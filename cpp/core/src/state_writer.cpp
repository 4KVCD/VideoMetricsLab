#include "state_writer.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "vml/append.h"
#include "vml/video_state.h"

namespace vml::job_parts {

namespace {

bool same_keys(const std::vector<std::string>& some, const std::vector<std::string>& others) {
    return some.size() == others.size() &&
           std::all_of(some.begin(), some.end(), [&others](const std::string& key) { return contains(others, key); });
}

std::vector<std::string> keys_of(const PassState& pass) {
    std::vector<std::string> keys;
    for (const MetricState& metric : pass.metrics) {
        keys.push_back(metric.key);
    }
    return keys;
}

bool among(const std::vector<int>& ids, int id) { return std::find(ids.begin(), ids.end(), id) != ids.end(); }

// Pass state transition helpers:

void run(PassState& pass) {
    pass.phase = PassPhase::starting;
    for (MetricState& metric : pass.metrics) {
        if (metric.phase == MetricPhase::to_do) {
            metric.phase = MetricPhase::running;
        }
    }
}

void queue(PassState& pass) {
    pass.phase = PassPhase::queued;
    pass.check.reset();
    for (MetricState& metric : pass.metrics) {
        if (metric.phase == MetricPhase::running) {
            metric.phase = MetricPhase::to_do;
        }
    }
}

void forget_reason(PassState& pass) {
    pass.restart = Restart::none;
    pass.restarting.clear();
    pass.to_cpu.clear();
}

// Marks the pass ended; remaining unscored metrics will be retried or failed next.
void close(PassState& pass) {
    queue(pass);
    pass.phase = PassPhase::ended;
    forget_reason(pass);
}

// Advances to the next attempt from frame 0 if the pass has already counted frames or ended.
void begin_again(PassState& pass) {
    if (pass.frames == 0 && pass.phase != PassPhase::ended) {
        return;  // Still on the current attempt.
    }
    ++pass.attempt;
    pass.phase = PassPhase::queued;
    pass.frames = 0;
    pass.fps = 0.0;
    pass.past_length = false;
}

// Records why metrics in `about` are restarting (and which move to CPU); no-op if none match.
void give_reason(PassState& pass, Restart why, const std::vector<std::string>& about,
                 const std::vector<std::string>& to_cpu) {
    forget_reason(pass);
    if (why == Restart::none) {
        return;
    }
    for (MetricState& metric : pass.metrics) {
        if (metric.phase == MetricPhase::done || !contains(about, metric.key)) {
            continue;
        }
        pass.restart = why;
        pass.restarting.push_back(metric.key);
        if (contains(to_cpu, metric.key)) {
            pass.to_cpu.push_back(metric.key);
            metric.place = Device::cpu;
        }
    }
}

// Returns the promised total frame count if valid and >= done, or nullopt if unknown.
std::optional<long long> promised(const TaskCount& counted) {
    return counted.total >= counted.done && counted.total > 0 ? std::optional(counted.total) : std::nullopt;
}

// Updates frame progress (`length` == nullopt when total is no longer known). Scorers signal
// the final frame by reporting total == done, or total == done + 1 when the file exceeded
// its estimated length (whole_so_far).
void count(PassState& pass, long long frames, std::optional<long long> length) {
    pass.frames = frames;
    if (frames > 0) {
        pass.phase = length == frames ? PassPhase::finishing : PassPhase::playing;
        pass.check.reset();
        forget_reason(pass);  // Clear restart notice once progress resumes.
    }
    const bool last_promised = length == frames + 1 && pass.length == frames;
    pass.past_length = !length && pass.length && frames >= *pass.length;
    if (length && !last_promised) {
        pass.length = length;
    }
}

// Handles a frame count regression without an explicit restart reason. Keeps the current
// attempt number so subsequent reports are not mistaken for another attempt.
void count_falls(PassState& pass) {
    pass.frames = 0;
    pass.fps = 0.0;
    pass.phase = PassPhase::starting;
    give_reason(pass, Restart::error, pass.left(), {});
}

}  // namespace

StateWriter::StateWriter(const std::vector<std::vector<PlannedPass>>& tasks) {
    for (const std::vector<PlannedPass>& plan : tasks) {
        tasks_.push_back({.plan = plan, .passes = add_passes(plan)});
    }
    changed();
}

std::vector<std::string> StateWriter::on_gpu(std::size_t task, const std::vector<std::string>& keys) const {
    std::vector<std::string> found;
    for (const PassState& pass : state_.passes) {
        for (const MetricState& metric : pass.metrics) {
            if (metric.place == Device::gpu && among(tasks_[task].passes, pass.id) && contains(keys, metric.key)) {
                found.push_back(metric.key);
            }
        }
    }
    return found;
}

PassState& StateWriter::pass(int id) {
    const auto found =
        std::find_if(state_.passes.begin(), state_.passes.end(), [id](const PassState& pass) { return pass.id == id; });
    if (found == state_.passes.end()) {
        throw std::logic_error("the video has no pass " + std::to_string(id));
    }
    return *found;
}

void StateWriter::remove_pass(Task& task, int id) {
    std::erase(task.passes, id);
    std::erase(task.now, id);
    std::erase_if(state_.passes, [id](const PassState& pass) { return pass.id == id; });
}

std::vector<int> StateWriter::add_passes(const std::vector<PlannedPass>& plan) {
    std::vector<int> ids;
    for (const PlannedPass& planned : plan) {
        PassState pass;
        pass.id = ++last_id_;
        pass.queue = planned.queue;
        for (const auto& [key, place] : planned.metrics) {
            pass.metrics.push_back({.key = key, .place = place, .failure = {}});
        }
        state_.passes.push_back(std::move(pass));
        ids.push_back(last_id_);
    }
    return ids;
}

int StateWriter::pass_for(Task& task, const std::vector<std::string>& keys) {
    for (const int id : task.passes) {
        const PassState& found = pass(id);
        if (same_keys(found.left(), keys) || same_keys(keys_of(found), keys)) {
            return id;
        }
    }
    return hand_over(task, task, keys);
}

int StateWriter::hand_over(Task& task, Task& to, const std::vector<std::string>& keys) {
    PassState taken;
    taken.id = ++last_id_;
    for (const int id : std::vector<int>(task.passes)) {
        PassState& from = pass(id);
        taken.queue = from.queue;
        const auto leaves = [&keys](const MetricState& metric) { return contains(keys, metric.key); };
        if (std::none_of(from.metrics.begin(), from.metrics.end(), leaves)) {
            continue;
        }
        taken.decoding = from.decoding;
        taken.length = from.length;
        std::copy_if(from.metrics.begin(), from.metrics.end(), std::back_inserter(taken.metrics), leaves);
        std::erase_if(from.metrics, leaves);
        if (from.restart != Restart::none) {  // Carry the restart reason with the moved metrics.
            const std::vector<std::string> about = from.restarting;
            const std::vector<std::string> to_cpu = from.to_cpu;
            give_reason(taken, from.restart, about, to_cpu);
            give_reason(from, from.restart, about, to_cpu);
        }
        if (from.metrics.empty()) {
            remove_pass(task, id);
        }
    }
    const int before = to.passes.empty() ? 0 : to.passes.back();
    const auto last = std::find_if(state_.passes.begin(), state_.passes.end(),
                                   [before](const PassState& pass) { return pass.id == before; });
    to.passes.push_back(taken.id);
    state_.passes.insert(last == state_.passes.end() ? last : std::next(last), std::move(taken));
    return last_id_;
}

void StateWriter::comes_next(Task& task, int id) {
    const auto first = std::find_if(task.passes.begin(), task.passes.end(),
                                    [&](int other) { return other == id || pass(other).phase != PassPhase::ended; });
    if (first == task.passes.end() || *first == id) {
        return;
    }
    const int before = *first;
    const PassState moved = pass(id);
    std::erase_if(state_.passes, [id](const PassState& pass) { return pass.id == id; });
    state_.passes.insert(std::find_if(state_.passes.begin(), state_.passes.end(),
                                      [before](const PassState& pass) { return pass.id == before; }),
                         moved);
    std::erase(task.passes, id);
    task.passes.insert(std::find(task.passes.begin(), task.passes.end(), before), id);
}

void StateWriter::leave(Task& task, const std::vector<int>& but) {
    for (const int id : std::exchange(task.now, {})) {
        PassState& before = pass(id);
        if (among(but, id)) {
            continue;
        }
        // A pass that never counted frames and wasn't explicitly named stays queued for later.
        before.frames == 0 && !task.named && !before.left().empty() ? queue(before) : close(before);
    }
}

bool StateWriter::waits(const std::vector<std::optional<TaskWait>>& tasks) {
    bool others = false;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        others = others || tasks_[task].wait != tasks[task];
        tasks_[task].wait = tasks[task];
    }
    if (others) {
        changed();
    }
    return others;
}

void StateWriter::takes(std::size_t task) {
    Task& own = tasks_[task];
    own.wait.reset();
    if (!own.passes.empty()) {
        own.now = {own.passes.front()};
        run(pass(own.passes.front()));
    }
    changed();
}

void StateWriter::begins_pass(std::size_t task, const std::vector<std::string>& keys, int passes_left,
                              bool counts_anew) {
    Task& own = tasks_[task];
    const int next = pass_for(own, keys);
    leave(own, {next});
    comes_next(own, next);
    PassState& begun = pass(next);
    begin_again(begun);
    for (MetricState& metric : begun.metrics) {
        metric.phase = contains(keys, metric.key) ? MetricPhase::to_do : metric.phase;
    }
    run(begun);
    own.now = {next};
    own.named = true;
    own.alone = false;
    own.reached = counts_anew ? 0 : own.reached;
    own.before = own.reached;
    own.passes_left = std::max(1, passes_left);
    changed();
}

void StateWriter::goes_on_on_cpu(std::size_t task, const std::vector<std::string>& keys) {
    Task& own = tasks_[task];
    own.named = false;
    leave(own, {});
    for (const std::string& key : keys) {
        PassState& moved = pass(pass_for(own, {key}));
        begin_again(moved);
        for (MetricState& metric : moved.metrics) {
            metric.place = metric.key == key ? Device::cpu : metric.place;
        }
        if (own.now.empty()) {
            own.now = {moved.id};
            run(moved);
        }
    }
    own.alone = false;
    own.before = own.reached = 0;
    own.passes_left = 1;
    changed();
}

bool StateWriter::counts(std::size_t task, const TaskCount& counted) {
    Task& own = tasks_[task];
    goes_on(own);
    if (counted.done < own.before) {
        own.before = 0;  // Task restarted counting from 0 (e.g., stock Vship fallback).
    }
    own.reached = counted.done;
    const long long frames = counted.done - own.before;
    std::optional<long long> length = promised(counted);
    if (length) {
        length = (*length - own.before) / own.passes_left;
    }
    const bool fell = !own.now.empty() &&
                      std::all_of(own.now.begin(), own.now.end(), [&](int id) { return frames < pass(id).frames; });
    for (const int id : own.now) {
        PassState& now = pass(id);
        if (fell) {
            count_falls(now);
        } else if (frames >= now.frames && (now.phase != PassPhase::finishing || own.now.size() == 1)) {
            count(now, frames, length);  // Otherwise this report is from a slower parallel part (counts_part).
        }
    }
    changed();
    return fell;
}

bool StateWriter::counts_part(std::size_t task, const std::vector<std::string>& keys, const TaskCount& counted) {
    bool of_a_pass = false;
    for (const int id : tasks_[task].now) {
        PassState& now = pass(id);
        const std::vector<std::string> own = keys_of(now);
        if (!std::all_of(own.begin(), own.end(), [&keys](const std::string& key) { return contains(keys, key); })) {
            continue;  // Pass contains other metrics too, so it tracks the slower part overall.
        }
        of_a_pass = true;
        if (now.phase == PassPhase::queued) {
            run(now);
        }
        if (counted.done < now.frames) {
            count_falls(now);
        } else {
            count(now, counted.done, promised(counted));
        }
    }
    if (of_a_pass) {
        changed();
    }
    return of_a_pass;
}

void StateWriter::starts_over(Task& task, Restart why, const std::vector<std::string>& about,
                              const std::vector<std::string>& to_cpu, bool waits) {
    std::vector<int> again;          // Passes restarting in place (or recording a reason before counting).
    std::vector<std::string> apart;  // Metrics splitting out of a pass whose other metrics continue.
    for (const int id : task.passes) {
        const PassState& found = pass(id);
        const std::vector<std::string> left = found.left();
        std::vector<std::string> of_it;
        std::copy_if(left.begin(), left.end(), std::back_inserter(of_it),
                     [&about](const std::string& key) { return contains(about, key); });
        if (of_it.empty()) {
            continue;
        }
        if (of_it.size() == left.size() || (found.frames == 0 && !waits)) {
            again.push_back(id);
        } else {
            append(apart, of_it);
        }
    }
    for (const int id : again) {
        begin_again(pass(id));
        give_reason(pass(id), why, about, to_cpu);
    }
    const auto is_now = [&task](int id) { return among(task.now, id); };
    const bool others_go_on =
        std::any_of(task.now.begin(), task.now.end(), [&again](int id) { return !among(again, id); });
    // Normally active passes run in parallel, but a named Vship pass that failed is
    // followed sequentially by retry passes for its failed metrics.
    const bool in_turn =
        task.named && !again.empty() && !(others_go_on && std::any_of(again.begin(), again.end(), is_now));
    if (in_turn) {
        task.named = false;
        leave(task, again);
        task.now = {again.front()};
    }
    for (const int id : again) {
        is_now(id) ? run(pass(id)) : queue(pass(id));
    }
    if (!apart.empty()) {  // Run split-out metrics alongside the rest of their pass.
        const int beside = hand_over(task, task, apart);
        give_reason(pass(beside), why, about, to_cpu);
        run(pass(beside));
        task.now.push_back(beside);
    }
}

void StateWriter::goes_on(Task& task) {
    for (const int id : task.now) {
        if (pass(id).phase == PassPhase::queued) {
            run(pass(id));
        }
    }
    task.alone = false;
}

void StateWriter::says(std::size_t task, const RunStatus& status) {
    Task& own = tasks_[task];
    const bool waits = status.activity == Activity::waiting;
    std::vector<int> about_these = own.now;  // Passes affected by this status.
    if (status.restart != Restart::none) {
        std::vector<std::string> about = status.restarting;
        for (const int id : own.now) {
            if (status.restarting.empty()) {
                append(about, pass(id).left());
            }
        }
        starts_over(own, status.restart, about, status.to_cpu, waits);
        about_these.clear();
        std::copy_if(own.now.begin(), own.now.end(), std::back_inserter(about_these), [&](int id) {
            const std::vector<std::string> keys = keys_of(pass(id));
            return std::any_of(keys.begin(), keys.end(),
                               [&about](const std::string& key) { return contains(about, key); });
        });
    } else if (!waits) {
        goes_on(own);
    }
    own.alone = own.alone || waits;
    if (status.kind == StatusKind::gpu_retry_alone) {
        own.before = own.reached = 0;  // Retry counts from frame 0.
    }
    for (const int id : about_these) {
        PassState& now = pass(id);
        if (waits) {
            queue(now);
        } else if (status.activity == Activity::black_bars && now.frames == 0) {
            now.phase = PassPhase::black_bars;
            now.check = status.progress;
        } else if (now.phase == PassPhase::black_bars) {
            now.phase = PassPhase::starting;
            now.check.reset();
        }
    }
    if (const std::optional<FallbackNote> note = note_of(status);
        note && std::find(state_.fallbacks.begin(), state_.fallbacks.end(), *note) == state_.fallbacks.end()) {
        state_.fallbacks.push_back(*note);
    }
    changed();
}

void StateWriter::places(std::size_t task, const std::vector<std::string>& keys,
                         const std::vector<std::string>& on_gpu) {
    for (const int id : tasks_[task].passes) {
        for (MetricState& metric : pass(id).metrics) {
            if (contains(keys, metric.key)) {
                metric.place = contains(on_gpu, metric.key) ? Device::gpu : Device::cpu;
            }
        }
    }
    changed();
}

void StateWriter::decodes(std::size_t task, const std::optional<HardwareDecoding>& decoding) {
    for (const int id : tasks_[task].now) {
        pass(id).decoding = decoding;
    }
    changed();
}

void StateWriter::made(std::size_t task, const std::vector<std::string>& keys) {
    Task& own = tasks_[task];
    for (const int id : own.passes) {
        PassState& of = pass(id);
        for (MetricState& metric : of.metrics) {
            metric.phase = contains(keys, metric.key) ? MetricPhase::done : metric.phase;
        }
        if (of.left().empty()) {
            close(of);
            std::erase(own.now, id);
        }
    }
    changed();
}

void StateWriter::timed(std::size_t task, double fps) {
    for (const int id : tasks_[task].now) {
        pass(id).fps = fps;
    }
    changed();
}

void StateWriter::ends(std::size_t task, const std::function<MetricEnd(const std::string& key)>& came_out) {
    Task& own = tasks_[task];
    own.now.clear();
    for (const int id : own.passes) {
        PassState& over = pass(id);
        close(over);
        for (MetricState& metric : over.metrics) {
            const MetricEnd end = came_out(metric.key);
            metric.phase = end.phase;
            metric.failure = end.failure;
        }
    }
    changed();
}

void StateWriter::leaves_to(std::size_t task, std::size_t other, const std::vector<std::string>& keys, Restart why) {
    Task& from = tasks_[task];
    Task& to = tasks_[other];
    PassState& own = pass(hand_over(from, to, keys));
    queue(own);
    own.decoding.reset();  // The new task uses its own decoders.
    give_reason(own, why, keys, {});
    // Keep each task's plan updated in case it later starts afresh.
    PlannedPass planned{own.queue, {}};
    for (PlannedPass& before : from.plan) {
        const auto leaves = [&keys](const auto& metric) { return contains(keys, metric.first); };
        std::copy_if(before.metrics.begin(), before.metrics.end(), std::back_inserter(planned.metrics), leaves);
        std::erase_if(before.metrics, leaves);
    }
    to.plan.push_back(std::move(planned));
    changed();
}

void StateWriter::starts_afresh(std::size_t task, Restart why, bool in_queue) {
    Task& own = tasks_[task];
    std::vector<PassState> before;
    for (const int id : std::vector<int>(own.passes)) {
        before.push_back(pass(id));
        remove_pass(own, id);
    }
    own = {.plan = own.plan, .passes = add_passes(own.plan)};
    for (int& id : own.passes) {
        PassState& fresh = pass(id);
        // Reuse the previous pass ID and increment attempt when the metric set matches.
        const auto same = std::find_if(before.begin(), before.end(), [&fresh](const PassState& old) {
            return same_keys(keys_of(old), keys_of(fresh));
        });
        if (same != before.end()) {
            id = fresh.id = same->id;
            fresh.attempt = same->attempt + 1;
            fresh.length = same->length;
        }
        give_reason(fresh, why, keys_of(fresh), {});
    }
    if (!in_queue && !own.passes.empty()) {
        own.now = {own.passes.front()};
        run(pass(own.passes.front()));
    }
    changed();
}

void StateWriter::does(VideoStep step) {
    state_.step = step;
    changed();
}

void StateWriter::ends_video(VideoEnd end) {
    state_.step = VideoStep::none;
    state_.end = end;
    changed();
}

// Returns what is blocking this task's first queued pass.
PassWait StateWriter::wait_of(std::size_t task) {
    const Task& own = tasks_[task];
    PassWait wait;
    for (std::size_t other = 0; other < tasks_.size(); ++other) {
        const bool named =
            own.wait && std::find(own.wait->tasks.begin(), own.wait->tasks.end(), other) != own.wait->tasks.end();
        for (const int id : tasks_[other].passes) {
            const PassState& found = pass(id);
            const bool beside = own.alone && other != task && found.queue == Device::gpu && found.under_way();
            if (beside || (named && found.phase != PassPhase::ended)) {
                wait.passes.push_back(id);
            }
        }
    }
    wait.others = own.wait && own.wait->by_others;
    return wait;
}

void StateWriter::changed() {
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        std::optional<int> before;  // Earlier unfinished pass in this task.
        for (const int id : tasks_[task].passes) {
            PassState& own = pass(id);
            if (own.phase == PassPhase::queued) {
                own.began = 0;  // Reset even if sibling metrics split off and ran ahead.
            } else if (own.began == 0) {
                own.began = ++begun_;
            }
            own.wait.reset();
            if (own.phase == PassPhase::queued) {
                own.wait = before ? PassWait{{*before}} : wait_of(task);
                for (const int waited_for : own.wait->passes) {
                    if (std::find(own.after.begin(), own.after.end(), waited_for) == own.after.end()) {
                        own.after.push_back(waited_for);
                    }
                }
            }
            if (own.phase != PassPhase::ended) {
                before = id;
            }
        }
    }
    ++state_.version;
}

}  // namespace vml::job_parts
