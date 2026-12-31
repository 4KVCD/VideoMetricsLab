// CLI progress reporting implementation (progress.h).
#include "progress.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "vml/platform/this_process.h"
#include "vml/python_text.h"

namespace vml::cli {

Progress::Progress(bool quiet, bool jsonl, EventStream events)
    : quiet_(quiet && !jsonl),
      redraw_(!jsonl && platform::is_terminal(platform::Stream::error)),
      jsonl_(jsonl),
      events_(std::move(events)),
      began_(event_time()) {}

Progress::~Progress() { done(); }

void Progress::event(nlohmann::ordered_json event) {
    const std::lock_guard lock(mutex_);
    write_event(std::move(event));
}

void Progress::name_job(std::size_t index, nlohmann::ordered_json who) {
    const std::lock_guard lock(mutex_);
    jobs_[index] = std::move(who);
}

void Progress::job_event(std::size_t index, nlohmann::ordered_json event) {
    const std::lock_guard lock(mutex_);
    if (canceling_ || ended_.contains(index)) return;
    const Clock::time_point now = event_time();
    const auto last = last_event_.find(index);
    if (last != last_event_.end() && now - last->second < redraw_every_) {
        return;
    }
    last_event_[index] = now;
    write_event(with_job(index, std::move(event)), now);
}

void Progress::message(const std::string& text) {
    const std::lock_guard lock(mutex_);
    if (jsonl_) {
        write_event({{"event", "message"}, {"text", text}});
        return;
    }
    write(text);
}

void Progress::problem(const std::string& text) {
    const std::lock_guard lock(mutex_);
    if (jsonl_) {
        write_event({{"event", "problem"}, {"text", text}});
        return;
    }
    if (quiet_ || !redraw_) {
        platform::write_text(platform::Stream::error, text + "\n");
        return;
    }
    platform::write_text(platform::Stream::error, wipe() + text + "\n" + shown_);
}

bool Progress::comparisons(std::size_t count, const CancelToken& cancel, bool controls) {
    if (!redraw_ || quiet_) return !controls;
    const std::lock_guard lock(mutex_);
    if (canceling_) return true;
    if (controls) {
        input_.emplace();
        if (!input_->active()) return false;
    }
    output_.emplace(platform::Stream::error);
    color_ = output_->active() && !platform::environment_variable("NO_COLOR");
    dashboard_.total = count;
    cancel_ = cancel;
    return true;
}

void Progress::started(std::size_t index, const std::string& name, bool source_only) {
    const std::lock_guard lock(mutex_);
    if (!canceling_ && !ended_.contains(index)) {
        auto& job = dashboard_.active[index];
        job.name = name;
        job.source_only = source_only;
    }
}

void Progress::changed(std::size_t index, const VideoState& state) {
    const std::lock_guard lock(mutex_);
    if (canceling_ || ended_.contains(index)) return;
    auto& job = dashboard_.active[index];
    if (state.version < job.state.version) return;
    job.state = state;
    job.updated = active_seconds();
    if (!next_draw_) draw_dashboard();
}

void Progress::start() {
    const std::lock_guard lock(mutex_);
    if (redraw_ && !quiet_ && !ticker_.joinable()) {
        stopping_ = false;
        ticker_ = std::thread([this] { tick(); });
    }
}

void Progress::job(std::size_t index, LineText text, bool other_words) {
    if (quiet_ || jsonl_) {  // JSONL uses job_event() instead.
        return;
    }
    const std::lock_guard lock(mutex_);
    if (canceling_ || ended_.contains(index)) {
        return;
    }
    const auto [found, added] = lines_.try_emplace(index);
    Line& line = found->second;
    line.text = std::move(text);
    line.told = Clock::now();
    if (!redraw_) {
        if (!line.written || line.told - *line.written >= write_every_) {
            line.written = line.told;
            write(line.text(0.0, std::numeric_limits<std::size_t>::max()));
        }
    } else if (lines_.begin()->first == index && (added || other_words)) {
        draw();
    }
}

void Progress::finished(std::size_t index, const std::string& text, const char* status) {
    const std::lock_guard lock(mutex_);
    const bool first = ended_.insert(index).second;
    if (jsonl_) {
        nlohmann::ordered_json event{{"event", "video_done"}};
        if (status != nullptr) {
            event["status"] = status;
        }
        event["text"] = text;
        last_event_.erase(index);
        write_event(with_job(index, std::move(event)));
        return;
    }
    if (dashboard_.total) {
        if (first && status) dashboard_.finish(index, status);
        clear_dashboard();
        write(text);
        return;
    }
    const bool was_shown = !lines_.empty() && lines_.begin()->first == index;
    lines_.erase(index);
    if (was_shown && redraw_ && !quiet_) {
        platform::write_text(platform::Stream::error, wipe());
        shown_.clear();
    }
    write(text);
    if (was_shown && redraw_ && !quiet_ && !lines_.empty()) {
        draw();
    }
}

void Progress::canceling() {
    const std::lock_guard lock(mutex_);
    clear_dashboard();
    release_terminal();
    canceling_ = true;
    lines_.clear();
}

void Progress::done() {
    stop_ticking();
    const std::lock_guard lock(mutex_);
    clear_dashboard();
    release_terminal();
    lines_.clear();
}

double Progress::active_seconds() const { return cancel_->now() - cancel_->paused_seconds(); }

void Progress::release_terminal() {
    if (input_ && cancel_ && cancel_->paused()) cancel_->resume();
    input_.reset();
    output_.reset();
    cancel_.reset();
    dashboard_ = {};
    next_draw_.reset();
}

void Progress::clear_dashboard() {
    if (!shown_.empty()) platform::write_text(platform::Stream::error, wipe());
    shown_.clear();
    shown_rows_ = 0;
}

void Progress::read_key() {
    const platform::Key key = input_->poll();
    if (key == platform::Key::end) {
        if (cancel_->paused()) cancel_->resume();
        input_.reset();
    } else if (key == platform::Key::p || key == platform::Key::space) {
        if (cancel_->paused()) cancel_->resume();
        else if (!cancel_->cancelled()) cancel_->pause();
    }
}

void Progress::draw_dashboard() {
    const auto size = platform::terminal_size(platform::Stream::error);
    const bool paused = cancel_->paused();
    const auto rows = dashboard_.lines(size, active_seconds(), input_.has_value(), paused);
    const std::string erased = wipe();
    if (output_->active()) {
        shown_ = rows.front();
        if (color_) shown_ = (paused ? "\033[33m" : "\033[36m") + shown_ + "\033[0m";
        for (std::size_t i = 1; i < rows.size(); ++i) shown_ += "\r\n" + rows[i];
        shown_rows_ = rows.size();
    } else {
        // Keep the job rather than just the count if cursor movement is unavailable.
        shown_ = paused || rows.size() == 1 ? rows.front() : rows[1];
    }
    platform::write_text(platform::Stream::error, erased + shown_);
    next_draw_ = Clock::now() + redraw_every_;
}

void Progress::tick() {
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        const auto now = Clock::now();
        auto wake = next_draw_.value_or(now + redraw_every_);
        if (input_) wake = std::min(wake, now + std::chrono::milliseconds(50));
        if (woken_.wait_until(lock, wake, [this] { return stopping_; })) break;
        if (input_) read_key();
        if (next_draw_ && Clock::now() < *next_draw_) continue;
        if (dashboard_.total > dashboard_.completed + dashboard_.failed) {
            draw_dashboard();
        } else {
            next_draw_.reset();
            if (!lines_.empty()) draw();
        }
    }
}

void Progress::stop_ticking() {
    std::thread ticker;
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
        ticker = std::move(ticker_);
    }
    woken_.notify_all();
    if (ticker.joinable()) {
        ticker.join();
    }
}

void Progress::draw() {
    const Line& line = lines_.begin()->second;
    const std::string wiped = wipe();
    shown_ = line.text(std::chrono::duration<double>(Clock::now() - line.told).count(), widest_line_);
    platform::write_text(platform::Stream::error, wiped + shown_);
}

void Progress::write(const std::string& text) {
    if (quiet_) {
        return;
    }
    if (!redraw_) {
        platform::write_text(platform::Stream::error, text + "\n");
        return;
    }
    platform::write_text(platform::Stream::error, wipe() + text + "\n" + shown_);
}

Progress::Clock::time_point Progress::event_time() const { return events_.now ? events_.now() : Clock::now(); }

void Progress::write_event(nlohmann::ordered_json event) { write_event(std::move(event), event_time()); }

void Progress::write_event(nlohmann::ordered_json event, Clock::time_point now) {
    nlohmann::ordered_json timed;
    for (auto item = event.begin(); item != event.end(); ++item) {
        timed[item.key()] = item.value();
        if (item.key() == "event") {
            timed["seconds"] = std::round(std::chrono::duration<double>(now - began_).count() * 1000) / 1000;
        }
    }
    const auto line = timed.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace) + "\n";
    if (events_.write) events_.write(line);
    else platform::write_text(platform::Stream::error, line);
}

nlohmann::ordered_json Progress::with_job(std::size_t index, nlohmann::ordered_json event) const {
    nlohmann::ordered_json named;
    std::size_t at = 0;
    const auto who = jobs_.find(index);
    for (auto item = event.begin(); item != event.end(); ++item, ++at) {
        if (at == 1) {
            named["job"] = index;
            if (who != jobs_.end()) {
                named.update(who->second);
            }
        }
        named[item.key()] = item.value();
    }
    return named;
}

std::string Progress::wipe() const {
    if (shown_.empty()) return {};
    if (!shown_rows_) return "\r" + std::string(python_length(shown_), ' ') + "\r";
    std::string text = "\r\033[2K";
    for (std::size_t i = 1; i < shown_rows_; ++i) text += "\033[1A\033[2K";
    return text;
}

}  // namespace vml::cli
