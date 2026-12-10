#include "vml/run_line.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <string_view>
#include <utility>

#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/time_format.h"

namespace vml {

namespace {

// A group of a video's metrics that are calculated together, in one place,
// with how far along they are: one entry on the video's line.
struct MetricUnit {
    std::string place;  // "CPU" or "GPU": where the metrics are calculated now
    std::vector<std::string> keys;
    TaskStatus state = TaskStatus::starting;  // queued: a later pass of a task
    const TaskSnapshot* task = nullptr;
    long long done = 0;  // progress is done / whole; the line rounds it down
    long long whole = 0;
    // whole / scale is the pass's frame count, so (whole - done) / scale /
    // fps is the seconds left.
    long long scale = 1;
    double fps = 0.0;
    // Why its metrics start again, and whether they go on on the CPU (TaskSnapshot's, of these metrics alone).
    Restart restart = Restart::none;
    bool to_cpu = false;
};

bool contains(const std::vector<std::string>& keys, const std::string& key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// `english` with its {fields} filled from `values`, as Python's str.format
// fills them: "{name}", "{name:,}" for a whole number with its thousands
// grouped, and "{name:.Nf}" for a number with N decimals.
std::string filled(std::string_view english, const WordingValues& values) {
    std::string out;
    std::size_t at = 0;
    while (at < english.size()) {
        const char c = english[at];
        if ((c == '{' || c == '}') && at + 1 < english.size() && english[at + 1] == c) {
            out += c;
            at += 2;
            continue;
        }
        const std::size_t close = c == '{' ? english.find('}', at) : std::string_view::npos;
        if (close == std::string_view::npos) {
            out += c;
            ++at;
            continue;
        }
        const std::string_view field = english.substr(at + 1, close - at - 1);
        const std::size_t colon = field.find(':');
        const std::string_view name = field.substr(0, colon);
        const std::string_view spec = colon == std::string_view::npos ? std::string_view() : field.substr(colon + 1);
        const auto found = std::find_if(values.begin(), values.end(),
                                        [name](const auto& value) { return value.first == name; });
        if (found == values.end()) {
            out += english.substr(at, close - at + 1);
        } else if (const auto* text = std::get_if<std::string>(&found->second)) {
            out += *text;
        } else if (const auto* number = std::get_if<long long>(&found->second)) {
            out += spec == "," ? with_thousands(*number) : std::to_string(*number);
        } else if (spec.size() >= 3 && spec.front() == '.' && spec.back() == 'f') {
            const int decimals = std::stoi(std::string(spec.substr(1, spec.size() - 2)));
            out += format_fixed(std::get<double>(found->second), decimals);
        } else {
            out += python_repr(std::get<double>(found->second));
        }
        at = close + 1;
    }
    return out;
}

// A task's state as the line says it: one that has counted frames starts again until its pass counts one.
TaskStatus shown_state(const TaskSnapshot& task) {
    return task.state == TaskStatus::running && !task.pass_counts ? TaskStatus::starting : task.state;
}

// Adds the units for `task`'s metrics among `keys` whose pass in `place` is
// over: those done, and the others: failed or, the task cancelled,
// cancelled. With `may_retry`, they wait for the rest of their task, which
// may calculate them again another way: failed once it has ended.
void add_finished(std::vector<MetricUnit>& units, const TaskSnapshot& task, const std::vector<std::string>& keys,
                  const std::string& place, bool may_retry) {
    std::vector<std::string> kept;
    std::vector<std::string> unmade;
    for (const std::string& key : keys) {
        (contains(task.done_keys, key) ? kept : unmade).push_back(key);
    }
    if (!kept.empty()) {
        units.push_back({place, kept, TaskStatus::done, &task});
    }
    if (!unmade.empty()) {
        const TaskStatus ended = task.state == TaskStatus::cancelled    ? TaskStatus::cancelled
                                 : may_retry && !task_ended(task.state) ? TaskStatus::queued
                                                                        : TaskStatus::failed;
        units.push_back({place, unmade, ended, &task});
    }
}

// Adds the unit for `task`'s metrics `keys`, still being calculated in
// `place`.
void add_under_way(std::vector<MetricUnit>& units, const TaskSnapshot& task, const std::vector<std::string>& keys,
                   const std::string& place) {
    units.push_back({place, keys, shown_state(task), &task, task.current, task.total, 1, task.fps});
}

// Adds the units of a task whose metrics `place` calculates in passes: those finished, under way and queued.
void add_pass_units(std::vector<MetricUnit>& units, const TaskSnapshot& task, const std::string& place) {
    std::vector<std::vector<std::string>> passes;
    for (const std::vector<std::string>& group : task.passes) {
        if (!group.empty()) {
            passes.push_back(group);
        }
    }
    if (passes.empty()) {
        passes.push_back(task.metric_keys);
    }
    if (task_ended(task.state)) {
        for (const std::vector<std::string>& group : passes) {
            add_finished(units, task, group, place, false);
        }
        return;
    }
    if (task.state != TaskStatus::running || !task.phase) {
        // Its passes with scores for all their metrics are done (before a retry of the others, gpu_retry_alone),
        // the first of the rest is under way, those after it queued. All scored (a retry of them all): from the first.
        const auto scored = [&task](const std::vector<std::string>& group) {
            return std::all_of(group.begin(), group.end(),
                               [&task](const std::string& key) { return contains(task.done_keys, key); });
        };
        std::size_t first = static_cast<std::size_t>(std::find_if_not(passes.begin(), passes.end(), scored) -
                                                     passes.begin());
        first = first == passes.size() ? 0 : first;
        for (std::size_t position = 0; position < passes.size(); ++position) {
            if (position < first) {
                add_finished(units, task, passes[position], place, true);
            } else if (position == first) {
                add_under_way(units, task, passes[position], place);
            } else {
                units.push_back({place, passes[position], TaskStatus::queued, &task});
            }
        }
        return;
    }
    const auto [number, count, start] = *task.phase;
    for (std::size_t position = 1; position <= passes.size(); ++position) {
        const auto at = static_cast<long long>(position);
        if (at < number) {
            add_finished(units, task, passes[position - 1], place, true);
        } else if (at == number) {
            // All of the task's passes share one progress count (Vship's
            // task). This pass counts from `start`, out of `left` passes of
            // the same length.
            const long long left = std::max(1LL, count - number + 1);
            units.push_back({place, passes[position - 1], shown_state(task), &task, (task.current - start) * left,
                             task.total - start, left, task.fps});
        } else {
            units.push_back({place, passes[position - 1], TaskStatus::queued, &task});
        }
    }
}

// Adds the units of a task on the CPU, or one the CPU took over: those of its
// metrics the GPU keeps (finished), then its metrics on the CPU, in passes
// one after the other or in one, less those the GPU calculates in it.
void add_cpu_units(std::vector<MetricUnit>& units, const TaskSnapshot& task) {
    const bool ended = task_ended(task.state);
    if (!task.cpu_keys.empty()) {
        std::vector<std::string> kept;
        std::copy_if(task.metric_keys.begin(), task.metric_keys.end(), std::back_inserter(kept),
                     [&task](const std::string& key) { return !contains(task.cpu_keys, key); });
        add_finished(units, task, kept, "GPU", false);  // the CPU took what it could: the rest failed
        if (task.phase) {
            add_pass_units(units, task, "CPU");
            return;
        }
    }
    const std::vector<std::string>& keys = task.cpu_keys.empty() ? task.metric_keys : task.cpu_keys;
    // Those the GPU calculates in the same pass (CIEDE2000, CAMBI and MS-SSIM, as its
    // CPU scorer said: gpu_keys) are GPU metrics, with the pass's figures.
    std::vector<std::string> on_cpu;
    std::vector<std::string> on_gpu;
    for (const std::string& key : keys) {
        (contains(task.gpu_keys, key) ? on_gpu : on_cpu).push_back(key);
    }
    for (const auto& [group, place] : {std::pair{&on_cpu, "CPU"}, std::pair{&on_gpu, "GPU"}}) {
        if (group->empty()) {
            continue;
        }
        if (ended) {
            add_finished(units, task, *group, place, false);
        } else {
            add_under_way(units, task, *group, place);
        }
    }
}

// `units` with each metric in the last unit it is in only, in their order.
std::vector<MetricUnit> last_unit_of_each_metric(const std::vector<MetricUnit>& units) {
    std::vector<MetricUnit> kept;
    std::set<std::string> seen;
    for (auto unit = units.rbegin(); unit != units.rend(); ++unit) {
        std::vector<std::string> keys;
        for (const std::string& key : unit->keys) {
            if (seen.insert(key).second) {
                keys.push_back(key);
            }
        }
        if (!keys.empty()) {
            kept.push_back(*unit);
            kept.back().keys = std::move(keys);
        }
    }
    std::reverse(kept.begin(), kept.end());
    return kept;
}

// `units` with the metrics of each that `apart` says apart from its others, in a unit of their own after them, as
// `mark` makes it.
std::vector<MetricUnit> split_units(const std::vector<MetricUnit>& units,
                                    const std::function<bool(const MetricUnit&, const std::string&)>& apart,
                                    const std::function<void(MetricUnit&)>& mark) {
    std::vector<MetricUnit> split;
    for (const MetricUnit& unit : units) {
        MetricUnit others = unit;
        MetricUnit own = unit;
        std::erase_if(others.keys, [&](const std::string& key) { return apart(unit, key); });
        std::erase_if(own.keys, [&](const std::string& key) { return !apart(unit, key); });
        if (!others.keys.empty()) {
            split.push_back(std::move(others));
        }
        if (!own.keys.empty()) {
            mark(own);
            split.push_back(std::move(own));
        }
    }
    return split;
}

// The units of one of a video's task snapshots. The reason its metrics start
// again for is given to the units of the metrics it is about alone, which
// start while the pass's others go on.
std::vector<MetricUnit> task_units(const TaskSnapshot& task) {
    std::vector<MetricUnit> units;
    if (task.lane == Device::cpu || !task.cpu_keys.empty()) {
        add_cpu_units(units, task);
    } else {
        add_pass_units(units, task, "GPU");
        units = split_units(
            units, [&task](const MetricUnit&, const std::string& key) { return contains(task.cpu_planned, key); },
            [](MetricUnit& unit) { unit.place = "CPU"; });
    }
    if (task.restart == Restart::none) {
        return units;
    }
    const auto starts = [&task](const MetricUnit& unit) {
        return unit.state == TaskStatus::starting || unit.state == TaskStatus::waiting ||
               (unit.state == TaskStatus::running && !task.restarting.empty());
    };
    units = split_units(
        units,
        [&](const MetricUnit& unit, const std::string& key) {
            return starts(unit) && (task.restarting.empty() || contains(task.restarting, key));
        },
        [&task](MetricUnit& unit) {
            unit.restart = task.restart;
            unit.state = unit.state == TaskStatus::running ? TaskStatus::starting : unit.state;
        });
    return split_units(
        units,
        [&](const MetricUnit& unit, const std::string& key) {
            return unit.restart != Restart::none && contains(task.to_cpu, key);
        },
        [](MetricUnit& unit) { unit.to_cpu = true; });
}

// Adds a pass's units (`own`) to `units`, with `held`, the GPU's units of the
// CPU metrics scored beside that pass (TaskSnapshot::beside), such as VMAF
// YUV's U and V beside VMAF: each joins the pass's first GPU unit in its
// state, with the metrics that unit lacks. One with none to join (the pass's
// metrics moved to the CPU after a GPU failure) is shown on its own, before
// them, as it was.
void add_pass(std::vector<MetricUnit>& units, std::vector<MetricUnit> held, std::vector<MetricUnit> own) {
    for (MetricUnit& unit : held) {
        const auto pass = std::find_if(own.begin(), own.end(), [&unit](const MetricUnit& candidate) {
            return candidate.place == "GPU" && candidate.state == unit.state && candidate.restart == unit.restart &&
                   candidate.to_cpu == unit.to_cpu;
        });
        if (pass == own.end()) {
            units.push_back(std::move(unit));
            continue;
        }
        for (const std::string& key : unit.keys) {
            if (!contains(pass->keys, key)) {
                pass->keys.push_back(key);
            }
        }
    }
    units.insert(units.end(), std::make_move_iterator(own.begin()), std::make_move_iterator(own.end()));
}

// The metric among `keys` that names the plane `key` (MetricDefinition::plane_of): its own, or for PSNR YUV's
// planes PSNR YUV (6:1:1), made of the same planes. Empty for a key that is not a plane, or whose metric is not
// among `keys`.
std::string_view naming_metric(const std::string& key, const std::vector<std::string>& keys) {
    const std::string_view metric = metric_definition(key).plane_of;
    if (!metric.empty() && contains(keys, std::string(metric))) {
        return metric;
    }
    if (metric == "psnr_yuv" && contains(keys, "psnr_yuv_mse")) {
        return "psnr_yuv_mse";
    }
    return {};
}

// A YUV metric counts as one on the line. In each unit, its planes are not
// named beside it, and its U and V together are named as it: the metric they
// make (VMAF YUV from VMAF's Y, PSNR YUV from a saved Y), unless it is
// elsewhere on the line. A plane alone, one that failed while the rest of its
// metric was done, or one asked alone, keeps its own name. A plane's key is
// its metric's with "_y", "_u" or "_v" after it.
// PSNR YUV averaged in decibels counts as PSNR YUV: the two are one
// calculation, and their names differ in how the planes are averaged.
void fold_planes(std::vector<MetricUnit>& units) {
    std::set<std::string> on_line;
    for (const MetricUnit& unit : units) {
        on_line.insert(unit.keys.begin(), unit.keys.end());
    }
    for (MetricUnit& unit : units) {
        std::vector<std::string> named;
        for (const std::string& key : unit.keys) {
            std::string name = key;
            if (const std::string metric(metric_definition(key).plane_of); !metric.empty()) {
                if (!naming_metric(key, unit.keys).empty()) {
                    continue;  // its metric is named
                }
                if (contains(unit.keys, metric + "_u") && contains(unit.keys, metric + "_v") &&
                    !on_line.contains(metric)) {
                    name = metric;
                }
            }
            if (name == "psnr_yuv") {
                name = "psnr_yuv_mse";
            }
            if (!contains(named, name)) {
                named.push_back(std::move(name));
            }
        }
        unit.keys = std::move(named);
    }
    std::erase_if(units, [](const MetricUnit& unit) { return unit.keys.empty(); });
}

// Splits a video's metrics into the units they are calculated in, in the
// order they run. A unit is one pass of one or more metrics, in one place.
// Each metric appears in one unit only: the last one it is in, for example
// its retry. When the CPU takes over the metrics of a task in the GPU's
// queue (after a GPU failure), they are shown as CPU metrics, with the
// CPU's figures. A YUV metric's planes are named as it (fold_planes).
std::vector<MetricUnit> metric_units(const std::vector<TaskSnapshot>& tasks) {
    std::vector<MetricUnit> units;
    std::vector<MetricUnit> held;  // the GPU's units of a beside snapshot, for the next snapshot's pass
    for (const TaskSnapshot& task : tasks) {
        std::vector<MetricUnit> made = task_units(task);
        if (task.beside) {
            for (MetricUnit& unit : made) {
                (unit.place == "GPU" ? held : units).push_back(std::move(unit));
            }
            continue;
        }
        add_pass(units, std::exchange(held, {}), std::move(made));
    }
    units.insert(units.end(), held.begin(), held.end());  // a beside snapshot with no pass after it
    std::vector<MetricUnit> kept = last_unit_of_each_metric(units);
    fold_planes(kept);
    return last_unit_of_each_metric(kept);  // two units may hold what is one metric once folded
}

// `done` of `whole` in tenths of a percent, rounded down, so that 99.96%
// does not read "100.0%" while work remains.
long long tenths_done(long long done, long long whole) {
    return whole > 0 ? std::min(1000LL, 1000 * std::max(0LL, done) / whole) : 0;
}

std::string percent_text(long long tenths) {
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + "%";
}

// `names` in a list: "PSNR, VMAF NEG".
std::string listed(const std::vector<std::string>& names, const Wording& wording) {
    const std::string separator = wording.text(", ", {});
    std::string text;
    for (const std::string& name : names) {
        text += (text.empty() ? "" : separator) + name;
    }
    return text;
}

// The metrics' names on the line: the short ones, as a name with a bracket of its own ("VMAF YUV (6:1:1)") would
// stand beside its state's.
std::vector<std::string> metric_names(const std::vector<std::string>& keys) {
    std::vector<std::string> names;
    for (const std::string& key : keys) {
        names.emplace_back(metric_definition(key).short_label);
    }
    return names;
}

// `keys` as a unit of the line would name them (fold_planes).
std::vector<std::string> names_on_line(const std::vector<std::string>& keys) {
    std::vector<MetricUnit> units{{"", keys, TaskStatus::done, nullptr}};
    fold_planes(units);
    return units.empty() ? std::vector<std::string>() : metric_names(units.front().keys);
}

// "{time} remaining". A second at the least, as work remains.
std::string time_remaining(double seconds, const Wording& wording) {
    return wording.text("{time} remaining", {{"time", format_hms(std::max(1.0, seconds))}});
}

std::string in_brackets(const std::string& text, const std::string& state, const Wording& wording) {
    return wording.text("{kind} ({step})", {{"kind", text}, {"step", state}});
}

// How far a part of the line is.
struct Figures {
    std::optional<long long> tenths;  // none where the number of frames is not known; 1000: the last is in
    long long frames = 0;
    struct Speed {
        double fps;
        double seconds_left;
    };
    std::optional<Speed> speed;  // none before the first
};

// A running unit's figures, of its own pass.
Figures unit_figures(const MetricUnit& unit) {
    Figures figures;
    figures.frames = std::max(0LL, unit.done) / unit.scale;
    if (unit.whole > 0) {
        figures.tenths = tenths_done(unit.done, unit.whole);
        if (unit.fps > 0) {
            const double frames_left =
                static_cast<double>(std::max(0LL, unit.whole - unit.done)) / static_cast<double>(unit.scale);
            figures.speed = Figures::Speed{unit.fps, frames_left / unit.fps};
        }
    }
    return figures;
}

// `head` with how far its metrics are: "CPU metric: PSNR 14.6% (9.8 fps, 0:00:22 remaining)".
std::string with_figures(const std::string& head, const Figures& figures, bool paused, const Wording& wording) {
    const auto& say = wording.text;
    if (!figures.tenths) {
        if (figures.frames < 2) {
            return in_brackets(head, paused ? say("paused", {}) : say("starting", {}), wording);
        }
        const std::string text =
            say("{metrics}, {frames:,} frames done", {{"metrics", head}, {"frames", figures.frames}});
        return paused ? in_brackets(text, say("paused", {}), wording) : text;
    }
    const std::string percent = percent_text(*figures.tenths);
    const bool all_frames = *figures.tenths == 1000;  // its scorer said so (whole_so_far): it puts the scores together
    if (paused) {  // the last speed and time left would read as if it were still running
        return in_brackets(
            head,
            *figures.tenths == 0 || all_frames ? say("paused", {}) : say("paused at {percent}", {{"percent", percent}}),
            wording);
    }
    if (all_frames) {
        return in_brackets(head, say("finishing", {}), wording);
    }
    const std::string text = head + " " + percent;
    if (!figures.speed) {
        return in_brackets(text, say("estimating time remaining", {}), wording);
    }
    const double fps = std::max(0.01, figures.speed->fps);
    const std::string speed = fps < 1.0 ? say("{fps:.2f} fps", {{"fps", fps}}) : say("{fps:.1f} fps", {{"fps", fps}});
    return in_brackets(text, listed({speed, time_remaining(figures.speed->seconds_left, wording)}, wording), wording);
}

// How a unit's metrics begin, or begin again, as the line says it: each case has its words (no default).
std::string starting_words(const MetricUnit& unit, const Wording& wording) {
    const auto& say = wording.text;
    switch (unit.restart) {
    case Restart::none:
        return say("starting", {});
    case Restart::other_decoder:
        return say("starting over with another decoder", {});
    case Restart::decoding:
        return say("starting over after a decoding problem", {});
    case Restart::read_problem:
        return say("starting over after a problem reading a video", {});
    case Restart::low_memory:
        return say("low on memory, starting over in two parts", {});
    case Restart::gpu_error:
        return unit.to_cpu ? say("starting over on the CPU after a GPU error", {})
                           : say("starting over after a GPU error", {});
    case Restart::no_gpu:
        return say("starting on the CPU instead of the GPU", {});
    case Restart::error:
        return say("starting over after an error", {});
    }
    return {};
}

// What a waiting unit waits for: what its scheduler says (TaskSnapshot::waiting_on).
std::string waiting_words(const MetricUnit& unit, const Wording& wording) {
    const auto& say = wording.text;
    const TaskSnapshot& task = *unit.task;
    if (unit.restart != Restart::none) {
        return say("waiting to start over after a GPU error", {});
    }
    const std::vector<std::string> names = names_on_line(task.waiting_on);
    switch (names.size()) {
    case 0:
        if (!task.waiting_on_others) {
            return starting_words(unit, wording);
        }
        return task.waiting_for == Device::cpu || contains(task.cpu_planned, unit.keys.front())
                   ? say("waiting for the CPU", {})
                   : say("waiting for the GPU", {});
    case 1:
        return say("waiting for {metric} to finish", {{"metric", names[0]}});
    case 2:
        return say("waiting for {first} and {second} to finish", {{"first", names[0]}, {"second", names[1]}});
    default:
        return say("waiting for this video's other metrics", {});
    }
}

// Whether the unit's videos are being checked for black bars, as its line says.
bool checks_black_bars(const MetricUnit& unit) {
    return unit.state == TaskStatus::starting && unit.task->activity == Activity::black_bars;
}

// What a unit that counts no frames now does, in the line's words: each state has its own (no default).
std::string state_words(const MetricUnit& unit, bool paused, const Wording& wording) {
    const auto& say = wording.text;
    if (paused && !task_ended(unit.state)) {
        return say("paused", {});
    }
    switch (unit.state) {
    case TaskStatus::starting:
        return checks_black_bars(unit) ? say("checking for black bars", {}) : starting_words(unit, wording);
    case TaskStatus::waiting:
        return waiting_words(unit, wording);
    case TaskStatus::queued:  // a later pass of a task under way
        return say("waiting for this video's other metrics", {});
    case TaskStatus::done:
        return say("done", {});
    case TaskStatus::failed:  // the reason is in the video's tooltip once the run is over
        return say("failed", {});
    case TaskStatus::cancelled:
        return say("canceled", {});
    case TaskStatus::running:
        break;  // its figures say it
    }
    return {};
}

// The furthest progress of the black bar checks of `units`, the first where several are as far.
std::optional<StepProgress> furthest_check(const std::vector<const MetricUnit*>& units) {
    std::optional<StepProgress> furthest;
    for (const MetricUnit* unit : units) {
        const std::optional<StepProgress>& progress = unit->task->activity_progress;
        if (progress && progress->total > 0 &&
            (!furthest ||
             tenths_done(progress->done, progress->total) > tenths_done(furthest->done, furthest->total))) {
            furthest = progress;
        }
    }
    return furthest;
}

// The time a black bar check has left, once it can be told and while there is any.
std::optional<std::string> check_time_left(const StepProgress& progress, const Wording& wording) {
    if (!progress.seconds_left || progress.done >= progress.total) {
        return std::nullopt;
    }
    return time_remaining(*progress.seconds_left, wording);
}

// "checking for black bars 40.0%, 0:00:04 remaining", for one part's brackets.
std::string black_bar_words(const std::vector<const MetricUnit*>& units, const Wording& wording) {
    const auto& say = wording.text;
    const std::optional<StepProgress> progress = furthest_check(units);
    if (!progress) {
        return say("checking for black bars", {});
    }
    const std::string text = say("checking for black bars {percent}",
                                 {{"percent", percent_text(tenths_done(progress->done, progress->total))}});
    const std::optional<std::string> left = check_time_left(*progress, wording);
    return left ? listed({text, *left}, wording) : text;
}

// The whole line while every place's metrics wait for the black bars they share: "Checking for black bars 40.0%
// (0:00:04 remaining), then PSNR, VMAF NEG".
std::string black_bar_line(const std::vector<const MetricUnit*>& units, const std::vector<std::string>& keys,
                           const Wording& wording) {
    const auto& say = wording.text;
    const std::string metrics = listed(metric_names(keys), wording);
    const std::optional<StepProgress> progress = furthest_check(units);
    if (!progress) {
        return say("Checking for black bars, then {metrics}", {{"metrics", metrics}});
    }
    const std::string percent = percent_text(tenths_done(progress->done, progress->total));
    if (const std::optional<std::string> left = check_time_left(*progress, wording)) {
        return say("Checking for black bars {percent} ({time}), then {metrics}",
                   {{"percent", percent}, {"time", *left}, {"metrics", metrics}});
    }
    return say("Checking for black bars {percent}, then {metrics}", {{"percent", percent}, {"metrics", metrics}});
}

}  // namespace

const Wording& english() {
    static const Wording wording{
        [](std::string_view text, const WordingValues& values) { return filled(text, values); },
    };
    return wording;
}

std::string numbers_text(std::vector<int> numbers) {
    std::sort(numbers.begin(), numbers.end());
    if (numbers.size() > 1 && numbers.back() - numbers.front() == static_cast<int>(numbers.size()) - 1) {
        return std::to_string(numbers.front()) + "–" + std::to_string(numbers.back());
    }
    std::string text;
    for (const int number : numbers) {
        text += (text.empty() ? "" : ", ") + std::to_string(number);
    }
    return text;
}

namespace {

// When a unit's turn comes among its place's: those that ended, those under way, then those that wait. Starting or
// running makes no difference, so that a number stays as it is while its metric is under way.
int turn_of(const MetricUnit& unit) {
    switch (unit.state) {
    case TaskStatus::done:
        return 0;
    case TaskStatus::failed:
    case TaskStatus::cancelled:
        return 1;
    case TaskStatus::starting:
    case TaskStatus::running:
        return 2;
    case TaskStatus::waiting:
        return 3;
    case TaskStatus::queued:
        break;
    }
    return 4;
}

// Each place's metrics ("CPU", "GPU"), numbered in the order their turns
// come (turn_of), so that the first number under way is one more than those
// that ended; and the start of a part's text with them.
class MetricNumbering {
public:
    MetricNumbering(const std::vector<MetricUnit>& units, const Wording& wording) : wording_(wording) {
        std::vector<const MetricUnit*> by_turn;
        for (const MetricUnit& unit : units) {
            by_turn.push_back(&unit);
        }
        std::stable_sort(by_turn.begin(), by_turn.end(),
                         [](const MetricUnit* a, const MetricUnit* b) { return turn_of(*a) < turn_of(*b); });
        for (const MetricUnit* unit : by_turn) {
            std::vector<std::string>& keys = order_[unit->place];
            for (const std::string& key : unit->keys) {
                if (!contains(keys, key)) {
                    keys.push_back(key);
                }
            }
        }
    }

    // `place`'s metrics, in their numbers' order.
    const std::vector<std::string>& keys(const std::string& place) const {
        static const std::vector<std::string> none;
        const auto found = order_.find(place);
        return found == order_.end() ? none : found->second;
    }
    // The start of a part's text, such as "GPU metric: VMAF NEG"; with their numbers where the line leaves metrics of
    // the place out (`numbered`), as "GPU metrics 1–2 of 5: VMAF NEG, VMAF v1".
    std::string head(const std::string& place, const std::vector<std::string>& shown, bool numbered) const {
        std::vector<int> numbers;
        std::vector<std::string> in_order;
        const std::vector<std::string>& all = keys(place);
        for (std::size_t at = 0; at < all.size(); ++at) {
            if (contains(shown, all[at])) {
                numbers.push_back(static_cast<int>(at) + 1);
                in_order.push_back(all[at]);
            }
        }
        if (!numbered) {
            return place_head(place, in_order, wording_);
        }
        const auto& say = wording_.text;
        return say("{kind} {numbers} of {count}: {labels}", {{"kind", place_name(place, in_order.size(), wording_)},
                                                             {"numbers", numbers_text(numbers)},
                                                             {"count", static_cast<long long>(all.size())},
                                                             {"labels", listed(metric_names(in_order), wording_)}});
    }

    // "CPU metric" or "CPU metrics", for `count` of them.
    static std::string place_name(const std::string& place, std::size_t count, const Wording& wording) {
        const auto& say = wording.text;
        if (place == "CPU") {
            return count == 1 ? say("CPU metric", {}) : say("CPU metrics", {});
        }
        return count == 1 ? say("GPU metric", {}) : say("GPU metrics", {});
    }
    static std::string place_head(const std::string& place, const std::vector<std::string>& keys,
                                  const Wording& wording) {
        return wording.text("{kind}: {labels}", {{"kind", place_name(place, keys.size(), wording)},
                                                 {"labels", listed(metric_names(keys), wording)}});
    }

private:
    std::map<std::string, std::vector<std::string>> order_;
    const Wording& wording_;
};

// The units of `place` the line shows: those under way; else those that
// wait; else the first queued; else those that failed.
std::vector<const MetricUnit*> shown_units(const std::vector<MetricUnit>& units, const std::string& place) {
    const auto in_place = [&units, &place](const std::function<bool(const MetricUnit&)>& wanted) {
        std::vector<const MetricUnit*> found;
        for (const MetricUnit& unit : units) {
            if (unit.place == place && wanted(unit)) {
                found.push_back(&unit);
            }
        }
        return found;
    };
    std::vector<const MetricUnit*> shown = in_place(
        [](const MetricUnit& unit) { return unit.state == TaskStatus::running || unit.state == TaskStatus::starting; });
    if (shown.empty()) {
        shown = in_place([](const MetricUnit& unit) { return unit.state == TaskStatus::waiting; });
    }
    if (shown.empty()) {
        shown = in_place([](const MetricUnit& unit) { return unit.state == TaskStatus::queued; });
        shown.resize(std::min<std::size_t>(shown.size(), 1));
    }
    if (shown.empty()) {
        shown = in_place([](const MetricUnit& unit) { return unit.state == TaskStatus::failed; });
    }
    return shown;
}

// Units of one place the line shows as one part: those in the same state, or those of one task running (no words:
// its figures say it).
struct PartGroup {
    std::string words;
    bool black_bars = false;
    std::vector<const MetricUnit*> members;

    std::vector<std::string> keys() const {
        std::vector<std::string> all;
        for (const MetricUnit* member : members) {
            for (const std::string& key : member->keys) {
                if (!contains(all, key)) {
                    all.push_back(key);
                }
            }
        }
        return all;
    }
};

// `shown`, the units a place shows, in the line's parts, in their order.
std::vector<PartGroup> part_groups(const std::vector<const MetricUnit*>& shown, bool paused, const Wording& wording) {
    std::vector<PartGroup> groups;
    for (const MetricUnit* unit : shown) {
        std::string words = unit->state == TaskStatus::running ? std::string() : state_words(*unit, paused, wording);
        const auto found = std::find_if(groups.begin(), groups.end(), [&words, unit](const PartGroup& group) {
            return group.words == words && (!words.empty() || group.members.front()->task == unit->task);
        });
        if (found != groups.end()) {
            found->members.push_back(unit);
        } else {
            groups.push_back({std::move(words), checks_black_bars(*unit) && !paused, {unit}});
        }
    }
    return groups;
}

// One part's text: its metrics with their figures, or with what they do.
std::string part_text(const std::string& head, const PartGroup& group, bool paused, const Wording& wording) {
    if (group.words.empty()) {
        return with_figures(head, unit_figures(*group.members.front()), paused, wording);
    }
    return in_brackets(head, group.black_bars ? black_bar_words(group.members, wording) : group.words, wording);
}

// The line's parts: the units each place shows, or that its metrics are
// done.
std::vector<std::string> line_parts(const std::vector<MetricUnit>& units, const MetricNumbering& numbering,
                                    bool paused, const Wording& wording) {
    const auto& say = wording.text;
    if (std::any_of(units.begin(), units.end(),
                    [](const MetricUnit& unit) { return unit.state == TaskStatus::cancelled; })) {
        return {say("Canceling...", {})};  // until its tasks have ended, and the line with them
    }
    if (units.empty()) {
        return {say("finishing", {})};  // every score is saved: its frames are counted
    }
    // Every task has ended, and the video not: its scores are put together, its frames counted
    const bool all_ended =
        std::all_of(units.begin(), units.end(), [](const MetricUnit& unit) { return task_ended(unit.state); });
    std::vector<std::string> parts;
    // While every part checks for black bars: all of them, and their metrics
    bool all_check = true;
    std::vector<const MetricUnit*> checking;
    std::vector<std::string> checking_keys;
    for (const std::string place : {"CPU", "GPU"}) {
        const std::vector<std::string>& in_place = numbering.keys(place);
        if (in_place.empty()) {
            continue;
        }
        const std::vector<PartGroup> groups = part_groups(shown_units(units, place), paused, wording);
        if (groups.empty()) {
            parts.push_back(all_ended ? in_brackets(MetricNumbering::place_head(place, in_place, wording),
                                                    say("finishing", {}), wording)
                                      : in_brackets(MetricNumbering::place_name(place, in_place.size(), wording),
                                                    say("done", {}), wording));
            all_check = false;
        }
        std::size_t said = 0;
        for (const PartGroup& group : groups) {
            said += group.keys().size();
        }
        for (const PartGroup& group : groups) {
            const std::vector<std::string> keys = group.keys();
            parts.push_back(part_text(numbering.head(place, keys, said < in_place.size()), group, paused, wording));
            all_check = all_check && group.black_bars;
            checking.insert(checking.end(), group.members.begin(), group.members.end());
            checking_keys.insert(checking_keys.end(), keys.begin(), keys.end());
        }
    }
    if (parts.size() > 1 && all_check) {  // said once, rather than after each part
        return {black_bar_line(checking, checking_keys, wording)};
    }
    return parts;
}

// The line's tooltip: each metric on a line of its own, in the line's words.
std::string line_tooltip(const std::vector<MetricUnit>& units, const MetricNumbering& numbering, bool paused,
                         const Wording& wording) {
    std::string tooltip;
    for (const std::string place : {"CPU", "GPU"}) {
        for (const std::string& key : numbering.keys(place)) {
            const MetricUnit& unit = *std::find_if(units.begin(), units.end(), [&place, &key](const MetricUnit& unit) {
                return unit.place == place && contains(unit.keys, key);
            });
            const std::string head = MetricNumbering::place_head(place, {key}, wording);
            const PartGroup alone = part_groups({&unit}, paused, wording).front();
            tooltip += (tooltip.empty() ? "" : "\n") + part_text(head, alone, paused, wording);
        }
    }
    return tooltip;
}

// Where the videos are decoded for the units under way: each way once, with its metrics' names.
std::vector<MetricsDecoding> decoding_now(const std::vector<MetricUnit>& units) {
    std::vector<MetricsDecoding> decoding;
    for (const MetricUnit& unit : units) {
        const bool all_frames = unit.whole > 0 && unit.done == unit.whole;  // nothing is left to decode for it
        if (!unit.task->decode || all_frames ||
            (unit.state != TaskStatus::running && unit.state != TaskStatus::starting)) {
            continue;
        }
        auto found = std::find_if(decoding.begin(), decoding.end(),
                                  [&unit](const MetricsDecoding& known) { return known.plan == *unit.task->decode; });
        if (found == decoding.end()) {
            found = decoding.insert(decoding.end(), MetricsDecoding{{}, *unit.task->decode});
        }
        for (std::string& name : metric_names(unit.keys)) {
            if (!contains(found->metrics, name)) {
                found->metrics.push_back(std::move(name));
            }
        }
    }
    return decoding;
}

// The metrics one video is decoded for on the CPU, and those on the GPU.
struct DecodedFor {
    std::vector<std::string> cpu;
    std::vector<std::string> gpu;

    bool both() const { return !cpu.empty() && !gpu.empty(); }
};

// `video`: HardwareDecoding's source or distorted.
DecodedFor decoded_for(const std::vector<MetricsDecoding>& decoding,
                       std::optional<std::string> HardwareDecoding::* video) {
    DecodedFor found;
    for (const MetricsDecoding& one : decoding) {
        std::vector<std::string>& metrics = (one.plan.*video).has_value() ? found.gpu : found.cpu;
        metrics.insert(metrics.end(), one.metrics.begin(), one.metrics.end());
    }
    return found;
}

std::string device_text(const DecodedFor& video, const Wording& wording) {
    return video.both() ? wording.text("CPU and GPU", {}) : video.gpu.empty() ? "CPU" : "GPU";
}

}  // namespace

MetricLine canceling_line(const std::vector<TaskSnapshot>& tasks, const Wording& wording) {
    std::vector<TaskSnapshot> stopping = tasks;
    for (TaskSnapshot& task : stopping) {
        if (!task_ended(task.state)) {
            task.state = TaskStatus::cancelled;
        }
    }
    const MetricLine line = metric_line(stopping, false, wording);
    return {{wording.text("Canceling...", {})}, line.tooltip, {}};
}

MetricLine metric_line(const std::vector<TaskSnapshot>& tasks, bool paused, const Wording& wording) {
    const std::vector<MetricUnit> units = metric_units(tasks);
    const MetricNumbering numbering(units, wording);
    return MetricLine{line_parts(units, numbering, paused, wording), line_tooltip(units, numbering, paused, wording),
                      decoding_now(units)};
}

LineShape line_shape(const std::vector<TaskSnapshot>& tasks) {
    LineShape shape;
    for (const TaskSnapshot& task : tasks) {
        shape.push_back({shown_state(task), task.activity, task.restart, task.phase, task.waiting_for, task.waiting_on,
                         task.waiting_on_others, task.cpu_keys, task.done_keys, task.gpu_keys,
                         task.total > 0 && task.current == task.total});
    }
    return shape;
}

std::string decoder_text(const std::vector<MetricsDecoding>& decoding, bool source_only, const Wording& wording) {
    if (decoding.empty()) {
        return {};
    }
    const std::string reference = device_text(decoded_for(decoding, &HardwareDecoding::source), wording);
    const std::string test =
        source_only ? reference : device_text(decoded_for(decoding, &HardwareDecoding::distorted), wording);
    if (reference == test && (source_only || reference == "CPU" || reference == "GPU")) {
        return wording.text("Decoding on the {device}", {{"device", reference}});
    }
    return wording.text("Decoding: reference on the {reference}, test video on the {test}",
                        {{"reference", reference}, {"test", test}});
}

std::string decoder_tooltip(const std::vector<MetricsDecoding>& decoding, bool source_only, const Wording& wording) {
    const auto& say = wording.text;
    const DecodedFor reference = decoded_for(decoding, &HardwareDecoding::source);
    const DecodedFor test = decoded_for(decoding, &HardwareDecoding::distorted);
    std::string text;
    if (reference.both()) {
        text = say("Reference: CPU for {cpu}; GPU for {gpu}",
                   {{"cpu", listed(reference.cpu, wording)}, {"gpu", listed(reference.gpu, wording)}});
    }
    if (!source_only && test.both()) {
        text +=
            (text.empty() ? "" : "\n") + say("Test video: CPU for {cpu}; GPU for {gpu}",
                                             {{"cpu", listed(test.cpu, wording)}, {"gpu", listed(test.gpu, wording)}});
    }
    return text;
}

}  // namespace vml
