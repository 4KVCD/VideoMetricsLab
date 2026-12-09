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
#include "vml/translatable.h"

namespace vml {

namespace {

constexpr std::string_view white_space = " \t\r\n\f\v";
constexpr std::string_view ellipsis = "…";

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
};

bool contains(const std::vector<std::string>& keys, const std::string& key) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
}

// How each place is named on the line.
std::string_view place_name(std::string_view place) { return place == "CPU" ? N_("CPU metrics") : N_("GPU metrics"); }

// Where a task's metrics are calculated now: "CPU" for a task in the CPU's
// queue, and for a task in the GPU's queue whose metrics the CPU has taken
// over; "GPU" otherwise.
std::string place_of(const TaskSnapshot& task) {
    return task.lane == Device::cpu || !task.cpu_keys.empty() ? "CPU" : "GPU";
}

// `english` with its {fields} filled from `values`, as Python's str.format
// fills them: "{name}", and "{name:.Nf}" for a number with N decimals.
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
            out += std::to_string(*number);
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

// Adds the units for `task`'s finished metrics among `keys`, calculated in
// `place`: those done, and the others, failed or, the task cancelled,
// cancelled.
void add_finished(std::vector<MetricUnit>& units, const TaskSnapshot& task, const std::vector<std::string>& keys,
                  const std::string& place) {
    std::vector<std::string> kept;
    std::vector<std::string> unmade;
    for (const std::string& key : keys) {
        (contains(task.done_keys, key) ? kept : unmade).push_back(key);
    }
    if (!kept.empty()) {
        units.push_back({place, kept, TaskStatus::done, &task});
    }
    if (!unmade.empty()) {
        const TaskStatus ended = task.state == TaskStatus::cancelled ? TaskStatus::cancelled : TaskStatus::failed;
        units.push_back({place, unmade, ended, &task});
    }
}

// Adds the unit for `task`'s metrics `keys`, still being calculated in
// `place`.
void add_under_way(std::vector<MetricUnit>& units, const TaskSnapshot& task, const std::vector<std::string>& keys,
                   const std::string& place) {
    units.push_back({place, keys, task.state, &task, task.current, task.total, 1, task.fps});
}

// Adds the units of a task on the CPU, or one the CPU took over: its passes
// on the GPU before (finished), then one pass of its metrics on the CPU, less
// those the GPU calculates in it.
void add_cpu_units(std::vector<MetricUnit>& units, const TaskSnapshot& task) {
    const bool ended = task_ended(task.state);
    if (!task.cpu_keys.empty()) {
        for (const std::vector<std::string>& group : task.passes) {
            std::vector<std::string> on_gpu;
            for (const std::string& key : group) {
                if (!contains(task.cpu_keys, key)) {
                    on_gpu.push_back(key);
                }
            }
            add_finished(units, task, on_gpu, "GPU");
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
            add_finished(units, task, *group, place);
        } else {
            add_under_way(units, task, *group, place);
        }
    }
}

// Adds the units of a task on the GPU: its passes, finished, under way or
// queued.
void add_gpu_units(std::vector<MetricUnit>& units, const TaskSnapshot& task) {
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
            add_finished(units, task, group, "GPU");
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
                add_finished(units, task, passes[position], "GPU");
            } else if (position == first) {
                add_under_way(units, task, passes[position], "GPU");
            } else {
                units.push_back({"GPU", passes[position], TaskStatus::queued, &task});
            }
        }
        return;
    }
    const auto [number, count, start] = *task.phase;
    for (std::size_t position = 1; position <= passes.size(); ++position) {
        const auto at = static_cast<long long>(position);
        if (at < number) {
            add_finished(units, task, passes[position - 1], "GPU");
        } else if (at == number) {
            // All of the task's passes share one progress count (Vship's
            // task). This pass counts from `start`, out of `left` passes of
            // the same length.
            const long long left = std::max(1LL, count - number + 1);
            units.push_back({"GPU", passes[position - 1], TaskStatus::running, &task, (task.current - start) * left,
                             task.total - start, left, task.fps});
        } else {
            units.push_back({"GPU", passes[position - 1], TaskStatus::queued, &task});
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

// The units of one of a video's task snapshots.
std::vector<MetricUnit> task_units(const TaskSnapshot& task) {
    std::vector<MetricUnit> units;
    if (task.lane == Device::cpu || !task.cpu_keys.empty()) {
        add_cpu_units(units, task);
    } else {
        add_gpu_units(units, task);
    }
    return units;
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
            return candidate.place == "GPU" && candidate.state == unit.state;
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
    return kept;
}

// `done` of `whole` in tenths of a percent, rounded down, so that 99.96%
// does not read "100.0%" while work remains.
long long tenths_done(long long done, long long whole) {
    return whole > 0 ? std::min(1000LL, 1000 * std::max(0LL, done) / whole) : 0;
}

std::string percent_text(long long tenths) {
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + "%";
}

// The unit's progress as a percentage.
std::string percent(const MetricUnit& unit) { return percent_text(tenths_done(unit.done, unit.whole)); }

// The seconds a running unit has left.
double seconds_left(const MetricUnit& unit) {
    return static_cast<double>(std::max(0LL, unit.whole - unit.done)) / static_cast<double>(unit.scale) / unit.fps;
}

// `details` in brackets after `text`, if there are any.
std::string with_details(std::string text, const std::vector<std::string>& details, const Wording& wording) {
    if (!details.empty()) {
        const std::string separator = wording.text(", ", {});
        text += " (";
        for (std::size_t at = 0; at < details.size(); ++at) {
            text += (at == 0 ? "" : separator) + details[at];
        }
        text += ")";
    }
    return text;
}

// The details of a step's progress: that the run is paused, or the time it has left once it can be told.
std::vector<std::string> step_details(const StepProgress& progress, bool paused, const Wording& wording) {
    if (paused) {
        return {wording.text("paused", {})};
    }
    if (progress.seconds_left) {
        return {wording.text("{time} remaining", {{"time", format_hms(*progress.seconds_left)}})};
    }
    return {};
}

// `step` with how far it is, where it says ("Detecting black bars in source 40.0%"), and its details: after a
// comma inside a unit's brackets (`in_brackets`), else in brackets of their own.
std::string step_with_progress(const std::string& step, const std::optional<StepProgress>& progress, bool paused,
                               bool in_brackets, const Wording& wording) {
    if (!progress || progress->total <= 0) {
        return step;
    }
    const std::string text = step + " " + percent_text(tenths_done(progress->done, progress->total));
    const std::vector<std::string> details = step_details(*progress, paused, wording);
    if (!in_brackets) {
        return with_details(text, details, wording);
    }
    return details.empty() ? text : text + wording.text(", ", {}) + details.front();
}

// The furthest progress of `units`' steps (their tasks' latest status), the first where several are as far.
std::optional<StepProgress> furthest_step(const std::vector<const MetricUnit*>& units) {
    std::optional<StepProgress> furthest;
    for (const MetricUnit* unit : units) {
        const std::optional<StepProgress>& progress = unit->task->step.progress;
        if (progress && (!furthest || tenths_done(progress->done, progress->total) >
                                          tenths_done(furthest->done, furthest->total))) {
            furthest = progress;
        }
    }
    return furthest;
}

// One unit's entry on the line: `head` (for example "GPU metrics 1–2 of 5:
// VMAF v0.6.1, VMAF NEG"), then its progress or what it is waiting for.
// `holder` names this video's metrics that hold the GPU's turn. A starting
// unit's step comes with its progress, `step_progress`, where it says.
std::string unit_text(const std::string& head, const MetricUnit& unit, bool paused, const std::string& holder,
                      const std::optional<StepProgress>& step_progress, const Wording& wording) {
    const auto& say = wording.text;
    if (unit.state == TaskStatus::waiting) {
        if (unit.task->waiting_for == Device::cpu) {
            return say("{kind} queued (waiting for a free CPU slot)", {{"kind", head}});
        }
        if (!holder.empty()) {
            return say("{kind} queued (waiting for this video's {other} to finish)",
                       {{"kind", head}, {"other", holder}});
        }
        return say("{kind} queued (another video is using the GPU)", {{"kind", head}});
    }
    if (unit.state == TaskStatus::starting || unit.state == TaskStatus::queued) {
        const std::string step = unit.state == TaskStatus::starting ? step_text(unit.task->step, wording) : "";
        return step.empty() ? say("{kind} starting", {{"kind", head}})
                            : say("{kind} ({step})",
                                  {{"kind", head},
                                   {"step", step_with_progress(step, step_progress, paused, true, wording)}});
    }
    if (unit.state == TaskStatus::done) {
        return say("{kind} done", {{"kind", head}});
    }
    if (unit.state == TaskStatus::failed) {  // the reason is in the video's tooltip once the run is over
        return say("{kind} failed", {{"kind", head}});
    }
    if (unit.state == TaskStatus::cancelled) {
        return say("{kind} canceled", {{"kind", head}});
    }
    std::vector<std::string> details;
    if (paused) {
        // The last speed and time left would read as if it were still running.
        details.push_back(say("paused", {}));
    } else if (unit.fps > 0 && unit.whole > 0) {
        details.push_back(say("{fps:.1f} fps", {{"fps", unit.fps}}));
        details.push_back(say("{time} remaining", {{"time", format_hms(seconds_left(unit))}}));
    }
    return with_details(head + " " + percent(unit), details, wording);
}

// The entry of units under way side by side in one place, `members` (a
// video's GPU tasks run together): how far the least done of their tasks
// is, each by its own count, which runs on across its passes, so that the
// figure never drops when one task's pass ends; and once every one of them
// has a speed, the time the slowest has left, with its speed. A unit still
// starting counts as none done.
std::string merged_text(const std::string& head, const std::vector<const MetricUnit*>& members, bool paused,
                        const Wording& wording) {
    const auto& say = wording.text;
    if (std::none_of(members.begin(), members.end(),
                     [](const MetricUnit* member) { return member->state == TaskStatus::running; })) {
        return say("{kind} starting", {{"kind", head}});
    }
    long long tenths = 1000;
    std::optional<std::pair<double, double>> slowest;  // its seconds left and speed
    bool all_timed = true;
    for (const MetricUnit* member : members) {
        const TaskSnapshot& task = *member->task;
        const bool counting = member->state == TaskStatus::running && task.total > 0;
        tenths = std::min(tenths, counting ? tenths_done(task.current, task.total) : 0);
        if (!counting || task.fps <= 0) {
            all_timed = false;
            continue;
        }
        const double left = static_cast<double>(std::max(0LL, task.total - task.current)) / task.fps;
        if (!slowest || left > slowest->first) {
            slowest = std::pair{left, task.fps};
        }
    }
    std::vector<std::string> details;
    if (paused) {
        details.push_back(say("paused", {}));
    } else if (all_timed && slowest) {
        details.push_back(say("{fps:.1f} fps", {{"fps", slowest->second}}));
        details.push_back(say("{time} remaining", {{"time", format_hms(slowest->first)}}));
    }
    return with_details(head + " " + percent_text(tenths), details, wording);
}

// One metric's line in its video's tooltip, for example "GPU metrics 3 of
// 5: SSIMULACRA2 40.0% (0:00:15 remaining)" or "... (done)".
std::string unit_tooltip(const std::string& line, const MetricUnit& unit, bool paused, const Wording& wording) {
    const auto& say = wording.text;
    if (unit.state == TaskStatus::done) {
        return say("{label} (done)", {{"label", line}});
    }
    if (unit.state == TaskStatus::failed) {
        return say("{label} (failed)", {{"label", line}});
    }
    if (unit.state == TaskStatus::cancelled) {
        return say("{label} (canceled)", {{"label", line}});
    }
    if (unit.state == TaskStatus::running) {
        const std::string text = line + " " + percent(unit);
        if (paused) {
            return text + " (" + say("paused", {}) + ")";
        }
        if (unit.fps > 0 && unit.whole > 0) {
            return text + " (" + say("{time} remaining", {{"time", format_hms(seconds_left(unit))}}) + ")";
        }
        return text;
    }
    if (unit.state == TaskStatus::starting) {
        return say("{kind} starting", {{"kind", line}});
    }
    return say("{label} (queued)", {{"label", line}});
}

}  // namespace

const Wording& english() {
    static const Wording wording{
        [](std::string_view text, const WordingValues& values) { return filled(text, values); },
        [](std::string_view message) { return std::string(message); },
    };
    return wording;
}

std::string step_text(const RunStatus& status, const Wording& wording) {
    if (status.kind == StatusKind::starting || status.kind == StatusKind::gpu_pass) {
        return "";
    }
    std::string text = status.brief.empty() ? status.text : status.brief;
    const auto trim = [&text] {
        text.erase(0, std::min(text.size(), text.find_first_not_of(white_space)));
        text.erase(text.find_last_not_of(white_space) + 1);
    };
    trim();
    while (true) {  // the dots and ellipses that end it
        if (text.ends_with('.')) {
            text.pop_back();
        } else if (text.ends_with(ellipsis)) {
            text.erase(text.size() - ellipsis.size());
        } else {
            break;
        }
    }
    trim();
    const std::string_view distorted = "distorted";
    const std::string_view test_video = "test video";
    for (std::size_t at = text.find(distorted); at != std::string::npos; at = text.find(distorted, at)) {
        text.replace(at, distorted.size(), test_video);
        at += test_video.size();
    }
    return text.empty() ? text : wording.message(text);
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

// Each place's metrics ("CPU", "GPU"), numbered in the order their units
// come, and the start of a unit's text with them.
class MetricNumbering {
public:
    MetricNumbering(const std::vector<MetricUnit>& units, const Wording& wording) : wording_(wording) {
        for (const MetricUnit& unit : units) {
            std::vector<std::string>& keys = order_[unit.place];
            for (const std::string& key : unit.keys) {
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
    int number_of(const std::string& place, const std::string& key) const {
        const std::vector<std::string>& in_place = keys(place);
        return static_cast<int>(std::find(in_place.begin(), in_place.end(), key) - in_place.begin()) + 1;
    }
    // The start of a unit's text, such as "GPU metrics 1 of 2: VMAF NEG".
    std::string head(const MetricUnit& unit) const {
        std::vector<int> numbers;
        for (const std::string& key : unit.keys) {
            numbers.push_back(number_of(unit.place, key));
        }
        std::sort(numbers.begin(), numbers.end());
        std::vector<std::string> labelled;
        for (const int number : numbers) {
            labelled.push_back(keys(unit.place)[static_cast<std::size_t>(number) - 1]);
        }
        return wording_.text("{kind} {numbers} of {count}: {labels}",
                             {{"kind", wording_.text(place_name(unit.place), {})},
                              {"numbers", numbers_text(numbers)},
                              {"count", static_cast<long long>(keys(unit.place).size())},
                              {"labels", metric_labels(labelled)}});
    }

private:
    std::map<std::string, std::vector<std::string>> order_;
    const Wording& wording_;
};

// The units of `place` the line shows: those under way; else the first that
// waits; else the first queued; else those that failed or were cancelled.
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
        shown.resize(std::min<std::size_t>(shown.size(), 1));
    }
    if (shown.empty()) {
        shown = in_place([](const MetricUnit& unit) { return unit.state == TaskStatus::queued; });
        shown.resize(std::min<std::size_t>(shown.size(), 1));
    }
    if (shown.empty()) {
        shown = in_place([](const MetricUnit& unit) {
            return unit.state == TaskStatus::failed || unit.state == TaskStatus::cancelled;
        });
    }
    return shown;
}

// The metrics of this video whose tasks hold the GPU's turn while `unit`
// waits for it: every task of the GPU's queue under way, as several share
// the GPU. Such a task may be running on the CPU (the engine's, or one after
// a GPU failure); it keeps the GPU's turn until it finishes.
std::string turn_holder(const std::vector<MetricUnit>& units, const MetricUnit& unit) {
    std::vector<std::string> holding;
    for (const MetricUnit& other : units) {
        if (other.task != unit.task && (other.state == TaskStatus::running || other.state == TaskStatus::starting) &&
            other.task->gpu_queue) {
            for (const std::string& key : other.keys) {
                if (!contains(holding, key)) {
                    holding.push_back(key);
                }
            }
        }
    }
    return holding.empty() ? std::string() : metric_labels(holding);
}

// `shown`, the units a place shows, in the groups the line shows as one
// part each, in their order: those under way side by side together (a
// video's GPU tasks run at once), but for those starting on a step of their
// own, which a part with others running would not say; those starting on
// the same step together; every other alone.
std::vector<std::vector<const MetricUnit*>> part_groups(const std::vector<const MetricUnit*>& shown,
                                                       const Wording& wording) {
    std::vector<std::vector<const MetricUnit*>> groups;
    // Each group's key: "" for those under way, else the step; none for one alone
    std::vector<std::optional<std::string>> group_of;
    for (const MetricUnit* unit : shown) {
        const std::string step = unit->state == TaskStatus::starting ? step_text(unit->task->step, wording) : "";
        const bool under_way =
            unit->state == TaskStatus::running || (unit->state == TaskStatus::starting && step.empty());
        const std::optional<std::string> key =
            under_way ? std::optional<std::string>("") : step.empty() ? std::nullopt : std::optional(step);
        const auto found = key ? std::find(group_of.begin(), group_of.end(), key) : group_of.end();
        if (found != group_of.end()) {
            groups[static_cast<std::size_t>(found - group_of.begin())].push_back(unit);
        } else {
            groups.push_back({unit});
            group_of.push_back(key);
        }
    }
    return groups;
}

// The line's parts: the units each place shows, or that its metrics are
// done.
std::vector<std::string> line_parts(const std::vector<MetricUnit>& units, const MetricNumbering& numbering,
                                    bool paused, const Wording& wording) {
    const auto& say = wording.text;
    std::vector<std::string> parts;
    // Each part's head, the step it starts on, and its units
    struct Heading {
        std::string head;
        std::string step;
        std::vector<const MetricUnit*> members;
    };
    std::vector<Heading> heads;
    for (const std::string place : {"CPU", "GPU"}) {
        if (numbering.keys(place).empty()) {
            continue;
        }
        const std::vector<const MetricUnit*> shown = shown_units(units, place);
        if (shown.empty()) {
            parts.push_back(say("{kind} done", {{"kind", say(place_name(place), {})}}));
            heads.emplace_back();
        }
        for (const std::vector<const MetricUnit*>& members : part_groups(shown, wording)) {
            const MetricUnit& first = *members.front();
            MetricUnit all = first;  // its metrics, for its head
            for (const MetricUnit* member : members) {
                for (const std::string& key : member->keys) {
                    if (!contains(all.keys, key)) {
                        all.keys.push_back(key);
                    }
                }
            }
            const std::string head = numbering.head(all);
            const std::string step = first.state == TaskStatus::starting ? step_text(first.task->step, wording) : "";
            // Several units on one step are said as the first, with the furthest progress of it
            parts.push_back(members.size() > 1 && step.empty()
                                ? merged_text(head, members, paused, wording)
                                : unit_text(head, first, paused, turn_holder(units, first), furthest_step(members),
                                            wording));
            heads.push_back({head, step, members});
        }
    }
    // Every part starting on the same step (the CPU's and the GPU's metrics
    // waiting for the black bars they share): the step said once, first,
    // with the furthest progress of it, rather than after each part.
    const bool one_step = std::all_of(heads.begin(), heads.end(), [&heads](const Heading& part) {
        return !part.step.empty() && part.step == heads.front().step;
    });
    if (parts.size() > 1 && one_step) {
        std::vector<const MetricUnit*> starting;
        for (const Heading& part : heads) {
            starting.insert(starting.end(), part.members.begin(), part.members.end());
        }
        parts = {step_with_progress(heads.front().step, furthest_step(starting), paused, false, wording)};
        for (const Heading& part : heads) {
            parts.push_back(part.head);
        }
    }
    return parts;
}

// The line's tooltip: each metric's line, with its progress.
std::string line_tooltip(const std::vector<MetricUnit>& units, const MetricNumbering& numbering, bool paused,
                         const Wording& wording) {
    const auto& say = wording.text;
    std::string tooltip;
    for (const std::string place : {"CPU", "GPU"}) {
        for (const std::string& key : numbering.keys(place)) {
            const MetricUnit& unit = *std::find_if(units.begin(), units.end(), [&place, &key](const MetricUnit& unit) {
                return unit.place == place && contains(unit.keys, key);
            });
            const std::string metric = say("{kind} {numbers} of {count}: {labels}",
                                           {{"kind", say(place_name(place), {})},
                                            {"numbers", static_cast<long long>(numbering.number_of(place, key))},
                                            {"count", static_cast<long long>(numbering.keys(place).size())},
                                            {"labels", std::string(metric_definition(key).label)}});
            tooltip += (tooltip.empty() ? "" : "\n") + unit_tooltip(metric, unit, paused, wording);
        }
    }
    return tooltip;
}

// Each decoding task's plan, by its name on the line (MetricLine::plans).
// Each task decodes the videos itself. A finished task no longer decodes,
// so it is left out unless every task has finished.
std::vector<std::pair<std::string, HardwareDecoding>> decoding_plans(const std::vector<TaskSnapshot>& tasks,
                                                                     const MetricNumbering& numbering,
                                                                     const Wording& wording) {
    std::vector<const TaskSnapshot*> decoding;
    for (const TaskSnapshot& task : tasks) {
        if (task.decode && !task_ended(task.state)) {
            decoding.push_back(&task);
        }
    }
    if (decoding.empty()) {
        for (const TaskSnapshot& task : tasks) {
            if (task.decode) {
                decoding.push_back(&task);
            }
        }
    }
    std::vector<std::pair<std::string, HardwareDecoding>> plans;
    for (const TaskSnapshot* task : decoding) {
        const std::string place = place_of(*task);
        std::string name = wording.text(place_name(place), {});
        const bool differs = std::any_of(decoding.begin(), decoding.end(), [&](const TaskSnapshot* other) {
            return other != task && place_of(*other) == place && other->decode != task->decode;
        });
        if (differs) {
            std::vector<int> numbers;
            for (const std::string& key : task->cpu_keys.empty() ? task->metric_keys : task->cpu_keys) {
                // A plane is numbered as the metric that names it (fold_planes).
                const std::vector<std::string>& numbered = numbering.keys(place);
                const std::string_view metric = naming_metric(key, numbered);
                const std::string named = contains(numbered, key) || metric.empty() ? key : std::string(metric);
                if (contains(numbered, named)) {
                    const int number = numbering.number_of(place, named);
                    if (std::find(numbers.begin(), numbers.end(), number) == numbers.end()) {
                        numbers.push_back(number);
                    }
                }
            }
            name += " " + numbers_text(numbers);
        }
        // A name already there keeps its place and takes the later plan, as
        // a dict's key does.
        const auto existing =
            std::find_if(plans.begin(), plans.end(), [&name](const auto& plan) { return plan.first == name; });
        if (existing != plans.end()) {
            existing->second = *task->decode;
        } else {
            plans.emplace_back(name, *task->decode);
        }
    }
    return plans;
}

}  // namespace

MetricLine metric_line(const std::vector<TaskSnapshot>& tasks, bool paused, const Wording& wording) {
    const std::vector<MetricUnit> units = metric_units(tasks);
    const MetricNumbering numbering(units, wording);
    return MetricLine{line_parts(units, numbering, paused, wording), line_tooltip(units, numbering, paused, wording),
                      decoding_plans(tasks, numbering, wording)};
}

LineShape line_shape(const std::vector<TaskSnapshot>& tasks) {
    LineShape shape;
    for (const TaskSnapshot& task : tasks) {
        shape.push_back({task.state, task.phase, task.waiting_for, task.cpu_keys, task.done_keys});
    }
    return shape;
}

std::string decoder_text(const std::vector<std::pair<std::string, HardwareDecoding>>& plans, bool source_only,
                         const Wording& wording) {
    // Where one video is decoded, "GPU" or "CPU", by task where they differ.
    const auto side = [&plans](bool source) {
        std::vector<std::pair<std::string, std::string>> found;  // each task's name and decoder
        for (const auto& [name, plan] : plans) {
            found.emplace_back(name, (source ? plan.source : plan.distorted) ? "GPU" : "CPU");
        }
        if (!found.empty() && std::all_of(found.begin(), found.end(),
                                          [&found](const auto& one) { return one.second == found.front().second; })) {
            return found.front().second;
        }
        std::string text;
        for (const auto& [name, decoder] : found) {
            text += (text.empty() ? "" : " / ") + decoder + " (" + name + ")";
        }
        return text;
    };
    if (source_only) {  // a resolution test decodes only the source
        return wording.text("Decoder: Source: {source}", {{"source", side(true)}});
    }
    return wording.text("Decoder: Source: {source}, test video: {test}",
                        {{"source", side(true)}, {"test", side(false)}});
}

}  // namespace vml
