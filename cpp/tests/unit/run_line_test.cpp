// The line that says how far a video's metrics are (run_line.h): every
// sentence it can say, from snapshots of the video's tasks made in every
// state, held to reference/run_line_catalog.txt, which a person reads, and
// to the rules its words follow.
#include "vml/run_line.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/ffmpeg_run.h"
#include "vml/metrics.h"

namespace vml {
namespace {

// Every value of the typed facts the words are made from.
constexpr std::array activities{Activity::none, Activity::black_bars, Activity::waiting};
constexpr std::array restarts{Restart::none,       Restart::other_decoder, Restart::decoding, Restart::read_problem,
                              Restart::low_memory, Restart::gpu_error,     Restart::no_gpu,   Restart::error};

// A task of `keys` in the queue of `lane`, starting. Its note holds a text no line may show.
TaskSnapshot task_of(Device lane, std::vector<std::string> keys) {
    TaskSnapshot task;
    task.kind = lane == Device::cpu ? TaskKind::ffmpeg : TaskKind::gpu_vmaf;
    task.lane = lane;
    task.metric_keys = std::move(keys);
    task.passes = {task.metric_keys};
    task.note = FallbackNote{"gpu_fallback", "NOTE"};
    return task;
}

TaskSnapshot running(TaskSnapshot task, long long current, long long total, double fps) {
    task.state = TaskStatus::running;
    task.current = current;
    task.total = total;
    task.fps = fps;
    return task;
}

TaskSnapshot in_state(TaskSnapshot task, TaskStatus state) {
    task.state = state;
    if (state == TaskStatus::waiting) {
        task.waiting_for = task.lane;
    } else if (state == TaskStatus::done) {
        task.done_keys = task.metric_keys;
    }
    return task;
}

TaskSnapshot restarting(TaskSnapshot task, Restart restart) {
    task.restart = restart;
    return task;
}

// `task` in its queue while the video's metrics `on` hold its place, or others' do.
TaskSnapshot waiting(TaskSnapshot task, std::vector<std::string> on, bool on_others = false) {
    task = in_state(std::move(task), TaskStatus::waiting);
    task.waiting_on = std::move(on);
    task.waiting_on_others = on_others;
    return task;
}

TaskSnapshot checking(TaskSnapshot task, std::optional<StepProgress> progress) {
    task.activity = Activity::black_bars;
    task.activity_progress = progress;
    return task;
}

TaskSnapshot decoded(TaskSnapshot task, bool reference_on_gpu, bool test_on_gpu) {
    const auto side = [](bool on_gpu) { return on_gpu ? std::optional<std::string>("cuda") : std::nullopt; };
    task.decode = HardwareDecoding{side(reference_on_gpu), side(test_on_gpu)};
    return task;
}

// `task` in every state a task can be in.
std::vector<TaskSnapshot> every_state(const TaskSnapshot& task) {
    std::vector<TaskSnapshot> states;
    for (const Activity activity : activities) {
        for (const Restart restart : restarts) {
            for (const std::optional<StepProgress>& progress :
                 {std::optional<StepProgress>(), std::optional(StepProgress{1, 20, std::nullopt}),
                  std::optional(StepProgress{8, 20, 4.4}), std::optional(StepProgress{20, 20, 0.0})}) {
                if (progress && activity != Activity::black_bars) {
                    continue;  // only the black bars' check says how far it is
                }
                TaskSnapshot state = restarting(task, restart);
                state.activity = activity;
                state.activity_progress = progress;
                if (activity == Activity::waiting) {
                    state.state = TaskStatus::waiting;
                    state.waiting_for = Device::gpu;
                }
                states.push_back(state);
                state.to_cpu = state.metric_keys;
                states.push_back(std::move(state));
            }
        }
    }
    states.push_back(in_state(task, TaskStatus::waiting));
    states.push_back(waiting(task, {}, true));
    states.push_back(waiting(task, {"ms_ssim"}));
    states.push_back(waiting(task, {"ms_ssim", "cambi"}));
    states.push_back(waiting(task, {"ms_ssim", "cambi", "ciede2000"}));
    for (const auto& [current, fps] :
         {std::pair{0LL, 0.0}, {146LL, 0.03}, {146LL, 9.8}, {999LL, 9.8}, {1000LL, 9.8}}) {  // the last of them in
        states.push_back(running(task, current, 1000, fps));
    }
    for (const long long current : {1LL, 1200LL}) {  // the number of frames is not known, or was passed
        states.push_back(running(task, current, 0, 9.8));
    }
    states.push_back(running(task, 1000, 3000, 9.8));  // a pass that has begun, and counted nothing yet
    states.back().pass_counts = false;
    for (const TaskStatus state : {TaskStatus::done, TaskStatus::failed, TaskStatus::cancelled}) {
        states.push_back(in_state(task, state));
    }
    return states;
}

constexpr std::string_view separator = "   ·   ";  // the window's, between the line's parts

// A line as the window shows it, with where the videos are decoded.
std::string whole_line(const MetricLine& line) {
    std::string text;
    for (const std::string& part : line.parts) {
        text += (text.empty() ? "" : std::string(separator)) + part;
    }
    const std::string decoder = decoder_text(line.decoding, false);
    return text + (decoder.empty() ? "" : std::string(separator) + decoder);
}

std::string tooltip_of(const MetricLine& line) {
    const std::string decoder = decoder_tooltip(line.decoding, false);
    return line.tooltip + (decoder.empty() ? "" : "\n\n" + decoder);
}

std::vector<std::string> split(std::string_view text, std::string_view by) {
    std::vector<std::string> pieces;
    while (true) {
        const std::size_t at = text.find(by);
        pieces.emplace_back(text.substr(0, at));
        if (at == std::string_view::npos) {
            return pieces;
        }
        text.remove_prefix(at + by.size());
    }
}

// The metrics a part names: what is between its ": " and its figures or its brackets.
std::vector<std::string> names_in(const std::string& part) {
    const std::size_t colon = part.find(": ");
    std::string names = part.substr(colon + 2);
    names = names.substr(0, names.find(" ("));
    if (const std::size_t figure = names.find('%'); figure != std::string::npos) {
        names = names.substr(0, names.rfind(' ', figure));
    }
    if (const std::size_t frames = names.find(" frames done"); frames != std::string::npos) {
        names = names.substr(0, names.rfind(", ", names.find_first_of("0123456789", names.rfind(", ") - 1)));
    }
    return split(names, ", ");
}

// The rule of the line's words that `part`, a part of the line or a line of its tooltip, breaks; empty for none.
std::string broken_rule(const std::string& part) {
    for (const std::string_view word : {"NOTE",
                                        "Vship",
                                        "pass",
                                        "slot",
                                        "allback",
                                        "extracted",
                                        "lane",
                                        "device",
                                        "engine",
                                        "process",
                                        "FFmpeg",
                                        "VVdeC",
                                        "VideoMetricsLab",
                                        "ource",
                                        "distorted",
                                        "stock",
                                        "software",
                                        "queued",
                                        "{",
                                        "  ",
                                        "..."}) {
        if (part.find(word) != std::string::npos && part != "Canceling...") {
            return "a word that is not the reader's: " + std::string(word);
        }
    }
    const auto brackets = std::count(part.begin(), part.end(), '(');
    const bool black_bar_line = part.starts_with("Checking for black bars");
    if (brackets > 1 || (brackets == 1 && !part.ends_with(')') && !black_bar_line)) {
        return "one bracket, at the end";
    }
    if (part.find("remaining") != std::string::npos && part.find("estimating") == std::string::npos &&
        (part.find("0:00:00") != std::string::npos || part.find("100.0%") != std::string::npos ||
         part.find("(0.0 fps") != std::string::npos || part.find("(0.00 fps") != std::string::npos)) {
        return "time remaining where none is";
    }
    if (part.starts_with("Decoding") || part.starts_with("Reference: ") || part.starts_with("Test video: ") ||
        black_bar_line || part == "Canceling..." || part == "finishing" || part.ends_with(" (done)")) {
        return {};
    }
    const std::size_t colon = part.find(": ");
    if (colon == std::string::npos) {
        return "a part names its metrics";
    }
    const std::string head = part.substr(0, colon);
    const std::size_t named = names_in(part).size();
    if ((head.find("metrics") != std::string::npos) != (named > 1)) {
        return "metric for one, metrics for more";
    }
    for (const std::string& name : names_in(part)) {
        if (name.find("dB") != std::string::npos || name.find("avg") != std::string::npos) {
            return "a name without units";
        }
    }
    return {};
}

// The numbers of the line's parts, held to its tooltip, which lists each place's metrics in their numbers' order: none
// where the line names them all, and the first of those not ended is one more than those that ended.
std::string broken_numbers(const MetricLine& line) {
    for (const std::string_view place : {"CPU", "GPU"}) {
        std::vector<std::string> metrics;
        std::size_t ended = 0;
        for (const std::string& below : split(line.tooltip, "\n")) {
            if (below.starts_with(place)) {
                metrics.push_back(names_in(below).front());
                ended += below.ends_with("(done)") || below.ends_with("(failed)") || below.ends_with("(canceled)");
            }
        }
        std::size_t named = 0;
        bool numbered = false;
        for (const std::string& part : line.parts) {
            if (!part.starts_with(place) || part.find(": ") == std::string::npos) {
                continue;
            }
            const std::vector<std::string> names = names_in(part);
            named += names.size();
            const std::size_t space = part.find(' ', part.find("metric"));
            if (space == std::string::npos || space > part.find(": ")) {
                continue;
            }
            const std::size_t first = std::stoul(part.substr(space + 1));
            if (metrics.at(first - 1) != names.front()) {
                return "a number is not its metric's: " + part;
            }
            if (!numbered && !part.ends_with("(failed)") && first != ended + 1) {
                return "the first number is not one more than those that ended: " + part;
            }
            numbered = true;
        }
        if (numbered != (named > 0 && named < metrics.size())) {
            return "numbers where the line leaves metrics out, and only there";
        }
    }
    return {};
}

// The first metric that `texts`, the line's parts or its tooltip's lines, name twice; empty for none.
std::string named_twice(const std::vector<std::string>& texts) {
    std::set<std::string> named;
    for (const std::string& text : texts) {
        const std::size_t then = text.find("), then ");
        if (text.find(": ") == std::string::npos && then == std::string::npos) {
            continue;  // "CPU metrics (done)"
        }
        for (const std::string& name :
             then == std::string::npos ? names_in(text) : split(text.substr(then + 8), ", ")) {
            if (!named.insert(name).second) {
                return name;
            }
        }
    }
    return {};
}

// Every text of `line` that is not in `seen` yet holds to the rules, and its numbers.
void hold_to_the_rules(const MetricLine& line, std::set<std::string>& seen) {
    EXPECT_EQ(broken_numbers(line), "") << whole_line(line) << "\n" << line.tooltip;
    EXPECT_EQ(named_twice(line.parts), "") << whole_line(line);
    EXPECT_EQ(named_twice(split(line.tooltip, "\n")), "") << line.tooltip;
    std::vector<std::string> texts = line.parts;
    for (const std::string& text : split(line.tooltip, "\n")) {
        texts.push_back(text);
    }
    if (!line.decoding.empty()) {
        texts.push_back(decoder_text(line.decoding, false));
        for (const std::string& text : split(decoder_tooltip(line.decoding, false), "\n")) {
            texts.push_back(text);
        }
    }
    for (const std::string& text : texts) {
        if (!text.empty() && seen.insert(text).second) {
            EXPECT_EQ(broken_rule(text), "") << text;
        }
    }
}

// What a part says after the name of its one metric, "PSNR" or "VMAF NEG".
std::string after_the_name(const std::string& part) {
    for (const std::string_view head : {"CPU metric: PSNR", "GPU metric: VMAF NEG"}) {
        if (part.starts_with(head)) {
            return part.substr(head.size() + (part.substr(head.size()).starts_with(' ') ? 1 : 0));
        }
    }
    return part;
}

struct Moment {
    std::string name;
    std::vector<TaskSnapshot> tasks;
    enum { line_only, with_tooltip } shown = line_only;
    bool paused = false;
};

// Moments of a run whose whole line is in the catalog.
std::vector<Moment> moments() {
    const TaskSnapshot psnr = task_of(Device::cpu, {"psnr"});
    const TaskSnapshot cpu = task_of(Device::cpu, {"psnr", "ssim", "xpsnr"});
    const TaskSnapshot vmaf = task_of(Device::gpu, {"vmaf", "vmaf_neg"});
    const TaskSnapshot ssimulacra2 = task_of(Device::gpu, {"ssimulacra2"});
    const TaskSnapshot butteraugli = task_of(Device::gpu, {"butteraugli"});
    TaskSnapshot engine = task_of(Device::cpu, {"ms_ssim", "cambi"});  // the GPU takes these from the CPU's task
    engine.gpu_keys = engine.metric_keys;
    TaskSnapshot passes = task_of(Device::gpu, {"ssimulacra2", "butteraugli", "cvvdp"});
    passes.passes = {{"ssimulacra2"}, {"butteraugli"}, {"cvvdp"}};
    passes.done_keys = {"ssimulacra2"};
    passes.phase = {2, 3, 1000};
    TaskSnapshot taken_over = restarting(vmaf, Restart::gpu_error);
    taken_over.cpu_keys = taken_over.metric_keys;
    taken_over.to_cpu = taken_over.metric_keys;
    // The GPU fails CAMBI, which it calculated beside PSNR: the CPU's pass starts over with both
    TaskSnapshot moved = restarting(task_of(Device::cpu, {"psnr", "cambi"}), Restart::gpu_error);
    moved.to_cpu = {"cambi"};
    // The GPU's check failed for VMAF: it starts beside PSNR, whose place it never was
    TaskSnapshot left = restarting(task_of(Device::cpu, {"psnr", "vmaf"}), Restart::no_gpu);
    left.restarting = left.to_cpu = {"vmaf"};
    // Vship found no GPU for SSIMULACRA2, which waits for VMAF on the CPU
    TaskSnapshot planned = waiting(ssimulacra2, {"vmaf"});
    planned.cpu_planned = planned.metric_keys;
    TaskSnapshot retried = restarting(passes, Restart::gpu_error);
    retried.activity = Activity::waiting;
    retried.state = TaskStatus::waiting;
    retried.waiting_for = Device::gpu;
    TaskSnapshot partly = in_state(passes, TaskStatus::done);
    partly.done_keys = {"ssimulacra2"};
    // XPSNR, scored beside the others by an FFmpeg of its own, is read again from its start
    TaskSnapshot apart = running(cpu, 250, 1000, 42.0);
    apart.restart = Restart::read_problem;
    apart.restarting = {"xpsnr"};
    const StepProgress bars{8, 20, 4.4};
    return {
        {"One metric", {decoded(running(psnr, 250, 1000, 9.8), true, true)}},
        {"One metric, its videos checked for black bars", {checking(psnr, bars)}},
        {"Metrics on the CPU and the GPU begin",
         {cpu, vmaf, waiting(ssimulacra2, {"vmaf", "vmaf_neg"})},
         Moment::with_tooltip},
        {"Their videos are checked for black bars",
         {checking(cpu, bars), checking(vmaf, bars), waiting(ssimulacra2, {"vmaf", "vmaf_neg"})}},
        {"They run, some of the GPU's later",
         {decoded(running(cpu, 250, 1000, 42.0), true, false), decoded(running(vmaf, 250, 1000, 80.0), true, false),
          waiting(ssimulacra2, {"vmaf", "vmaf_neg"})},
         Moment::with_tooltip},
        {"Two tasks side by side on the GPU, one still starting",
         {in_state(cpu, TaskStatus::done), decoded(running(vmaf, 250, 1000, 80.0), true, true), ssimulacra2},
         Moment::with_tooltip},
        {"The GPU's first task still starts while the second runs, and a third waits",
         {vmaf, running(ssimulacra2, 250, 1000, 80.0), waiting(butteraugli, {"vmaf", "vmaf_neg", "ssimulacra2"})},
         Moment::with_tooltip},
        {"The reference is decoded in two places",
         {decoded(running(cpu, 250, 1000, 42.0), false, true), decoded(running(vmaf, 250, 1000, 80.0), false, true),
          decoded(running(ssimulacra2, 250, 1000, 80.0), true, true)},
         Moment::with_tooltip},
        {"A metric of the GPU in three parts, the second under way",
         {decoded(running(passes, 1250, 3000, 80.0), true, true)},
         Moment::with_tooltip},
        {"The GPU fails VMAF: the CPU takes it",
         {decoded(running(cpu, 250, 1000, 42.0), true, true), taken_over},
         Moment::with_tooltip},
        {"The GPU fails CAMBI, calculated beside PSNR: the CPU takes it", {moved}, Moment::with_tooltip},
        {"The GPU can't take VMAF: it starts on the CPU beside PSNR", {left}, Moment::with_tooltip},
        {"No GPU for SSIMULACRA2: it waits for VMAF, as both need the whole CPU",
         {running(task_of(Device::cpu, {"vmaf"}), 250, 1000, 42.0), planned},
         Moment::with_tooltip},
        {"The GPU fails a metric beside others: it waits",
         {running(vmaf, 250, 1000, 80.0), retried},
         Moment::with_tooltip},
        {"A metric waits for one other of its video",
         {waiting(butteraugli, {"ms_ssim"}), running(task_of(Device::gpu, {"ms_ssim"}), 1, 9, 2.0)},
         Moment::with_tooltip},
        {"A metric waits for two others",
         {waiting(psnr, {}, true), waiting(butteraugli, {"ms_ssim", "cambi"}), running(engine, 250, 1000, 80.0)},
         Moment::with_tooltip},
        {"A video waits for the others' turn to end",
         {waiting(cpu, {}, true), waiting(vmaf, {}, true), waiting(ssimulacra2, {}, true)},
         Moment::with_tooltip},
        {"A metric beside others starts over, and they go on", {decoded(apart, true, true)}, Moment::with_tooltip},
        {"Two of the GPU's three metrics fail", {in_state(cpu, TaskStatus::done), partly}, Moment::with_tooltip},
        {"The last frames of the GPU's metrics are in: nothing is decoded any more",
         {in_state(cpu, TaskStatus::done), decoded(running(vmaf, 1000, 1000, 80.0), true, true)},
         Moment::with_tooltip},
        {"The last frames of one of the GPU's passes are in", {decoded(running(passes, 3000, 3000, 80.0), true, true)}},
        {"Every metric has ended, and the video is being finished",
         {in_state(cpu, TaskStatus::done), in_state(vmaf, TaskStatus::done)},
         Moment::with_tooltip},
        {"A video whose scores are all saved", {}},
        {"Both kinds of PSNR YUV, calculated together",
         {running(task_of(Device::cpu, {"psnr", "psnr_yuv", "psnr_yuv_mse"}), 250, 1000, 42.0)},
         Moment::with_tooltip},
        {"VMAF YUV and the colour difference, by their short names",
         {running(task_of(Device::cpu, {"psnr_yuv", "ciede2000"}), 250, 1000, 42.0),
          running(task_of(Device::gpu, {"vmaf_yuv"}), 250, 1000, 42.0)}},
        {"Paused", {decoded(running(cpu, 420, 1000, 42.0), true, true), vmaf}, Moment::line_only, true},
        {"Canceled, one task already done",
         {in_state(cpu, TaskStatus::done), in_state(vmaf, TaskStatus::cancelled)},
         Moment::with_tooltip},
    };
}

// The catalog as the line makes it now.
std::string catalog() {
    std::string text =
        "Every sentence of the line that says how far a video is, and of its tooltip (run_line_test.cpp makes this\n"
        "file; after a change of the words, the failing test prints it whole). Not here, as they are said elsewhere:\n"
        "the end of a run, the progress button, a row's tooltip, a video being opened or waiting in the list.\n\n"
        "AFTER THE METRICS' NAMES, as in \"CPU metric: PSNR (starting)\"\n\n";
    std::vector<std::string> said;
    for (const TaskSnapshot& task : {task_of(Device::cpu, {"psnr"}), task_of(Device::gpu, {"vmaf_neg"})}) {
        for (const TaskSnapshot& state : every_state(task)) {
            for (const bool paused : {false, true}) {
                const std::string words = after_the_name(metric_line({state}, paused).parts.front());
                if (std::find(said.begin(), said.end(), words) == said.end()) {
                    said.push_back(words);
                }
            }
        }
    }
    std::sort(said.begin(), said.end());
    for (const std::string& words : said) {
        text += "    " + words + "\n";
    }
    text += "\nTHE METRICS' NAMES (PSNR YUV is said for both of its kinds)\n\n";
    std::vector<std::string> names;
    std::size_t width = 0;
    for (const MetricDefinition& metric : metrics()) {
        const TaskSnapshot task = task_of(Device::cpu, {std::string(metric.key)});
        const std::string name = names_in(metric_line({task}, false).tooltip).front();
        if (std::find(names.begin(), names.end(), name) != names.end()) {
            continue;
        }
        const bool new_row = width == 0 || width > 90;
        text += (names.empty() ? "    " : new_row ? ",\n    " : ", ") + name;
        width = new_row ? name.size() : width + name.size() + 2;
        names.push_back(name);
    }
    text += "\n";
    text += "\nWHOLE LINES, and the tooltip of some (|)\n";
    for (const Moment& moment : moments()) {
        const MetricLine line = metric_line(moment.tasks, moment.paused);
        text += "\n" + moment.name + "\n    " + whole_line(line) + "\n";
        if (moment.shown == Moment::with_tooltip) {
            for (const std::string& below : split(tooltip_of(line), "\n")) {
                text += below.empty() ? "" : "        | " + below + "\n";
            }
        }
    }
    return text;
}

TEST(RunLine, SaysOnlyTheCatalogsSentences) {
    std::ifstream file(std::string(VML_REFERENCE_DIR) + "/run_line_catalog.txt", std::ios::binary);
    std::string known((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::erase(known, '\r');
    const std::string now = catalog();
    EXPECT_TRUE(known == now) << "the line's sentences changed; the catalog now:\n" << now;
}

// The rules, for one task in every state, and for every two tasks in each state of a kind.
TEST(RunLine, EverySentenceHoldsToTheRules) {
    std::set<std::string> seen;
    for (const Moment& moment : moments()) {
        hold_to_the_rules(metric_line(moment.tasks, moment.paused), seen);
    }
    // One state of each sentence
    const auto kinds = [&seen](const TaskSnapshot& task) {
        std::vector<TaskSnapshot> kept;
        std::set<std::string> said;
        for (TaskSnapshot& state : every_state(task)) {
            if (state.waiting_on.size() > 1) {
                continue;  // said as for one, with more names
            }
            const MetricLine line = metric_line({state}, false);
            hold_to_the_rules(line, seen);
            hold_to_the_rules(metric_line({state}, true), seen);
            if (said.insert(line.tooltip).second) {
                kept.push_back(std::move(state));
            }
        }
        return kept;
    };
    const std::vector<TaskSnapshot> on_cpu = kinds(decoded(task_of(Device::cpu, {"psnr", "ssim"}), false, true));
    const std::vector<TaskSnapshot> on_gpu = kinds(decoded(task_of(Device::gpu, {"vmaf_yuv"}), true, true));
    const std::vector<TaskSnapshot> beside = kinds(decoded(task_of(Device::gpu, {"cvvdp"}), false, true));
    for (const TaskSnapshot& one : on_cpu) {
        for (const TaskSnapshot& other : on_gpu) {
            hold_to_the_rules(metric_line({one, other}, false), seen);
        }
    }
    // Three tasks of the GPU's queue: the last waits while the first two are under way, in every way
    const TaskSnapshot last = waiting(task_of(Device::gpu, {"butteraugli"}), {"vmaf_yuv"});
    for (const TaskSnapshot& one : on_gpu) {
        for (const TaskSnapshot& other : beside) {
            hold_to_the_rules(metric_line({one, other, last}, false), seen);
        }
    }
    // The first of them running, the third waits, starts over or is done
    const TaskSnapshot third = decoded(task_of(Device::gpu, {"cvvdp"}), false, true);
    for (const TaskSnapshot& state :
         {waiting(third, {"vmaf_yuv"}), restarting(third, Restart::gpu_error), in_state(third, TaskStatus::done)}) {
        for (const TaskSnapshot& other : on_gpu) {
            hold_to_the_rules(metric_line({running(on_cpu.front(), 250, 1000, 42.0), other, state}, false), seen);
        }
    }
    EXPECT_GT(seen.size(), 200u);
}

// A task in the CPU's queue whose scorer gave CIEDE2000 and CAMBI to the GPU
// (gpu_keys, from a metrics_on_gpu status): the line names them GPU metrics,
// as the results do, with the pass's figures; the rest stay CPU metrics.
TEST(RunLine, MetricsTheGpuTakesFromTheCpusTaskAreGpuMetrics) {
    TaskSnapshot task;
    task.kind = TaskKind::ffmpeg;
    task.lane = Device::cpu;
    task.metric_keys = {"psnr", "cambi", "ciede2000"};
    task.passes = {task.metric_keys};
    task.state = TaskStatus::running;
    task.current = 300;
    task.total = 1000;
    task.fps = 30.0;
    EXPECT_EQ(metric_line({task}, false).parts,
              (std::vector<std::string>{"CPU metrics: PSNR, CAMBI, CIEDE2000 30.0% (30.0 fps, 0:00:23 remaining)"}));
    task.gpu_keys = {"ciede2000", "cambi"};
    EXPECT_EQ(metric_line({task}, false).parts,
              (std::vector<std::string>{"CPU metric: PSNR 30.0% (30.0 fps, 0:00:23 remaining)",
                                        "GPU metrics: CAMBI, CIEDE2000 30.0% (30.0 fps, 0:00:23 remaining)"}));
    // Done: each where it was calculated.
    task.state = TaskStatus::done;
    task.done_keys = task.metric_keys;
    const std::string tooltip = metric_line({task}, false).tooltip;
    EXPECT_EQ(tooltip, "CPU metric: PSNR (done)\nGPU metric: CAMBI (done)\nGPU metric: CIEDE2000 (done)");
}

// The CPU metrics scored beside VMAF's GPU pass (a beside snapshot, then the
// pass's own, of one task): VMAF YUV's U and V, which the GPU calculates in
// that pass, are on the line in the same part as VMAF.
TEST(RunLine, MetricsTheGpuScoresBesideAPassAreInThatPassesPart) {
    TaskSnapshot beside;
    beside.kind = TaskKind::ffmpeg;
    beside.lane = Device::cpu;
    beside.beside = true;
    beside.metric_keys = {"psnr", "vmaf_yuv_u", "vmaf_yuv_v"};
    beside.gpu_keys = {"vmaf_yuv_u", "vmaf_yuv_v"};
    TaskSnapshot own;
    own.kind = TaskKind::gpu_vmaf;
    own.lane = Device::gpu;
    own.metric_keys = {"vmaf", "vmaf_neg"};
    for (TaskSnapshot* task : {&beside, &own}) {
        task->passes = {task->metric_keys};
        task->state = TaskStatus::running;
        task->current = 300;
        task->total = 1000;
        task->fps = 30.0;
    }
    // U and V, the metric they make with VMAF's Y, are named as VMAF YUV (fold_planes).
    EXPECT_EQ(metric_line({beside, own}, false).parts,
              (std::vector<std::string>{"CPU metric: PSNR 30.0% (30.0 fps, 0:00:23 remaining)",
                                        "GPU metrics: VMAF v0.6.1, VMAF NEG, VMAF YUV 30.0% (30.0 fps, 0:00:23 "
                                        "remaining)"}));
}

// A YUV metric counts as one: its planes are not named beside it, unless one
// failed while the rest were done.
TEST(RunLine, AYuvMetricsPlanesAreNotNamedBesideIt) {
    TaskSnapshot task;
    task.kind = TaskKind::ffmpeg;
    task.lane = Device::cpu;
    task.metric_keys = {"psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v", "ssim"};
    task.passes = {task.metric_keys};
    task.state = TaskStatus::running;
    task.current = 300;
    task.total = 1000;
    task.fps = 30.0;
    EXPECT_EQ(metric_line({task}, false).parts,
              (std::vector<std::string>{"CPU metrics: PSNR YUV, SSIM 30.0% (30.0 fps, 0:00:23 remaining)"}));
    task.state = TaskStatus::done;
    task.done_keys = {"psnr_yuv", "psnr_yuv_y", "psnr_yuv_v", "ssim"};
    const MetricLine line = metric_line({task}, false);
    EXPECT_EQ(line.parts, (std::vector<std::string>{"CPU metric 3 of 3: PSNR U (failed)"}));
}

// A video's tasks that run side by side in one place have a part each, with their own figures: as one, as far as the
// least done, a metric well on its way read as if it had begun again when another joined it.
TEST(RunLine, TasksRunningSideBySideHaveAPartEach) {
    TaskSnapshot vmaf;
    vmaf.kind = TaskKind::gpu_vmaf;
    vmaf.metric_keys = {"vmaf", "vmaf_neg"};
    TaskSnapshot vship;
    vship.kind = TaskKind::perceptual;
    vship.metric_keys = {"ssimulacra2", "butteraugli"};
    for (TaskSnapshot* task : {&vmaf, &vship}) {
        task->lane = Device::gpu;
        task->passes = {task->metric_keys};
        task->state = TaskStatus::running;
        task->total = 242;
    }
    vmaf.current = 158;
    vmaf.fps = 312.97;
    vship.current = 59;
    vship.fps = 118.95;
    EXPECT_EQ(metric_line({vmaf, vship}, false).parts,
              (std::vector<std::string>{"GPU metrics: VMAF v0.6.1, VMAF NEG 65.2% (313.0 fps, 0:00:01 remaining)",
                                        "GPU metrics: SSIMULACRA2, Butteraugli 24.3% (119.0 fps, 0:00:01 "
                                        "remaining)"}));
    vship.state = TaskStatus::starting;
    EXPECT_EQ(metric_line({vmaf, vship}, false).parts,
              (std::vector<std::string>{"GPU metrics: VMAF v0.6.1, VMAF NEG 65.2% (313.0 fps, 0:00:01 "
                                        "remaining)",
                                        "GPU metrics: SSIMULACRA2, Butteraugli (starting)"}));
}

// The black bars' check that says how far it is: in the part, or once for the whole line where every part waits for
// it (the furthest of them).
TEST(RunLine, TheBlackBarChecksProgressIsShown) {
    const TaskSnapshot cpu = checking(task_of(Device::cpu, {"psnr"}), StepProgress{4, 20, std::nullopt});
    const TaskSnapshot gpu = checking(task_of(Device::gpu, {"vmaf"}), StepProgress{8, 20, 4.4});
    EXPECT_EQ(metric_line({cpu, gpu}, false).parts,
              (std::vector<std::string>{"Checking for black bars 40.0% (0:00:04 remaining), then PSNR, VMAF v0.6.1"}));
    EXPECT_EQ(metric_line({gpu}, false).parts,
              (std::vector<std::string>{"GPU metric: VMAF v0.6.1 (checking for black bars 40.0%, 0:00:04 remaining)"}));
    EXPECT_EQ(metric_line({gpu}, true).parts, (std::vector<std::string>{"GPU metric: VMAF v0.6.1 (paused)"}));
}

// A step's time left goes on at the pace so far; none before the first is
// done.
TEST(RunLine, AStepsTimeLeftGoesOnAtItsPace) {
    EXPECT_FALSE(step_seconds_left(3.0, 0, 20).has_value());
    EXPECT_DOUBLE_EQ(step_seconds_left(3.0, 5, 20).value(), 9.0);
    EXPECT_DOUBLE_EQ(step_seconds_left(3.0, 20, 20).value(), 0.0);
}

// The status a CPU scorer sends as it starts, both ways.
TEST(RunLine, MetricsOnGpuStatusTextGoesBothWays) {
    const std::string text = metrics_on_gpu_text({"psnr", "cambi", "ciede2000"}, {"cambi", "ciede2000"});
    EXPECT_EQ(text, "psnr,cambi,ciede2000;cambi,ciede2000");
    const auto [metrics, on_gpu] = metrics_on_gpu_from(text);
    EXPECT_EQ(metrics, (std::vector<std::string>{"psnr", "cambi", "ciede2000"}));
    EXPECT_EQ(on_gpu, (std::vector<std::string>{"cambi", "ciede2000"}));
    const auto [none_metrics, none_on_gpu] = metrics_on_gpu_from(metrics_on_gpu_text({"cambi"}, {}));
    EXPECT_EQ(none_metrics, std::vector<std::string>{"cambi"});
    EXPECT_TRUE(none_on_gpu.empty());
}

}  // namespace
}  // namespace vml
