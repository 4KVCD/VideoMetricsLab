#include "compare.h"
#include "compare_options.h"
#include "compare_parts.h"
#include "compare_reads.h"
#include "compare_run.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <cstdio>
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <utility>

#include "batch_file.h"
#include "codes.h"
#include "common.h"
#include "file_names.h"
#include "path_arguments.h"
#include "report.h"
#include "stills.h"
#include "watch.h"
#include "weak_report.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/bd_rate_report.h"
#include "vml/cancel.h"
#include "vml/comparison_list.h"
#include "vml/comparison_list_file.h"
#include "vml/comparison_run.h"
#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/frame_pairing.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_share.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/job_runner.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/settings.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"
#include "vml/vship.h"

namespace vml::cli {

namespace {

using Clock = std::chrono::steady_clock;

// Background GPU capability probes, VRAM warmup, and decoder discovery launched
// while videos are probed so startup latencies overlap. Results are cached
// globally; destroying the futures waits for any probes still in flight.
struct StartedGpuChecks {
    std::vector<std::shared_future<void>> checks;  // Awaited before scoring starts.
    // Pre-warms GPU free-memory queries (~0.3 s first call) asynchronously without blocking run start.
    std::future<void> memory_reads;
    // GPU/driver warm-up flags for pre-spawned isolated worker processes (ChildrenAhead).
    ChildWarmUp warm_up;
};

StartedGpuChecks start_gpu_checks(const CompareArguments& arguments, const Settings& settings,
                                  const std::vector<std::string>& metrics, const std::string& ffmpeg) {
    const VmafOptions options = row_options(arguments, settings, metrics);
    StartedGpuChecks started;
    const GpuChecks gpu = gpu_checks_for(options, metrics, perceptual_backends(arguments));
    // The scoring worker already starts Vulkan alongside the decoders.
    // Warming it in the handoff as well blocks the first task until the
    // driver loads. Multi-metric runs can hide that behind the VRAM query.
    started.warm_up.structural = gpu.structural;
    if (metrics.size() > 1) {
        add_child_warm_up(started.warm_up, gpu);
    }
    std::shared_future<void> checked;
    if (!gpu_checks_ready(gpu)) {
        checked = std::async(std::launch::async, [gpu] { run_gpu_checks(gpu); }).share();
        started.checks.push_back(checked);
    }
    // A single metric normally has no competing GPU pass. If planning
    // splits it, the ledger still reads the budget on demand.
    if (gpu.gpu_kind && metrics.size() > 1) {
        started.memory_reads = std::async(std::launch::async, [checked] {
            if (checked.valid()) {
                checked.wait();
            }
            prepare_gpu_memory_reads();
        });
    }
    if (options.gpu_decode) {
        started.warm_up.video_toolbox = platform::has_video_toolbox;
        // Probe hardware decoder capabilities (0.05-0.25 s) while videos are probed.
        started.checks.push_back(
            std::async(std::launch::async, [ffmpeg] { DecodingCapabilities::remembered(ffmpeg); }).share());
    }
    return started;
}

// Builds a SaveTarget for `video` in `folder`, or std::nullopt if saving is disabled.
std::optional<SaveTarget> save_target(const TestVideo& video, const std::vector<MetricRequestSpec>& metrics,
                                      const std::optional<std::filesystem::path>& folder) {
    if (!folder || !video.save_scores) {
        return std::nullopt;
    }
    return SaveTarget{*folder, video.saved_path(), video.request.recipe, platform::path_text(video.path.stem()),
                      metrics};
}

std::string ffmpeg_problem(const ToolsStatus& status) {
    std::string text = "FFmpeg cannot be used:";
    for (const std::string& problem : status.problems()) {
        text += "\n  " + problem;
    }
#ifdef _WIN32
    // The GUI's "Download FFmpeg" installs into the shared Settings FFmpeg directory.
    return text + "\nOpen the VideoMetricsLab window once and click \"Download FFmpeg\", put ffmpeg and ffprobe on "
                  "PATH, or set FFmpeg's folder in the app's Settings tab.";
#else
    return text + "\nPut ffmpeg and ffprobe on PATH, or set FFmpeg's folder in the app's Settings tab.";
#endif
}

// Formats up to 3 video names followed by "and N more" for grouped notes.
std::string videos_named(const std::vector<const TestVideo*>& videos) {
    constexpr std::size_t named = 3;
    std::string text;
    for (std::size_t v = 0; v < videos.size() && v < named; ++v) {
        text += (v == 0 ? "" : v + 1 == videos.size() ? " and " : ", ") + videos[v]->name();
    }
    if (videos.size() > named) {
        text += " and " + std::to_string(videos.size() - named) + " more";
    }
    return text;
}

// Expands globs for one `--batch` reference group, deduplicating files while keeping row links.
std::unique_ptr<Comparison> batch_comparison(const BatchGroup& group) {
    auto comparison = std::make_unique<Comparison>();
    comparison->reference = group.reference;
    std::set<std::string> files;  // Canonicalized test paths already added.
    for (const BatchRow& row : group.rows) {
        for (std::filesystem::path& path : expand_tests({row.test}, group.reference)) {
            if (files.insert(resolved(path)).second) {
                comparison->tests.push_back(std::move(path));
                comparison->rows.push_back(&row);
            }
        }
    }
    return comparison;
}

// Loads a `--list` file into a Comparison with deduplicated test video paths.
// Throws ComparisonListError on malformed or unreadable list files.
std::unique_ptr<Comparison> listed_comparison(const CompareArguments& arguments, const Settings& settings) {
    auto comparison = std::make_unique<Comparison>();
    const ComparisonList& list = comparison->list.emplace(read_comparison_list(
        python_path(*arguments.list), row_options(arguments, settings, {}), perceptual_backends(arguments)));
    comparison->reference = list.reference;
    for (const ComparisonEntry& entry : list.entries) {
        const std::filesystem::path& file = entry.identity_path();
        if (!entry.options.resample_test && !entry.cvvdp_display_of &&
            std::ranges::find(comparison->tests, file) == comparison->tests.end()) {
            comparison->tests.push_back(file);
        }
    }
    return comparison;
}

// Collects all unique metric keys referenced by `list` in first-seen order.
std::vector<std::string> listed_metrics(const ComparisonList& list) {
    std::vector<std::string> keys;
    for (const ComparisonEntry& entry : list.entries) {
        for (const std::string& key : entry.metrics) {
            if (std::ranges::find(keys, key) == keys.end()) {
                keys.push_back(key);
            }
        }
    }
    return keys;
}

}  // namespace

// Expands requested comparisons from `--list`, `--batch`, or positional args
// (filesystem only; does not probe videos yet). Throws ComparisonListError or std::runtime_error.
Comparisons comparisons_asked(const CompareArguments& arguments, const Settings& settings,
                              std::vector<BatchGroup>& groups) {
    Comparisons comparisons;
    if (arguments.list) {
        comparisons.push_back(listed_comparison(arguments, settings));
        return comparisons;
    }
    if (!arguments.batch) {
        auto comparison = std::make_unique<Comparison>();
        comparison->reference = absolute_path(python_path(*arguments.reference));
        comparison->tests = expand_tests(arguments.tests, comparison->reference);
        comparisons.push_back(std::move(comparison));
        return comparisons;
    }
    const std::filesystem::path list = python_path(*arguments.batch);
    groups = read_batch_file(read_whole_file(list), absolute_path(list).parent_path(), platform::path_text(list));
    for (const BatchGroup& group : groups) {
        comparisons.push_back(batch_comparison(group));
    }
    return comparisons;
}

namespace {

// Orchestrates `compare` in sequential phases; each phase returns an optional
// early-exit code. Thread/future-owning guards (RunWatch, ComparisonReads,
// StartedGpuChecks, ChildrenAhead) live as locals in run() so they destroy in
// strict reverse order while member data outlives them.
class CompareCommand {
public:
    CompareCommand(const CompareArguments& given, const ChosenSettings& chosen, bool gpu_from_settings,
                   Session& session)
        : given_(given),
          chosen_(chosen),
          settings_(chosen.settings),
          gpu_from_settings_(gpu_from_settings),
          session_(session),
          start_(std::chrono::system_clock::now()),
          started_utc_(utc_text(start_)),
          fields_(run_fields(platform::local_time(std::chrono::system_clock::to_time_t(start_)))),
          progress_(std::make_shared<Progress>(given.quiet, given.progress == "jsonl")),
          stage_(std::make_shared<std::atomic<RunStage>>(RunStage::outside)) {}

    int run();

private:
    std::optional<int> find_comparisons();
    std::optional<int> refuse_wrong_difference_or_gpu();
    void take_saved_scores_use();
    std::optional<int> refuse_wrong_arguments();
    std::optional<int> plan_comparison(std::size_t index, ComparisonReads& reads);
    void report_plans(const std::vector<TestVideo>& videos);
    std::optional<int> plan_comparisons(ComparisonReads& reads);
    void say_notes();
    // Returns the cache directory if score saving is enabled, else std::nullopt.
    std::optional<std::filesystem::path> saved_in() const;
    void gather_jobs();
    void run_jobs(const StartedGpuChecks& gpu_checks);
    void tally();
    void write_outputs(RunWatch& watch);
    void let_gpu_processes_end(const RunWatch& watch);

    const CompareArguments& given_;
    const ChosenSettings& chosen_;
    const Settings& settings_;
    const bool gpu_from_settings_;
    Session& session_;
    // Wall-clock start timestamps for RunRecord and filename templates.
    const std::chrono::system_clock::time_point start_;
    const std::string started_utc_;
    const NameFields fields_;
    const Clock::time_point began_ = Clock::now();
    CancelToken cancel_;
    const std::shared_ptr<Progress> progress_;
    const std::shared_ptr<std::atomic<RunStage>> stage_;
    // Shared stream-hash reader for detecting moved/renamed/remuxed cached videos.
    StreamReads whole_streams_{cancel_, true, [progress = progress_](const std::filesystem::path& file) {
        progress->message("Checking whether " + platform::path_text(file.filename()) +
                          " is a video already scored (moved, renamed or remuxed): reading its stream...");
    }};

    std::vector<BatchGroup> groups_;  // Owns `--batch` rows referenced by Comparison::rows.
    Comparisons comparisons_;
    CompareArguments arguments_;  // Copy of `given_` with output path templates expanded.
    SavedScoresUse saved_;
    SavedScoresUse scores_;  // Score cache policy (`saved_.read` further gated by `--recalculate` and `use_cache`).
    ToolPaths tool_paths_;
    ToolsStatus tools_;
    std::vector<CvvdpDisplayChoice> displays_;
    std::vector<std::string> asked_;               // Metric keys requested (plus required inputs).
    std::vector<std::string> saved_left_out_;      // `--segments saved` conditions skipped for uncompared metrics.
    std::optional<WeakCondition> saved_fallback_;  // Fallback condition used when a profile has no matching metrics.

    // Aggregated jobs across all comparisons plus cached videos needing frame-count/bitrate backfill.
    std::vector<VmafJob> jobs_;
    std::vector<TestVideo*> targets_;
    std::vector<SavedRun> saved_runs_;
    std::vector<TestVideo*> saved_targets_;
    bool has_jobs_ = false;
    CompareOutcome outcome_;
};

int CompareCommand::run() {
    // In `--progress jsonl` mode, route app logs and errors to JSONL events until return.
    const struct LinesAsEvents {
        bool on;
        ~LinesAsEvents() {
            if (on) {
                app_log::console_lines_to({});
                print_errors_to({});
            }
        }
    } lines_as_events{progress_->jsonl()};
    if (progress_->jsonl()) {
        app_log::console_lines_to([progress = progress_](std::string_view level, std::string_view name,
                                                         std::string_view text) {
            progress->event(
                {{"event", "log"}, {"level", std::string(level)}, {"logger", std::string(name)}, {"text", std::string(text)}});
        });
        print_errors_to([progress = progress_](const std::string& text) { progress->problem(text); });
    }
    const std::function<void(const std::string&)> interrupt = cancel_on_interrupt(cancel_, progress_, stage_);
    if (given_.cancel_on_stdin_eof) {
        cancel_at_end_of_input(interrupt, stage_);
    }
    RunWatch watch(given_, cancel_, progress_, stage_);  // Enforces `--timeout`.
    if (const std::optional<int> code = find_comparisons()) {
        return *code;
    }
    if (const std::optional<int> code = refuse_wrong_difference_or_gpu()) {
        return *code;
    }
    take_saved_scores_use();
    // Run `ffmpeg -version` / `ffprobe -version` concurrently with video probing and GPU checks.
    tool_paths_ = find_tools(settings_);
    std::future<ToolsStatus> checked_tools =
        std::async(std::launch::async, [tool_paths = tool_paths_] { return check_found_tools(tool_paths); });
    // Enable stream-hash matching for remuxed references and (when configured) test videos.
    session_.recognise_test_remuxes(arguments_.test_remuxes.value_or(settings_.recognise_test_remuxes));
    session_.use_tools(tool_paths_.ffmpeg, tool_paths_.ffprobe);
    if (const std::optional<int> code = refuse_wrong_arguments()) {
        return *code;
    }
    ComparisonReads reads(session_.videos(), comparisons_, arguments_, settings_, tool_paths_);  // Starts async probing.
    const StartedGpuChecks gpu_checks = start_gpu_checks(arguments_, settings_, asked_, tool_paths_.ffmpeg);
    tools_ = checked_tools.get();
    if (!tools_.ok()) {
        stop_gpu_probes();  // Avoid waiting on background probes when exiting early.
        print_error(ffmpeg_problem(tools_));
        return exit_usage;
    }
    // Pre-spawn and warm up the isolated GPU worker while videos finish probing
    // (cancelled below if all metrics hit cache).
    std::optional<ChildrenAhead> children_ahead;
    children_ahead.emplace(cancel_, gpu_checks.warm_up);
    if (const std::optional<int> code = plan_comparisons(reads)) {
        stop_gpu_probes();
        return *code;
    }
    outcome_.written = !arguments_.save_list || save_list(python_path(*arguments_.save_list), *comparisons_.front());
    say_notes();
    gather_jobs();
    if (!has_jobs_) {
        // All metrics answered from cache: cancel unused background GPU probes and pre-spawned worker.
        stop_gpu_probes();
        children_ahead.reset();
    }
    if (has_jobs_ || !saved_runs_.empty()) {
        run_jobs(gpu_checks);
    }
    // Keep stage in `running` until write_outputs() finishes transitioning so
    // Ctrl+C/--timeout still emits already-computed results.
    *stage_ = RunStage::running;
    tally();
    write_outputs(watch);
    let_gpu_processes_end(watch);
    const int code = outcome_.exit_code();
    app_log::Logger("vml.cli").info("Command line finished: exit code " + std::to_string(code));
    if (progress_->jsonl()) {
        progress_->event({{"event", "run_done"},
                          {"exit_code", code},
                          {"cancelled", outcome_.cancelled},
                          {"timed_out", outcome_.timed_out()}});
    }
    return code;
}

// Resolves input file lists and validates output paths against inputs before probing.
std::optional<int> CompareCommand::find_comparisons() {
    // Check `--list`/`--batch` overwrite collisions before reading them (so an
    // unreadable-list error JSON cannot overwrite the list file itself).
    {
        CompareArguments named = given_;
        if (!name_paths(named, {}, fields_)) {
            if (const std::optional<std::string> wrong = output_files_refusal(output_files(named), files_read(named))) {
                print_error(*wrong);
                return exit_usage;
            }
        }
    }
    try {
        comparisons_ = comparisons_asked(given_, settings_, groups_);
    } catch (const ComparisonListError& error) {
        const std::string why = "--list: " + *given_.list + ": " + error.what();
        print_error(why);
        write_error_json(given_, why, codes::list_unreadable);
        return exit_input;
    } catch (const std::runtime_error& error) {
        const std::string why = "--batch: " + std::string(error.what());
        print_error(why);
        write_error_json(given_, why, codes::batch_unreadable);
        return exit_input;
    }
    arguments_ = given_;
    if (const std::optional<std::string> wrong = name_paths(arguments_, comparisons_, fields_)) {
        print_error(*wrong);
        return exit_usage;
    }
    if (const std::optional<std::string> wrong = compare_outputs_refusal(arguments_, comparisons_)) {
        print_error(*wrong);
        return exit_usage;
    }
    return std::nullopt;
}

// Validates `--difference` count and explicit `--gpu`; warns (without failing)
// if a Settings/VML_GPU selection does not match any installed GPU.
std::optional<int> CompareCommand::refuse_wrong_difference_or_gpu() {
    if (arguments_.difference) {
        if (const std::optional<std::string> refused = difference_refusal(comparisons_.front()->tests.size())) {
            print_error(*refused);
            return exit_usage;
        }
    }
    if (const std::optional<std::string> refused = gpu_refusal(arguments_.gpu, platform::gpu_adapters())) {
        print_error(*refused);
        return exit_usage;
    }
    if (!arguments_.gpu) {
        if (const std::optional<std::string> problem =
                chosen_gpu_problem(chosen_gpu(), gpu_from_settings_, platform::gpu_adapters())) {
            progress_->problem(*problem);
        }
    }
    return std::nullopt;
}

void CompareCommand::take_saved_scores_use() {
    saved_ = saved_scores_use(arguments_.profile, settings_);
    // `--recalculate` and `use_cache == false` disable cached score reads while
    // still allowing cached black-bar crops to be reused.
    const bool read_scores = saved_.read && !arguments_.recalculate && settings_.use_cache;
    session_.use_saved_scores(saved_);  // Configure crop/cache directory on Session.
    scores_ = saved_;
    scores_.read = read_scores;
}

// Validates CVVDP presets, custom VMAF model file, `--segments`, `--require`,
// `--vship`, `--gpu-decode`, and `--log-file` before probing videos.
std::optional<int> CompareCommand::refuse_wrong_arguments() {
    try {
        displays_ = cvvdp_displays(arguments_, settings_);
    } catch (const std::invalid_argument& error) {
        print_error(error.what());
        return exit_usage;
    }
    // Include required input metrics (e.g. VMAF when VMAF YUV is requested).
    asked_ =
        with_metric_inputs(comparisons_.front()->list ? listed_metrics(*comparisons_.front()->list)
                                                      : arguments_.metrics.value_or(default_metric_keys(settings_)));
    if (const std::optional<std::string> wrong = model_file_wrong(arguments_, asked_)) {
        print_error(*wrong);
        return exit_usage;
    }
    if (arguments_.segments_saved) {
        try {
            saved_left_out_ = take_saved_segments(arguments_, settings_, asked_, &saved_fallback_);
        } catch (const std::invalid_argument& error) {
            print_error(error.what());
            return exit_usage;
        }
    }
    if (const std::optional<std::string> refused = segments_refusal(arguments_.segments, asked_)) {
        print_error(*refused);
        return exit_usage;
    }
    for (const GateRule& rule : arguments_.require) {
        if (std::find(asked_.begin(), asked_.end(), rule.metric) == asked_.end()) {
            print_error("--require: " + rule.metric + " is not one of the metrics compared (-m)");
            return exit_usage;
        }
    }
    if (arguments_.vship && !vship_build_bundled(vship_build_from(*arguments_.vship))) {
        print_error("--vship " + *arguments_.vship + ": " +
                    std::string(vship_build_label(vship_build_from(*arguments_.vship))) +
                    " is not bundled with this package.");
        return exit_usage;
    }
#ifdef __APPLE__
    if (const std::optional<std::string> refused = mac_gpu_decode_refusal(arguments_.gpu_decode)) {
        print_error(*refused);
        return exit_usage;
    }
#endif
    if (const std::optional<std::string> missing =
            missing_gpu_maker(arguments_.gpu_decode, detected_gpu_vendors(), platform::lists_gpus())) {
        print_error(*missing);
        return exit_usage;
    }
    if (arguments_.log_file &&
        !start_log_file(python_path(*arguments_.log_file), arguments_.command_line, *progress_)) {
        return exit_usage;
    }
    return std::nullopt;
}

// Logs planning results (skipped videos, deduplicated notes, and full cache hits).
void CompareCommand::report_plans(const std::vector<TestVideo>& videos) {
    // Group identical notes across videos so repeated notes (e.g. color tags) print once.
    std::vector<std::pair<std::string, std::string>> notes;  // (text, code)
    std::map<std::string, std::vector<const TestVideo*>> of;
    for (const TestVideo& video : videos) {
        for (std::size_t n = 0; n < video.notes.size(); ++n) {
            std::vector<const TestVideo*>& listed = of[video.notes[n]];
            if (listed.empty()) {
                notes.emplace_back(video.notes[n], n < video.note_codes.size() ? video.note_codes[n] : "");
            }
            listed.push_back(&video);
        }
    }
    for (const TestVideo& video : videos) {
        if (!video.error.empty()) {
            progress_->message(video.name() + ": not compared: " + video.error);
        }
        for (const TestVideo& other : video.other_displays) {
            if (!other.error.empty()) {
                progress_->message(other.label() + ": not compared: " + other.error);
            }
        }
    }
    for (const auto& [text, code] : notes) {
        const std::vector<const TestVideo*>& listed = of[text];
        if (progress_->jsonl()) {
            nlohmann::ordered_json paths = nlohmann::ordered_json::array();
            for (const TestVideo* video : listed) {
                paths.push_back(platform::path_text(video->path));
            }
            progress_->event({{"event", "note"}, {"code", code}, {"text", text}, {"videos", std::move(paths)}});
        } else {
            progress_->message(videos_named(listed) + ": " + text);
        }
    }
    for (const TestVideo& video : videos) {
        if (video.from_cache) {
            progress_->message(video.name() + ": every score is saved; nothing to calculate");
        }
    }
}

// Plans all test videos for comparison `index`; returns exit_usage on CLI
// errors, or records reference read errors on `comparison` (so `--batch` continues).
std::optional<int> CompareCommand::plan_comparison(std::size_t index, ComparisonReads& reads) {
    Comparison& comparison = *comparisons_[index];
    try {
        CommandRead read = reads.reference(index);
        if (!read.info) {
            print_error(read.wrong);
            return exit_usage;
        }
        comparison.source = with_assumed_colour(std::move(*read.info), arguments_.colour);
        if (comparison.list && !is_raw_yuv(comparison.reference)) {
            comparison.source.with_film_grain = comparison.list->reference_film_grain;
        }
    } catch (const ProbeError& error) {
        comparison.error = std::string("The reference could not be read: ") + error.what();
        comparison.error_code = codes::reference_unreadable;
        progress_->problem(platform::path_text(comparison.reference) + ": not compared: " + comparison.error);
        return std::nullopt;
    }
    const bool metrics_named = comparison.list ? comparison.list->metrics_named : arguments_.metrics.has_value();
    ComparisonPlanner& planner =
        comparison.planner.emplace(arguments_, settings_, comparison.source, displays_, asked_, metrics_named, scores_,
                                   whole_streams_);
    planner.use_for_alignment(tools_.ffprobe.path, progress_.get(), cancel_, stage_);
    if (comparison.list) {
        const auto read = [&reads, index](std::size_t test) { return reads.test(index, test); };
        planner.plan_list(*comparison.list, read, comparison.tests, tools_.ffmpeg.path);
        if (planner.command_wrong) {
            print_error(*planner.command_wrong);
            return exit_usage;
        }
    } else {
        planner.list.reference = comparison.reference;
        planner.list.reference_film_grain = comparison.source.with_film_grain;
        planner.list.metrics_named = metrics_named;
        for (std::size_t test = 0; test < comparison.tests.size(); ++test) {
            const auto read = [&reads, index, test] { return reads.test(index, test); };
            const std::size_t first = planner.videos.size();
            planner.plan(comparison.tests[test], read, tools_.ffmpeg.path);
            // Attach the originating `--batch` row to every variant created for this test file.
            if (!comparison.rows.empty()) {
                for (std::size_t video = first; video < planner.videos.size(); ++video) {
                    planner.videos[video].batch_row = comparison.rows[test];
                }
            }
            if (planner.command_wrong) {
                print_error(*planner.command_wrong);
                return exit_usage;
            }
        }
        planner.plan_resolution_tests(tools_.ffmpeg.path);
    }
    if (planner.videos.empty()) {
        if (!arguments_.batch) {
            print_error("No test videos: the patterns find only the reference.");
            return exit_usage;
        }
        comparison.error = "its rows find only the reference";
        comparison.error_code = codes::no_test_video;
        comparison.planner.reset();
        progress_->problem(platform::path_text(comparison.reference) + ": not compared: " + comparison.error);
        return std::nullopt;
    }
    if (arguments_.difference) {  // File count was checked up front; now verify planned variant count == 2.
        if (const std::optional<std::string> refused = difference_videos_refusal(planner.videos.size(), arguments_)) {
            print_error(*refused);
            return exit_usage;
        }
    }
    report_plans(planner.videos);
    return std::nullopt;
}

// Plans every comparison group in order.
std::optional<int> CompareCommand::plan_comparisons(ComparisonReads& reads) {
    for (std::size_t index = 0; index < comparisons_.size(); ++index) {
        if (const std::optional<int> wrong = plan_comparison(index, reads)) {
            return *wrong;
        }
    }
    return std::nullopt;
}

void CompareCommand::say_notes() {
    for (const std::string& note : unused_argument_notes(comparisons_)) {
        progress_->message(note);
    }
    for (const std::string& note : arguments_.notes) {
        progress_->message(note);
    }
    if (arguments_.parallel) {
        progress_->message("note: --parallel is no longer used: the CPU's metrics are calculated one video at a time");
    }
    for (const std::string& condition : saved_left_out_) {
        progress_->message("note: --segments " + segments_source(arguments_) + ": " + condition +
                           " is left out: its metric is not compared (-m)");
    }
    if (saved_fallback_) {
        progress_->message(starting_condition_note(arguments_, *saved_fallback_));
    }
}

std::optional<std::filesystem::path> CompareCommand::saved_in() const {
    return scores_.save ? std::optional(saved_.folder) : std::nullopt;
}

// Combines all comparisons' jobs into a single scheduler run so GPU warm-up is shared.
void CompareCommand::gather_jobs() {
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (comparison->planner) {
            append(targets_, comparison->planner->job_targets());
            std::vector<VmafJob>& planned = comparison->planner->jobs;
            jobs_.insert(jobs_.end(), std::make_move_iterator(planned.begin()), std::make_move_iterator(planned.end()));
            planned.clear();
        }
    }
    // Queue fully cached videos that still need exact frame counts or range
    // bitrate backfill (RunRequest::saved) so run_comparisons() completes and re-saves them.
    const auto complete_if_saved = [this](TestVideo& video) {
        const bool to_count = video.result && video.result->frames_short && video.result->frames_short->to_count();
        const bool rate_to_read =
            video.result && !video.result->scored_bit_rate && scored_test_frames(*video.result).has_value();
        if (video.from_cache && (to_count || rate_to_read)) {
            saved_runs_.push_back({std::make_shared<const ComparisonResult>(*video.result),
                                   save_target(video, video.request.metrics, saved_in())});
            saved_targets_.push_back(&video);
        }
    };
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            complete_if_saved(video);
            std::ranges::for_each(video.other_displays, complete_if_saved);
        }
    }
    if (progress_->jsonl()) {
        progress_->event({{"event", "run_started"}, {"jobs", jobs_.size()}});
    }
    has_jobs_ = !jobs_.empty();
}

// Executes all queued scoring jobs and cached-result frame/bitrate backfills.
void CompareCommand::run_jobs(const StartedGpuChecks& gpu_checks) {
    const Clock::time_point started = Clock::now();
    *stage_ = RunStage::running;
    // Sweep orphaned temp files from crashed runs concurrently while scoring runs.
    const std::future<void> leftovers = !has_jobs_ ? std::future<void>() : std::async(std::launch::async, [] {
        std::error_code error;
        const std::filesystem::path folder = std::filesystem::temp_directory_path(error);
        if (!error) {
            remove_leftovers(folder);
        }
    });
    // Wait for background GPU/decoder probes before building RunEnvironment and RunRequest.
    for (const std::shared_future<void>& check : gpu_checks.checks) {
        check.wait();
    }
    RunRequest request;
    request.gpu_metrics_together = arguments_.vship_one_pass;
    request.more_gpu_metrics_at_once = arguments_.more_gpu_at_once.value_or(settings_.more_gpu_metrics_at_once);
    // Enable full-file packet counting on short-frame mismatches only when requested.
    request.read_whole_files = arguments_.frame_counts.value_or(settings_.check_frame_counts);
    // Enable cached/computed range bitrate lookups for partial-range runs (KI-31).
    request.saved_bitrate_folder = saved_.save ? saved_.folder : std::filesystem::path();
    request.read_saved_bitrate = saved_.read;
    if (arguments_.video_timeout) {
        request.video_timeout = static_cast<double>(*arguments_.video_timeout);
    }
    for (std::size_t index = 0; index < jobs_.size(); ++index) {
        const TestVideo& video = *targets_[index];
        request.jobs.push_back({std::move(jobs_[index]), save_target(video, video.saved_metrics, saved_in())});
    }
    request.saved = std::move(saved_runs_);
    request.environment = run_environment(tools_, request.jobs);
    // Qualify cli::run() to avoid shadowing by CompareCommand::run().
    const std::vector<bool> timed_out = cli::run(session_, std::move(request), targets_, saved_targets_, *progress_,
                                                 cancel_, arguments_.video_timeout);
    outcome_.video_timed_out = std::ranges::count(timed_out, true) > 0;
    outcome_.cancelled = cancel_.cancelled();
    if (has_jobs_) {
        if (arguments_.video_timeout) {
            say_timed_out_videos(targets_, timed_out, *arguments_.video_timeout);
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        progress_->message(std::string(outcome_.cancelled ? "Canceled after " : "Finished in ") + format_hms(seconds));
    }
}

// Summarizes per-video outcomes and attaches post-run crop and frame-count notes.
void CompareCommand::tally() {
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        outcome_.every_ok = outcome_.every_ok && comparison->error.empty();
        // Batch groups matching only the reference count as failures, not input_unread.
        outcome_.input_unread = outcome_.input_unread || comparison->error_code == codes::reference_unreadable;
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            outcome_.input_unread = outcome_.input_unread || video.error_code == codes::no_match ||
                                    video.error_code == codes::unreadable;
            if (const std::optional<std::string> note = near_miss_note(video)) {
                video.note(codes::near_miss_crop, *note);
            }
            if (const std::optional<std::string> note = shifted_crop_note(video)) {
                video.note(codes::shifted_crop, *note);
            }
            if (video.result && video.result->frames_short && !video.result->frames_short->in_step()) {
                video.note(codes::frame_counts, frames_short_text(*video.result->frames_short));
            }
            outcome_.every_ok = outcome_.every_ok && video_status(video, false) == "ok";
        }
    }
}

// Writes reports (probing bitrate stats first if needed), evaluates quality
// gates, sends notifications, and records stream hashes for remux matching.
void CompareCommand::write_outputs(RunWatch& watch) {
    watch.run_ended();
    outcome_.cancelled = outcome_.cancelled || cancel_.cancelled();  // Re-check right after run_ended().
    outcome_.run_timed_out = watch.timed_out();
    // CLI does not support pausing, so paused_seconds is always 0.0.
    RunRecord record{UserInterface::command_line,
                     arguments_.command_line,
                     started_utc_,
                     utc_text(std::chrono::system_clock::now()),
                     std::chrono::duration<double>(Clock::now() - began_).count(),
                     0.0,
                     1,
                     this_machine(tools_.ffmpeg.path, format_version(tools_.ffmpeg.version), tools_.ffmpeg.build)};
    // Probe bitrate statistics after capturing RunRecord wall time so scoring duration stays clean.
    if (!outcome_.cancelled && arguments_.bitrate_stats &&
        (arguments_.json_path || arguments_.score_summary || arguments_.run_dir)) {
        watch.reading_bitrate();
        read_bitrate_stats(comparisons_, tools_.ffprobe.path, saved_, *progress_, cancel_);
        watch.run_ended();
    }
    StillsFfmpeg stills_ffmpeg(tools_.ffmpeg);  // Reuse the already-verified FFmpeg.
    const bool timed = arguments_.timeout || arguments_.video_timeout;
    const bool written =
        write_results(arguments_, settings_, comparisons_, outcome_.cancelled,
                      timed ? std::optional(outcome_.timed_out()) : std::nullopt, record,
                      profile_json(chosen_, scores_, options_from_settings(arguments_, gpu_from_settings_)), fields_,
                      stills_ffmpeg, *progress_);
    outcome_.written = outcome_.written && written;
    *stage_ = RunStage::results_given;
    // Aggregate quality-gate results computed during write_results().
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (comparison->planner) {
            for (const TestVideo& video : comparison->planner->videos) {
                outcome_.gate_failed = outcome_.gate_failed || !gate_passed(video.checks);
            }
        }
    }
    if (arguments_.notify) {
        notify_of_run(settings_, comparisons_, outcome_.cancelled, outcome_.every_ok,
                      record.wall_seconds.value_or(0.0), *progress_);
    }
    if (session_.recognises_test_remuxes() && scores_.save && !outcome_.cancelled) {
        record_test_streams(comparisons_, saved_.folder, *progress_, cancel_);  // Runs after results are emitted.
    }
}

// Gives cancelled GPU child processes (isolated.h) a brief grace window to
// close cleanly before process exit (killing mid-teardown can trigger NVIDIA
// driver errors), bounded by ChildEndWaits::grace + 1 s and RunWatch::latest_end().
void CompareCommand::let_gpu_processes_end(const RunWatch& watch) {
    auto deadline = std::chrono::steady_clock::now() + ChildEndWaits{}.grace + std::chrono::seconds(1);
    if (const std::optional<std::chrono::steady_clock::time_point> latest = watch.latest_end()) {
        deadline = std::min(deadline, *latest);
    }
    const app_log::Logger logger("vml.cli");
    if (!wait_for_asked_children(deadline)) {
        logger.warning("A GPU process asked to stop is still closing its GPU work as the command ends; it ends with "
                       "the command");
    }
    if (const int ending = gpu_work_ending(); ending > 0) {
        logger.info("GPU processes still ending as the command ends: " + std::to_string(ending) +
                    " (they end with it)");
    }
}

}  // namespace

int CompareOutcome::exit_code() const {
    return run_timed_out            ? exit_timeout
           : cancelled              ? exit_cancelled
           : video_timed_out        ? exit_timeout
           : input_unread           ? exit_input
           : !every_ok || !written  ? exit_failed
           : gate_failed            ? exit_gate_failed
                                    : exit_ok;
}

int compare(const CompareArguments& given, const ChosenSettings& chosen, bool gpu_from_settings, Session& session) {
    return CompareCommand(given, chosen, gpu_from_settings, session).run();
}

}  // namespace vml::cli
