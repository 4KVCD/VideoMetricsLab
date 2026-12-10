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

// Starts the GPU checks a run of `metrics` needs (gpu_checks_for), in the
// background while the videos are read, rather than one after another as
// they are set up, and where the videos may be decoded on the GPU, which
// decoders `ffmpeg` and the GPUs have. Their answers are kept, and a caller
// that asks while one runs waits for it. The checks still running when the
// futures go are waited for.
struct StartedGpuChecks {
    std::vector<std::shared_future<void>> checks;  // what the run waits for before it starts
    // Then, for a GPU metric, the GPU's free memory read once ahead of the first GPU task, which would wait ~0.3 s
    // for that first read (prepare_gpu_memory_reads): beside the run's start, not waited for by it.
    std::future<void> memory_reads;
    // What the run's children started ahead warm up (ChildrenAhead).
    ChildWarmUp warm_up;
};

StartedGpuChecks start_gpu_checks(const CompareArguments& arguments, const Settings& settings,
                                  const std::vector<std::string>& metrics, const std::string& ffmpeg) {
    const VmafOptions options = row_options(arguments, settings, metrics);
    StartedGpuChecks started;
    const GpuChecks gpu = gpu_checks_for(options, metrics, perceptual_backends(arguments));
    add_child_warm_up(started.warm_up, gpu);
    std::shared_future<void> checked;
    if (!gpu_checks_ready(gpu)) {
        checked = std::async(std::launch::async, [gpu] { run_gpu_checks(gpu); }).share();
        started.checks.push_back(checked);
    }
    if (gpu.gpu_kind) {
        started.memory_reads = std::async(std::launch::async, [checked] {
            if (checked.valid()) {
                checked.wait();
            }
            prepare_gpu_memory_reads();
        });
    }
    if (options.gpu_decode) {
        // The GPUs' decoders and FFmpeg's (0.05 to 0.25 s), asked while the
        // videos are read, not as the first video is planned
        started.checks.push_back(
            std::async(std::launch::async, [ffmpeg] { DecodingCapabilities::remembered(ffmpeg); }).share());
    }
    return started;
}

// Where job `index`'s scores are saved (`folder`: the saved scores; none,
// --no-save, saves nothing), or none: a video whose save_scores is false.
std::optional<SaveTarget> save_target(const TestVideo& video, const std::optional<std::filesystem::path>& folder) {
    if (!folder || !video.save_scores) {
        return std::nullopt;
    }
    return SaveTarget{*folder, video.saved_path(), video.request.recipe, platform::path_text(video.path.stem()),
                      video.saved_metrics};
}

// Where a video answered by its saved scores alone is saved again once its
// frames are counted: under the metrics its saved scores were found by.
std::optional<SaveTarget> resave_target(const TestVideo& video, const std::optional<std::filesystem::path>& folder) {
    if (!folder || !video.save_scores) {
        return std::nullopt;
    }
    return SaveTarget{*folder, video.saved_path(), video.request.recipe, platform::path_text(video.path.stem()),
                      video.request.metrics};
}

std::string ffmpeg_problem(const ToolsStatus& status) {
    std::string text = "FFmpeg cannot be used:";
    for (const std::string& problem : status.problems()) {
        text += "\n  " + problem;
    }
#ifdef _WIN32
    // The window downloads it into a folder this program uses too (the
    // settings' FFmpeg folder).
    return text + "\nOpen the VideoMetricsLab window once and click \"Download FFmpeg\", put ffmpeg and ffprobe on "
                  "PATH, or set FFmpeg's folder in the app's Settings tab.";
#else
    return text + "\nPut ffmpeg and ffprobe on PATH, or set FFmpeg's folder in the app's Settings tab.";
#endif
}

// What the planning found for each video: why it is not compared, its
// notes, or that every score is saved.
// Videos as a note names them: up to three by name, then how many more
// ("a.mkv, b.mkv, c.mkv and 7 more").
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

void report_plans(const std::vector<TestVideo>& videos, Progress& progress) {
    // Each note once, with the videos it is of, in the order first said: the
    // same note of ten videos (their colour tags, say) is one line.
    std::vector<std::pair<std::string, std::string>> notes;  // text and code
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
            progress.message(video.name() + ": not compared: " + video.error);
        }
        for (const TestVideo& other : video.other_displays) {
            if (!other.error.empty()) {
                progress.message(other.label() + ": not compared: " + other.error);
            }
        }
    }
    for (const auto& [text, code] : notes) {
        const std::vector<const TestVideo*>& listed = of[text];
        if (progress.jsonl()) {
            nlohmann::ordered_json paths = nlohmann::ordered_json::array();
            for (const TestVideo* video : listed) {
                paths.push_back(platform::path_text(video->path));
            }
            progress.event({{"event", "note"}, {"code", code}, {"text", text}, {"videos", std::move(paths)}});
        } else {
            progress.message(videos_named(listed) + ": " + text);
        }
    }
    for (const TestVideo& video : videos) {
        if (video.from_cache) {
            progress.message(video.name() + ": every score is saved; nothing to calculate");
        }
    }
}

// A --batch group's test videos, each with its row: each row's pattern found
// as TEST's are (expand_tests), a file found twice taken once.
std::unique_ptr<Comparison> batch_comparison(const BatchGroup& group) {
    auto comparison = std::make_unique<Comparison>();
    comparison->reference = group.reference;
    std::set<std::string> files;  // each test video's, resolved()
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

// The comparison --list's file holds (read_comparison_list): its test
// videos each once, in the order compared, where and with what it runs as
// the command and `settings` say. Throws ComparisonListError.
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

// The metrics --list's entries compare, each once, in the order first asked.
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

// The comparisons the command asks for, their test videos found (which reads
// only the file system): --list's, those of --batch's list (`groups` keeps
// its rows), or REFERENCE's. Throws ComparisonListError for a --list file,
// and std::runtime_error for a --batch list, that cannot be read.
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

// Takes `comparison`'s reference as read (reads, the comparison's `index`)
// and plans its test videos. Returns the exit code of a wrong command, or
// nothing. A reference that cannot be read is the comparison's error (with
// --batch, the others are still made), which the results give.
std::optional<int> plan_comparison(Comparison& comparison, std::size_t index, ComparisonReads& reads,
                                   const CompareArguments& arguments, const Settings& settings,
                                   const ToolsStatus& tools, const std::vector<CvvdpDisplayChoice>& displays,
                                   const std::vector<std::string>& asked, const SavedScoresUse& saved,
                                   Progress& progress, StreamReads& stream_reads, const CancelToken& cancel,
                                   const std::shared_ptr<std::atomic<RunStage>>& stage) {
    try {
        CommandRead read = reads.reference(index);
        if (!read.info) {
            print_error(read.wrong);
            return exit_usage;
        }
        comparison.source = with_assumed_colour(std::move(*read.info), arguments.colour);
        if (comparison.list && !is_raw_yuv(comparison.reference)) {
            comparison.source.with_film_grain = comparison.list->reference_film_grain;
        }
    } catch (const ProbeError& error) {
        comparison.error = std::string("The reference could not be read: ") + error.what();
        comparison.error_code = codes::reference_unreadable;
        progress.problem(platform::path_text(comparison.reference) + ": not compared: " + comparison.error);
        return std::nullopt;
    }
    const bool metrics_named = comparison.list ? comparison.list->metrics_named : arguments.metrics.has_value();
    ComparisonPlanner& planner =
        comparison.planner.emplace(arguments, settings, comparison.source, displays, asked, metrics_named, saved,
                                   stream_reads);
    planner.use_for_alignment(tools.ffprobe.path, &progress, cancel, stage);
    const auto cannot_yet = [](const std::string& missing) {
        print_error("The C++ command line cannot do this yet: " + missing + ".");
        return exit_usage;
    };
    if (comparison.list) {
        const auto read = [&reads, index](std::size_t test) { return reads.test(index, test); };
        if (const std::optional<std::string> missing =
                planner.plan_list(*comparison.list, read, comparison.tests, tools.ffmpeg.path)) {
            return cannot_yet(*missing);
        }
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
            if (const std::optional<std::string> missing =
                    planner.plan(comparison.tests[test], read, tools.ffmpeg.path)) {
                return cannot_yet(*missing);
            }
            // Its row goes with each video the file gives (each way it is compared).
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
        if (const std::optional<std::string> missing = planner.plan_resolution_tests(tools.ffmpeg.path)) {
            return cannot_yet(*missing);
        }
    }
    if (planner.videos.empty()) {
        if (!arguments.batch) {
            print_error("No test videos: the patterns find only the reference.");
            return exit_usage;
        }
        comparison.error = "its rows find only the reference";
        comparison.error_code = codes::no_test_video;
        comparison.planner.reset();
        progress.problem(platform::path_text(comparison.reference) + ": not compared: " + comparison.error);
        return std::nullopt;
    }
    if (arguments.difference) {  // two files checked before they were read; now their videos, before the run
        if (const std::optional<std::string> refused = difference_videos_refusal(planner.videos.size(), arguments)) {
            print_error(*refused);
            return exit_usage;
        }
    }
    report_plans(planner.videos, progress);
    return std::nullopt;
}

// The compare command, in its phases. Each phase that can end the command returns its exit code; run() calls them
// in order.
//
// What owns a thread or a future that waits as it ends (the console's events, the interrupt handler, --timeout's
// watch, the tools' check, the reads, the GPU checks, the children started ahead) is a local of run(), lent to the
// phases: they end in the reverse of their order there, before run() returns, and the command's data they use
// outlive them. The members hold plain data.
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
    std::optional<int> plan_comparisons(ComparisonReads& reads);
    void say_notes();
    // Where the scores are saved, unless they are not.
    std::optional<std::filesystem::path> saved_in() const;
    void gather_jobs();
    void run_jobs(const StartedGpuChecks& gpu_checks);
    void tally();
    void write_outputs(RunWatch& watch);
    void let_gpu_processes_end(const RunWatch& watch);
    int exit_code(const RunWatch& watch) const;

    const CompareArguments& given_;
    const ChosenSettings& chosen_;
    const Settings& settings_;
    const bool gpu_from_settings_;
    Session& session_;
    // The command's start, for the results' record and the files' names
    const std::chrono::system_clock::time_point start_;
    const std::string started_utc_;
    const NameFields fields_;
    const Clock::time_point began_ = Clock::now();
    CancelToken cancel_;
    const std::shared_ptr<Progress> progress_;
    const std::shared_ptr<std::atomic<RunStage>> stage_;
    // The saved scores' lookups may read a test video's or a reference's
    // whole stream to tell a remux of a saved one, or confirm a file moved,
    // renamed or copied (said first): a run saved by it takes longer than the
    // reading. The comparisons' planners refer to it.
    StreamReads whole_streams_{cancel_, true, [progress = progress_](const std::filesystem::path& file) {
        progress->message("Checking whether " + platform::path_text(file.filename()) +
                          " is a video already scored (moved, renamed or remuxed): reading its stream...");
    }};

    std::vector<BatchGroup> groups_;  // --batch's rows, which the comparisons point to
    Comparisons comparisons_;
    CompareArguments arguments_;  // given, with the fields in its paths replaced
    SavedScoresUse saved_;
    SavedScoresUse scores_;  // the scores': read as asked (saved_, less --recalculate and the settings' choice)
    ToolPaths tool_paths_;
    ToolsStatus tools_;
    std::vector<CvvdpDisplayChoice> displays_;
    std::vector<std::string> asked_;               // the metrics compared
    std::vector<std::string> saved_left_out_;      // --segments saved's conditions on metrics not compared
    std::optional<WeakCondition> saved_fallback_;  // the one taken for a profile with none on them
    bool list_saved_ = true;                       // --save-list's file written, where asked

    // Every comparison's jobs in one run, and the videos answered by saved scores alone with something to add
    std::vector<VmafJob> jobs_;
    std::vector<TestVideo*> targets_;
    std::vector<SavedRun> saved_runs_;
    std::vector<TestVideo*> saved_targets_;
    bool has_jobs_ = false;
    bool cancelled_ = false;
    std::vector<bool> jobs_timed_out_;  // each job: whether --video-timeout stopped it

    bool every_ok_ = true;
    bool input_unread_ = false;  // a reference or a test video could not be read, or a pattern found nothing
    bool timed_out_ = false;
    bool written_ = true;
    bool gate_failed_ = false;
};

int CompareCommand::run() {
    // --progress jsonl: every line on standard error an event, the app's log
    // (its failures, everything with -v) and the errors said as well, until
    // the command returns.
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
    RunWatch watch(given_, cancel_, progress_, stage_);  // --timeout, --video-timeout
    if (const std::optional<int> code = find_comparisons()) {
        return *code;
    }
    if (const std::optional<int> code = refuse_wrong_difference_or_gpu()) {
        return *code;
    }
    take_saved_scores_use();
    // FFmpeg's and ffprobe's -version, the only way to know they run, are asked while the videos' reads and the GPU
    // checks start; a command whose tools do not run ends there.
    tool_paths_ = find_tools(settings_);
    std::future<ToolsStatus> checked_tools =
        std::async(std::launch::async, [tool_paths = tool_paths_] { return check_found_tools(tool_paths); });
    // A remuxed or moved reference, and a remuxed test video with
    // --test-remuxes on (or Settings'), keep their saved scores.
    session_.recognise_test_remuxes(arguments_.test_remuxes ? *arguments_.test_remuxes == "on"
                                                            : settings_.recognise_test_remuxes);
    session_.use_tools(tool_paths_.ffmpeg, tool_paths_.ffprobe);
    if (const std::optional<int> code = refuse_wrong_arguments()) {
        return *code;
    }
    ComparisonReads reads(session_.videos(), comparisons_, arguments_, settings_, tool_paths_);  // started now
    const StartedGpuChecks gpu_checks = start_gpu_checks(arguments_, settings_, asked_, tool_paths_.ffmpeg);
    tools_ = checked_tools.get();
    if (!tools_.ok()) {
        stop_gpu_probes();  // else waited for as the command ends
        print_error(ffmpeg_problem(tools_));
        return exit_usage;
    }
    // The first pass's process starts and loads its GPU drivers while the videos are read; ended where saved scores
    // answer every video.
    std::optional<ChildrenAhead> children_ahead;
    children_ahead.emplace(cancel_, gpu_checks.warm_up);
    if (const std::optional<int> code = plan_comparisons(reads)) {
        stop_gpu_probes();
        return *code;
    }
    list_saved_ = !arguments_.save_list || save_list(python_path(*arguments_.save_list), *comparisons_.front());
    say_notes();
    gather_jobs();
    if (!has_jobs_) {
        // Nothing to calculate: the GPU checks started with the command
        // would only be waited for as it ends, and no pass takes the child started ahead.
        stop_gpu_probes();
        children_ahead.reset();
    }
    if (has_jobs_ || !saved_runs_.empty()) {
        run_jobs(gpu_checks);
    }
    // Until the results are given, Ctrl+C or --timeout marks the run
    // cancelled, and the results are still given.
    *stage_ = RunStage::running;
    tally();
    write_outputs(watch);
    let_gpu_processes_end(watch);
    const int code = exit_code(watch);
    app_log::Logger("vml.cli").info("Command line finished: exit code " + std::to_string(code));
    if (progress_->jsonl()) {
        progress_->event(
            {{"event", "run_done"}, {"exit_code", code}, {"cancelled", cancelled_}, {"timed_out", timed_out_}});
    }
    return code;
}

// The test videos, found first (it reads only the file system), so that a wrong command is said before any work,
// and the outputs checked against the files read.
std::optional<int> CompareCommand::find_comparisons() {
    // An output over the --list file or the --batch list, before either is
    // read (an unreadable one's error document would replace it). The videos
    // are checked once found, below; a path with a video's field waits for them.
    {
        CompareArguments named = given_;
        if (!name_paths(named, {}, fields_)) {
            if (const std::optional<std::string> wrong = output_names_an_input(output_files(named), files_read(named))) {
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
    if (const std::optional<std::string> wrong = output_names_a_file_read(arguments_, comparisons_)) {
        print_error(*wrong);
        return exit_usage;
    }
    return std::nullopt;
}

// --difference with other than two test videos, or a --gpu this PC does not have. A GPU the settings or VML_GPU
// choose that it does not have is said, and the command goes on.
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
    arguments_.score_summary_columns = settings_.saved_details_columns;  // --score-summary' columns, as the window's
    arguments_.cvvdp_presets_json = settings_.cvvdp_presets_json;
    saved_ = saved_scores_use(arguments_.profile, settings_);
    // Saved scores read unless asked to calculate again (--recalculate, or
    // the settings' "Reuse a saved result when a video is added again" off);
    // the black bars found are still read: they are not scores.
    const bool read_scores = saved_.read && !arguments_.recalculate && settings_.use_cache;
    session_.use_saved_scores(saved_);  // the black bars found, kept with the saved scores as they are used
    scores_ = saved_;
    scores_.read = read_scores;
}

// The rest of what makes a wrong command, said before the videos are read: CVVDP's displays, the metrics' models
// and segments, --require, --vship, the decoders asked for, what the command line cannot do yet, and a log file
// that cannot be written. Takes the metrics compared.
std::optional<int> CompareCommand::refuse_wrong_arguments() {
    try {
        displays_ = cvvdp_displays(arguments_, settings_);
    } catch (const std::invalid_argument& error) {
        print_error(error.what());
        return exit_usage;
    }
    // VMAF with VMAF YUV, which is made from its score.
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
    if (const std::optional<std::string> missing = not_yet(arguments_, settings_, asked_)) {
        print_error("The C++ command line cannot do this yet: " + *missing + ".");
        return exit_usage;
    }
    if (arguments_.log_file &&
        !start_log_file(python_path(*arguments_.log_file), arguments_.command_line, *progress_)) {
        return exit_usage;
    }
    return std::nullopt;
}

// Each comparison's videos read, and their jobs planned, or the videos answered by saved scores.
std::optional<int> CompareCommand::plan_comparisons(ComparisonReads& reads) {
    for (std::size_t index = 0; index < comparisons_.size(); ++index) {
        if (const std::optional<int> wrong =
                plan_comparison(*comparisons_[index], index, reads, arguments_, settings_, tools_, displays_, asked_,
                                scores_, *progress_, whole_streams_, cancel_, stage_)) {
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

// Every comparison's jobs in one run: one start of the GPU's work for all.
void CompareCommand::gather_jobs() {
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (comparison->planner) {
            append(targets_, comparison->planner->job_targets());
            std::vector<VmafJob>& planned = comparison->planner->jobs;
            jobs_.insert(jobs_.end(), std::make_move_iterator(planned.begin()), std::make_move_iterator(planned.end()));
            planned.clear();
        }
    }
    // A video answered by its saved scores alone had no job to count its
    // frames in (frame_pairing.h): the run counts them after its jobs, and
    // saves them with its scores (RunRequest::saved).
    const auto complete_if_saved = [this](TestVideo& video) {
        // Its frames to count, or the bitrate of the part its scores are of to read (KI-31).
        const bool to_count = video.result && video.result->frames_short && video.result->frames_short->to_count();
        const bool rate_to_read =
            video.result && !video.result->scored_bit_rate && scored_test_frames(*video.result).has_value();
        if (video.from_cache && (to_count || rate_to_read)) {
            saved_runs_.push_back(
                {std::make_shared<const ComparisonResult>(*video.result), resave_target(video, saved_in())});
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

// The jobs, and the videos answered by saved scores that have frames to count or a part's bitrate to read.
void CompareCommand::run_jobs(const StartedGpuChecks& gpu_checks) {
    const Clock::time_point started = Clock::now();
    *stage_ = RunStage::running;
    // What runs ended outright (End task, a crash) left in the temporary
    // folder goes while this one runs; waited for as the block ends.
    const std::future<void> leftovers = !has_jobs_ ? std::future<void>() : std::async(std::launch::async, [] {
        std::error_code error;
        const std::filesystem::path folder = std::filesystem::temp_directory_path(error);
        if (!error) {
            remove_leftovers(folder);
        }
    });
    // The run reads the GPU checks' kept answers (the GPU's kind: known_small_integrated_gpu): those still
    // running are waited for, as the plans before waited for most of them.
    for (const std::shared_future<void>& check : gpu_checks.checks) {
        check.wait();
    }
    RunRequest request;
    request.gpu_metrics_together = arguments_.vship_pass == "one";
    request.more_gpu_metrics_at_once =
        arguments_.more_gpu_at_once ? *arguments_.more_gpu_at_once == "on" : settings_.more_gpu_metrics_at_once;
    // A video with fewer frame pairs scored than its length holds has its
    // files' frames counted (frame_pairing.h); whole files read only when asked.
    request.read_whole_files =
        arguments_.frame_counts ? *arguments_.frame_counts == "on" : settings_.check_frame_counts;
    // A part scored is rated by its own bitrate (KI-31): the test video's packets, saved as the saved
    // scores are (bitrate's own saved packets read where saved ones are).
    request.saved_bitrate_folder = saved_.save ? saved_.folder : std::filesystem::path();
    request.read_saved_bitrate = saved_.read;
    if (arguments_.video_timeout) {
        request.video_timeout = static_cast<double>(*arguments_.video_timeout);
    }
    for (std::size_t index = 0; index < jobs_.size(); ++index) {
        request.jobs.push_back({std::move(jobs_[index]), save_target(*targets_[index], saved_in())});
    }
    request.saved = std::move(saved_runs_);
    request.environment = run_environment(tools_, request.jobs);
    jobs_timed_out_ = cli::run(session_, std::move(request), targets_, saved_targets_, *progress_, cancel_,
                               arguments_.video_timeout);  // (cli::run: the class's own run() hides it)
    cancelled_ = cancel_.cancelled();
    if (has_jobs_) {
        if (arguments_.video_timeout) {
            say_timed_out_videos(targets_, jobs_timed_out_, *arguments_.video_timeout);
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        progress_->message(std::string(cancelled_ ? "Cancelled" : "Finished") + " after " + format_hms(seconds));
    }
}

// Whether every comparison and video came out well, and whether an input could not be read; each video's notes
// of black bars that nearly matched and of frames out of step.
void CompareCommand::tally() {
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        every_ok_ = every_ok_ && comparison->error.empty();
        // (one whose --batch rows find only the reference is a failure: without
        // --batch, a wrong command)
        input_unread_ = input_unread_ || comparison->error_code == codes::reference_unreadable;
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            input_unread_ =
                input_unread_ || video.error_code == codes::no_match || video.error_code == codes::unreadable;
            if (const std::optional<std::string> note = near_miss_note(video)) {
                video.note(codes::near_miss_crop, *note);
            }
            if (video.result && video.result->frames_short && !video.result->frames_short->in_step()) {
                video.note(codes::frame_counts, frames_short_text(*video.result->frames_short));
            }
            every_ok_ = every_ok_ && video_status(video, false) == "ok";
        }
    }
}

// The results (the files' bitrate statistics first, where they are written), then the quality gates, the
// notification and the test streams recognised.
void CompareCommand::write_outputs(RunWatch& watch) {
    watch.run_ended();
    cancelled_ = cancelled_ || cancel_.cancelled();  // right after the run
    // The command line cannot pause: no paused time
    RunRecord record{UserInterface::command_line,
                     arguments_.command_line,
                     started_utc_,
                     utc_text(std::chrono::system_clock::now()),
                     std::chrono::duration<double>(Clock::now() - began_).count(),
                     0.0,
                     1,
                     this_machine(tools_.ffmpeg.path, format_version(tools_.ffmpeg.version), tools_.ffmpeg.build)};
    timed_out_ = watch.timed_out() || std::ranges::count(jobs_timed_out_, true) > 0;
    // The files' bitrate statistics, for the reports that write them: after the run's record, as the run's own
    // time is the scores'.
    // Ctrl+C, the input's end or --timeout stop it, the run left as it ended.
    if (!cancelled_ && arguments_.bitrate_stats.value_or("on") == "on" &&
        (arguments_.json_path || arguments_.score_summary || arguments_.run_dir)) {
        watch.reading_bitrate();
        read_bitrate_stats(comparisons_, tools_.ffprobe.path, saved_, *progress_, cancel_);
        watch.run_ended();
    }
    StillsFfmpeg stills_ffmpeg(tools_.ffmpeg);  // the FFmpeg this run used
    written_ =
        write_results(arguments_, comparisons_, cancelled_,
                      arguments_.timeout || arguments_.video_timeout ? std::optional(timed_out_) : std::nullopt, record,
                      profile_json(chosen_, scores_, options_from_settings(arguments_, gpu_from_settings_)), fields_,
                      stills_ffmpeg, *progress_);
    *stage_ = RunStage::results_given;
    // A video below a --require bar, or with a weak segment (--fail-on-segments): its checks are made as the
    // results are written.
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (comparison->planner) {
            for (const TestVideo& video : comparison->planner->videos) {
                gate_failed_ = gate_failed_ || !gate_passed(video.checks);
            }
        }
    }
    if (arguments_.notify) {
        notify_of_run(settings_, comparisons_, cancelled_, every_ok_, record.wall_seconds.value_or(0.0), *progress_);
    }
    if (session_.recognises_test_remuxes() && scores_.save && !cancelled_) {
        record_test_streams(comparisons_, saved_.folder, *progress_, cancel_);  // after the results: nothing waits
    }
}

// Before the command ends, which ends every process it started: a GPU process a Cancel asked to stop (isolated.h's
// ChildGpu) is given the time to close its GPU work, as one ended mid-close makes an NVIDIA GPU log an error: up to
// the grace it has to answer, and with --timeout at most until 2 s past it (RunWatch::latest_end). A second Ctrl+C
// still ends the command at once. The GPU processes still ending after that, which end with the command, are said.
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

int CompareCommand::exit_code(const RunWatch& watch) const {
    return cancelled_                                ? (watch.timed_out() ? exit_timeout : exit_cancelled)
           : timed_out_                              ? exit_timeout
           : input_unread_                           ? exit_input
           : !every_ok_ || !written_ || !list_saved_ ? exit_failed
           : gate_failed_                            ? exit_gate_failed
                                                     : exit_ok;
}

}  // namespace

int compare(const CompareArguments& given, const ChosenSettings& chosen, bool gpu_from_settings, Session& session) {
    return CompareCommand(given, chosen, gpu_from_settings, session).run();
}

}  // namespace vml::cli
