#include "compare_parts.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <system_error>
#include <utility>

#include "batch_file.h"
#include "codes.h"
#include "common.h"
#include "file_names.h"
#include "notify.h"
#include "report.h"
#include "stills.h"
#include "weak_report.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/bd_rate_report.h"
#include "vml/bitrate_stats.h"
#include "vml/bitrate_store.h"
#include "vml/cancel.h"
#include "vml/comparison_list.h"
#include "vml/comparison_list_file.h"
#include "vml/ffprobe.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/settings.h"
#include "vml/time_format.h"
namespace vml::cli {

// Returns explicit single-file output options for collision checking
// (per-video directory outputs generate unique filenames on their own).
std::vector<OutputFile> output_files(const CompareArguments& arguments) {
    return {{"--json", arguments.json_path},
            {"--scores-csv", arguments.scores_csv},
            {"--segments-report", arguments.segments_report},
            {"--log-file", arguments.log_file},
            {"--save-list", arguments.save_list}};
}

// Returns non-video input files read by `compare` (--list, --batch, custom --model, settings).
std::vector<InputFile> files_read(const CompareArguments& arguments) {
    std::vector<InputFile> inputs;
    if (arguments.list) {
        inputs.emplace_back(python_path(*arguments.list), "the --list file");
    }
    if (arguments.batch) {
        inputs.emplace_back(python_path(*arguments.batch), "the --batch list");
    }
    if (vmaf_model_named(arguments.model) == nullptr) {
        inputs.emplace_back(python_path(arguments.model), "the --model file");
    }
    add_settings_input(inputs, arguments.profile);
    return inputs;
}

// Checks whether any output file collides with an input file, video, or another output.
std::optional<std::string> compare_outputs_refusal(const CompareArguments& arguments,
                                                    const Comparisons& comparisons) {
    std::vector<InputFile> inputs = files_read(arguments);
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        inputs.emplace_back(comparison->reference, "one of the videos");
        for (const std::filesystem::path& test : comparison->tests) {
            inputs.emplace_back(test, "one of the videos");
        }
    }
    return output_files_refusal(output_files(arguments), inputs);
}

// Intersects unused-argument notes across all comparisons that read at least one test video.
std::vector<std::string> unused_argument_notes(const Comparisons& comparisons) {
    std::optional<std::vector<std::string>> unused;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        const auto was_read = [](const TestVideo& video) { return video.info.has_value(); };
        if (!comparison->planner || std::ranges::none_of(comparison->planner->videos, was_read)) {
            continue;
        }
        std::vector<std::string> notes = comparison->planner->unused_argument_notes();
        if (!unused) {
            unused = std::move(notes);
        } else {
            std::erase_if(*unused, [&notes](const std::string& note) { return std::ranges::count(notes, note) == 0; });
        }
    }
    return unused.value_or(std::vector<std::string>{});
}

std::optional<std::string> not_in_scores_file(const std::string& video, const ComparisonResult& result) {
    const RateRefusal refusal = rate_refusal(result);
    if (refusal == RateRefusal::none) {
        return std::nullopt;
    }
    return video + ": not in the scores file: " + rate_refusal_reason(refusal);
}

std::optional<std::string> another_take_left_out(const TestVideo& video) {
    if (video.variant.empty()) {
        return std::nullopt;
    }
    return video.name() + ": not in the scores file: another take of " + platform::path_text(video.path.filename()) +
           ", one point per file";
}

namespace {

// Writes `--scores-csv` (sequence, kbps, per-metric scores, test, reference,
// and extra batch columns) for input to `bdrate`. Skips secondary variants and
// videos without valid bitrates (logging reasons). Returns false on write error.
bool write_scores_csv(const std::filesystem::path& file, const Comparisons& comparisons, Progress& progress) {
    RateTable table;
    std::vector<std::string> list_columns;  // Extra --batch columns in first-seen order.
    const auto is_scores_column = [](const std::string& column) {
        return column == "kbps" || find_metric(column) != nullptr;
    };
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (!comparison->planner) {
            continue;
        }
        for (const TestVideo& video : comparison->planner->videos) {
            if (!video.result) {
                continue;  // Error already shown in tables.
            }
            if (const std::optional<std::string> left_out = another_take_left_out(video)) {
                progress.problem(*left_out);
                continue;
            }
            if (const std::optional<std::string> left_out = not_in_scores_file(video.name(), *video.result)) {
                progress.problem(*left_out);
                continue;
            }
            std::optional<RateTable::Encode> encode = rate_encode(*video.result);  // Guaranteed present after check above.
            std::erase_if(encode->scores,
                          [&video](const auto& score) { return std::ranges::count(video.metrics, score.first) == 0; });
            encode->text["test"] = platform::path_text(video.path);
            encode->text["reference"] = encode->reference;
            if (const BatchRow* row = video.batch_row) {
                if (!row->sequence.empty()) {
                    encode->sequence = row->sequence;
                }
                for (const auto& [column, cell] : row->text) {
                    if (is_scores_column(column)) {
                        continue;  // Do not overwrite computed kbps/metric columns.
                    }
                    encode->text[column] = cell;
                    if (std::ranges::count(list_columns, column) == 0) {
                        list_columns.push_back(column);
                    }
                }
            }
            table.encodes.push_back(std::move(*encode));
        }
    }
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        const auto has_it = [&key](const RateTable::Encode& encode) { return encode.scores.contains(key); };
        if (std::ranges::any_of(table.encodes, has_it)) {
            table.metric_keys.push_back(key);
        }
    }
    table.columns = {"sequence", "kbps"};
    append(table.columns, table.metric_keys);
    append(table.columns, std::vector<std::string>{"test", "reference"});
    append(table.columns, list_columns);
    if (const std::optional<std::string> failure = write_bytes_file(file, rate_table_csv(table))) {
        print_error("The scores file could not be written: " + *failure);
        return false;
    }
    progress.message("Rates and scores for bdrate in " + platform::path_text(file));
    return true;
}

}  // namespace

// Expands `--name` for each video in `videos` (`{sequence}` defaults to the
// reference stem when not supplied by a `--batch` row).
void name_files(std::vector<TestVideo>& videos, const std::filesystem::path& reference, const std::string& name,
                NameFields fields) {
    fields.reference = platform::path_text(reference.stem());
    for (TestVideo& video : videos) {
        fields.test = platform::path_text(video.path.stem());
        const BatchRow* row = video.batch_row;
        fields.sequence = row != nullptr && !row->sequence.empty() ? row->sequence : *fields.reference;
        video.file_name = expand_names(name, fields);
    }
}

namespace {

// Exports all per-comparison files (run files, CSVs, segments, stills),
// evaluates quality gates, appends text tables, and returns the comparison JSON.
nlohmann::ordered_json comparison_results(const CompareArguments& arguments, const Settings& settings,
                                          Comparison& comparison, bool cancelled, const RunRecord& record,
                                          const NameFields& fields, StillsFfmpeg& stills_ffmpeg, std::string& tables,
                                          bool& written, const Reporter& reporter) {
    std::vector<TestVideo>& videos = comparison.planner->videos;
    const std::vector<Summaries> summaries = summarize(videos);
    const std::optional<nlohmann::ordered_json> difference =
        arguments.difference ? difference_metrics(videos, summaries) : std::nullopt;
    if (arguments.difference && !difference) {
        const auto missing = std::find_if(videos.begin(), videos.end(), [](const TestVideo& v) { return !v.result; });
        reporter.failed("No difference: " + (missing != videos.end() ? missing->name() : "a video") +
                         " has no result.");
    }
    if (arguments.name) {
        name_files(videos, comparison.reference, *arguments.name, fields);
    }
    if (arguments.run_dir) {
        written = write_run_files(videos, python_path(*arguments.run_dir), reporter) && written;
    }
    if (arguments.frames_json) {
        written = write_csvs(videos, python_path(*arguments.frames_json), reporter, true) && written;
    }
    if (arguments.score_summary) {
        written = write_score_summary(videos, comparison.reference, python_path(*arguments.score_summary), settings,
                                      reporter) &&
                  written;
    }
    if (arguments.csv) {
        const std::filesystem::path folder = python_path(*arguments.csv);
        written = write_csvs(videos, folder, reporter) && written;
        if (arguments.difference) {
            written = write_difference_csv(videos, folder, reporter) && written;
        }
    }
    const SegmentRules rules = segment_rules(arguments);
    if (!rules.conditions.empty() && arguments.segments_dir) {
        written = write_segment_files(videos, rules, python_path(*arguments.segments_dir), reporter) && written;
    }
    // Evaluate `--require` and `--fail-on-segments` quality gates for JSON and text output.
    if (!arguments.require.empty() || arguments.fail_on_segments) {
        const bool on_segments = arguments.fail_on_segments && !rules.conditions.empty();
        for (std::size_t v = 0; v < videos.size(); ++v) {
            TestVideo& video = videos[v];
            video.checks =
                gate_checks(gate_video(video), summaries[v], arguments.require, on_segments ? &rules : nullptr);
            if (!gate_passed(video.checks)) {
                std::string failing;
                for (const GateCheck& check : video.checks) {
                    if (check.passed && !*check.passed) {
                        failing += (failing.empty() ? "" : ", ") + check.rule;
                    }
                }
                reporter.message(video.name() + ": quality gate FAILED: " + failing);
            }
        }
    }
    if (arguments.stills) {
        written = write_stills(videos, stills_ffmpeg, arguments.stills_from.value_or(default_stills_from),
                               static_cast<std::size_t>(arguments.stills_count.value_or(default_still_count)), rules,
                               python_path(*arguments.stills), reporter) &&
                  written;
    }
    // Build JSON after CSV/stills exports so output paths are recorded on each video.
    nlohmann::ordered_json document =
        results_document(comparison.source, videos, summaries, cancelled, difference, &record);
    add_segments_json(document, videos, rules);
    if (arguments.log_file) {
        document["log_file"] = platform::path_text(python_path(*arguments.log_file));
    }
    tables += (tables.empty() ? "" : "\n") +
              output_tables(arguments, rules, comparison.source, videos, summaries, cancelled, difference);
    if (const std::string gates = gate_text(videos); !gates.empty()) {
        tables += "\n" + gates;
    }
    return document;
}

}  // namespace

// Emits all comparison outputs (tables or `--json -`, JSON file, `--scores-csv`,
// `--segments-report`). Wraps `--batch` runs in a `"batch"` array. Returns false on any write error.
bool write_results(const CompareArguments& arguments, const Settings& settings, const Comparisons& comparisons,
                   bool cancelled, const std::optional<bool>& timed_out, const RunRecord& record,
                   const nlohmann::ordered_json& profile, const NameFields& fields,
                   StillsFfmpeg& stills_ffmpeg, Progress& progress) {
    Reporter reporter{[&progress](const std::string& text) { progress.message(text); },
                            [&progress](const std::string& text) { progress.problem(text); }};
    for (const auto& output : output_files(arguments)) {
        reporter.destinations.push_back(output.second);
    }
    bool written = true;
    std::string tables;
    nlohmann::ordered_json batch = nlohmann::ordered_json::array();
    nlohmann::ordered_json document;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (!comparison->error.empty()) {
            const std::string reference = platform::path_text(comparison->reference);
            tables += (tables.empty() ? "" : "\n") + reference + ": not compared: " + comparison->error + "\n";
            batch.push_back(
                {{"reference", reference}, {"error", comparison->error}, {"error_code", comparison->error_code}});
            if (!arguments.batch) {
                document = error_document(reference, comparison->error, comparison->error_code, &record);
                document["profile"] = profile;
            }
            continue;
        }
        document = comparison_results(arguments, settings, *comparison, cancelled, record, fields, stills_ffmpeg,
                                      tables, written, reporter);
        document["profile"] = profile;
        if (timed_out) {
            document["timed_out"] = *timed_out;  // Present when --timeout or --video-timeout was set.
        }
        batch.push_back(document);
    }
    if (arguments.batch) {
        document = {{"batch", std::move(batch)}};
    }
    if (arguments.scores_csv) {
        written = write_scores_csv(python_path(*arguments.scores_csv), comparisons, progress) && written;
    }
    if (arguments.segments_report) {
        // Combine all test videos from all references into one segments report.
        std::vector<std::pair<const TestVideo*, std::filesystem::path>> videos;
        for (const std::unique_ptr<Comparison>& comparison : comparisons) {
            if (comparison->error.empty() && comparison->planner) {
                for (const TestVideo& video : comparison->planner->videos) {
                    videos.emplace_back(&video, comparison->reference);
                }
            }
        }
        written = write_segments_report(videos, segment_rules(arguments), python_path(*arguments.segments_report),
                                        "every test video", reporter) &&
                  written;
    }
    return give_results(arguments, document, tables, reporter) && written;
}

// Sends run-end notifications (`--notify`) configured in Settings > Notifications
// and logs delivery status on `progress`.
void notify_of_run(const Settings& settings, const Comparisons& comparisons, bool cancelled, bool every_ok,
                   double seconds, Progress& progress) {
    NotifiedRun run;
    run.outcome = run_outcome(cancelled, !every_ok);
    run.outcome_text = cancelled ? "Canceled" : every_ok ? "Finished" : "Finished with failures";
    run.seconds = seconds;
    run.app = std::string("VideoMetricsLab ") + VML_VERSION;
    const std::tm now = platform::local_time(std::time(nullptr));
    char finished[32];
    std::strftime(finished, sizeof finished, "%Y-%m-%d %H:%M", &now);
    run.finished_at = finished;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        run.reference += (run.reference.empty() ? "" : ", ") + platform::path_text(comparison->reference.filename());
        if (!comparison->planner) {
            continue;
        }
        for (const TestVideo& video : comparison->planner->videos) {
            if (!video.for_display_only) {
                run.videos.push_back(notified_video(video, cancelled, settings.metric_order));
            }
        }
    }
    for (const NotifyLine& line : notify_run_end(settings, run, utc_text(std::chrono::system_clock::now()))) {
        if (line.problem) {
            progress.problem(line.text);
        } else {
            progress.message(line.text);
        }
    }
}

// Expands template placeholders in `--json`, `--scores-csv`, `--segments-report`,
// and `--log-file`. Rejects `{sequence}` and rejects `{test}`/`{reference}` when
// comparing multiple videos.
std::optional<std::string> name_paths(CompareArguments& arguments, const Comparisons& comparisons,
                                      NameFields fields) {
    const bool one_video = comparisons.size() == 1 && comparisons.front()->tests.size() == 1;
    if (one_video) {
        fields.reference = platform::path_text(comparisons.front()->reference.stem());
        fields.test = platform::path_text(comparisons.front()->tests.front().stem());
    }
    const std::pair<std::optional<std::string>*, const char*> paths[] = {
        {&arguments.json_path, "--json"},
        {&arguments.scores_csv, "--scores-csv"},
        {&arguments.segments_report, "--segments-report"},
        {&arguments.log_file, "--log-file"}};
    for (const auto& [path, option] : paths) {
        if (!*path || **path == "-") {
            continue;
        }
        if (const std::optional<std::string> field = video_field_in(**path)) {
            if (*field == "{sequence}") {
                return std::string(option) + " " + **path + ": {sequence} names a test video's files (--name), not "
                                                            "the run's";
            }
            if (!one_video) {
                return std::string(option) + " " + **path + ": " + *field +
                       " is a test video's, and this run compares more than one";
            }
        }
        **path = expand_names(**path, fields);
    }
    return std::nullopt;
}

// Opens `--log-file` and writes the standard session header and command line.
// Prints error and returns false if the file cannot be opened.
bool start_log_file(const std::filesystem::path& file, const std::vector<std::string>& command_line,
                    Progress& progress) {
    if (!app_log::start_logging_to(file)) {
        print_error("--log-file: " + platform::path_text(file) + " could not be opened");
        return false;
    }
    progress.message("The log in " + platform::path_text(file));
    const app_log::Logger log("vml.cli");
    log.info("==== VideoMetricsLab-cli" + std::string(app_log::session_start));
    for (const std::string& line : app_log::environment_lines(VML_VERSION)) {
        log.info(line);
    }
    std::string words;
    for (const std::string& word : command_line) {
        const bool quoted = word.empty() || word.find(' ') != std::string::npos;
        words += (words.empty() ? "" : " ") + (quoted ? "\"" + word + "\"" : word);
    }
    log.info("Command line: " + words);
    return true;
}

// Writes `--save-list` with absolute paths before scoring starts so cancellation
// still leaves a reusable list. Prints error and returns false on failure.
bool save_list(const std::filesystem::path& file, const Comparison& comparison) {
    if (!comparison.planner) {
        print_error("--save-list: no list was written: " + comparison.error);
        return false;
    }
    ComparisonList list = comparison.planner->list;
    make_paths_absolute(list);
    try {
        write_comparison_list(file, list);
        return true;
    } catch (const ComparisonListError& error) {
        print_error("--save-list: " + platform::path_text(file) + " could not be written: " + error.what());
        return false;
    }
}

namespace {

// Heuristic check: returns true if the first non-whitespace byte (after optional
// UTF-8 BOM) is `{`. Used to avoid overwriting a video file with an error JSON
// when the input list could not be parsed.
bool looks_like_a_json_document(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::array<char, 4096> bytes{};
    file.read(bytes.data(), bytes.size());
    std::string_view text(bytes.data(), static_cast<std::size_t>(std::max<std::streamsize>(file.gcount(), 0)));
    if (text.starts_with("\xEF\xBB\xBF")) {
        text.remove_prefix(3);
    }
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    return first != std::string_view::npos && text[first] == '{';
}

}  // namespace

void write_error_json(const CompareArguments& given, const std::string& error, const std::string& code) {
    CompareArguments arguments = given;
    const NameFields fields = run_fields(platform::local_time(std::time(nullptr)));
    if (!arguments.json_path || name_paths(arguments, {}, fields)) {
        return;
    }
    // Guard against overwriting any input file (settings, batch/list, or video).
    // If `--json` points to an existing file and the batch/list could not be read
    // to enumerate videos, refuse to overwrite unless the file already looks like JSON.
    std::vector<InputFile> inputs = files_read(arguments);
    std::error_code missing;
    const bool there = *arguments.json_path != "-" &&
                       std::filesystem::status(python_path(*arguments.json_path), missing).type() !=
                           std::filesystem::file_type::not_found;
    std::optional<std::string> unchecked;  // Reason input videos could not be enumerated.
    if (there && (arguments.batch || arguments.list || arguments.reference)) {
        try {
            std::vector<BatchGroup> groups;
            for (const std::unique_ptr<Comparison>& comparison :
                 comparisons_asked(arguments, Settings::defaults(), groups)) {
                inputs.emplace_back(comparison->reference, "one of the videos");
                for (const std::filesystem::path& test : comparison->tests) {
                    inputs.emplace_back(test, "one of the videos");
                }
            }
        } catch (const std::exception&) {
            unchecked = arguments.list    ? "the --list file could not be read"
                        : arguments.batch ? "the --batch list could not be read"
                                          : "the videos could not be found";
        }
    }
    if (const std::optional<std::string> wrong = output_files_refusal({{"--json", arguments.json_path}}, inputs)) {
        print_error(*wrong + "; the error document was not written");
        return;
    }
    if (unchecked && !looks_like_a_json_document(python_path(*arguments.json_path))) {
        print_error("--json " + *arguments.json_path + ": the error document was not written: the file there is not "
                    "a JSON document, and " + *unchecked + " to make sure it is not one of the videos");
        return;
    }
    const std::optional<std::string> reference =
        arguments.batch || !arguments.reference
            ? std::nullopt
            : std::optional(platform::path_text(absolute_path(python_path(*arguments.reference))));
    const nlohmann::ordered_json document = error_document(reference, error, code);
    write_json_answer(*arguments.json_path, document);
}

// Populates `source_bitrate` and `distorted_bitrate` (bitrate_stats.h) on each
// scored video for JSON/summary/run-dir reports, deduplicating reads per file
// and reusing cached bitrate data. Skips raw YUV and resolution-test synthetic
// paths; Ctrl+C stops remaining reads cleanly.
void read_bitrate_stats(const std::vector<std::unique_ptr<Comparison>>& comparisons, const std::string& ffprobe,
                        const SavedScoresUse& saved, Progress& progress, const CancelToken& cancel) {
    struct Read {
        std::optional<BitrateStats> stats;
        std::string why;  // Failure message if unreadable.
    };
    std::map<std::filesystem::path, Read> read;
    const Read none;
    bool said = false;
    const auto stats_of = [&](const VideoInfo& info) -> const Read& {
        auto found = read.find(info.path);
        if (found != read.end()) {
            return found->second;
        }
        Read file;
        if (cancel.cancelled()) {
            return read.emplace(info.path, file).first->second;  // Cancelled; omit without recording a failure.
        }
        if (!said) {
            progress.message(
                "Reading the bitrate of each video for its statistics (--bitrate-stats off skips "
                "this; Ctrl+C stops it):");
            said = true;
        }
        const auto started = std::chrono::steady_clock::now();
        try {
            const StoredBitrate stored =
                saved_or_read_bitrate(ffprobe, info, saved.folder, saved.read, saved.save, cancel);
            file.stats = bitrate_stats(stored.data);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            progress.message("  " + platform::path_text(info.path.filename()) + ": " +
                             (stored.from_saved ? std::string("saved before") : format_fixed(seconds, 1) + " s"));
        } catch (const Cancelled&) {
            progress.message("  " + platform::path_text(info.path.filename()) + ": stopped");
        } catch (const std::exception& error) {
            file.why = error.what();
            progress.problem(platform::path_text(info.path.filename()) +
                             ": its bitrate could not be read: " + file.why);
        }
        return read.emplace(info.path, std::move(file)).first->second;
    };
    const auto take = [&](TestVideo& video, const VideoInfo& source) {
        if (!video.result) {
            return;
        }
        const Read& reference = is_raw_yuv(source.path) ? none : stats_of(source);
        video.result->source_bitrate = reference.stats;
        if (!reference.why.empty()) {
            video.note(codes::bitrate_unreadable, "The reference's bitrate could not be read: " + reference.why);
        }
        // Raw YUV and resolution tests have no encoded test stream; leave distorted_bitrate unset.
        if (video.resample_test || !video.info || is_raw_yuv(video.path)) {
            return;
        }
        VideoInfo test = *video.info;
        test.path = video.path;
        const Read& own = stats_of(test);
        video.result->distorted_bitrate = own.stats;
        if (!own.why.empty()) {
            video.note(codes::bitrate_unreadable, "Its bitrate could not be read: " + own.why);
        }
    };
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            take(video, comparison->source);
            for (TestVideo& other : video.other_displays) {
                take(other, comparison->source);
            }
        }
    }
}

// Records stream hashes (record_streams) after results are emitted when
// `--test-remuxes` is enabled, so remuxed copies reuse cached scores. Covers
// newly scored videos and legacy cache entries missing stream hashes (streams_wanted).
void record_test_streams(const std::vector<std::unique_ptr<Comparison>>& comparisons,
                         const std::filesystem::path& cache_folder, Progress& progress, const CancelToken& cancel) {
    std::vector<const TestVideo*> recorded;
    std::set<std::filesystem::path> paths;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (comparison->planner) {
            for (const TestVideo& video : comparison->planner->videos) {
                const bool calculated = video.save_scores && video.result && !video.from_cache;
                const bool found_without_one = video.result && video.from_cache &&
                                               streams_wanted(cache_folder, video.saved_path());
                if ((calculated || found_without_one) && paths.insert(video.saved_path()).second) {
                    recorded.push_back(&video);
                }
            }
        }
    }
    if (recorded.empty()) {
        return;
    }
    progress.message("Reading the stream of each test video calculated, or scored by an older version, and of its "
                     "reference, so that a remux of either keeps its saved scores (--test-remuxes off skips this; "
                     "Ctrl+C stops it):");
    for (const TestVideo* video : recorded) {
        if (cancel.cancelled()) {
            return;
        }
        const auto started = std::chrono::steady_clock::now();
        bool read = false;
        try {
            read = record_streams(cache_folder, video->saved_path(), cancel);
        } catch (const std::exception&) {
            // Best-effort metadata recording; scores are already saved.
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        progress.message("  " + platform::path_text(video->saved_path().filename()) + ": " +
                         (cancel.cancelled() ? std::string("stopped")
                          : read             ? format_fixed(seconds, 1) + " s"
                                             : std::string("recorded before")));
    }
}

}  // namespace vml::cli
