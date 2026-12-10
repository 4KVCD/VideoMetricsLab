#include "saved.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

#include "common.h"
#include "compare.h"
#include "report.h"
#include "test_video.h"
#include "stills.h"
#include "weak_report.h"
#include "vml/isolated.h"
#include "vml/metric_cache.h"
#include "vml/saved_index.h"
#include "vml/saved_relocation.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/saved_audit.h"
#include "vml/segment_profiles.h"
#include "vml/speed_history.h"
#include "vml/settings.h"
#include "vml/text_table.h"
#include "vml/time_format.h"
#include "vml/vship.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

// How many of a video's weak segments the tables show (compare's too).
constexpr std::size_t shown_segments = 20;
// An ID's least prefix: show's (one of 16^6 is enough to tell a few
// thousand comparisons apart); delete's longer, so a typo deletes nothing.
constexpr std::size_t show_prefix = 6;
constexpr std::size_t delete_prefix = 12;

// The saved results' folder: the settings', else the default.

// A path as two are compared: whole, its separators the system's, in the
// case the system ignores.
std::string path_as_compared(std::filesystem::path path) {
    return platform::name_as_compared(platform::path_text(path.lexically_normal().make_preferred()));
}

bool is_hex(const std::string& text) {
    return !text.empty() &&
           std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isxdigit(c) != 0; });
}

// `keys` in the app's order of metrics.
std::vector<std::string> in_metric_order(const std::vector<std::string>& keys) {
    std::vector<std::string> ordered;
    for (const MetricDefinition& metric : metrics()) {
        if (std::find(keys.begin(), keys.end(), metric.key) != keys.end()) {
            ordered.emplace_back(metric.key);
        }
    }
    return ordered;
}

// A result read back (saved, or a run file) as a compared video, its scores
// all saved: what the reports take.
TestVideo video_of(ComparisonResult result) {
    TestVideo video;
    video.path = result.distorted;
    video.info = result.distorted_info;
    video.source = result.source_info;
    video.metrics = in_metric_order(result.metric_results.keys());
    video.save_scores = false;
    video.from_cache = true;
    video.result = std::move(result);
    return video;
}

// The videos of one reference, as compare groups them.
struct Group {
    VideoInfo source;
    std::vector<TestVideo> videos;
};

void add_to_groups(std::vector<Group>& groups, TestVideo video) {
    const std::string reference = path_as_compared(video.source.path);
    const auto found = std::find_if(groups.begin(), groups.end(), [&reference](const Group& group) {
        return path_as_compared(group.source.path) == reference;
    });
    if (found != groups.end()) {
        found->videos.push_back(std::move(video));
    } else {
        groups.push_back(Group{video.source, {}});
        groups.back().videos.push_back(std::move(video));
    }
}

// The reports of `groups`, as compare gives them for scores it found saved:
// the tables on standard output (or the JSON there for --json -), and the
// files asked for. `read_from` says where the scores came from, in the JSON.
// False when a file could not be written.
bool report_groups(SavedArguments arguments, const Settings& settings, std::vector<Group>& groups,
                   const std::string& read_from) {
    CompareArguments& output = arguments.output;
    output.score_summary_columns = settings.saved_details_columns;  // --score-summary' columns, as the window's
    output.cvvdp_presets_json = settings.cvvdp_presets_json;
    const auto message = [&output](const std::string& text) {
        if (!output.quiet) {
            print_error(text);
        }
    };
    const auto failed = [](const std::string& text) { print_error(text); };
    StillsFfmpeg stills_ffmpeg(settings);
    std::vector<std::string> asked;
    for (const Group& group : groups) {
        for (const TestVideo& video : group.videos) {
            for (const std::string& key : video.metrics) {
                if (std::find(asked.begin(), asked.end(), key) == asked.end()) {
                    asked.push_back(key);
                }
            }
        }
    }
    asked = in_metric_order(asked);
    if (output.segments_saved) {
        take_saved_segments_of_scores(output, settings, asked, message);
    }
    if (const std::optional<std::string> refused = segments_refusal(output.segments, asked)) {
        throw UsageError(*refused);
    }
    const SegmentRules rules = segment_rules(output);
    bool written = true;
    std::string tables;
    Json batch = Json::array();
    for (Group& group : groups) {
        std::vector<TestVideo>& videos = group.videos;
        const std::vector<Summaries> summaries = summarize(videos);
        if (output.run_dir) {
            written = write_run_files(videos, python_path(*output.run_dir), message, failed) && written;
        }
        if (output.csv) {
            written = write_csvs(videos, python_path(*output.csv), message, failed) && written;
        }
        if (output.frames_json) {
            written = write_csvs(videos, python_path(*output.frames_json), message, failed, true) && written;
        }
        if (output.score_summary) {
            written = write_score_summary(videos, group.source.path, python_path(*output.score_summary), output,
                                          message, failed) &&
                      written;
        }
        if (!rules.conditions.empty() && output.segments_dir) {
            written =
                write_segment_files(videos, rules, python_path(*output.segments_dir), message, failed) && written;
        }
        if (output.stills) {
            written = write_stills(videos, stills_ffmpeg, output.stills_from.value_or("worst"),
                                   static_cast<std::size_t>(output.stills_count.value_or(5)), rules,
                                   python_path(*output.stills), message, failed) &&
                      written;
        }
        Json document = results_document(group.source, videos, summaries, false);
        document["read_from"] = read_from;
        if (!rules.conditions.empty()) {
            add_segments_json(document, videos, rules);
        }
        batch.push_back(std::move(document));
        tables += (tables.empty() ? "" : "\n") + results_table(group.source, videos, summaries, false, std::nullopt);
        if (output.worst) {
            tables += "\n" + worst_text(videos, static_cast<std::size_t>(*output.worst));
        }
        if (!rules.conditions.empty()) {
            tables += "\n" + segments_text(videos, rules, shown_segments);
        }
    }
    if (output.segments_report) {
        std::vector<std::pair<const TestVideo*, std::filesystem::path>> all;
        for (const Group& group : groups) {
            for (const TestVideo& video : group.videos) {
                all.emplace_back(&video, group.source.path);
            }
        }
        const std::filesystem::path file = python_path(*output.segments_report);
        if (const std::optional<std::string> failure = write_segments_report(all, rules, file)) {
            failed("The weak segments report could not be written: " + *failure);
            written = false;
        } else {
            message("Weak segments of every video in " + platform::path_text(file));
        }
    }
    // One reference: its document; several: {"batch": [...]}, as compare --batch writes them.
    const Json document = batch.size() == 1 ? batch.front() : Json{{"batch", batch}};
    if (output.json_path && *output.json_path == "-") {
        return print_results(python_json_dumps(document) + "\n") && written;
    }
    written = print_results(tables + "\n") && written;
    if (output.json_path) {
        if (const std::optional<std::string> failure = write_json_file(python_path(*output.json_path), document)) {
            failed("The JSON file could not be written: " + *failure);
            return false;
        }
        message("Results as JSON in " + platform::path_text(python_path(*output.json_path)));
    }
    return written;
}

std::string metrics_text(const SavedComparison& comparison) {
    // A metric this build doesn't know (a score saved by a newer version
    // sharing the folder) by its key, as the Saved Results tab lists it.
    std::string text;
    for (const std::string& key : comparison.keys()) {
        const MetricDefinition* metric = find_metric(key);
        text += (text.empty() ? "" : ", ") + (metric != nullptr ? std::string(metric->short_label) : key);
    }
    return text;
}

}  // namespace

void take_saved_segments_of_scores(CompareArguments& output, const Settings& settings,
                                   const std::vector<std::string>& asked,
                                   const std::function<void(const std::string&)>& message) {
    std::optional<WeakCondition> fallback;
    std::vector<std::string> left_out;
    try {
        left_out = take_saved_segments(output, settings, asked, &fallback);
    } catch (const std::invalid_argument& error) {
        throw UsageError(error.what());  // as compare: the message, exit code 2
    }
    for (const std::string& condition : left_out) {
        message("note: --segments " + segments_source(output) + ": " + condition +
                " is left out: no video here has its metric");
    }
    if (fallback) {
        message(starting_condition_note(output, *fallback));
    }
}

std::string saved_id(const SavedComparison& comparison) { return platform::path_text(comparison.folder.filename()); }

std::vector<const SavedComparison*> saved_named(const std::vector<SavedComparison>& saved, const std::string& item,
                                                std::size_t min_prefix, bool ids_only) {
    std::vector<const SavedComparison*> found;
    const std::string lower = ascii_lower(item);
    if (is_hex(lower) && lower.size() >= min_prefix) {
        for (const SavedComparison& comparison : saved) {
            if (saved_id(comparison).starts_with(lower)) {
                found.push_back(&comparison);
            }
        }
        return found;
    }
    const std::string wanted_id =
        "at least " + std::to_string(min_prefix) + " of its hex digits, saved list gives them";
    if (ids_only) {
        throw UsageError(item + ": not a saved comparison's ID (" + wanted_id + ")");
    }
    const bool path = item.find_first_of("/\\.") != std::string::npos;
    if (!path) {
        throw UsageError(item + ": not a saved comparison's ID (" + wanted_id + ") nor a video's path");
    }
    std::error_code ignored;
    const std::filesystem::path whole = std::filesystem::absolute(python_path(item), ignored);
    const std::string wanted = path_as_compared(whole);
    for (const SavedComparison& comparison : saved) {
        if (path_as_compared(comparison.distorted) == wanted) {
            found.push_back(&comparison);
        }
    }
    return found;
}

namespace {

// The "videos" pick's question for this command, its Vship GPUs checked when first asked (a metric
// with two or more saved scores, one made on the GPU), as a compare checks them.
VideosWouldUse videos_would_use(const Settings& settings) {
    return VideosWouldUse(
        settings, [](VshipBuild build) { return detect_vship_device(build, gpu_probes_token()).first.has_value(); });
}

// A saved comparison with each metric's score the one Settings' rule picks, as the window's Saved Results
// has it (saved_scores_by_rule); each file read once, its first usable read passed to `used`.
std::optional<std::pair<ComparisonResult, std::string>> load_by_rule(
    const SavedComparison& comparison, const Settings& settings, VideosWouldUse& would_use,
    const std::function<void(const std::filesystem::path&)>& used = {}) {
    SavedScoreReads reads;
    const std::map<std::string, std::filesystem::path> chosen =
        saved_scores_by_rule(comparison, saved_score_rule(settings), reads, &would_use);
    const auto read = [&reads, &used](const std::filesystem::path& file) {
        std::optional<SavedScore> score = take_read(reads, file);
        if (score && !score->outdated && used) {
            used(file);
        }
        return score;
    };
    return load_saved_comparison(comparison, chosen, read);
}

// saved relocate FROM TO: each saved comparison with a file under FROM, the
// file at its path under TO checked, and those found the same rewritten
// (none with --dry-run). Exit 0; 1 where one could not be written; 4 where
// no saved comparison has a file under FROM.
int relocate(const SavedArguments& arguments, const std::vector<SavedComparison>& all) {
    // As absolute paths, as the plan takes them (a relative TO is of this folder).
    std::error_code ignored;
    const std::filesystem::path from = std::filesystem::absolute(python_path(arguments.items[0]), ignored);
    const std::filesystem::path to = arguments.items[1].empty()
                                         ? std::filesystem::path()
                                         : std::filesystem::absolute(python_path(arguments.items[1]), ignored);
    std::vector<PlannedRelocation> plan = plan_relocation(all, from, to);
    if (plan.empty()) {
        print_error("No saved comparison has a file in " + platform::path_text(from) + ".");
        return exit_input;
    }
    std::vector<RelocationResult> results(plan.size(), RelocationResult::not_verified);
    if (!arguments.dry_run) {
        results = relocate_saved(plan);
    }
    bool failed = false;
    std::string text;
    int count = 0;
    int verified = 0;
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const PlannedRelocation& planned = plan[i];
        const std::string id = planned.folder.filename().string();
        verified += planned.verified() ? 1 : 0;
        const bool rewritten = results[i] == RelocationResult::rewritten;
        count += rewritten ? 1 : 0;
        const bool unwritten = !arguments.dry_run && planned.verified() && !rewritten;
        failed = failed || unwritten;
        text += id.substr(0, 12) + "  " + planned.label +
                (unwritten                 ? "  (not rewritten: a file changed since it was read, or is in use)"
                 : !planned.verified()     ? "  (left as it is)"
                 : arguments.dry_run       ? "  (would be rewritten)"
                                           : "  (rewritten)") +
                "\n";
        for (const auto& [side, name] :
             {std::pair(&planned.reference, "reference"), std::pair(&planned.test, "test video")}) {
            if (side->moves) {
                text += std::string("    ") + name + ": " + platform::path_text(side->from) + " -> " +
                        platform::path_text(side->to) + " (" + relocation_check_text(side->check) + ")\n";
            }
        }
    }
    const long long planned_count = static_cast<long long>(plan.size());
    const std::string comparisons = planned_count == 1 ? " saved comparison" : " saved comparisons";
    text += arguments.dry_run
                ? with_thousands(verified) + " of " + with_thousands(planned_count) + comparisons +
                      " would be rewritten (--dry-run: none was).\n"
                : with_thousands(count) + " of " + with_thousands(planned_count) + comparisons + " rewritten.\n";
    if (verified < planned_count) {
        text += "Left as it is: a file at its new path that is not found, another file, one modified since it was "
                "scored (the same samples, another time), or one saved before its files were recorded.\n";
    }
    const bool written_since = std::any_of(plan.begin(), plan.end(), [](const PlannedRelocation& planned) {
        return planned.reference.check == RelocationCheck::written_since ||
               planned.test.check == RelocationCheck::written_since;
    });
    if (written_since) {
        // Its stream tells, where it was recorded: read by the app's Relocate
        // with the setting on, or recorded as that file by a compare.
        text += "A file written since can be checked by its stream: in the app's Saved Results > Relocate files... "
                "with \"Recognize scored test videos even after they're remuxed\" on, or with `vml-cli compare "
                "REFERENCE VIDEO --test-remuxes on` at its new path, which records it as the file scored; then run "
                "this again.\n";
    }
    // Nothing that could be rewritten is a relocation that failed at its job.
    failed = failed || (arguments.dry_run ? verified == 0 : count == 0);
    const Json json = saved_relocate_json(from, to, arguments.dry_run, plan, results);
    const std::optional<std::string>& json_path = arguments.output.json_path;
    if (json_path && *json_path == "-") {
        return print_results(python_json_dumps(json) + "\n") && !failed ? exit_ok : exit_failed;
    }
    bool ok = print_results(text);
    if (json_path) {
        if (const std::optional<std::string> failure = write_json_file(python_path(*json_path), json)) {
            print_error("The JSON file could not be written: " + *failure);
            ok = false;
        }
    }
    return ok && !failed ? exit_ok : exit_failed;
}

}  // namespace

ComparisonResult read_comparison(const std::string& item, const std::filesystem::path& folder,
                                 const Settings& settings) {
    const std::filesystem::path path = python_path(item);
    std::error_code ignored;
    if (std::filesystem::is_regular_file(path, ignored)) {
        return load_run(path).first;
    }
    if (!is_hex(ascii_lower(item)) || item.size() < show_prefix) {
        throw std::runtime_error("no such file, nor a saved comparison's ID (at least " +
                                 std::to_string(show_prefix) + " of its hex digits, saved list gives them)");
    }
    const std::vector<SavedComparison> all = list_saved_comparisons(folder);
    const std::vector<const SavedComparison*> found = saved_named(all, item, show_prefix);
    if (found.empty()) {
        throw std::runtime_error("no saved comparison has it (saved list gives them)");
    }
    if (found.size() > 1) {
        throw std::runtime_error("more than one saved comparison's ID begins with it; give more of it");
    }
    VideosWouldUse would_use = videos_would_use(settings);
    std::optional<std::pair<ComparisonResult, std::string>> loaded = load_by_rule(*found.front(), settings, would_use);
    if (!loaded) {
        throw std::runtime_error("its saved scores could not be read");
    }
    if (!settings.show_yuv_planes) {
        // As saved show reports them (a run file holds what was asked for, and keeps it all).
        drop_planes_of_scored_metrics(loaded->first.metric_results);
    }
    return std::move(loaded->first);
}

std::string saved_list_text(const std::vector<const SavedComparison*>& saved) {
    if (saved.empty()) {
        return "No saved comparisons.\n";
    }
    std::vector<std::vector<std::string>> rows{{"ID", "Saved (UTC)", "Test video", "Reference", "Size", "Metrics"}};
    for (const SavedComparison* comparison : saved) {
        rows.push_back({saved_id(*comparison).substr(0, 12), utc_text(comparison->saved), name_of(comparison->distorted),
                        name_of(comparison->source) + (comparison->reference_found ? "" : " (not found)"),
                        file_size_text(comparison->bytes), metrics_text(*comparison)});
    }
    std::vector<std::string> lines;
    add_table(lines, rows, true);
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text + with_thousands(static_cast<long long>(saved.size())) +
           (saved.size() == 1 ? " saved comparison\n" : " saved comparisons\n");
}

Json saved_relocate_json(const std::filesystem::path& from, const std::filesystem::path& to, bool dry_run,
                         const std::vector<PlannedRelocation>& plan, const std::vector<RelocationResult>& results) {
    Json list = Json::array();
    for (std::size_t i = 0; i < plan.size(); ++i) {
        const PlannedRelocation& planned = plan[i];
        Json item{{"id", planned.folder.filename().string()},
                  {"label", planned.label},
                  {"verified", planned.verified()},
                  {"rewritten", results[i] == RelocationResult::rewritten}};
        for (const auto& [side, key] : {std::pair(&planned.reference, "reference"), std::pair(&planned.test, "test")}) {
            if (!side->moves) {
                item[key] = nullptr;
                continue;
            }
            item[key] = Json{{"from", platform::path_text(side->from)},
                             {"to", platform::path_text(side->to)},
                             {"check", relocation_check_text(side->check)}};
        }
        list.push_back(std::move(item));
    }
    Json json = document_head(saved_relocate_format);
    json["from"] = platform::path_text(from);
    json["to"] = platform::path_text(to);
    json["dry_run"] = dry_run;
    json["comparisons"] = std::move(list);
    return json;
}

Json saved_list_json(const std::vector<const SavedComparison*>& saved) {
    Json list = Json::array();
    for (const SavedComparison* comparison : saved) {
        list.push_back(Json{{"id", saved_id(*comparison)},
                            {"test", platform::path_text(comparison->distorted)},
                            {"reference", platform::path_text(comparison->source)},
                            {"reference_found", comparison->reference_found},
                            {"saved_utc", utc_text(comparison->saved)},
                            {"bytes", comparison->bytes},
                            {"metrics", comparison->keys()}});
    }
    Json json = document_head(saved_list_format);
    json["comparisons"] = std::move(list);
    return json;
}

namespace {

std::string table_text(const std::vector<std::vector<std::string>>& rows) {
    std::vector<std::string> lines;
    add_table(lines, rows, true);
    std::string text;
    for (const std::string& line : lines) {
        text += line + "\n";
    }
    return text;
}

// saved audit: the reports of every saved comparison, as the window's Saved Results > Reports... gives them.
int audit(const SavedArguments& arguments, const Settings& settings, const std::vector<SavedComparison>& all) {
    const std::string chosen = arguments.report.value_or("both");
    const AuditReport report = chosen == "health" ? AuditReport::health
                               : chosen == "card" ? AuditReport::card
                                                  : AuditReport::both;
    const SpeedHistory speeds = load_speed_history(speed_history_file());
    VideosWouldUse would_use = videos_would_use(settings);
    AuditOptions options;
    options.wanted = arguments.output.metrics.value_or(default_metric_keys(settings));
    options.rule = saved_score_rule(settings);
    options.would_use = &would_use;
    options.segments = segment_profile_in_use(settings).rules;
    options.speeds = &speeds;
    // This PC's CPU and the GPU a run scores on (the settings' GPU, as compare's), which a speed was timed on or not.
    options.machine = this_machine({}, {});
    options.device_of = [&settings](const std::string& key) { return metric_device(settings, key); };
    // The comparisons --filter keeps, as the window audits the list its Filter shows.
    std::vector<SavedComparison> audited;
    const SavedFilter filter(arguments.filter.value_or(""));
    for (const SavedComparison& comparison : all) {
        if (filter.matches(comparison)) {
            audited.push_back(comparison);
        }
    }
    const SavedAudit found = audit_saved(audited, options);
    const CompareArguments& output = arguments.output;
    const AuditCounts counts = audit_counts(found);
    bool written = true;
    if (output.json_path && *output.json_path == "-") {
        written = print_results(python_json_dumps(saved_audit_json(found, report)) + "\n");
    } else {
        std::string text;
        if (report != AuditReport::card) {
            text += "Health Report\n" + table_text(health_table(found)) + "\n";
        }
        if (report != AuditReport::health) {
            text += "Report Card\n" + table_text(card_table(found)) + "\n";
        }
        text += with_thousands(counts.comparisons) +
                (counts.comparisons == 1 ? " saved result: " : " saved results: ") +
                std::to_string(counts.older_format) + " older format, " + std::to_string(counts.outdated) +
                " recalculated, " + std::to_string(counts.stale) + " stale, " + std::to_string(counts.lost) +
                " lost, " + std::to_string(counts.duplicates) + " duplicates, " + std::to_string(counts.partial) +
                " partial, " + std::to_string(counts.with_gaps) + " missing metrics\n" +
                "Times are estimates from this PC's past runs with its CPU and GPU as they are now; unknown: metrics "
                "not timed yet with them.\n";
        written = print_results(text);
        if (output.json_path) {
            const std::filesystem::path file = python_path(*output.json_path);
            if (const std::optional<std::string> failure = write_json_file(file, saved_audit_json(found, report))) {
                print_error("The JSON file could not be written: " + *failure);
                written = false;
            } else if (!output.quiet) {
                print_error("The reports as JSON in " + platform::path_text(file));
            }
        }
    }
    if (output.csv) {
        std::filesystem::path file = python_path(*output.csv);
        std::error_code ignored;
        if (ascii_lower(platform::path_text(file.extension())) != ".csv" ||
            std::filesystem::is_directory(file, ignored)) {
            file /= "saved-audit-" + chosen + ".csv";
        }
        if (const std::optional<std::string> failure = write_bytes_file(file, saved_audit_csv(found, report))) {
            print_error("The CSV file could not be written: " + *failure);
            written = false;
        } else if (!output.quiet) {
            print_error("The reports as CSV in " + platform::path_text(file));
        }
    }
    return written ? exit_ok : exit_failed;
}

}  // namespace

std::optional<std::string> output_names_an_item(const SavedArguments& arguments) {
    const CompareArguments& output = arguments.output;
    std::vector<OutputFile> outputs{{"--json", output.json_path}, {"--segments-report", output.segments_report}};
    if (arguments.action == "audit") {
        outputs.emplace_back("--csv", output.csv);  // a file there, else the folder of one
    }
    // Run files (report's patterns as it finds them), diff's runs, or saved show's IDs and videos' paths (a path
    // only matched against the saved comparisons, but the user's file).
    std::vector<InputFile> inputs;
    if (arguments.action == "report") {
        for (const std::filesystem::path& item : expand_videos(arguments.items, std::nullopt)) {
            inputs.emplace_back(item, "one of the run files");
        }
    } else if (arguments.action == "diff") {
        inputs.emplace_back(python_path(arguments.items.at(0)), "OLD");
        inputs.emplace_back(python_path(arguments.items.at(1)), "NEW");
    } else {
        for (const std::string& item : arguments.items) {
            inputs.emplace_back(python_path(item), "one of the items");
        }
    }
    add_settings_input(inputs, arguments.profile);
    return output_names_an_input(outputs, inputs);
}

namespace {

int saved_rebuild(const std::filesystem::path& folder) {
    const std::optional<int> read = saved_index::rebuild(folder);
    if (!read) {
        print_error("The index could not be made in " + platform::path_text(folder) +
                    "; the saved comparisons are read from their folders.");
        return exit_failed;
    }
    return print_results("Read " + with_thousands(*read) + (*read == 1 ? " saved comparison" : " saved comparisons") +
                         " into the index.\n")
               ? exit_ok
               : exit_failed;
}

// The saved comparisons --filter keeps (the Saved Results tab's filter), as text, or as JSON to standard output
// (--json -) or to a file as well.
int saved_list(const SavedArguments& arguments, const std::vector<SavedComparison>& all) {
    std::vector<const SavedComparison*> shown;
    const SavedFilter filter(arguments.filter.value_or(""));
    for (const SavedComparison& comparison : all) {
        if (filter.matches(comparison)) {
            shown.push_back(&comparison);
        }
    }
    const std::optional<std::string>& json = arguments.output.json_path;
    if (json && *json == "-") {
        return print_results(python_json_dumps(saved_list_json(shown)) + "\n") ? exit_ok : exit_failed;
    }
    if (!print_results(saved_list_text(shown))) {
        return exit_failed;
    }
    if (json) {
        if (const std::optional<std::string> failure = write_json_file(python_path(*json), saved_list_json(shown))) {
            print_error("The JSON file could not be written: " + *failure);
            return exit_failed;
        }
    }
    return exit_ok;
}

// The comparisons saved delete or saved show names: each item's, each once, in the order named.
struct NamedComparisons {
    std::vector<const SavedComparison*> found;
    bool missing = false;  // an item named none (said)
};

NamedComparisons named_comparisons(const SavedArguments& arguments, const std::vector<SavedComparison>& all,
                                   bool deleting) {
    NamedComparisons named;
    for (const std::string& item : arguments.items) {
        const std::vector<const SavedComparison*> found =
            saved_named(all, item, deleting ? delete_prefix : show_prefix, deleting);
        if (found.empty()) {
            print_error(item + ": no saved comparison has it (saved list gives them)");
            named.missing = true;
        }
        if (deleting && found.size() > 1) {
            throw UsageError(item + ": more than one saved comparison's ID begins with it; give more of it");
        }
        for (const SavedComparison* comparison : found) {
            if (std::find(named.found.begin(), named.found.end(), comparison) == named.found.end()) {
                named.found.push_back(comparison);
            }
        }
    }
    return named;
}

int saved_delete(const std::filesystem::path& folder, const NamedComparisons& named) {
    std::vector<SavedComparison> chosen;
    for (const SavedComparison* comparison : named.found) {
        chosen.push_back(*comparison);
    }
    const std::vector<bool> gone = delete_saved_comparisons(folder, chosen);
    bool ok = true;
    for (std::size_t i = 0; i < named.found.size(); ++i) {
        const SavedComparison* comparison = named.found[i];
        if (gone[i]) {
            print_results("Deleted " + saved_id(*comparison).substr(0, 12) + ": " + name_of(comparison->distorted) +
                          " against " + name_of(comparison->source) + "\n");
        } else {
            print_error(saved_id(*comparison).substr(0, 12) + ": could not be deleted (a file in use?)");
            ok = false;
        }
    }
    return named.missing ? exit_input : ok ? exit_ok : exit_failed;
}

// A saved comparison's scores as the run that saved them would report them, by the settings' rule; nothing where
// they cannot be read.
std::optional<TestVideo> saved_video(const SavedComparison& comparison, const Settings& settings,
                                     VideosWouldUse& would_use, const std::filesystem::path& folder,
                                     SavedBitrateStats& bitrates) {
    // Which file each metric's score came from (the first usable, the
    // rule's pick first, as load_saved_comparison takes them): its time
    // is the score details' "saved".
    std::map<std::string, std::chrono::system_clock::time_point> times;
    const auto used = [&comparison, &times](const std::filesystem::path& file) {
        for (const SavedScoreFile& saved : comparison.scores) {
            if (saved.file == file) {
                times.try_emplace(saved.key, saved.saved);  // the first usable is the one used
            }
        }
    };
    std::optional<std::pair<ComparisonResult, std::string>> loaded =
        load_by_rule(comparison, settings, would_use, used);
    if (!loaded) {
        return std::nullopt;
    }
    if (!settings.show_yuv_planes) {
        // Saved with their metrics (with_planes); reported where the window shows them. Planes asked
        // for by name, saved alone, stay.
        drop_planes_of_scored_metrics(loaded->first.metric_results);
    }
    // The files' bitrate statistics as their bitrate was saved with the scores: the files are not read.
    loaded->first.source_bitrate = saved_bitrate_stats(folder, comparison.folder, true, &bitrates);
    // A resolution test's test video is the reference scaled: no file of its own.
    if (!loaded->first.resample_target) {
        loaded->first.distorted_bitrate = saved_bitrate_stats(folder, comparison.folder, false, &bitrates);
    }
    TestVideo video = video_of(std::move(loaded->first));
    video.saved_times = std::move(times);
    return video;
}

int saved_show(const SavedArguments& arguments, const Settings& settings, const std::filesystem::path& folder,
               const NamedComparisons& named) {
    bool ok = true;
    std::vector<Group> groups;
    VideosWouldUse would_use = videos_would_use(settings);
    SavedBitrateStats bitrates;  // each file's loaded once
    for (const SavedComparison* comparison : named.found) {
        std::optional<TestVideo> video = saved_video(*comparison, settings, would_use, folder, bitrates);
        if (!video) {
            print_error(saved_id(*comparison).substr(0, 12) + ": its saved scores could not be read");
            ok = false;
            continue;
        }
        add_to_groups(groups, std::move(*video));
    }
    if (!groups.empty()) {
        ok = report_groups(arguments, settings, groups, "saved results") && ok;
    }
    return named.missing ? exit_input : ok ? exit_ok : exit_failed;
}

}  // namespace

int saved(const SavedArguments& arguments, const Settings& settings) {
    if (const std::optional<std::string> wrong = output_names_an_item(arguments)) {
        print_error(*wrong);
        return exit_usage;
    }
    // The settings' folder, or --cache-dir's (compare's own)
    const std::filesystem::path folder = saved_scores_use(arguments.profile, settings).folder;
    if (arguments.action == "rebuild") {
        return saved_rebuild(folder);
    }
    const std::vector<SavedComparison> all = list_saved_comparisons(folder);
    if (arguments.action == "relocate") {
        return relocate(arguments, all);
    }
    if (arguments.action == "audit") {
        return audit(arguments, settings, all);
    }
    if (arguments.action == "list") {
        return saved_list(arguments, all);
    }
    const bool deleting = arguments.action == "delete";
    const NamedComparisons named = named_comparisons(arguments, all, deleting);
    return deleting ? saved_delete(folder, named) : saved_show(arguments, settings, folder, named);
}

int report(const SavedArguments& arguments, const Settings& settings) {
    if (const std::optional<std::string> wrong = output_names_an_item(arguments)) {
        print_error(*wrong);
        return exit_usage;
    }
    std::vector<Group> groups;
    bool unread = false;
    // Patterns (runs\*.metrics.json) as compare finds its test videos.
    for (const std::filesystem::path& path : expand_videos(arguments.items, std::nullopt)) {
        if (const std::optional<std::string> nothing = found_nothing(path)) {
            print_error(platform::path_text(path) + ": " + *nothing);
            unread = true;
            continue;
        }
        try {
            auto [result, label] = load_run(path);
            add_to_groups(groups, video_of(std::move(result)));
        } catch (const std::exception& error) {
            print_error(platform::path_text(path) + ": not read: " + error.what());
            unread = true;
        }
    }
    const bool written = groups.empty() || report_groups(arguments, settings, groups, "run files");
    return unread ? exit_input : written ? exit_ok : exit_failed;
}

}  // namespace vml::cli
