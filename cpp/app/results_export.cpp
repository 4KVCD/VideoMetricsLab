#include "results_export.h"

#include <QAction>
#include <QMenu>

#include <algorithm>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <tuple>

#include "dialogs.h"
#include "i18n.h"
#include "window_helpers.h"
#include "vml/app_log.h"
#include "vml/score_summary.h"
#include "vml/export_csv.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results_document.h"
#include "vml/results_summary.h"
#include "vml/temp_files.h"
#include "vml/weak_frames.h"

namespace vml::app {

namespace {

using Json = nlohmann::ordered_json;

const app_log::Logger logger("vml.results_export");

// The first run of `reference`, whose saved comparison its bitrate is read
// as (a saved one's as saved with it); none without one.
std::optional<BitrateQuery> reference_query(const std::optional<VideoInfo>& reference,
                                            const std::vector<ExportedRun>& runs) {
    if (!reference) {
        return std::nullopt;
    }
    const auto of_it = std::find_if(runs.begin(), runs.end(), [&reference](const ExportedRun& run) {
        return same_path(run.result->source, reference->path);
    });
    if (of_it == runs.end()) {
        return std::nullopt;
    }
    return BitrateQuery{reference->path, true, of_it->result.get(), of_it->saved_folder};
}

// The metrics any of `results` has scores of, in the app's order.
std::vector<std::string> scored_keys(const std::vector<const ComparisonResult*>& results) {
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (std::any_of(results.begin(), results.end(), [&key](const ComparisonResult* result) {
                return score_samples(result->metric_results, key).has_value();
            })) {
            keys.push_back(key);
        }
    }
    return keys;
}

// Every metric `result` has, summed up, by key.
MetricSummaries summaries_of(const ComparisonResult& result) {
    MetricSummaries summaries;
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (std::optional<Json> summary = metric_summary(result, key)) {
            summaries.emplace(key, std::move(*summary));
        }
    }
    return summaries;
}

// A run's entry, as the command line's --json writes a video's, with its
// metrics' `summaries`.
ResultsEntry entry_of(const ExportedRun& run, const MetricSummaries& summaries, const BitrateLookup& bitrate) {
    const ComparisonResult& result = *run.result;
    // Its metrics each have their score or failed (settled_for_export).
    ResultsEntry entry{result.distorted, result.source, run.label.toStdString(),
                       results_status(run.failures.empty(), true, !run.failures.empty(), false)};
    entry.info = &result.distorted_info;
    if (const std::optional<BitrateQuery> test = video_queries(result, run.variant_of, run.saved_folder).test;
        test && bitrate) {
        entry.bitrate = looked_up(bitrate, *test);
    }
    for (const auto& [key, why] : run.failures) {
        entry.failures.push_back({key, why.toStdString(), ""});
    }
    entry.result = &result;
    entry.from_saved_scores = run.from_saved_scores;
    entry.summaries = &summaries;
    entry.variant_of = run.variant_of;
    entry.cvvdp_display = run.cvvdp_display;
    // Every display CVVDP was scored on, the first (metrics.cvvdp's) too:
    // a display that is no preset by its parameters alone (name "").
    if (result.metric_results.sequence("cvvdp") != nullptr) {
        entry.displays.push_back({run.cvvdp_display, &result, run.from_saved_scores});
    }
    for (const ExportedDisplay& other : run.other_displays) {
        entry.displays.push_back({other.name, other.result.get(), other.from_saved_scores, true, other.facts.get()});
    }
    entry.facts = run.facts.get();
    return entry;
}

// The window's runs the exported videos came from, as one: the first's
// start, the last's end (none while one is still running), their times
// added up, and the latest finished one's machine (`machine` without one).
RunRecord runs_record(const std::vector<ExportedRun>& runs, const MachineFacts& machine) {
    std::set<const RunRecord*> records;
    for (const ExportedRun& run : runs) {
        if (run.record) {
            records.insert(run.record.get());
        }
    }
    RunRecord all;
    all.user_interface = UserInterface::window;
    all.runs = static_cast<int>(records.size());
    all.machine = machine;
    if (records.empty()) {
        return all;
    }
    const bool running = std::any_of(records.begin(), records.end(),
                                     [](const RunRecord* record) { return record->finished_utc.empty(); });
    double wall = 0.0;
    double paused = 0.0;
    std::string latest;  // the latest finished run's end
    for (const RunRecord* record : records) {
        // utc_text's times sort as text
        if (all.started_utc.empty() || record->started_utc < all.started_utc) {
            all.started_utc = record->started_utc;
        }
        if (!record->finished_utc.empty() && record->finished_utc > latest) {
            latest = record->finished_utc;
            all.machine = record->machine;
        }
        wall += record->wall_seconds.value_or(0.0);
        paused += record->paused_seconds.value_or(0.0);
    }
    if (!running) {
        all.finished_utc = latest;
        all.wall_seconds = wall;
        all.paused_seconds = paused;
    }
    return all;
}

bool listed(const std::vector<std::string>& list, std::string_view key) {
    return std::find(list.begin(), list.end(), key) != list.end();
}

// Whether a format export_files writes its reports in is ticked.
bool json_or_csv(const Settings& settings) {
    return listed(settings.export_formats, "json") || listed(settings.export_formats, "csv");
}

}  // namespace

std::optional<std::filesystem::path> bitrate_file(const ComparisonResult& result,
                                                  const std::optional<std::filesystem::path>& variant_of) {
    if (result.resample_target) {
        return std::nullopt;
    }
    return variant_of.value_or(result.distorted);
}

std::vector<std::filesystem::path> bitrate_files_of(
    const std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>>& results) {
    std::vector<std::filesystem::path> files;
    std::set<std::filesystem::path> listed;
    const auto add = [&files, &listed](const std::filesystem::path& file) {
        if (listed.insert(file).second) {
            files.push_back(file);
        }
    };
    for (const auto& [result, test_file] : results) {
        add(result->source);
        if (const std::optional<std::filesystem::path> test = bitrate_file(*result, test_file)) {
            add(*test);
        }
    }
    return files;
}

Json export_document(const std::optional<VideoInfo>& reference, const std::vector<ExportedRun>& runs,
                     const MachineFacts& machine, const BitrateLookup& bitrate) {
    std::vector<MetricSummaries> summaries;  // the entries point into it: made whole first
    summaries.reserve(runs.size());
    for (const ExportedRun& run : runs) {
        summaries.push_back(summaries_of(*run.result));
    }
    std::vector<ResultsEntry> entries;
    entries.reserve(runs.size());
    for (std::size_t i = 0; i < runs.size(); ++i) {
        entries.push_back(entry_of(runs[i], summaries[i], bitrate));
    }
    const RunRecord record = runs_record(runs, machine);
    // The reference's, as the first run of it knows it.
    std::optional<BitrateStats> reference_bitrate;
    if (const std::optional<BitrateQuery> query = reference_query(reference, runs); query && bitrate) {
        reference_bitrate = looked_up(bitrate, *query);
    }
    return results_document(reference ? &*reference : nullptr, entries, false, &record, reference_bitrate);
}

std::vector<BitrateQuery> document_lookups(const std::optional<VideoInfo>& reference,
                                           const std::vector<ExportedRun>& runs) {
    // entry_of's, then export_document's own.
    std::vector<BitrateQuery> queries;
    for (const ExportedRun& run : runs) {
        if (std::optional<BitrateQuery> test = video_queries(*run.result, run.variant_of, run.saved_folder).test) {
            queries.push_back(std::move(*test));
        }
    }
    if (std::optional<BitrateQuery> query = reference_query(reference, runs)) {
        queries.push_back(std::move(*query));
    }
    return queries;
}

PrepareDocument document_preparer(std::optional<VideoInfo> reference, std::vector<ExportedRun> runs,
                                  std::function<MachineFacts()> machine, BitrateLookup bitrate) {
    return [reference = std::move(reference), runs = std::move(runs), machine = std::move(machine),
            bitrate = std::move(bitrate)] {
        return MakeDocument([reference, runs, machine = machine(),
                             bitrate = frozen_bitrate(bitrate, document_lookups(reference, runs))] {
            return export_document(reference, runs, machine, bitrate);
        });
    };
}

std::optional<BitrateStats> looked_up(const BitrateLookup& bitrate, const BitrateQuery& query) {
    return bitrate(query.file, query.reference, *query.result, query.saved_folder);
}

VideoQueries video_queries(const ComparisonResult& result, const std::optional<std::filesystem::path>& test_file,
                           const std::optional<std::filesystem::path>& saved_folder) {
    VideoQueries queries{std::nullopt, {result.source, true, &result, saved_folder}};
    if (std::optional<std::filesystem::path> test = bitrate_file(result, test_file)) {
        queries.test = BitrateQuery{std::move(*test), false, &result, saved_folder};
    }
    return queries;
}

BitrateLookup frozen_bitrate(const BitrateLookup& live, const std::vector<BitrateQuery>& queries) {
    if (!live) {
        return {};
    }
    using Key = std::tuple<std::filesystem::path, bool, const ComparisonResult*, std::optional<std::filesystem::path>>;
    auto answers = std::make_shared<std::map<Key, std::optional<BitrateStats>>>();
    for (const BitrateQuery& query : queries) {
        answers->try_emplace(Key{query.file, query.reference, query.result, query.saved_folder},
                             looked_up(live, query));
    }
    return [answers](const std::filesystem::path& file, bool reference, const ComparisonResult& result,
                     const std::optional<std::filesystem::path>& saved_folder) -> std::optional<BitrateStats> {
        const auto found = answers->find(Key{file, reference, &result, saved_folder});
        if (found == answers->end()) {
            logger.error("The bitrate of " + platform::path_text(file) + " was not read for the export");
            return std::nullopt;
        }
        return found->second;
    };
}

QString export_contents(const std::vector<std::string>& items) {
    const auto has = [&items](std::string_view key) { return std::find(items.begin(), items.end(), key) != items.end(); };
    QStringList kinds;
    if (has("results")) {
        kinds << app::tr("results");
    }
    if (has("frames")) {
        kinds << app::tr("per-frame scores");
    }
    if (has("score_summary")) {
        kinds << app::tr("score summary");
    }
    if (has("graphs")) {
        kinds << app::tr("graphs");
    }
    if (has("worst_frames")) {
        kinds << app::tr("worst frames");
    }
    if (has("weak_segments")) {
        kinds << app::tr("weak segments");
    }
    if (kinds.size() <= 1) {
        return kinds.value(0);
    }
    const QString last = kinds.takeLast();
    return app::tr("{items} and {last}", {{"items", kinds.join(app::tr(", "))}, {"last", last}});
}

QString export_action_text(ExportScope scope, const std::vector<std::string>& items) {
    const QString contents = export_contents(items);
    if (contents.isEmpty()) {
        return app::tr("Export: nothing is ticked in Settings > Storage > Exports include");
    }
    switch (scope) {
    case ExportScope::this_video:
        return app::tr("Export this video's {contents}...", {{"contents", contents}});
    case ExportScope::all_videos:
        return app::tr("Export all videos' {contents}...", {{"contents", contents}});
    case ExportScope::selected_videos:
        return app::tr("Export the selected videos' {contents}...", {{"contents", contents}});
    }
    return contents;
}

QString export_item_title(const std::string& key) {
    if (key == "results") {
        return app::tr("Results");
    }
    if (key == "frames") {
        return app::tr("Per-frame scores");
    }
    if (key == "score_summary") {
        return app::tr("Score summary");
    }
    if (key == "graphs") {
        return app::tr("Graphs");
    }
    if (key == "worst_frames") {
        return app::tr("Worst frames");
    }
    if (key == "weak_segments") {
        return app::tr("Weak segments");
    }
    return QString::fromStdString(key);
}

QString nothing_scored_text() {
    return app::tr("No test video has been scored against the reference yet.");
}

std::optional<WeakCondition> report_starting_condition(const Settings& settings, const SegmentRules& rules,
                                                       const std::vector<const ComparisonResult*>& results) {
    return starting_condition_for(rules.conditions, scored_keys(results), settings.graph_metric);
}

QString starting_condition_text(const QString& name, const WeakCondition& condition) {
    return app::tr("{name}'s weak segments use {condition}, Worst Frames' default: the profile has no condition "
                   "on the metrics scored.",
                   {{"name", name}, {"condition", QString::fromStdString(condition.text())}});
}

QString one_reference_text() {
    return app::tr("Graphs and weak segments are exported for test videos of one reference: select results that share "
                   "it.");
}

bool settled_for_export(const std::vector<std::string>& requested, const std::vector<std::string>& kept,
                        const std::vector<std::string>& failed) {
    const auto in = [](const std::vector<std::string>& keys, const std::string& key) {
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    };
    bool any = false;
    for (const std::string& key : requested) {
        if (in(kept, key)) {
            any = true;
        } else if (!in(failed, key)) {
            return false;
        }
    }
    return any;
}

std::vector<std::filesystem::path> write_loose_export(const std::filesystem::path& folder,
                                                      const std::vector<BundleFile>& files) {
    std::vector<std::string> names;
    for (const BundleFile& file : files) {
        names.push_back(file.first);
    }
    // Looked at as it is written: the writes run one after another, so an
    // export written before this one is on disk by now.
    std::set<std::filesystem::path> reserved;
    const std::vector<std::filesystem::path> paths = unique_output_names(folder, names, reserved);
    for (std::size_t i = 0; i < files.size(); ++i) {
        write_file_whole(paths[i], files[i].second);
    }
    return paths;
}

std::vector<SummaryFile> score_summary_files(const std::vector<BundleVideo>& videos,
                                             const std::filesystem::path& reference, const QString& name) {
    const auto reference_of = [&reference](const BundleVideo& video) -> const std::filesystem::path& {
        return video.result->source.empty() ? reference : video.result->source;
    };
    // The references, in the videos' order, each with its videos.
    std::vector<std::pair<std::filesystem::path, std::vector<std::size_t>>> groups;
    for (std::size_t i = 0; i < videos.size(); ++i) {
        const std::filesystem::path& own = reference_of(videos[i]);
        const auto found = std::find_if(groups.begin(), groups.end(),
                                        [&own](const auto& group) { return same_path(group.first, own); });
        if (found != groups.end()) {
            found->second.push_back(i);
        } else {
            groups.push_back({own, {i}});
        }
    }
    const QString suffix = QStringLiteral(" - score summary");
    if (groups.size() <= 1) {
        std::vector<std::size_t> all(videos.size());
        std::iota(all.begin(), all.end(), std::size_t{0});
        return {{file_safe(name + suffix).toStdString(), std::move(all)}};
    }
    std::vector<SummaryFile> files;
    std::set<std::string> taken;
    for (auto& [path, places] : groups) {
        const QString base = text_of(path.stem());
        std::string stem = file_safe(base + suffix).toStdString();
        for (int number = 2; taken.contains(ascii_lower(stem)); ++number) {
            stem = file_safe(base + QStringLiteral(" (%1)").arg(number) + suffix).toStdString();
        }
        taken.insert(ascii_lower(stem));
        files.push_back({std::move(stem), std::move(places)});
    }
    return files;
}

std::vector<std::string> shared_stems(const QString& name, const std::vector<BundleVideo>& videos,
                                      const std::filesystem::path& reference) {
    std::vector<std::string> stems{file_safe(name + QStringLiteral(" - results")).toStdString(),
                                   file_safe(name + QStringLiteral(" - weak segments")).toStdString()};
    for (SummaryFile& file : score_summary_files(videos, reference, name)) {
        stems.push_back(std::move(file.stem));
    }
    return stems;
}

std::vector<BundleFile> in_video_folders(std::vector<BundleFile> files, const std::vector<QString>& names,
                                         const std::vector<std::string>& shared) {
    // A video's files are named file_safe(name + " - ..."), so they are found
    // by the start that makes, not by file_safe(name) + " - ": the two differ
    // for a name ending in a dot ("v2.") or a device's ("CON"). The folder is
    // file_safe(name), a name of its own.
    struct VideoFolder {
        std::string start;
        std::string folder;
    };
    std::vector<VideoFolder> folders;
    for (const QString& name : names) {
        folders.push_back({file_safe(name + QStringLiteral(" - ")).toStdString() + " ", file_safe(name).toStdString()});
    }
    std::sort(folders.begin(), folders.end(),
              [](const VideoFolder& a, const VideoFolder& b) { return a.start.size() > b.start.size(); });
    for (BundleFile& file : files) {
        if (std::any_of(shared.begin(), shared.end(),
                        [&file](const std::string& stem) { return file.first.starts_with(stem + "."); })) {
            continue;
        }
        for (const VideoFolder& video : folders) {
            if (file.first.starts_with(video.start)) {
                file.first = video.folder + "/" + file.first;
                break;
            }
        }
    }
    return files;
}

std::vector<BundleFile> made_files(std::vector<BundleFile> files, const std::vector<FrameFiles>& frames) {
    for (const FrameFiles& video : frames) {
        if (video.worst_dips > 0) {
            WorstFramesReports reports =
                worst_frames_reports(video.result->metric_results, video.worst_dips, video.json, video.csv);
            if (video.json) {
                files.at(video.json_at).second = python_json_dumps(reports.json) + "\n";
            }
            if (video.csv) {
                files.at(video.csv_at).second = std::move(reports.csv);
            }
            continue;
        }
        PerFrameTexts texts = per_frame_texts(*video.result, video.csv, video.json);
        if (video.json) {
            files.emplace_back(video.stem + ".json", std::move(texts.json));
        }
        if (video.csv) {
            files.emplace_back(video.stem + ".csv", std::move(texts.csv));
        }
    }
    return files;
}

std::vector<BundleFile> export_files(const Settings& settings, const std::vector<BundleVideo>& videos,
                                     const std::filesystem::path& reference, const std::function<Json()>& document,
                                     const SegmentRules& rules, bool several, const QString& name,
                                     std::vector<FrameFiles>& frames, std::optional<WeakCondition>& taken,
                                     const VideoBitrate& bitrate) {
    const std::vector<std::string> items = exported_items(settings);
    const auto wanted = [&items](std::string_view key) {
        return std::find(items.begin(), items.end(), key) != items.end();
    };
    // Results and weak segments in each format ticked.
    const std::vector<std::string>& formats = settings.export_formats;
    const bool json = std::find(formats.begin(), formats.end(), "json") != formats.end();
    const bool csv = std::find(formats.begin(), formats.end(), "csv") != formats.end();
    std::vector<BundleFile> files;
    frames.clear();
    taken.reset();
    if (wanted("results")) {
        const Json made = document();
        const std::string stem = file_safe(name + QStringLiteral(" - results")).toStdString();
        if (json) {
            files.push_back({stem + ".json", python_json_dumps(made) + "\n"});
        }
        if (csv) {
            files.push_back({stem + ".csv", results_csv(made)});
        }
    }
    if (wanted("score_summary") && (json || csv) && !videos.empty()) {
        // Every video's scores in one file of each format for each reference,
        // as the command line's --score-summary writes them: Saved Results
        // exports comparisons of different references together where nothing
        // needs one (no graphs, no weak segments), and the CSV names none.
        for (const SummaryFile& summary : score_summary_files(videos, reference, name)) {
            std::vector<ScoreSummaryEntry> entries;
            for (const std::size_t i : summary.videos) {
                const BundleVideo& video = videos[i];
                const std::filesystem::path& own = video.result->source.empty() ? reference : video.result->source;
                ScoreSummaryEntry& entry = entries.emplace_back(
                    ScoreSummaryEntry{video.label.toStdString(), video.path, own,
                                      score_summary(*video.result, settings.cvvdp_presets_json, video.saved)});
                if (bitrate) {
                    entry.test_bitrate = bitrate(i, false);
                    entry.reference_bitrate = bitrate(i, true);
                }
            }
            if (json) {
                files.push_back({summary.stem + ".json",
                                 python_json_dumps(score_summary_json(entries, settings.saved_details_columns)) +
                                     "\n"});
            }
            if (csv) {
                files.push_back({summary.stem + ".csv", score_summary_csv(entries, settings.saved_details_columns)});
            }
        }
    }
    if (wanted("frames") && (json || csv)) {
        // A file for each video, named as its graphs are.
        const std::vector<QString> names = bundle_names(videos);
        for (std::size_t i = 0; i < videos.size(); ++i) {
            frames.push_back(
                {videos[i].result, file_safe(names[i] + QStringLiteral(" - frames")).toStdString(), json, csv});
        }
    }
    if (wanted("worst_frames") && (json || csv)) {
        // Each video's, every metric's dips, as many as Worst Frames lists.
        const std::vector<QString> names = bundle_names(videos);
        const auto dips = static_cast<std::size_t>(std::max(settings.graph_worst_frames, 1));
        // Listed here, made as they are written (made_files): issue #140's
        // per-frame scores, for the same reason.
        for (std::size_t i = 0; i < videos.size(); ++i) {
            const std::string stem = file_safe(names[i] + QStringLiteral(" - worst frames")).toStdString();
            FrameFiles worst{videos[i].result, stem, json, csv, dips};
            if (json) {
                worst.json_at = files.size();
                files.push_back({stem + ".json", std::string()});
            }
            if (csv) {
                worst.csv_at = files.size();
                files.push_back({stem + ".csv", std::string()});
            }
            frames.push_back(std::move(worst));
        }
    }
    if (!wanted("weak_segments") || videos.empty() || !(json || csv)) {
        return files;
    }
    taken = export_files_condition(settings, videos, rules);
    if (rules.conditions.empty() && !taken) {
        return files;  // no metric scored: nothing to find segments by
    }
    if (several) {
        // One report of every video, as Export weak segments report saves it,
        // the starting condition for them all where taken (#221's review: the
        // several videos' report had none).
        std::vector<SegmentsReportVideo> report;
        for (const BundleVideo& video : videos) {
            report.push_back({video.label.toStdString(), platform::path_text(video.path),
                              platform::path_text(reference), video.result.get()});
        }
        SegmentRules used = rules;
        if (taken) {
            used.conditions = {*taken};
        }
        const std::string stem =
            (file_safe(name + QStringLiteral(" - weak segments")) + "." + qt_text(segments_file_suffix(used)))
                .toStdString();
        if (json) {
            files.push_back({stem + ".json", python_json_dumps(segments_report_json(report, used)) + "\n"});
        }
        if (csv) {
            files.push_back({stem + ".csv", segments_report_csv(report, used)});
        }
    } else {
        // By the conditions on the video's metrics, as the Weak segments
        // dialog and the command line take them; the rest (the profile's,
        // where the starting condition is taken) are said left out.
        const BundleVideo& video = videos.front();
        SegmentRules given = rules;
        if (taken) {
            given.conditions.push_back(*taken);
        }
        const VideoSegmentsFile file = video_segments_file(*video.result, given, json, csv);
        const std::string stem = suggested_file_name(video.label, "." + qt_text(file.suffix)).toStdString();
        if (json) {
            files.push_back({stem + ".json", file.json});
        }
        if (csv) {
            files.push_back({stem + ".csv", file.csv});
        }
    }
    return files;
}

bool export_files_report(const Settings& settings, const std::vector<BundleVideo>& videos) {
    const std::vector<std::string> items = exported_items(settings);
    return json_or_csv(settings) && (listed(items, "results") || (listed(items, "score_summary") && !videos.empty()));
}

std::optional<WeakCondition> export_files_condition(const Settings& settings, const std::vector<BundleVideo>& videos,
                                                    const SegmentRules& rules) {
    if (!listed(exported_items(settings), "weak_segments") || videos.empty() || !json_or_csv(settings)) {
        return std::nullopt;
    }
    // None of the profile's conditions on a metric any of them has (or none
    // at all): the starting condition, as the command line's --segments
    // saved takes it; the caller says so.
    std::vector<const ComparisonResult*> results;
    for (const BundleVideo& video : videos) {
        results.push_back(video.result.get());
    }
    return report_starting_condition(settings, rules, results);
}

}  // namespace vml::app
