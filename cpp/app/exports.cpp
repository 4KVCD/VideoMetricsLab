#include "exports.h"

#include <algorithm>
#include <memory>
#include <set>
#include <tuple>

#include "dialogs.h"
#include "file_writes.h"
#include "i18n.h"
#include "vml/app_log.h"
#include "vml/bitrate_store.h"
#include "vml/export_csv.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/settings.h"
#include "vml/temp_files.h"
#include "vml/zip_archive.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.graph_export");

bool ticked(const std::vector<std::string>& items, const char* item) {
    return std::find(items.begin(), items.end(), item) != items.end();
}

}  // namespace

ExportOutcome refused_export(const QString& why) { return {{}, why, why}; }

bool one_reference(const std::vector<LoadedSavedResult>& results) {
    return std::all_of(results.begin(), results.end(), [&results](const LoadedSavedResult& saved) {
        return same_path(saved.result->source, results.front().result->source);
    });
}

std::vector<ExportItem> saved_export_items(const std::vector<LoadedSavedResult>& results) {
    std::vector<ExportItem> items;
    for (const LoadedSavedResult& saved : results) {
        items.push_back(
            {{saved.result, saved.label, saved.result->distorted}, saved.result->source, saved.saved, saved.folder});
    }
    return items;
}

nlohmann::ordered_json saved_results_document(const std::vector<LoadedSavedResult>& results,
                                              const MachineFacts& machine) {
    std::vector<ExportedRun> runs;
    for (const LoadedSavedResult& saved : results) {
        runs.push_back({saved.result, saved.label});
    }
    const bool one = !results.empty() && one_reference(results);
    return export_document(one ? std::optional(results.front().result->source_info) : std::nullopt, runs, machine);
}

std::vector<ScoreSummaryEntry> summary_entries(const std::vector<ExportItem>& items, const std::string& presets_json) {
    std::vector<ScoreSummaryEntry> entries;
    for (const ExportItem& item : items) {
        entries.push_back({item.video.label.toStdString(), item.video.path, item.reference,
                           score_summary(*item.video.result, presets_json, item.saved)});
    }
    return entries;
}

QString run_file_filter() { return app::tr("Run files (*{suffix})", {{"suffix", qt_text(result_suffix)}}); }

bool needs_one_reference(const Settings& settings) {
    const std::vector<std::string> items = exported_items(settings);
    return ticked(items, "graphs") || ticked(items, "weak_segments");
}

std::string results_bytes(const nlohmann::ordered_json& document, bool csv) {
    return csv ? results_csv(document) : python_json_dumps(document) + "\n";
}

std::string summary_bytes(const std::vector<ScoreSummaryEntry>& entries, const std::vector<std::string>& columns,
                          bool csv) {
    return csv ? score_summary_csv(entries, columns) : python_json_dumps(score_summary_json(entries, columns)) + "\n";
}

Exports::Exports(Parts parts)
    : settings_(parts.settings),
      dialogs_(parts.dialogs),
      writes_(parts.writes),
      indicator_(parts.indicator),
      queue_bundle_(std::move(parts.queue_bundle)) {}

void Exports::report(const ExportOutcome& outcome) {
    if (!outcome.error.isEmpty()) {
        logger.info("Export failed: " + (outcome.details.isEmpty() ? outcome.error : outcome.details).toStdString());
    }
    indicator_.show_outcome(outcome);
}

void Exports::submit(const QString& description, std::function<QStringList()> write, bool quiet,
                     const QString& note) {
    if (!quiet) {
        indicator_.show_saving();
    }
    auto written = std::make_shared<QStringList>();
    writes_.submit(
        description, [write = std::move(write), written] { *written = write(); },
        [this, written, description, quiet, note](const QString& error) {
            if (error.isEmpty()) {
                if (!quiet) {
                    report({*written, {}, {}, note});
                } else if (!note.isEmpty()) {
                    indicator_.show_note(note, ExportIndicator::Note::info);  // nothing failed: it fades
                }
                return;
            }
            report({{},
                    tr_message(error),
                    app::tr("Could not {description}: {error}",
                            {{"description", description}, {"error", tr_message(error)}})});
        });
}

QuickSaves Exports::quick_saves() {
    return {dialogs_.export_folder, [this] { return quick_formats(settings_); },
            [this, written = written_by(writes_)](std::function<ExportOutcome()> save, ExportReport done) {
                indicator_.show_saving();
                written(std::move(save), std::move(done));
            }};
}

void Exports::quick_save_results(nlohmann::ordered_json document, const QString& name) {
    // Named as Export results names it; JSON and CSV numbered alike. Their
    // text is made as they are written, off the window's thread: a 2-hour
    // film's frames, each video's.
    const auto shared = std::make_shared<const nlohmann::ordered_json>(std::move(document));
    std::vector<QuickFile> files;
    for (const std::string& format : quick_formats(settings_)) {
        const bool csv = format == "csv";
        files.push_back(
            {file_safe(name + QStringLiteral(" - results")) + (csv ? ".csv" : ".json"),
             [shared, csv](const QString& path) { return write_export_file(path, results_bytes(*shared, csv)); }});
    }
    quick_saves().save(dialogs_.export_folder(), std::move(files),
                       [this](const ExportOutcome& outcome) { report(outcome); });
}

void Exports::quick_save_score_summary(std::vector<ScoreSummaryEntry> entries, const QString& name) {
    // As quick_save_results.
    const auto shared = std::make_shared<const std::vector<ScoreSummaryEntry>>(std::move(entries));
    const std::vector<std::string> columns = settings_.saved_details_columns;
    std::vector<QuickFile> files;
    for (const std::string& format : quick_formats(settings_)) {
        const bool csv = format == "csv";
        files.push_back({file_safe(name + QStringLiteral(" - score summary")) + (csv ? ".csv" : ".json"),
                         [shared, columns, csv](const QString& path) {
                             return write_export_file(path, summary_bytes(*shared, columns, csv));
                         }});
    }
    quick_saves().save(dialogs_.export_folder(), std::move(files),
                       [this](const ExportOutcome& outcome) { report(outcome); });
}

void Exports::save_run_files(const std::vector<std::pair<const ComparisonResult*, QString>>& runs) {
    if (runs.empty()) {
        return;
    }
    const QString suffix = qt_text(result_suffix);
    // Each result copied now, while it is the window's, with where it goes.
    std::vector<std::tuple<ComparisonResult, std::filesystem::path, std::string>> files;
    if (runs.size() == 1) {
        const QString chosen =
            dialogs_.save_file(app::tr("Export run file"), runs.front().second + suffix, run_file_filter());
        if (chosen.isEmpty()) {
            return;
        }
        files.emplace_back(*runs.front().first, path_of(chosen), runs.front().second.toStdString());
    } else {
        const QString folder =
            dialogs_.choose_folder(app::tr("Choose folder to save runs into"), dialogs_.export_folder());
        if (folder.isEmpty()) {
            return;
        }
        std::set<std::filesystem::path> reserved;
        for (const auto& [result, label] : runs) {
            files.emplace_back(*result,
                               unique_output_path(path_of(folder), label.toStdString(), suffix.toStdString(), reserved),
                               label.toStdString());
        }
    }
    // Saved off the window's thread (a long video's takes a while), the
    // indicator saying how it went.
    const QString name =
        files.size() == 1 ? name_of(std::get<1>(files.front())) : text_of(std::get<1>(files.front()).parent_path());
    submit(app::tr("save {name}", {{"name", name}}), [files = std::move(files)] {
        QStringList written;
        for (const auto& [result, path, label] : files) {
            save_run(result, path, label);
            written.append(text_of(path));
        }
        return written;
    });
}

void Exports::save_text_file(const QString& title, const QString& suggested, const QString& filter,
                             const std::function<std::string(const QString& path)>& bytes, const QString& note) {
    const QString path = dialogs_.save_file(title, suggested, filter);
    if (path.isEmpty()) {
        return;
    }
    // Made now, while the results are the window's; written on the worker.
    submit(
        app::tr("export {name}", {{"name", name_of(path_of(path))}}),
        [bytes = bytes(path), out = path_of(path)] {
            write_file_whole(out, bytes);
            return QStringList{text_of(out)};
        },
        false, note);
}

void Exports::save_per_frame_files(
    const std::vector<std::pair<std::shared_ptr<const ComparisonResult>, QString>>& results, bool json) {
    // A file per comparison, as the per-frame scores exports write it.
    const QString folder = dialogs_.choose_folder(app::tr("Export per-frame scores to"),
                                                  dialogs_.export_folder ? dialogs_.export_folder() : QString());
    if (folder.isEmpty()) {
        return;
    }
    std::set<std::filesystem::path> reserved;
    std::vector<std::pair<std::shared_ptr<const ComparisonResult>, std::filesystem::path>> files;
    for (const auto& [result, label] : results) {
        files.emplace_back(result, unique_output_path(path_of(folder), output_stem(label.toStdString()),
                                                      json ? ".json" : ".csv", reserved));
    }
    submit(app::tr("export {name}", {{"name", folder}}), [files = std::move(files), json] {
        QStringList written;
        for (const auto& [result, out] : files) {
            if (json) {
                export_per_frame_json(*result, out);
            } else {
                export_csv(*result, out);
            }
            written.append(text_of(out));
        }
        return written;
    });
}

Exports::Plan Exports::plan(std::vector<BundleVideo> videos, const std::filesystem::path& reference,
                            const std::function<nlohmann::ordered_json()>& document, const SegmentRules& rules,
                            bool several, const QString& name) {
    Plan plan{std::move(videos), reference, {}, {}, ticked(exported_items(settings_), "graphs"), several, name};
    std::optional<WeakCondition> taken;
    plan.files = export_files(settings_, plan.videos, reference, document, rules, several, name, plan.frames, taken);
    if (taken) {
        logger.info("Weak segments of " + name.toStdString() + " by " + taken->text() +
                    ": the profile has no condition on the metrics scored");
        plan.note = starting_condition_text(name, *taken);
    }
    if (plan.videos.empty()) {
        plan.graphs = false;  // a run's results without a scored video of the reference
    }
    return plan;
}

void Exports::save(Plan plan, const std::optional<std::filesystem::path>& folder, bool automatic) {
    if (plan.files.empty() && plan.frames.empty() && !plan.graphs) {
        // The user's own export is refused; after a run, nothing is said.
        if (!automatic) {
            report(
                refused_export(app::tr("Nothing that Settings > Storage > Exports include ticks could be exported.")));
        }
        return;
    }
    // The folders the videos' files go in (in_video_folders): their names,
    // with several videos; none for one.
    const std::vector<QString> folders =
        plan.several && plan.videos.size() > 1 ? bundle_names(plan.videos) : std::vector<QString>{};
    const std::vector<std::string> shared = shared_stems(plan.name);
    if (settings_.export_zip) {
        const QString file_name = file_safe(plan.name + QStringLiteral(" - VideoMetricsLab")) + ".zip";
        std::filesystem::path destination;
        if (folder) {
            destination = *folder / path_of(file_name);
        } else {
            const QString path = dialogs_.save_file(app::tr("Export"), file_name, app::tr("Zip archive (*.zip)"));
            if (path.isEmpty()) {
                return;
            }
            destination = path_of(path);
        }
        // The file the user named is replaced, as they were asked; one
        // written into a folder replaces none (the after-run export's is
        // named after the video's file, which another video's may share).
        const bool numbered = folder.has_value();
        if (plan.graphs) {
            queue_bundle_({plan.videos, plan.reference, destination, std::move(plan.files), plan.several, automatic,
                           false, numbered, std::move(plan.saved_bitrate), std::move(plan.frames), folders, shared,
                           plan.note});
            return;
        }
        // After a run (`automatic`): said only where it fails, on the indicator.
        submit(
            app::tr("export {name}", {{"name", name_of(destination)}}),
            [files = std::move(plan.files), frames = std::move(plan.frames), out = destination, numbered, folders,
             shared] {
                const std::filesystem::path written = numbered ? free_path(out) : out;
                write_zip(written, in_video_folders(made_files(files, frames), folders, shared));
                return QStringList{text_of(written)};
            },
            automatic, plan.note);
        return;
    }
    std::filesystem::path destination;
    if (folder) {
        destination = *folder;
    } else {
        const QString chosen =
            dialogs_.choose_folder(app::tr("Export to"), dialogs_.export_folder ? dialogs_.export_folder() : QString());
        if (chosen.isEmpty()) {
            return;
        }
        destination = path_of(chosen);
    }
    // Written at once with the graphs, if any, so that where a name is taken
    // they are all numbered alike (write_loose_export).
    if (plan.graphs) {
        queue_bundle_({plan.videos, plan.reference, destination, std::move(plan.files), plan.several, automatic, true,
                       false, std::move(plan.saved_bitrate), std::move(plan.frames), folders, shared, plan.note});
        return;
    }
    submit(
        app::tr("export {name}", {{"name", plan.name}}),
        [files = std::move(plan.files), frames = std::move(plan.frames), destination, folders, shared] {
            return write_loose(destination, in_video_folders(made_files(files, frames), folders, shared));
        },
        automatic, plan.note);
}

SavedBitrates Exports::saved_bitrates(std::vector<BundleVideo>& videos,
                                      const std::vector<std::filesystem::path>& folders,
                                      const std::filesystem::path& reference) const {
    // The file at a path is read by the Bitrate tab, which knows files by
    // their path, only where it is the one the scores were saved for. Issue
    // #134: a newer encode under the same name had its bitrate drawn beside
    // the older one's scores.
    return vml::app::saved_bitrates(
        videos, folders, reference, saved_file_at,
        [base = cache_folder_of(settings_)](const std::filesystem::path& folder, bool is_reference,
                                            const std::filesystem::path& file) {
            return load_saved_bitrate(base, saved_content_hash(folder, is_reference), file);
        });
}

void Exports::export_as(SavedResultsPanel::Export kind, const ExportSet& set) {
    using Export = SavedResultsPanel::Export;
    if (set.items.empty()) {
        return;
    }
    const ExportItem& first = set.items.front();
    const QString name = set.items.size() == 1 ? first.video.label : text_of(first.reference.stem());
    switch (kind) {
    case Export::contents:
        return;  // the window's own choice (export_rows, export_saved_contents)
    case Export::run_file: {
        std::vector<std::pair<const ComparisonResult*, QString>> runs;
        for (const ExportItem& item : set.items) {
            runs.emplace_back(item.video.result.get(), item.video.label);
        }
        save_run_files(runs);
        return;
    }
    case Export::results_json:
    case Export::results_csv: {
        const bool csv = kind == Export::results_csv;
        const nlohmann::ordered_json document = set.document();
        save_text_file(app::tr("Export results"),
                       file_safe(name + QStringLiteral(" - results")) + (csv ? ".csv" : ".json"),
                       csv ? app::tr("CSV file (*.csv)") : app::tr("JSON file (*.json)"),
                       [&document, csv](const QString&) { return results_bytes(document, csv); });
        return;
    }
    case Export::frames_json:
    case Export::frames_csv: {
        std::vector<std::pair<std::shared_ptr<const ComparisonResult>, QString>> results;
        for (const ExportItem& item : set.items) {
            results.emplace_back(item.video.result, item.video.label);
        }
        save_per_frame_files(results, kind == Export::frames_json);
        return;
    }
    case Export::score_summary_json:
    case Export::score_summary_csv: {
        // With the columns Settings > Saved Results ticks.
        const bool csv = kind == Export::score_summary_csv;
        const std::vector<ScoreSummaryEntry> entries = summary_entries(set.items, settings_.cvvdp_presets_json);
        save_text_file(app::tr("Export score summary"),
                       file_safe(name + QStringLiteral(" - score summary")) + (csv ? ".csv" : ".json"),
                       csv ? app::tr("CSV file (*.csv)") : app::tr("JSON file (*.json)"),
                       [this, &entries, csv](const QString&) {
                           return summary_bytes(entries, settings_.saved_details_columns, csv);
                       });
        return;
    }
    case Export::graphs: {
        // Each video's graph of every metric, all of them together, and their
        // bitrate with the reference's, as one .zip file.
        const bool one = std::all_of(set.items.begin(), set.items.end(), [&first](const ExportItem& item) {
            return same_path(item.video.result->source, first.video.result->source);
        });
        if (!one) {
            report(refused_export(one_reference_text()));
            return;
        }
        std::vector<BundleVideo> videos;
        std::vector<std::filesystem::path> folders;
        for (const ExportItem& item : set.items) {
            videos.push_back(item.video);
            if (item.saved_folder) {
                folders.push_back(*item.saved_folder);
            }
        }
        const QString path =
            dialogs_.save_file(app::tr("Export graphs"), file_safe(name + QStringLiteral(" - graphs")) + ".zip",
                               app::tr("Zip archive (*.zip)"));
        if (path.isEmpty()) {
            return;
        }
        // Saved comparisons' files drawn as their bitrate was saved; the
        // Videos table's as the Bitrate tab reads them.
        SavedBitrates saved = folders.empty() ? SavedBitrates{} : saved_bitrates(videos, folders, first.reference);
        queue_bundle_({videos, first.reference, path_of(path), {}, true, false, false, false, std::move(saved)});
        return;
    }
    case Export::segments: {
        // By the starting condition where none of the rules' is on a metric
        // scored (or they have none), as the exports and the command line's
        // --segments saved take it, said with the file.
        std::vector<SegmentsReportVideo> report_videos;
        std::vector<const ComparisonResult*> results;
        for (const ExportItem& item : set.items) {
            report_videos.push_back({item.video.label.toStdString(), platform::path_text(item.video.result->distorted),
                                     platform::path_text(item.video.result->source), item.video.result.get()});
            results.push_back(item.video.result.get());
        }
        SegmentRules rules = set.rules;
        QString note;
        if (const std::optional<WeakCondition> taken = report_starting_condition(settings_, rules, results)) {
            rules.conditions = {*taken};
            note = starting_condition_text(name, *taken);
        }
        if (rules.conditions.empty()) {
            report(refused_export(nothing_scored_text()));  // no metric scored: nothing to find segments by
            return;
        }
        save_text_file(app::tr("Export weak segments report"),
                       file_safe(text_of(first.reference.stem()) + QStringLiteral(" - weak segments")) + "." +
                           qt_text(segments_file_suffix(rules)) + ".json",
                       app::tr("JSON file (*.json);;CSV file (*.csv)"), [&report_videos, &rules](const QString& path) {
                           return path.endsWith(QStringLiteral(".csv"), Qt::CaseInsensitive)
                                      ? segments_report_csv(report_videos, rules)
                                      : python_json_dumps(segments_report_json(report_videos, rules)) + "\n";
                       },
                       note);
        return;
    }
    }
}

}  // namespace vml::app
