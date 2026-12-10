#include "exports.h"

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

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

// A value made once, by the first that asks for it, on its thread: a quick
// save's JSON and CSV files of one document or summary, made on the write
// queue's thread as the first of them is written.
template <typename T>
class MadeOnce {
public:
    explicit MadeOnce(std::function<T()> make) : make_(std::move(make)) {}
    const T& get() {
        std::call_once(made_, [this] {
            value_ = make_();
            make_ = nullptr;  // what it held (the results) let go
        });
        return *value_;
    }

private:
    std::once_flag made_;
    std::function<T()> make_;
    std::optional<T> value_;
};

// What makes the score summary's entries of `items` on any thread: with
// `bitrate`'s statistics and `settings`' CVVDP displays as they are now, on
// the window's thread.
std::function<std::vector<ScoreSummaryEntry>()> summary_maker(std::vector<ExportItem> items,
                                                              const Settings& settings,
                                                              const BitrateLookup& bitrate) {
    BitrateLookup frozen = frozen_bitrate(bitrate, summary_lookups(items));
    return [items = std::move(items), presets = settings.cvvdp_presets_json, frozen = std::move(frozen)] {
        return summary_entries(items, presets, frozen);
    };
}

// Each video's saved comparison, where any (Exports::plan's `saved_folders`).
std::optional<std::filesystem::path> saved_folder_of(const std::vector<std::optional<std::filesystem::path>>& folders,
                                                     std::size_t video) {
    return video < folders.size() ? folders[video] : std::nullopt;
}

// The bitrate statistics of `videos` by their place (VideoBitrate), as
// `bitrate` finds them.
VideoBitrate videos_bitrate(std::vector<BundleVideo> videos,
                            std::vector<std::optional<std::filesystem::path>> saved_folders, BitrateLookup bitrate) {
    return [videos = std::move(videos), saved_folders = std::move(saved_folders),
            bitrate = std::move(bitrate)](std::size_t index, bool is_reference) -> std::optional<BitrateStats> {
        if (!bitrate) {
            return std::nullopt;
        }
        const VideoQueries queries =
            video_queries(*videos[index].result, videos[index].path, saved_folder_of(saved_folders, index));
        if (is_reference) {
            return looked_up(bitrate, queries.reference);
        }
        return queries.test ? looked_up(bitrate, *queries.test) : std::nullopt;
    };
}

// The look-ups videos_bitrate makes.
std::vector<BitrateQuery> videos_lookups(const std::vector<BundleVideo>& videos,
                                         const std::vector<std::optional<std::filesystem::path>>& saved_folders) {
    std::vector<BitrateQuery> queries;
    for (std::size_t index = 0; index < videos.size(); ++index) {
        VideoQueries video =
            video_queries(*videos[index].result, videos[index].path, saved_folder_of(saved_folders, index));
        if (video.test) {
            queries.push_back(std::move(*video.test));
        }
        queries.push_back(std::move(video.reference));
    }
    return queries;
}

// The weak segments report's videos of `items` (which hold their results).
std::vector<SegmentsReportVideo> segments_videos(const std::vector<ExportItem>& items) {
    std::vector<SegmentsReportVideo> videos;
    for (const ExportItem& item : items) {
        videos.push_back({item.video.label.toStdString(), platform::path_text(item.video.result->distorted),
                          platform::path_text(item.video.result->source), item.video.result.get()});
    }
    return videos;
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

PrepareDocument saved_results_document(const std::vector<LoadedSavedResult>& results,
                                       std::function<MachineFacts()> machine, BitrateLookup bitrate) {
    std::vector<ExportedRun> runs;
    for (const LoadedSavedResult& saved : results) {
        ExportedRun& run = runs.emplace_back(ExportedRun{saved.result, saved.label});
        run.saved_folder = saved.folder;
    }
    const bool one = !results.empty() && one_reference(results);
    return document_preparer(one ? std::optional(results.front().result->source_info) : std::nullopt,
                             std::move(runs), std::move(machine), std::move(bitrate));
}

std::vector<std::filesystem::path> bitrate_files_of(const std::vector<ExportItem>& items) {
    std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>> results;
    for (const ExportItem& item : items) {
        results.emplace_back(item.video.result.get(), item.video.path);
    }
    return bitrate_files_of(results);
}

std::vector<ScoreSummaryEntry> summary_entries(const std::vector<ExportItem>& items, const std::string& presets_json,
                                               const BitrateLookup& bitrate) {
    std::vector<ScoreSummaryEntry> entries;
    for (const ExportItem& item : items) {
        const ComparisonResult& result = *item.video.result;
        ScoreSummaryEntry& entry =
            entries.emplace_back(ScoreSummaryEntry{item.video.label.toStdString(), item.video.path, item.reference,
                                                   score_summary(result, presets_json, item.saved)});
        if (bitrate) {
            // Its own file (a companion row's result names a stand-in).
            const VideoQueries queries = video_queries(result, item.video.path, item.saved_folder);
            if (queries.test) {
                entry.test_bitrate = looked_up(bitrate, *queries.test);
            }
            entry.reference_bitrate = looked_up(bitrate, queries.reference);
        }
    }
    return entries;
}

std::vector<BitrateQuery> summary_lookups(const std::vector<ExportItem>& items) {
    std::vector<BitrateQuery> queries;
    for (const ExportItem& item : items) {
        VideoQueries video = video_queries(*item.video.result, item.video.path, item.saved_folder);
        if (video.test) {
            queries.push_back(std::move(*video.test));
        }
        queries.push_back(std::move(video.reference));
    }
    return queries;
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
      queue_bundle_(std::move(parts.queue_bundle)),
      bitrate_(std::move(parts.bitrate)),
      when_read_(std::move(parts.when_read)) {}

void Exports::when_read(std::vector<std::filesystem::path> files, std::function<void()> then, bool quiet) {
    if (when_read_ && !files.empty()) {
        if (when_read_(std::move(files), std::move(then)) && !quiet) {
            indicator_.show_saving();  // until what `then` saves says how it went
        }
    } else {
        then();
    }
}

void Exports::report(const ExportOutcome& outcome, bool begun_before) {
    if (!outcome.error.isEmpty()) {
        logger.info("Export failed: " + (outcome.details.isEmpty() ? outcome.error : outcome.details).toStdString());
    }
    indicator_.show_outcome(outcome, begun_before);
}

void Exports::submit(const QString& description, std::function<QStringList()> write, bool quiet,
                     const QString& note, const QString& lacking, bool begun_before) {
    if (!quiet && begun_before) {
        indicator_.go_on_saving();
    } else if (!quiet) {
        indicator_.show_saving();
    }
    // Both said together, once the files are written.
    const QString said = note.isEmpty() || lacking.isEmpty() ? note + lacking
                                                             : note + QStringLiteral(" \u00B7 ") + lacking;
    auto written = std::make_shared<QStringList>();
    writes_.submit(
        description, [write = std::move(write), written] { *written = write(); },
        [this, written, description, quiet, said, lacking, begun_before](const QString& error) {
            if (error.isEmpty()) {
                if (!quiet) {
                    report({*written, {}, {}, said}, begun_before);
                } else if (!lacking.isEmpty()) {
                    indicator_.show_note(said, ExportIndicator::Note::kept);  // a run's: kept until clicked
                } else if (!said.isEmpty()) {
                    indicator_.show_note(said, ExportIndicator::Note::info);  // nothing failed: it fades
                }
                return;
            }
            report({{},
                    tr_message(error),
                    app::tr("Could not {description}: {error}",
                            {{"description", description}, {"error", tr_message(error)}})},
                   begun_before);
        });
}

QuickSaves Exports::quick_saves() {
    return {dialogs_.export_folder, [this] { return quick_formats(settings_); },
            [this, written = written_by(writes_)](std::function<ExportOutcome()> save, ExportReport done) {
                indicator_.show_saving();
                written(std::move(save), std::move(done));
            }};
}

void Exports::quick_save_results(PrepareDocument document, std::vector<std::filesystem::path> files,
                                 const QString& name) {
    // Named as Export results names it; JSON and CSV numbered alike. The
    // document and its text are made as they are written, off the window's
    // thread: a 2-hour film's frames, each video's; for many saved results,
    // seconds. It is prepared once its files' bitrate is read, for their
    // statistics.
    when_read(std::move(files), [this, document = std::move(document), name] {
        const auto shared = std::make_shared<MadeOnce<nlohmann::ordered_json>>(document());
        std::vector<QuickFile> quick;
        for (const std::string& format : quick_formats(settings_)) {
            const bool csv = format == "csv";
            quick.push_back({file_safe(name + QStringLiteral(" - results")) + (csv ? ".csv" : ".json"),
                             [shared, csv](const QString& path) {
                                 return write_export_file(path, results_bytes(shared->get(), csv));
                             }});
        }
        quick_save(std::move(quick));
    });
}

void Exports::quick_save(std::vector<QuickFile> files) {
    if (files.empty()) {
        indicator_.show_outcome({});  // nothing saved, as after a Cancel
        return;
    }
    quick_saves().save(dialogs_.export_folder(), std::move(files),
                       [this](const ExportOutcome& outcome) { report(outcome); });
}

void Exports::quick_save_score_summary(std::vector<ExportItem> items, const QString& name) {
    // As quick_save_results.
    std::vector<std::filesystem::path> files = bitrate_files_of(items);
    when_read(std::move(files), [this, items = std::move(items), name] {
        const auto shared =
            std::make_shared<MadeOnce<std::vector<ScoreSummaryEntry>>>(summary_maker(items, settings_, bitrate_));
        const std::vector<std::string> columns = settings_.saved_details_columns;
        std::vector<QuickFile> quick;
        for (const std::string& format : quick_formats(settings_)) {
            const bool csv = format == "csv";
            quick.push_back({file_safe(name + QStringLiteral(" - score summary")) + (csv ? ".csv" : ".json"),
                             [shared, columns, csv](const QString& path) {
                                 return write_export_file(path, summary_bytes(shared->get(), columns, csv));
                             }});
        }
        quick_save(std::move(quick));
    });
}

void Exports::save_run_files(const std::vector<ExportItem>& items) {
    if (items.empty()) {
        return;
    }
    const QString suffix = qt_text(result_suffix);
    // Where each goes.
    std::vector<std::pair<ExportItem, std::filesystem::path>> files;
    if (items.size() == 1) {
        const QString chosen =
            dialogs_.save_file(app::tr("Export run file"), items.front().video.label + suffix, run_file_filter());
        if (chosen.isEmpty()) {
            return;
        }
        files.emplace_back(items.front(), path_of(chosen));
    } else {
        const QString folder =
            dialogs_.choose_folder(app::tr("Choose folder to save runs into"), dialogs_.export_folder());
        if (folder.isEmpty()) {
            return;
        }
        std::set<std::filesystem::path> reserved;
        for (const ExportItem& item : items) {
            files.emplace_back(item, unique_output_path(path_of(folder), item.video.label.toStdString(),
                                                        suffix.toStdString(), reserved));
        }
    }
    when_read(bitrate_files_of(items), [this, files = std::move(files)] {
        // Each result copied now, while it is the window's, with its files'
        // bitrate statistics, which the run file keeps.
        std::vector<std::tuple<ComparisonResult, std::filesystem::path, std::string>> runs;
        for (const auto& [item, path] : files) {
            ComparisonResult result = *item.video.result;
            if (bitrate_) {
                result.source_bitrate = bitrate_(result.source, true, result, item.saved_folder);
                const std::optional<std::filesystem::path> test = bitrate_file(result, item.video.path);
                result.distorted_bitrate = test ? bitrate_(*test, false, result, item.saved_folder) : std::nullopt;
            }
            runs.emplace_back(std::move(result), path, item.video.label.toStdString());
        }
        // Saved off the window's thread (a long video's takes a while), the
        // indicator saying how it went.
        const QString name =
            runs.size() == 1 ? name_of(std::get<1>(runs.front())) : text_of(std::get<1>(runs.front()).parent_path());
        submit(app::tr("save {name}", {{"name", name}}), [runs = std::move(runs)] {
            QStringList written;
            for (const auto& [result, path, label] : runs) {
                save_run(result, path, label);
                written.append(text_of(path));
            }
            return written;
        });
    });
}

void Exports::save_text_file(const QString& title, const QString& suggested, const QString& filter,
                             std::function<MakeBytes()> prepare, const QString& note,
                             std::vector<std::filesystem::path> files) {
    const QString path = dialogs_.save_file(title, suggested, filter);
    if (path.isEmpty()) {
        return;
    }
    // Prepared once the files' bitrate is read; made and written on the
    // write queue's thread.
    when_read(std::move(files), [this, prepare = std::move(prepare), path, note] {
        submit(
            app::tr("export {name}", {{"name", name_of(path_of(path))}}),
            [bytes = prepare(), path, out = path_of(path)] {
                write_file_whole(out, bytes(path));
                return QStringList{text_of(out)};
            },
            false, note);
    });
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
                            const PrepareDocument& document, const SegmentRules& rules, bool several,
                            const QString& name, std::vector<std::optional<std::filesystem::path>> saved_folders) {
    Plan plan{std::move(videos), reference, {}, {}, ticked(exported_items(settings_), "graphs"), several, name};
    // An export of results or a score summary, which report the files'
    // bitrate, is prepared once that bitrate is read and made where it is
    // written, on the write queue's thread (`prepare`): for many saved
    // results its reports take seconds. Any other is made now.
    std::optional<WeakCondition> taken;
    if (export_files_report(settings_, plan.videos)) {
        std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>> results;
        for (const BundleVideo& video : plan.videos) {
            results.emplace_back(video.result.get(), video.path);
        }
        plan.bitrate_files = bitrate_files_of(results);
        plan.prepare = [this, videos = plan.videos, reference, document, rules, several, name, saved_folders] {
            // What the files take of the window, as it is now: Settings, the
            // files' bitrate statistics, the document's.
            VideoBitrate bitrate =
                videos_bitrate(videos, saved_folders, frozen_bitrate(bitrate_, videos_lookups(videos, saved_folders)));
            return MakeFiles([settings = settings_, videos, reference, document = document(), rules, several, name,
                              bitrate = std::move(bitrate)] {
                MadeFiles made;
                std::optional<WeakCondition> taken_then;  // said already, from export_files_condition
                made.first = export_files(settings, videos, reference, document, rules, several, name, made.second,
                                          taken_then, bitrate);
                return made;
            });
        };
        taken = export_files_condition(settings_, plan.videos, rules);
    } else {
        // No results document in it (export_files_report).
        plan.files =
            export_files(settings_, plan.videos, reference, [&document] { return document()(); }, rules, several,
                         name, plan.frames, taken, videos_bitrate(plan.videos, saved_folders, bitrate_));
    }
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
    if (plan.files.empty() && plan.frames.empty() && !plan.graphs && !plan.prepare) {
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
    const std::vector<std::string> shared = shared_stems(plan.name, plan.videos, plan.reference);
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
                           plan.note, std::move(plan.prepare)});
            return;
        }
        // After a run (`automatic`): said only where it fails, on the indicator. Once the files' bitrate is
        // read, for the results' statistics.
        when_ready(std::move(plan), automatic,
                   [this, out = destination, numbered, folders, shared, automatic](MakeFiles make,
                                                                                   const QString& note) {
                       submit(
                           app::tr("export {name}", {{"name", name_of(out)}}),
                           [make = std::move(make), out, numbered, folders, shared] {
                               const auto [files, frames] = make();
                               const std::filesystem::path written = numbered ? free_path(out) : out;
                               write_zip(written, in_video_folders(made_files(files, frames), folders, shared));
                               return QStringList{text_of(written)};
                           },
                           automatic, note);
                   });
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
                       false, std::move(plan.saved_bitrate), std::move(plan.frames), folders, shared, plan.note,
                       std::move(plan.prepare)});
        return;
    }
    const QString name = plan.name;
    when_ready(std::move(plan), automatic,
               [this, name, destination, folders, shared, automatic](MakeFiles make, const QString& note) {
                   submit(
                       app::tr("export {name}", {{"name", name}}),
                       [make = std::move(make), destination, folders, shared] {
                           const auto [files, frames] = make();
                           return write_loose(destination,
                                              in_video_folders(made_files(files, frames), folders, shared));
                       },
                       automatic, note);
               });
}

void Exports::when_ready(Plan plan, bool automatic, std::function<void(MakeFiles make, const QString& note)> write) {
    std::vector<std::filesystem::path> files = plan.bitrate_files;
    when_read(
        std::move(files),
        [plan = std::move(plan), write = std::move(write)]() mutable {
            // Prepared with the bitrate read by now.
            write(files_maker(plan.prepare, std::move(plan.files), std::move(plan.frames)), plan.note);
        },
        automatic);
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
            // The reading of the file the comparison was scored with (#134:
            // not of the file at its path now, another one).
            const SavedVideoIdentity recorded = saved_video_identity(folder, is_reference);
            return load_saved_bitrate(base, recorded.content_hash, file, recorded.files, true);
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
    case Export::run_file:
        save_run_files(set.items);
        return;
    case Export::results_json:
    case Export::results_csv: {
        const bool csv = kind == Export::results_csv;
        save_text_file(
            app::tr("Export results"), file_safe(name + QStringLiteral(" - results")) + (csv ? ".csv" : ".json"),
            csv ? app::tr("CSV file (*.csv)") : app::tr("JSON file (*.json)"),
            [document = set.document, csv] {
                return MakeBytes([make = document(), csv](const QString&) { return results_bytes(make(), csv); });
            },
            {}, bitrate_files_of(set.items));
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
        save_text_file(
            app::tr("Export score summary"),
            file_safe(name + QStringLiteral(" - score summary")) + (csv ? ".csv" : ".json"),
            csv ? app::tr("CSV file (*.csv)") : app::tr("JSON file (*.json)"),
            [this, items = set.items, csv] {
                return MakeBytes([entries = summary_maker(items, settings_, bitrate_),
                                  columns = settings_.saved_details_columns, csv](const QString&) {
                    return summary_bytes(entries(), columns, csv);
                });
            },
            {}, bitrate_files_of(set.items));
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
        std::vector<const ComparisonResult*> results;
        for (const ExportItem& item : set.items) {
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
                       app::tr("JSON file (*.json);;CSV file (*.csv)"),
                       [items = set.items, rules] {
                           return MakeBytes([items, rules](const QString& path) {
                               const std::vector<SegmentsReportVideo> videos = segments_videos(items);
                               return path.endsWith(QStringLiteral(".csv"), Qt::CaseInsensitive)
                                          ? segments_report_csv(videos, rules)
                                          : python_json_dumps(segments_report_json(videos, rules)) + "\n";
                           });
                       },
                       note);
        return;
    }
    }
}

}  // namespace vml::app
