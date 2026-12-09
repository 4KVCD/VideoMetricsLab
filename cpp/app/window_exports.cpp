// The window's exports (window_exports.h).
#include "window_exports.h"

#include <QItemSelectionModel>
#include <QMenu>
#include <QPushButton>
#include <QTabWidget>

#include <map>
#include <set>
#include <utility>

#include "bitrate_panel.h"
#include "dialogs.h"
#include "exports.h"
#include "graph_panel.h"
#include "i18n.h"
#include "main_window.h"
#include "table_widgets.h"
#include "vml/cvvdp.h"
#include "vml/results_summary.h"
#include "vml/platform/system.h"
#include "vml/segment_profiles.h"
#include "window_helpers.h"

namespace vml::app {

WindowExports::WindowExports(Window window) : window_(std::move(window)) {}

void WindowExports::open_panel() {
    if (export_panel_ == nullptr) {
        export_panel_ = new ExportPanel(window_.settings, *this, &window_.window);
    }
    export_panel_->open_under(&window_.export_button);
}

std::vector<int> WindowExports::graph_selection_rows() const {
    std::vector<int> rows;
    for (const std::string& identity : window_.graph.selected_identities()) {
        if (const std::optional<int> row = row_of_graph(identity)) {
            rows.push_back(*row);
        }
    }
    return rows;
}

std::optional<BundleVideo> WindowExports::exportable_video(const RowData& row_data) const {
    // A finished run of the reference's, whatever its ticked metrics: what it
    // has is exported, as Save selected results did.
    const std::shared_ptr<CompletedRun>& run = row_data.completed_run;
    if (!window_.rows.reference() || !run || run->partial || row_data.cvvdp_display_of ||
        !same_path(run->result.source, window_.rows.reference()->path)) {
        return std::nullopt;
    }
    return BundleVideo{std::shared_ptr<const ComparisonResult>(run, &run->result), run->label,
                       row_data.media_path.value_or(row_data.path)};
}

std::optional<BundleVideo> WindowExports::scored_video(const RowData& row_data) const {
    // An exportable video whose every ticked metric scored, or failed on the
    // run (settled_for_export).
    std::optional<BundleVideo> video = exportable_video(row_data);
    if (!video) {
        return std::nullopt;
    }
    std::vector<std::string> failed;
    for (const auto& [key, why] : row_data.metric_failures) {
        failed.push_back(key);
    }
    if (!window_.settled(row_data, failed)) {
        return std::nullopt;
    }
    return video;
}

std::optional<int> WindowExports::row_of_graph(const std::string& identity) const {
    for (std::size_t row = 0; row < window_.rows.size(); ++row) {
        const RowData& row_data = *window_.rows[row];
        if (row_data.completed_run && row_data.completed_run->graph_identity == identity &&
            scored_video(row_data)) {
            return static_cast<int>(row);
        }
    }
    return std::nullopt;
}

std::vector<BundleVideo> WindowExports::scored_videos() const {
    std::vector<BundleVideo> videos;
    for (const std::shared_ptr<RowData>& row_data : window_.rows) {
        if (std::optional<BundleVideo> video = scored_video(*row_data)) {
            videos.push_back(std::move(*video));
        }
    }
    return videos;
}

std::vector<ExportedRun> WindowExports::runs_of(const std::vector<int>& rows) const {
    std::set<const ComparisonResult*> chosen;
    for (const int row : rows) {
        if (const std::shared_ptr<CompletedRun>& run = window_.rows[static_cast<std::size_t>(row)]->completed_run) {
            chosen.insert(&run->result);
        }
    }
    std::vector<ExportedRun> runs;
    for (ExportedRun& run : exported_runs()) {
        if (chosen.contains(run.result.get())) {
            runs.push_back(std::move(run));
        }
    }
    return runs;
}

PrepareDocument WindowExports::runs_document(std::vector<ExportedRun> runs) const {
    return document_preparer(window_.rows.reference(), std::move(runs), [this] { return window_.machine(); },
                             bitrate_lookup());
}

PrepareDocument WindowExports::saved_document(const std::vector<LoadedSavedResult>& results) const {
    return saved_results_document(results, [this] { return window_.machine(); }, bitrate_lookup());
}

std::optional<BitrateStats> WindowExports::bitrate_stats_of(
    const std::filesystem::path& file, bool reference, const ComparisonResult& result,
    const std::optional<std::filesystem::path>& saved_folder) const {
    const std::optional<BitrateStats>& recorded = reference ? result.source_bitrate : result.distorted_bitrate;
    if (saved_folder) {
        // As saved with the comparison: the file there now may be another, a new encode under its name (#134).
        if (std::optional<BitrateStats> saved = saved_bitrate_stats(cache_folder_of(window_.settings), *saved_folder,
                                                                    reference, &saved_bitrate_stats_)) {
            return saved;
        }
        if (!saved_file_at(*saved_folder, reference, file)) {
            return recorded;
        }
    }
    if (const std::shared_ptr<const BitrateData> read = window_.bitrate.data_of(file)) {
        return bitrate_stats(*read);
    }
    return recorded;  // a run file's, as read when it was saved
}

BitrateLookup WindowExports::bitrate_lookup() const {
    return [this](const std::filesystem::path& file, bool reference, const ComparisonResult& result,
                  const std::optional<std::filesystem::path>& saved_folder) {
        return bitrate_stats_of(file, reference, result, saved_folder);
    };
}

bool WindowExports::rows_selected() const { return window_.table.selectionModel()->hasSelection(); }

std::vector<int> WindowExports::export_menu_rows() const {
    std::set<int> selected;
    for (const QModelIndex& index : window_.table.selectionModel()->selectedIndexes()) {
        selected.insert(index.row());
    }
    std::vector<int> rows;
    for (std::size_t row = 0; row < window_.rows.size(); ++row) {
        const bool chosen = selected.empty() || selected.contains(static_cast<int>(row));
        if (chosen && exportable_video(*window_.rows[row])) {
            rows.push_back(static_cast<int>(row));
        }
    }
    return rows;
}

void WindowExports::fill_videos_quick_menu(QMenu& menu) {
    // The quick grabs Saved Results' save icon offers too (add_quick_grabs),
    // the run file last: of the selected rows scored, else of every scored
    // row, as they are when one is clicked (export_menu_rows: the menu's own
    // event loop delivers a run's results while it is open). The archive is
    // the tab bar's Export panel's, and the table's right-click's.
    SavedResultsPanel::add_quick_grabs(menu, !export_menu_rows().empty(),
                                       [this](SavedResultsPanel::Export kind) { export_rows_as(kind); });
}

QString WindowExports::rows_save_text() const {
    const std::vector<int> rows = export_menu_rows();
    if (rows_selected() && rows.size() == 1) {
        return app::tr("the selected video's results ({name})",
                       {{"name", window_.rows[static_cast<std::size_t>(rows.front())]->completed_run->label}});
    }
    const auto count = static_cast<long long>(rows.size());
    return rows_selected() ? app::tr("the selected videos' results ({count})", {{"count", count}})
                           : app::tr("every scored video's results ({count})", {{"count", count}});
}

void WindowExports::save_rows_results() {
    // As Results as JSON / CSV in the Export menu (export_rows_as), at one click.
    const std::vector<int> rows = export_menu_rows();
    if (rows.empty() || !window_.rows.reference()) {
        return;
    }
    const QString name = rows.size() == 1 ? window_.rows[static_cast<std::size_t>(rows.front())]->completed_run->label
                                          : text_of(window_.rows.reference()->path.stem());
    std::vector<ExportedRun> runs = runs_of(rows);
    std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>> results;
    for (const ExportedRun& run : runs) {
        results.emplace_back(run.result.get(), run.variant_of);
    }
    window_.exports.quick_save_results(runs_document(std::move(runs)), bitrate_files_of(results), name);
}

void WindowExports::export_rows(const std::optional<std::filesystem::path>& folder) {
    if (!rows_selected()) {
        export_all_videos(folder);
        return;
    }
    export_rows_of(export_menu_rows(), folder);
}

void WindowExports::export_rows_of(std::vector<int> rows, const std::optional<std::filesystem::path>& folder) {
    // Of videos whose ticked metrics are all scored (or failed), as the menu
    // offered it.
    std::erase_if(rows, [this](int row) { return !scored_video(*window_.rows[static_cast<std::size_t>(row)]); });
    if (rows.empty() || !window_.rows.reference()) {
        return;
    }
    if (rows.size() == 1) {
        export_this_video(rows.front(), folder);
        return;
    }
    std::vector<BundleVideo> videos;
    for (const int row : rows) {
        videos.push_back(*scored_video(*window_.rows[static_cast<std::size_t>(row)]));
    }
    window_.exports.save(window_.exports.plan(std::move(videos), window_.rows.reference()->path,
                                              runs_document(runs_of(rows)), archive_rules(), true,
                                              text_of(window_.rows.reference()->path.stem())),
                         folder);
}

void WindowExports::export_rows_as(SavedResultsPanel::Export kind) {
    const std::vector<int> rows = export_menu_rows();
    if (rows.empty() || !window_.rows.reference()) {
        return;
    }
    if (kind == SavedResultsPanel::Export::contents) {
        export_rows();
        return;
    }
    // Their results document as Export results lists them (exported_runs),
    // with what each run knows of how it was made.
    ExportSet set{{}, runs_document(runs_of(rows)), saved_weak_rules()};
    for (const int row : rows) {
        set.items.push_back(
            {*exportable_video(*window_.rows[static_cast<std::size_t>(row)]), window_.rows.reference()->path});
    }
    window_.exports.export_as(kind, set);
}

void WindowExports::export_this_video(int row, const std::optional<std::filesystem::path>& folder) {
    const std::optional<BundleVideo> video = scored_video(*window_.rows[static_cast<std::size_t>(row)]);
    const std::vector<ExportedRun> runs = runs_of({row});
    if (!video || runs.empty()) {
        return;
    }
    window_.exports.save(window_.exports.plan({*video}, window_.rows.reference()->path, runs_document(runs),
                                              archive_rules(), false, video->label),
                         folder);
}

void WindowExports::export_all_videos(const std::optional<std::filesystem::path>& folder) {
    const std::vector<ExportedRun> runs = exported_runs();
    if (runs.empty()) {
        window_.exports.report(refused_export(nothing_scored_text()));
        return;
    }
    const std::filesystem::path reference =
        window_.rows.reference() ? window_.rows.reference()->path : std::filesystem::path();
    const QString name =
        window_.rows.reference() ? text_of(window_.rows.reference()->path.stem()) : QStringLiteral("results");
    window_.exports.save(
        window_.exports.plan(scored_videos(), reference, runs_document(runs), archive_rules(), true, name), folder);
}

void WindowExports::export_saved_contents(const std::vector<LoadedSavedResult>& results,
                                          const std::optional<std::filesystem::path>& folder) {
    if (results.empty()) {
        return;
    }
    const std::filesystem::path& reference = results.front().result->source;
    const bool several = results.size() > 1;
    if (several && !one_reference(results) && needs_one_reference(window_.settings)) {
        window_.exports.report(refused_export(one_reference_text()));
        return;
    }
    std::vector<BundleVideo> videos;
    std::vector<std::filesystem::path> folders;
    std::vector<std::optional<std::filesystem::path>> saved_folders;
    for (const LoadedSavedResult& saved : results) {
        videos.push_back({saved.result, saved.label, saved.result->distorted, {}, saved.saved});
        folders.push_back(saved.folder);
        saved_folders.emplace_back(saved.folder);
    }
    // Several of one reference: named after it; of different references
    // (results and score summaries only), after none of them.
    const QString name = !several                 ? results.front().label
                         : one_reference(results) ? text_of(reference.stem())
                                                  : QStringLiteral("Saved Results");
    Exports::Plan plan = window_.exports.plan(std::move(videos), reference, saved_document(results),
                                        window_.saved_results.segment_rules(), several, name,
                                        std::move(saved_folders));
    if (plan.graphs) {
        plan.saved_bitrate = window_.exports.saved_bitrates(plan.videos, folders, reference);
    }
    window_.exports.save(std::move(plan), folder);
}

void WindowExports::export_saved_results(SavedResultsPanel::Export kind,
                                         const std::vector<LoadedSavedResult>& results) {
    if (results.empty()) {
        return;
    }
    if (kind == SavedResultsPanel::Export::contents) {
        export_saved_contents(results);
        return;
    }
    window_.exports.export_as(
        kind, {saved_export_items(results), saved_document(results), window_.saved_results.segment_rules()});
}

SegmentRules WindowExports::saved_weak_rules() const {
    return segment_profile_in_use(window_.settings).rules;
}

SegmentRules WindowExports::archive_rules() const {
    // The Export panel's choice, kept by Saved Results (whose Export menu
    // had the picker): the profile in use until another is picked.
    return window_.saved_results.segment_rules();
}

void WindowExports::export_automatically(const RowData& row_data) {
    if (!window_.settings.after_run_export) {
        return;
    }
    const std::optional<int> row = window_.row_index_of(&row_data);
    const std::optional<BundleVideo> video = scored_video(row_data);
    const std::vector<ExportedRun> runs = row ? runs_of({*row}) : std::vector<ExportedRun>{};
    if (!video || runs.empty()) {
        return;
    }
    // In the export folder where chosen and set; else beside the test video.
    const QString chosen = export_folder_in_use(window_.settings.export_dir);
    const std::filesystem::path folder = window_.settings.after_run_place == "folder" && !chosen.isEmpty()
                                             ? path_of(chosen)
                                             : row_data.path.parent_path();
    window_.exports.save(window_.exports.plan({*video}, window_.rows.reference()->path, runs_document(runs),
                                              saved_weak_rules(), false, video->label),
                         folder, true);
}

std::vector<ExportedRun> WindowExports::exported_runs() const {
    // What Export results saves, from either table's menu: each test video
    // with its scores, in the Videos tab's order, then each other run on
    // Metric Graphs (a saved run added there, say) in the graph's order. A
    // video's result so far, during its run, is not its scores yet.
    const auto display_of = [this](const ComparisonResult& result, const std::string& preferred) {
        // The preset of the display its CVVDP score was made for, as its
        // provenance records it.
        const SequenceMetricResult* cvvdp = result.metric_results.sequence("cvvdp");
        const std::optional<CvvdpSettings> settings = cvvdp != nullptr ? cvvdp_display_of(*cvvdp) : std::nullopt;
        const std::optional<CvvdpPreset> preset =
            settings ? matching_cvvdp_preset(*settings, window_.settings.cvvdp_presets_json, preferred) : std::nullopt;
        return preset ? preset->name : std::string();
    };
    const auto facts_of = [this](const RowData& row_data, const CompletedRun& run) {
        return run.from_saved_scores ? window_.saved_facts(row_data, run.result) : run.facts;
    };
    // A row standing in for another row's file, scored another way (its
    // path made up: add_companion_row), is that file's variant; a resolution
    // test, a stand-in too, says what it is itself (resolution_test).
    const auto variant_of = [](const RowData& row_data) -> std::optional<std::filesystem::path> {
        if (row_data.options.resample_test || !row_data.media_path) {
            return std::nullopt;
        }
        return *row_data.media_path;
    };
    std::vector<ExportedRun> runs;
    std::set<std::string> listed;  // the rows' lines on the graph
    std::map<std::filesystem::path, std::size_t> run_of_row;  // a row's path: its run's place in `runs`
    std::vector<const RowData*> display_rows;                 // rows scoring another display (cvvdp_display_of)
    for (const std::shared_ptr<RowData>& row_data : window_.rows) {
        const std::shared_ptr<CompletedRun>& run = row_data->completed_run;
        if (!run) {
            continue;
        }
        listed.insert(run->graph_identity);
        if (run->partial) {
            continue;
        }
        if (row_data->cvvdp_display_of) {
            display_rows.push_back(row_data.get());
            continue;
        }
        run_of_row[row_data->path] = runs.size();
        runs.push_back({std::shared_ptr<const ComparisonResult>(run, &run->result),
                        run->label,
                        row_data->metric_failures,
                        display_of(run->result, row_data->cvvdp_preset),
                        {},
                        facts_of(*row_data, *run),
                        run->record,
                        variant_of(*row_data),
                        run->from_saved_scores});
    }
    // Another display's CVVDP is listed with the video it was scored for: in
    // its row's entry, or as an entry of its own where that row has no
    // scores to export.
    for (const RowData* row_data : display_rows) {
        const std::shared_ptr<CompletedRun>& run = row_data->completed_run;
        std::shared_ptr<const ComparisonResult> result(run, &run->result);
        const std::string display = display_of(run->result, row_data->cvvdp_preset);
        if (const auto parent = run_of_row.find(*row_data->cvvdp_display_of); parent != run_of_row.end()) {
            runs[parent->second].other_displays.push_back(
                {display, std::move(result), facts_of(*row_data, *run), run->from_saved_scores});
        } else {
            runs.push_back({std::move(result),
                            run->label,
                            row_data->metric_failures,
                            display,
                            {},
                            facts_of(*row_data, *run),
                            run->record,
                            *row_data->cvvdp_display_of,
                            run->from_saved_scores});
        }
    }
    for (const GraphPanel::Run& graphed : window_.graph.runs()) {
        if (!listed.contains(graphed.identity)) {
            runs.push_back({graphed.result, graphed.label, {}, display_of(*graphed.result, "")});
        }
    }
    return runs;
}

// ------------------------------------------------- the tab bar's Export panel

ExportPanel::Videos WindowExports::videos() const {
    // The open tab's selection where it lists videos (Videos, Metric Graphs'
    // statistics, Saved Results), else none; and every scored video.
    ExportPanel::Videos videos;
    const QString tab = window_.tabs.tabText(window_.tabs.currentIndex()).remove(QLatin1Char('&'));
    const auto selection_text = [&tab](const std::vector<QString>& names) {
        return names.size() == 1
                   ? app::tr("The selected video on {tab}: {name}", {{"tab", tab}, {"name", names.front()}})
                   : app::tr("The selected videos on {tab} ({count})",
                             {{"tab", tab}, {"count", static_cast<long long>(names.size())}});
    };
    const auto scored_names = [this](const std::vector<int>& rows) {
        std::vector<QString> names;
        for (const int row : rows) {
            if (const std::optional<BundleVideo> video = scored_video(*window_.rows[static_cast<std::size_t>(row)])) {
                names.push_back(video->label);
            }
        }
        return names;
    };
    switch (window_.tabs.currentIndex()) {
    case tab_videos:
        if (rows_selected()) {
            const std::vector<QString> names = scored_names(export_menu_rows());
            videos.selection = selection_text(names.empty() ? std::vector<QString>{QString()} : names);
            if (names.empty()) {
                videos.selection = app::tr("The selected videos on {tab}", {{"tab", tab}});
                videos.selection_refused = nothing_scored_text();
            }
        }
        break;
    case tab_graph:
        if (!window_.graph.selected_identities().empty()) {
            const std::vector<QString> names = scored_names(graph_selection_rows());
            videos.selection = names.empty() ? app::tr("The selected videos on {tab}", {{"tab", tab}})
                                             : selection_text(names);
            if (names.empty()) {
                // A saved run's line: its comparison is exported from Saved Results.
                videos.selection_refused = nothing_scored_text();
            }
        }
        break;
    case tab_saved_results: {
        // As listed: reading hundreds to name them would take seconds.
        const std::vector<QString> names = window_.saved_results.selected_labels();
        if (!names.empty()) {
            videos.selection = selection_text(names);
            // Refused while graphs or weak segments are ticked (the panel).
            if (window_.saved_results.several_references()) {
                videos.selection_mixed = one_reference_text();
            }
        }
        break;
    }
    default:
        break;
    }
    const auto all = static_cast<long long>(scored_videos().size());
    videos.all = app::tr("All scored videos ({count})", {{"count", all}});
    if (all == 0) {
        videos.all_refused = nothing_scored_text();
    }
    return videos;
}

std::vector<std::pair<QString, QString>> WindowExports::rule_choices() const {
    return window_.saved_results.segment_rule_choices();
}

QString WindowExports::rule_choice() const { return window_.saved_results.segment_rule_choice(); }

void WindowExports::pick_rules(const QString& choice) { window_.saved_results.pick_segment_rules(choice); }

QString WindowExports::folder() const { return window_.dialogs.export_folder(); }

void WindowExports::change_folder() {
    // A dialog closes the panel (a popup): open again once it is answered.
    export_panel_->hide();
    const QString chosen = window_.dialogs.choose_folder(app::tr("Export to"), window_.dialogs.export_folder());
    if (!chosen.isEmpty()) {
        window_.settings.export_dir = platform::path_text(path_of(chosen));
        window_.settings_changed();
    }
    export_panel_->open_under(&window_.export_button);
}

// The panel's ticks are Settings' Exports include itself.
void WindowExports::choices_changed() { window_.settings_changed(); }

void WindowExports::export_videos(bool selection) {
    // Into the export folder, as the panel says, without a dialog; its
    // names numbered where taken, as every export's.
    const std::filesystem::path folder = path_of(window_.dialogs.export_folder());
    std::error_code ignored;
    std::filesystem::create_directories(folder, ignored);
    if (!selection) {
        export_all_videos(folder);
        return;
    }
    switch (window_.tabs.currentIndex()) {
    case tab_videos:
        export_rows(folder);
        return;
    case tab_graph:
        export_rows_of(graph_selection_rows(), folder);
        return;
    case tab_saved_results:
        window_.saved_results.load_selected(
            [this, folder](const std::vector<LoadedSavedResult>& results) { export_saved_contents(results, folder); });
        return;
    default:
        export_all_videos(folder);
        return;
    }
}

}  // namespace vml::app
