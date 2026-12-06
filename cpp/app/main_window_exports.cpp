// What the window's exports export (exports.h writes them): Export > Graphs
// as ZIP, the tab bar's Export panel, a scored video's results with or
// without its graphs from its right-click menu, the Videos table's and Saved
// Results' Export menus, and Settings' export of each video's results and
// graphs after its run. The bitrate graphs need the files' bitrate, which the
// Bitrate tab reads after each run: an export made before it is read waits
// for it, and says so (export_queue.h).
#include "main_window.h"
#include "main_window_hosts.h"

#include <QHBoxLayout>
#include <QMenu>
#include <QPushButton>

#include <algorithm>
#include <set>
#include <utility>

#include "export_indicator.h"
#include "exports.h"
#include "graph_panel.h"
#include "i18n.h"
#include "vml/platform/system.h"
#include "vml/segment_profiles.h"
#include "widgets.h"
#include "window_helpers.h"

namespace vml::app {

void MainWindow::build_tab_corner() {
    // The tab bar's right end: the Export button (the archive's panel), last.
    // The title buttons join it there, before it, where the window has no
    // title bar of its own (make_title_buttons). Nothing else: what is going
    // on and what an action did are the status line's, under the tabs.
    if (tab_corner_ != nullptr) {
        return;
    }
    tab_corner_ = new QWidget;
    auto* corner = new QHBoxLayout(tab_corner_);
    corner->setContentsMargins(0, 0, 0, 0);
    corner->setSpacing(6);
    // A pixel above its buttons. Qt gives the corner the tab
    // bar's height and puts its bottom on the tab pane's top, which Modern's
    // style sheet sets a pixel into the tab bar, so the corner's first row
    // lies above the tab widget and is not drawn: the Export button's rounded
    // top border was cut off. Room at the right for its border too. None
    // below: the corner is a row shorter than the button's 28 (Modern's
    // button), and a margin there cut off its bottom border instead.
    theme::modern_margins(tab_corner_, QMargins(0, 1, 2, 0));
    tab_export_button_ = new QPushButton(app::tr("Export"));
    tab_export_button_->setObjectName("tabExportButton");
    tab_export_button_->setIcon(export_icon(tab_export_button_));
    tab_export_button_->setIconSize(QSize(20, 16));  // the glyph, 16 square, then room before the word
    tab_export_button_->setToolTip(app::tr("Export everything for these videos: results, per-frame scores, graphs, "
                                           "worst frames and weak segments, as Settings > Storage > Exports include "
                                           "says."));
    PopupPanel::open_on_press(tab_export_button_, [this] {
        build_export_panel();
        export_panel_->open_under(tab_export_button_);
    });
    corner->addWidget(tab_export_button_);
    tabs_->setCornerWidget(tab_corner_, Qt::TopRightCorner);
    tab_corner_->show();
}

void MainWindow::build_export_panel() {
    if (export_panel_ != nullptr) {
        return;
    }
    export_panel_ = new ExportPanel(settings_, hosts_->export_panel, this);
}

std::vector<int> MainWindow::graph_selection_rows() const {
    std::vector<int> rows;
    for (const std::string& identity : graph_panel_->selected_identities()) {
        if (const std::optional<int> row = row_of_graph(identity)) {
            rows.push_back(*row);
        }
    }
    return rows;
}

ExportPanel::Videos MainWindow::export_panel_videos() const {
    // The open tab's selection where it lists videos (Videos, Metric Graphs'
    // statistics, Saved Results), else none; and every scored video.
    ExportPanel::Videos videos;
    const QString tab = tabs_->tabText(tabs_->currentIndex()).remove(QLatin1Char('&'));
    const auto selection_text = [&tab](const std::vector<QString>& names) {
        return names.size() == 1 ? app::tr("The selected video on {tab}: {name}", {{"tab", tab}, {"name", names.front()}})
                                 : app::tr("The selected videos on {tab} ({count})",
                                           {{"tab", tab}, {"count", static_cast<long long>(names.size())}});
    };
    const auto scored_names = [this](const std::vector<int>& rows) {
        std::vector<QString> names;
        for (const int row : rows) {
            if (const std::optional<BundleVideo> video = scored_video(*rows_[static_cast<std::size_t>(row)])) {
                names.push_back(video->label);
            }
        }
        return names;
    };
    switch (tabs_->currentIndex()) {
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
        if (!graph_panel_->selected_identities().empty()) {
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
        const std::vector<LoadedSavedResult> chosen = saved_results_panel_->selected_results();
        if (!chosen.empty()) {
            std::vector<QString> names;
            for (const LoadedSavedResult& saved : chosen) {
                names.push_back(saved.label);
            }
            videos.selection = selection_text(names);
            if (!one_reference(chosen)) {  // refused while graphs or weak segments are ticked (the panel)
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

void MainWindow::export_from_panel(bool selection) {
    // Into the export folder, as the panel says, without a dialog; its
    // names numbered where taken, as every export's.
    const std::filesystem::path folder = path_of(dialogs_.export_folder());
    std::error_code ignored;
    std::filesystem::create_directories(folder, ignored);
    if (!selection) {
        export_all_videos(folder);
        return;
    }
    switch (tabs_->currentIndex()) {
    case tab_videos:
        export_rows(folder);
        return;
    case tab_graph:
        export_rows_of(graph_selection_rows(), folder);
        return;
    case tab_saved_results:
        export_saved_contents(saved_results_panel_->selected_results(), folder);
        return;
    default:
        export_all_videos(folder);
        return;
    }
}

std::optional<BundleVideo> MainWindow::exportable_video(const RowData& row_data) const {
    // A finished run of the reference's, whatever its ticked metrics: what it
    // has is exported, as Save selected results did.
    const std::shared_ptr<CompletedRun>& run = row_data.completed_run;
    if (!rows_.reference() || !run || run->partial || row_data.cvvdp_display_of ||
        !same_path(run->result.source, rows_.reference()->path)) {
        return std::nullopt;
    }
    return BundleVideo{std::shared_ptr<const ComparisonResult>(run, &run->result), run->label,
                       row_data.media_path.value_or(row_data.path)};
}

std::optional<BundleVideo> MainWindow::scored_video(const RowData& row_data) const {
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
    if (!settled_for_export(requested_metrics(row_data), reusable_metric_keys(row_data), failed)) {
        return std::nullopt;
    }
    return video;
}

std::optional<int> MainWindow::row_of_graph(const std::string& identity) const {
    for (std::size_t row = 0; row < rows_.size(); ++row) {
        const RowData& row_data = *rows_[row];
        if (row_data.completed_run && row_data.completed_run->graph_identity == identity &&
            scored_video(row_data)) {
            return static_cast<int>(row);
        }
    }
    return std::nullopt;
}

std::vector<BundleVideo> MainWindow::scored_videos() const {
    std::vector<BundleVideo> videos;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (std::optional<BundleVideo> video = scored_video(*row_data)) {
            videos.push_back(std::move(*video));
        }
    }
    return videos;
}

std::vector<ExportedRun> MainWindow::runs_of(const std::vector<int>& rows) const {
    std::set<const ComparisonResult*> chosen;
    for (const int row : rows) {
        if (const std::shared_ptr<CompletedRun>& run = rows_[static_cast<std::size_t>(row)]->completed_run) {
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

std::optional<nlohmann::ordered_json> MainWindow::row_document(int row) const {
    // The video's entry as Export results makes it, alone.
    const std::vector<ExportedRun> runs = runs_of({row});
    if (runs.empty()) {
        return std::nullopt;
    }
    return export_document(rows_.reference(), runs, current_machine(), bitrate_lookup());
}

std::optional<BitrateStats> MainWindow::bitrate_stats_of(
    const std::filesystem::path& file, bool reference, const ComparisonResult& result,
    const std::optional<std::filesystem::path>& saved_folder) const {
    const std::optional<BitrateStats>& recorded = reference ? result.source_bitrate : result.distorted_bitrate;
    if (saved_folder) {
        // As saved with the comparison: the file there now may be another, a new encode under its name (#134).
        if (std::optional<BitrateStats> saved =
                saved_bitrate_stats(cache_folder(), *saved_folder, reference, &saved_bitrate_stats_)) {
            return saved;
        }
        if (!saved_file_at(*saved_folder, reference, file)) {
            return recorded;
        }
    }
    if (const std::shared_ptr<const BitrateData> read = bitrate_panel_->data_of(file)) {
        return bitrate_stats(*read);
    }
    return recorded;  // a run file's, as read when it was saved
}

BitrateLookup MainWindow::bitrate_lookup() const {
    return [this](const std::filesystem::path& file, bool reference, const ComparisonResult& result,
                  const std::optional<std::filesystem::path>& saved_folder) {
        return bitrate_stats_of(file, reference, result, saved_folder);
    };
}

bool MainWindow::rows_selected() const { return distorted_table_->selectionModel()->hasSelection(); }

std::vector<int> MainWindow::export_menu_rows() const {
    std::set<int> selected;
    for (const QModelIndex& index : distorted_table_->selectionModel()->selectedIndexes()) {
        selected.insert(index.row());
    }
    std::vector<int> rows;
    for (std::size_t row = 0; row < rows_.size(); ++row) {
        const bool chosen = selected.empty() || selected.contains(static_cast<int>(row));
        if (chosen && exportable_video(*rows_[row])) {
            rows.push_back(static_cast<int>(row));
        }
    }
    return rows;
}

void MainWindow::fill_videos_quick_menu(QMenu& menu) {
    // The quick grabs Saved Results' save icon offers too (add_quick_grabs),
    // the run file last: of the selected rows scored, else of every scored
    // row, as they are when one is clicked (export_menu_rows: the menu's own
    // event loop delivers a run's results while it is open). The archive is
    // the tab bar's Export panel's, and the table's right-click's.
    SavedResultsPanel::add_quick_grabs(menu, !export_menu_rows().empty(),
                                       [this](SavedResultsPanel::Export kind) { export_rows_as(kind); });
}

QString MainWindow::rows_save_text() const {
    const std::vector<int> rows = export_menu_rows();
    if (rows_selected() && rows.size() == 1) {
        return app::tr("the selected video's results ({name})",
                       {{"name", rows_[static_cast<std::size_t>(rows.front())]->completed_run->label}});
    }
    const auto count = static_cast<long long>(rows.size());
    return rows_selected() ? app::tr("the selected videos' results ({count})", {{"count", count}})
                           : app::tr("every scored video's results ({count})", {{"count", count}});
}

void MainWindow::save_rows_results() {
    // As Results as JSON / CSV in the Export menu (export_rows_as), at one click.
    const std::vector<int> rows = export_menu_rows();
    if (rows.empty() || !rows_.reference()) {
        return;
    }
    const QString name = rows.size() == 1 ? rows_[static_cast<std::size_t>(rows.front())]->completed_run->label
                                          : text_of(rows_.reference()->path.stem());
    std::vector<ExportedRun> runs = runs_of(rows);
    std::vector<std::pair<const ComparisonResult*, std::optional<std::filesystem::path>>> results;
    for (const ExportedRun& run : runs) {
        results.emplace_back(run.result.get(), run.variant_of);
    }
    exports_->quick_save_results(
        [this, runs = std::move(runs), reference = rows_.reference()] {
            return export_document(reference, runs, current_machine(), bitrate_lookup());
        },
        bitrate_files_of(results), name);
}

void MainWindow::export_rows(const std::optional<std::filesystem::path>& folder) {
    if (!rows_selected()) {
        export_all_videos(folder);
        return;
    }
    export_rows_of(export_menu_rows(), folder);
}

void MainWindow::export_rows_of(std::vector<int> rows, const std::optional<std::filesystem::path>& folder) {
    // Of videos whose ticked metrics are all scored (or failed), as the menu
    // offered it.
    std::erase_if(rows, [this](int row) { return !scored_video(*rows_[static_cast<std::size_t>(row)]); });
    if (rows.empty() || !rows_.reference()) {
        return;
    }
    if (rows.size() == 1) {
        export_this_video(rows.front(), folder);
        return;
    }
    std::vector<BundleVideo> videos;
    for (const int row : rows) {
        videos.push_back(*scored_video(*rows_[static_cast<std::size_t>(row)]));
    }
    // The document is made again where the export waits for its files' bitrate: of these runs, by value.
    exports_->save(exports_->plan(
                       std::move(videos), rows_.reference()->path,
                       [this, runs = runs_of(rows), reference = rows_.reference()] {
                           return export_document(reference, runs, current_machine(), bitrate_lookup());
                       },
                       archive_rules(), true, text_of(rows_.reference()->path.stem())),
                   folder);
}

void MainWindow::export_rows_as(SavedResultsPanel::Export kind) {
    const std::vector<int> rows = export_menu_rows();
    if (rows.empty() || !rows_.reference()) {
        return;
    }
    if (kind == SavedResultsPanel::Export::contents) {
        export_rows();
        return;
    }
    // Their results document as Export results lists them (exported_runs),
    // with what each run knows of how it was made.
    ExportSet set{{},
                  [this, runs = runs_of(rows), reference = rows_.reference()] {
                      return export_document(reference, runs, current_machine(), bitrate_lookup());
                  },
                  saved_weak_rules()};
    for (const int row : rows) {
        set.items.push_back({*exportable_video(*rows_[static_cast<std::size_t>(row)]), rows_.reference()->path});
    }
    exports_->export_as(kind, set);
}

void MainWindow::export_this_video(int row, const std::optional<std::filesystem::path>& folder) {
    const std::optional<BundleVideo> video = scored_video(*rows_[static_cast<std::size_t>(row)]);
    const std::vector<ExportedRun> runs = runs_of({row});
    if (!video || runs.empty()) {
        return;
    }
    exports_->save(exports_->plan(
                       {*video}, rows_.reference()->path,
                       [this, runs, reference = rows_.reference()] {
                           return export_document(reference, runs, current_machine(), bitrate_lookup());
                       },
                       archive_rules(), false, video->label),
                   folder);
}

void MainWindow::export_all_videos(const std::optional<std::filesystem::path>& folder) {
    const std::vector<ExportedRun> runs = exported_runs();
    if (runs.empty()) {
        exports_->report(refused_export(nothing_scored_text()));
        return;
    }
    const std::filesystem::path reference = rows_.reference() ? rows_.reference()->path : std::filesystem::path();
    const QString name = rows_.reference() ? text_of(rows_.reference()->path.stem()) : QStringLiteral("results");
    exports_->save(exports_->plan(
                       scored_videos(), reference,
                       [this, runs, videos_reference = rows_.reference()] {
                           return export_document(videos_reference, runs, current_machine(), bitrate_lookup());
                       },
                       archive_rules(), true, name),
                   folder);
}

void MainWindow::export_saved_contents(const std::vector<LoadedSavedResult>& results,
                                       const std::optional<std::filesystem::path>& folder) {
    if (results.empty()) {
        return;
    }
    const std::filesystem::path& reference = results.front().result->source;
    const bool several = results.size() > 1;
    if (several && !one_reference(results) && needs_one_reference(settings_)) {
        exports_->report(refused_export(one_reference_text()));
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
    Exports::Plan plan = exports_->plan(
        std::move(videos), reference,
        [this, results] { return saved_results_document(results, current_machine(), bitrate_lookup()); },
        saved_results_panel_->segment_rules(), several, name, std::move(saved_folders));
    if (plan.graphs) {
        plan.saved_bitrate = exports_->saved_bitrates(plan.videos, folders, reference);
    }
    exports_->save(std::move(plan), folder);
}

void MainWindow::export_saved_results(SavedResultsPanel::Export kind, const std::vector<LoadedSavedResult>& results) {
    if (results.empty()) {
        return;
    }
    if (kind == SavedResultsPanel::Export::contents) {
        export_saved_contents(results);
        return;
    }
    exports_->export_as(
        kind, {saved_export_items(results),
               [this, results] { return saved_results_document(results, current_machine(), bitrate_lookup()); },
               saved_results_panel_->segment_rules()});
}

SegmentRules MainWindow::saved_weak_rules() const {
    return segment_profile_in_use(settings_).rules;
}

SegmentRules MainWindow::archive_rules() const {
    // The Export panel's choice, kept by Saved Results (whose Export menu
    // had the picker): the profile in use until another is picked.
    return saved_results_panel_->segment_rules();
}

void MainWindow::export_automatically(const RowData& row_data) {
    if (!settings_.after_run_export) {
        return;
    }
    const std::optional<int> row = row_index_of(&row_data);
    const std::optional<BundleVideo> video = scored_video(row_data);
    const std::vector<ExportedRun> runs = row ? runs_of({*row}) : std::vector<ExportedRun>{};
    if (!video || runs.empty()) {
        return;
    }
    // In the export folder where chosen and set; else beside the test video.
    const QString chosen = export_folder_in_use(settings_.export_dir);
    const std::filesystem::path folder = settings_.after_run_place == "folder" && !chosen.isEmpty()
                                             ? path_of(chosen)
                                             : row_data.path.parent_path();
    exports_->save(exports_->plan(
                       {*video}, rows_.reference()->path,
                       [this, runs, reference = rows_.reference()] {
                           return export_document(reference, runs, current_machine(), bitrate_lookup());
                       },
                       saved_weak_rules(), false, video->label),
                   folder, true);
}

void MainWindow::export_when_whole(const RowData& row_data) {
    if (!settings_.after_run_export) {
        return;
    }
    // The row whose entry holds `row_data`'s scores: its own, or the video's
    // it scores another display for.
    std::shared_ptr<RowData> owner;
    for (const std::shared_ptr<RowData>& candidate : rows_) {
        if (row_data.cvvdp_display_of ? !candidate->cvvdp_display_of && candidate->path == *row_data.cvvdp_display_of
                                      : candidate.get() == &row_data) {
            owner = candidate;
            break;
        }
    }
    // Its own video run and finished in this run (not a result left from
    // an earlier one): else its own end exports it, or nothing does.
    const std::optional<std::size_t> owner_job = run_book_.job_of(owner.get());
    if (!owner || !owner_job || !run_book_.over(static_cast<int>(*owner_job)) || !owner->completed_run ||
        owner->completed_run->partial || owner->completed_run->record != run_book_.record()) {
        return;
    }
    // Each display row of its in this run, still in the table, over:
    // finished or failed (mark_job_over).
    bool whole = true;
    for (std::size_t job = 0; job < run_book_.jobs().size(); ++job) {
        const RowData& job_row = *run_book_.jobs()[job].row;
        if (job_row.cvvdp_display_of && *job_row.cvvdp_display_of == owner->path && row_index_of(&job_row) &&
            !run_book_.over(static_cast<int>(job))) {
            whole = false;
        }
    }
    std::erase(auto_export_waiting_, owner);
    if (whole) {
        export_automatically(*owner);
    } else {
        auto_export_waiting_.push_back(owner);
    }
}

}  // namespace vml::app
