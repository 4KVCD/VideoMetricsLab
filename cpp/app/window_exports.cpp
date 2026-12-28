// Main-window export coordination (see window_exports.h).
#include "window_exports.h"

#include <QItemSelectionModel>
#include <QMenu>
#include <QPushButton>
#include <QTabWidget>

#include <algorithm>
#include <map>
#include <set>
#include <string_view>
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

namespace {

bool needs_document(SavedResultsPanel::Export kind) {
    using Export = SavedResultsPanel::Export;
    return kind == Export::results_json || kind == Export::results_csv;
}

}  // namespace

WindowExports::WindowExports(Window window) : window_(std::move(window)) {}

void WindowExports::open_panel() {
    if (export_panel_ == nullptr) {
        export_panel_ = new ExportPanel(window_.settings, *this, &window_.window);
    }
    export_panel_->open_under(&window_.export_button);
}

std::vector<BundleVideo> WindowExports::graph_videos(const std::vector<std::string>& identities) const {
    // Each selected graph line has a unique identity. Keep graph order, taking the
    // first settled row when more than one row has the same graph identity.
    std::map<std::string_view, std::size_t> wanted;
    for (std::size_t i = 0; i < identities.size(); ++i) wanted.emplace(identities[i], i);
    std::vector<BundleVideo> videos(identities.size());
    for (const auto& row : window_.rows) {
        if (wanted.empty()) break;
        if (!row->completed_run) continue;
        const auto found = wanted.find(row->completed_run->graph_identity);
        if (found == wanted.end()) continue;
        if (auto video = scored_video(*row)) {
            videos[found->second] = std::move(*video);
            wanted.erase(found);
        }
    }
    std::erase_if(videos, [](const BundleVideo& video) { return !video.result; });
    return videos;
}

void WindowExports::export_graph(const std::vector<std::string>& identities,
                                 const std::optional<std::filesystem::path>& folder) {
    export_selection(graph_videos(identities), folder, false);
}

std::optional<BundleVideo> WindowExports::exportable_video(const RowData& row_data) const {
    // Requires a finished (non-partial, non-companion-display) run matching the current reference.
    const std::shared_ptr<CompletedRun>& run = row_data.completed_run;
    if (!window_.rows.reference() || !run || run->partial || row_data.cvvdp_display_of ||
        !same_path(run->result.source, window_.rows.reference()->path)) {
        return std::nullopt;
    }
    return BundleVideo{std::shared_ptr<const ComparisonResult>(run, &run->result), run->label,
                       row_data.media_path.value_or(row_data.path)};
}

std::optional<BundleVideo> WindowExports::scored_video(const RowData& row_data) const {
    // Further requires every ticked metric to have either scored or failed.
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

std::vector<ExportedRun> WindowExports::runs_of(const std::vector<int>& rows) const {
    std::set<const ComparisonResult*> chosen;
    for (const int row : rows) {
        if (const std::shared_ptr<CompletedRun>& run = window_.rows[static_cast<std::size_t>(row)]->completed_run) {
            chosen.insert(&run->result);
        }
    }
    return exported_runs(&chosen);
}

PrepareDocument WindowExports::runs_document(std::vector<ExportedRun> runs) const {
    return document_preparer(window_.rows.reference(), std::move(runs), [this] { return window_.machine(); },
                             bitrate_lookup());
}

PrepareDocument WindowExports::saved_document(const std::vector<LoadedSavedResult>& results) const {
    return saved_document(results, one_reference(results));
}

PrepareDocument WindowExports::saved_document(const std::vector<LoadedSavedResult>& results, bool shared_reference) const {
    std::vector<ExportedRun> runs;
    runs.reserve(results.size());
    for (const LoadedSavedResult& saved : results) {
        auto& run = runs.emplace_back(ExportedRun{saved.result, saved.label});
        run.saved_folder = saved.folder;
    }
    return document_preparer(shared_reference && !results.empty() ? std::optional(results.front().result->source_info)
                                                                  : std::nullopt,
                             std::move(runs), [this] { return window_.machine(); }, bitrate_lookup());
}

std::optional<BitrateStats> WindowExports::bitrate_stats_of(
    const std::filesystem::path& file, bool reference, const ComparisonResult& result,
    const std::optional<std::filesystem::path>& saved_folder) const {
    const std::optional<BitrateStats>& recorded = reference ? result.source_bitrate : result.distorted_bitrate;
    if (saved_folder) {
        // Prefer bitrate saved with the comparison; the file on disk may have been replaced (#134).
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
    return recorded;  // fallback to stats recorded in the run file
}

BitrateLookup WindowExports::bitrate_lookup() const {
    return [this](const std::filesystem::path& file, bool reference, const ComparisonResult& result,
                  const std::optional<std::filesystem::path>& saved_folder) {
        return bitrate_stats_of(file, reference, result, saved_folder);
    };
}

bool WindowExports::rows_selected() const { return window_.table.selectionModel()->hasSelection(); }

std::set<int> WindowExports::selected_table_rows() const {
    std::set<int> selected;
    for (const QModelIndex& index : window_.table.selectionModel()->selectedIndexes()) {
        selected.insert(index.row());
    }
    return selected;
}

std::vector<int> WindowExports::export_menu_rows() const {
    const auto selected = selected_table_rows();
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
    // Populate quick-save formats; re-query export_menu_rows() on click since
    // background runs may finish while the menu is open.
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
    // One-click equivalent of Results as JSON / CSV from the Export menu.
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

void WindowExports::export_rows_of(const std::vector<int>& rows, const std::optional<std::filesystem::path>& folder,
                                   bool automatic) {
    std::vector<BundleVideo> videos;
    for (const int row : rows) {
        if (auto video = scored_video(*window_.rows[static_cast<std::size_t>(row)])) {
            videos.push_back(std::move(*video));
        }
    }
    export_selection(std::move(videos), folder, automatic);
}

void WindowExports::export_selection(std::vector<BundleVideo> videos,
                                     const std::optional<std::filesystem::path>& folder, bool automatic) {
    if (videos.empty()) return;
    // Both selection paths use scored_video(), which excludes partial runs
    // and companion displays. Only reports need to rejoin the display rows.
    PrepareDocument document;
    if (window_.exports.needs_reports()) {
        std::set<const ComparisonResult*> settled;
        for (const auto& video : videos) settled.insert(video.result.get());
        document = runs_document(exported_runs(&settled));
    }
    const bool several = videos.size() > 1;
    const auto& reference = window_.rows.reference()->path;
    const QString name = several ? text_of(reference.stem()) : videos.front().label;
    const SegmentRules rules = automatic ? saved_weak_rules() : window_.saved_results.segment_rules();
    window_.exports.save(window_.exports.plan(std::move(videos), reference, std::move(document), rules,
                                              several, name),
                         folder, automatic);
}

void WindowExports::export_rows_as(SavedResultsPanel::Export kind) {
    const std::vector<int> rows = export_menu_rows();
    if (rows.empty() || !window_.rows.reference()) {
        return;
    }
    if (kind == SavedResultsPanel::Export::contents) {
        if (rows_selected()) export_rows_of(rows, std::nullopt);
        else export_all_videos();
        return;
    }
    ExportSet set;
    if (needs_document(kind)) set.document = runs_document(runs_of(rows));
    if (kind == SavedResultsPanel::Export::segments) set.rules = saved_weak_rules();
    for (const int row : rows) {
        set.items.push_back(
            {*exportable_video(*window_.rows[static_cast<std::size_t>(row)]), window_.rows.reference()->path});
    }
    window_.exports.export_as(kind, set);
}

void WindowExports::export_this_video(int row, const std::optional<std::filesystem::path>& folder) {
    export_rows_of({row}, folder);
}

void WindowExports::export_all_videos(const std::optional<std::filesystem::path>& folder) {
    std::vector<BundleVideo> videos;
    for (const auto& row : window_.rows) {
        if (auto video = scored_video(*row)) videos.push_back(std::move(*video));
    }
    PrepareDocument document;
    const bool reports = window_.exports.needs_reports(!videos.empty());
    if (reports || videos.empty()) {
        // Graph-only results and standalone displays still count even when no video is settled.
        auto runs = exported_runs();
        if (runs.empty()) {
            window_.exports.report(refused_export(nothing_scored_text()));
            return;
        }
        if (reports) document = runs_document(std::move(runs));
    }
    const std::filesystem::path reference =
        window_.rows.reference() ? window_.rows.reference()->path : std::filesystem::path();
    const QString name =
        window_.rows.reference() ? text_of(window_.rows.reference()->path.stem()) : QStringLiteral("results");
    window_.exports.save(window_.exports.plan(std::move(videos), reference, std::move(document),
                                              window_.saved_results.segment_rules(), true, name),
                         folder);
}

void WindowExports::export_saved_contents(const std::vector<LoadedSavedResult>& results,
                                          const std::optional<std::filesystem::path>& folder) {
    if (results.empty()) {
        return;
    }
    const std::filesystem::path& reference = results.front().result->source;
    const bool several = results.size() > 1;
    const bool shared_reference = !several || one_reference(results);
    if (!shared_reference && needs_one_reference(window_.settings)) {
        window_.exports.report(refused_export(one_reference_text()));
        return;
    }
    std::vector<BundleVideo> videos;
    videos.reserve(results.size());
    for (const auto& saved : results) videos.push_back(saved_video(saved));
    const QString name = !several           ? results.front().label
                         : shared_reference ? text_of(reference.stem())
                                            : QStringLiteral("Saved Results");
    PrepareDocument document;
    if (window_.exports.needs_reports()) document = saved_document(results, shared_reference);
    Exports::Plan plan = window_.exports.plan(std::move(videos), reference, std::move(document),
                                              window_.saved_results.segment_rules(), several, name);
    if (plan.graphs) plan.saved_bitrate = window_.exports.saved_bitrates(plan.videos, reference);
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
    ExportSet set{saved_export_items(results), {}, {}};
    if (needs_document(kind)) set.document = saved_document(results);
    if (kind == SavedResultsPanel::Export::segments) set.rules = window_.saved_results.segment_rules();
    window_.exports.export_as(kind, set);
}

SegmentRules WindowExports::saved_weak_rules() const {
    return segment_profile_in_use(window_.settings).rules;
}

void WindowExports::export_automatically(const RowData& row_data) {
    if (!window_.settings.after_run_export) {
        return;
    }
    const std::optional<int> row = window_.rows.index_of(&row_data);
    if (!row) return;
    // Write to the configured export folder if requested and set, else beside the video.
    const QString chosen = export_folder_in_use(window_.settings.export_dir);
    const std::filesystem::path folder = window_.settings.after_run_place == "folder" && !chosen.isEmpty()
                                             ? path_of(chosen)
                                             : row_data.path.parent_path();
    export_rows_of({*row}, folder, true);
}

std::vector<ExportedRun> WindowExports::exported_runs(const std::set<const ComparisonResult*>* chosen) const {
    // Collect completed Videos-tab runs in table order (skipping partial runs),
    // attaching companion CVVDP display rows to their parent video, followed by
    // any additional saved runs loaded onto Metric Graphs.
    const auto display_of = [this](const ComparisonResult& result, const std::string& preferred) {
        // Resolve the CVVDP display preset recorded in metric provenance.
        const SequenceMetricResult* cvvdp = result.metric_results.sequence("cvvdp");
        const std::optional<CvvdpSettings> settings = cvvdp != nullptr ? cvvdp_display_of(*cvvdp) : std::nullopt;
        const std::optional<CvvdpPreset> preset =
            settings ? matching_cvvdp_preset(*settings, window_.settings.cvvdp_presets_json, preferred) : std::nullopt;
        return preset ? preset->name : std::string();
    };
    const auto facts_of = [this](const RowData& row_data, const CompletedRun& run) {
        return run.from_saved_scores ? window_.saved_facts(row_data, run.result) : run.facts;
    };
    // Companion rows (add_companion_row) share a media file with a synthetic path;
    // resolution tests are self-describing and do not set `variant_of`.
    const auto variant_of = [](const RowData& row_data) -> std::optional<std::filesystem::path> {
        if (row_data.options.resample_test || !row_data.media_path) {
            return std::nullopt;
        }
        return *row_data.media_path;
    };
    std::vector<ExportedRun> runs;
    std::set<std::string> listed;                             // graph identities already covered
    std::map<std::filesystem::path, std::size_t> run_of_row;  // row path -> index in `runs`
    std::vector<const RowData*> display_rows;                 // companion CVVDP display rows
    for (const std::shared_ptr<RowData>& row_data : window_.rows) {
        const std::shared_ptr<CompletedRun>& run = row_data->completed_run;
        if (!run) {
            continue;
        }
        if (!chosen) listed.insert(run->graph_identity);
        if (run->partial) {
            continue;
        }
        if (row_data->cvvdp_display_of) {
            display_rows.push_back(row_data.get());
            continue;
        }
        if (chosen && !chosen->contains(&run->result)) {
            // As in a full report, the last completed parent with this path owns its displays.
            run_of_row.erase(row_data->path);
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
    // Attach companion CVVDP display runs to their parent video entry (or emit
    // standalone if the parent row has no exportable scores).
    for (const RowData* row_data : display_rows) {
        const std::shared_ptr<CompletedRun>& run = row_data->completed_run;
        const auto parent = run_of_row.find(*row_data->cvvdp_display_of);
        if (chosen && parent == run_of_row.end()) continue;
        std::shared_ptr<const ComparisonResult> result(run, &run->result);
        const std::string display = display_of(run->result, row_data->cvvdp_preset);
        if (parent != run_of_row.end()) {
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
    if (chosen) return runs;
    for (const GraphPanel::Run& graphed : window_.graph.runs()) {
        if (!listed.contains(graphed.identity)) {
            runs.push_back({graphed.result, graphed.label, {}, display_of(*graphed.result, "")});
        }
    }
    return runs;
}

// ------------------------------------------------------- Tab-bar Export panel

ExportPanel::Videos WindowExports::videos() const {
    // Describe the active tab's selection (Videos, Metric Graphs, or Saved Results)
    // alongside the count of all scored videos.
    ExportPanel::Videos videos;
    const QString tab = window_.tabs.tabText(window_.tabs.currentIndex()).remove(QLatin1Char('&'));
    const auto selection_text = [&tab](const std::vector<QString>& names) {
        return names.size() == 1
                   ? app::tr("The selected video on {tab}: {name}", {{"tab", tab}, {"name", names.front()}})
                   : app::tr("The selected videos on {tab} ({count})",
                             {{"tab", tab}, {"count", static_cast<long long>(names.size())}});
    };
    const int current = window_.tabs.currentIndex();
    std::vector<QString> names;
    bool selected = false;
    std::set<int> rows;
    std::set<std::string> lines;
    if (current == tab_videos && rows_selected()) {
        selected = true;
        rows = selected_table_rows();
    } else if (current == tab_graph) {
        const auto identities = window_.graph.selected_identities();
        lines.insert(identities.begin(), identities.end());
        selected = !lines.empty();
    } else if (current == tab_saved_results) {
        // Listing labels avoids loading saved results just to open the menu.
        names = window_.saved_results.selected_labels();
        selected = !names.empty();
        if (selected && window_.saved_results.several_references()) videos.selection_mixed = one_reference_text();
    }
    long long all = 0;
    for (std::size_t i = 0; i < window_.rows.size(); ++i) {
        const auto& row = *window_.rows[i];
        if (const auto video = scored_video(row)) {
            ++all;
            // Only the single-selection label is shown. Count each graph identity once.
            const bool from_table = current == tab_videos && selected &&
                                    (rows.empty() || rows.contains(static_cast<int>(i)));
            if (from_table || (current == tab_graph && lines.erase(row.completed_run->graph_identity) != 0)) {
                names.push_back(video->label);
            }
        }
    }
    if (selected && names.empty()) {
        videos.selection = app::tr("The selected videos on {tab}", {{"tab", tab}});
        videos.selection_refused = nothing_scored_text();
    } else if (selected) {
        videos.selection = selection_text(names);
    }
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
    // Hide the popup panel while the modal folder dialog is open, then reopen it.
    export_panel_->hide();
    const QString chosen = window_.dialogs.choose_folder(app::tr("Export to"), window_.dialogs.export_folder());
    if (!chosen.isEmpty()) {
        window_.settings.export_dir = platform::path_text(path_of(chosen));
        window_.settings_changed();
    }
    export_panel_->open_under(&window_.export_button);
}

// ExportPanel mutates Settings directly; persist the updated flags.
void WindowExports::choices_changed() { window_.settings_changed(); }

void WindowExports::export_videos(bool selection) {
    // Write directly into the configured export folder (auto-numbering collisions).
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
        export_graph(window_.graph.selected_identities(), folder);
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
