// Saved-score lookups, remux stream checks, cache invalidation (Recalculate),
// and the Videos table context menu.
#include <QMenu>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "bitrate_panel.h"
#include "file_writes.h"
#include "formatting.h"
#include "graph_panel.h"
#include "i18n.h"
#include "main_window.h"
#include "run_waits.h"
#include "result_tabs.h"
#include "window_exports.h"
#include "stream_records.h"
#include "window_helpers.h"
#include "vml/metric_cache.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

std::filesystem::path MainWindow::cache_folder() const { return cache_folder_of(settings_); }

void MainWindow::use_saved_scores_settings() {
    session_.use_saved_scores({cache_folder()});
    session_.recognise_test_remuxes(settings_.recognise_test_remuxes);
}

AnalysisRequest MainWindow::analysis_request_of(const RowData& row_data) const {
    return analysis_request_of(row_data, metrics_.requested_metrics(row_data));
}

AnalysisRequest MainWindow::analysis_request_of(const RowData& row_data,
                                                 const std::vector<std::string>& keys) const {
    // Single source of truth for building a row's AnalysisRequest so cache
    // lookups and run saves always use identical recipes.
    const VideoInfo unknown;
    const auto& source = rows_.reference() ? *rows_.reference() : unknown;
    const auto& test = row_data.options.resample_test ? rows_.reference() : row_data.video_info;
    return analysis_request(row_data.options, keys, metric_backends_of(row_data.options.devices), row_data.cvvdp,
                            source, test ? *test : unknown);
}

std::shared_ptr<const RunFacts> MainWindow::saved_facts(const RowData& row_data, const ComparisonResult& shown) const {
    // Builds RunFacts for a row populated from saved scores (using `shown`'s
    // VideoInfo so cached crop records match).
    auto facts = std::make_shared<RunFacts>();
    facts->settings = VideoSettings{shown.source_info,
                                    shown.distorted_info,
                                    row_data.options,
                                    metrics_.requested_metrics(row_data),
                                    metric_backends_of(row_data.options.devices),
                                    row_data.cvvdp};
    for (const std::string& key : facts->settings.metrics) {
        facts->metrics.emplace_back(key, shown.has_metric(key) ? MetricOutcome{metric_saved, ""}
                                                               : MetricOutcome{metric_not_run, "no saved score", "no_saved_score"});
    }
    return facts;
}

SavedScoresQuery MainWindow::saved_scores_query(const RowData& row_data) const {
    SavedScoresQuery query{row_data.path, row_data.identity_path(), analysis_request_of(row_data), {}, {}};
    query.supplemental = supplemental_metrics(row_data.options, row_data.cvvdp, query.request);
    if (!row_data.forgotten_metrics.empty()) {
        const auto forgotten = row_data.forgotten_metrics.find(query.request.recipe.identity().dump());
        if (forgotten != row_data.forgotten_metrics.end()) {
            query.not_from_other_recipes = forgotten->second;
        }
    }
    return query;
}

CancelToken MainWindow::start_lookup(SavedLookups::Request lookup, LookupAnswers answers,
                                     std::function<void()> finished) {
    return tasks_.run(
        session_.work(), TaskPool::When::later,
        [lookup = std::move(lookup), answers = std::move(answers)](const BackgroundTasks::Post& post,
                                                                   const CancelToken& cancel) {
            look_up_saved_scores(*lookup, answers, post, cancel);
        },
        std::move(finished));
}

void MainWindow::start_cache_lookup(const std::vector<std::filesystem::path>& paths) {
    if (!rows_.reference() || rows_.reference()->is_raw_stream()) {
        interrupt_lookups();  // Retire the previous source's pending answers even when there is no new lookup.
        return;
    }
    if (paths.empty() || !settings_.use_cache || closing_) return;
    // Include pending rows, but keep table order and ignore rows removed in the meantime.
    std::set<int> wanted;
    const auto include = [&](const auto& path) {
        if (auto row = rows_.index_of(path)) wanted.insert(*row);
    };
    for (const auto& path : interrupt_lookups()) include(path);
    for (const auto& path : paths) include(path);
    SavedScoresLookup lookup{cache_folder(), rows_.reference()->path, false, {}};
    lookup.rows.reserve(wanted.size());
    for (int row : wanted) lookup.rows.push_back(saved_scores_query(*rows_[static_cast<std::size_t>(row)]));
    submit_lookup(std::move(lookup));
}

void MainWindow::start_stream_check() {
    if (!lookups_.stream_check_due() || lookups_.stream_checking() || run_active_ || closing_ ||
        !rows_.reference() || rows_.reference()->is_raw_stream() || !settings_.use_cache || !session_.recognises_test_remuxes()) {
        return;  // Leave due rows queued for later.
    }
    // Check remuxes in discovery order, at most once per row.
    std::set<int> seen;
    SavedScoresLookup lookup{cache_folder(), rows_.reference()->path, true, {}};
    for (const auto& path : lookups_.take_stream_check_due()) {
        if (auto row = rows_.index_of(path); row && seen.insert(*row).second) {
            lookup.rows.push_back(saved_scores_query(*rows_[static_cast<std::size_t>(*row)]));
        }
    }
    submit_lookup(std::move(lookup));
}

void MainWindow::submit_lookup(SavedScoresLookup lookup) {
    if (lookup.rows.empty()) return;
    const bool streams = lookup.whole_streams;
    lookups_.look_up(
        std::move(lookup),
        {.saved_found = [this](SavedScoresFound&& found) { on_saved_found(std::move(found)); },
         .other_displays_found = [this](OtherDisplaysFound&& found) { on_other_displays_found(std::move(found)); },
         .stream_check_started =
             [this](const std::filesystem::path& path) {
                 show_stream_status(
                     app::tr("Checking whether {name} is a remux of a video already scored: "
                             "reading its stream\xE2\x80\xA6",
                             {{"name", name_of(path)}}));
             }},
        [this, streams](bool current) {
            if (streams) on_stream_check_finished(current);
            else on_cache_lookup_finished(current);
        });
}

void MainWindow::cancel_stream_check() {
    if (lookups_.stream_checking()) {
        end_stream_status();
    }
    lookups_.cancel_stream_check();
}

void MainWindow::on_stream_check_finished(bool was_current) {
    on_lane_probed();
    if (was_current) {  // Cancelled checks already cleared their status.
        end_stream_status();
    }
}

void MainWindow::show_stream_status(const QString& text) {
    if (run_active_) {
        return;
    }
    stream_status_ = text;
    show_status(text);
}

void MainWindow::end_stream_status() {
    if (!stream_status_.isEmpty() && status_label_->full_text() == stream_status_ && !run_active_) {
        show_status(QString());
    }
    stream_status_.clear();
}

void MainWindow::reload_saved_scores(const std::vector<int>& rows) {
    std::vector<std::filesystem::path> paths;
    for (const int row : rows) {
        paths.push_back(rows_[static_cast<std::size_t>(row)]->path);
    }
    start_cache_lookup(paths);
}

std::vector<std::filesystem::path> MainWindow::interrupt_lookups() {
    const bool checking = lookups_.stream_checking();
    std::vector<std::filesystem::path> interrupted = lookups_.interrupt();
    if (checking) {
        end_stream_status();
    }
    return interrupted;
}

void MainWindow::on_cache_lookup_finished(bool was_current) {
    // Start any deferred run once all lookups finish; otherwise kick off background remux checks.
    on_lane_probed();
    if (waits_->waiting_for_saved_scores() && !lookups_.looking_up()) {
        waits_->stop_waiting_for_saved_scores();
        on_run_clicked(false);
    }
    if (was_current && !lookups_.looking_up()) {
        start_stream_check();
    }
}

std::optional<ComparisonRecipe> MainWindow::matching_recipe(const RowData& row, const std::string& token,
                                                             double backfilled_rate) const {
    if (!rows_.reference() || (row.video_info && row.video_info->frame_rate_unknown())) return std::nullopt;
    auto request = analysis_request_of(row);
    // The primary answer can supply the missing rate before the other displays arrive.
    // Match the original request only if that exact rate is still on the row.
    if (backfilled_rate > 0 && request.recipe.test_rate == backfilled_rate) request.recipe.test_rate = 0;
    if (lookup_token(rows_.reference()->path, row.identity_path(), request) != token) return std::nullopt;
    return std::move(request.recipe);
}

void MainWindow::on_saved_found(SavedScoresFound&& found) {
    const auto row = rows_.index_of(found.path);
    if (!row) return;
    RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
    auto recorded = matching_recipe(row_data, found.token);
    if (!recorded) return;
    // Backfill file identity and remux stream hash off the UI thread for older saved results.
    if (!(recorded->test_rate > 0.0)) recorded->test_rate = found.result.distorted_info.fps;
    file_writes_->submit(
        QStringLiteral("identity %1").arg(text_of(row_data.path.stem())),
        [base = cache_folder(), source = rows_.reference()->path, distorted = row_data.identity_path(),
         recipe = std::move(*recorded), records = stream_records_, recognise = settings_.recognise_test_remuxes] {
            record_saved_files(base, source, distorted, recipe);
            if (recognise && streams_wanted(base, distorted)) {
                records->add(base, distorted);
            }
        });
    auto& scores = found.result.metric_results;
    auto saved_keys = scores.keys();
    metrics_.drop_hidden_planes(scores);
    const auto& previous = row_data.completed_run;
    if (previous && std::ranges::all_of(scores.keys(), [&](const auto& key) { return previous->result.has_metric(key); })) {
        return;  // This lookup would add nothing to the row.
    }
    auto run = std::make_shared<CompletedRun>();
    run->saved_keys = std::move(saved_keys);
    run->result = std::move(found.result);
    // Label and key by row_data.path (not the underlying media path) so variant rows stay distinct.
    run->result.distorted = row_data.path;
    run->label = text_of(row_data.path.stem());
    // Merge current probe metadata (start_offset, container, film grain, bitrate) into the saved result.
    const bool test_read = row_data.video_info.has_value();
    run->result.source_info.take_current_reading(*rows_.reference());
    if (row_data.options.resample_test) {
        run->result.distorted_info.take_current_reading(*rows_.reference());
    } else if (row_data.video_info) {
        run->result.distorted_info.take_current_reading(*row_data.video_info);
    }
    if (previous) {
        // Reuse graph_identity so the series keeps its color and visibility toggle in Metric Graphs.
        run->graph_identity = previous->graph_identity;
        const MetricResultSet& shown = previous->result.metric_results;
        for (const std::string& key : shown.keys()) {
            if (run->result.has_metric(key)) {
                continue;
            }
            run->result.metric_results.copy_from(shown, key);
        }
    }
    for (const std::string& key : run->result.metric_results.keys()) {
        row_data.metric_failures.erase(key);
    }
    run->from_saved_scores = true;
    row_data.completed_run = std::move(run);
    refresh_length_note();
    row_data.analysis_status = metrics_.has_requested_results(row_data) ? std::optional(RowState::cached) : std::nullopt;
    row_data.status_detail =
        scores_detail(row_data.completed_run->result) +
        app::tr("\nLoaded from a previous run (matching files and calculation settings) -- right-click to "
                "recompute.");
    if (row_data.options.resample_test) {
        set_resample_row_info(*row, *row_data.options.resample_test);
    } else if (!test_read) {
        row_data.video_info = row_data.completed_run->result.distorted_info;
        show_video_info(*row);
    }
    set_row_metrics(*row);
    // Feed Bitrate Viewer before Metric Graphs so the reference claims its series color first.
    std::vector<VideoInfo> files = rows_.scored_files(row_data);
    std::optional<std::filesystem::path> unread;
    if (!test_read && files.size() > 1) {
        // Video not probed yet: let BitratePanel load from its bitrate cache or probe by path.
        unread = files.back().path;
        files.pop_back();
    }
    bitrate_panel_->add_and_analyze(rows_.reference()->path, std::move(files));
    if (unread) {
        bitrate_panel_->add_files({*unread}, {}, true);
    }
    const std::shared_ptr<CompletedRun>& shown = row_data.completed_run;
    graph_panel_->add_run(graph_run_of(shown));
    result_tabs_->sync_frame_compare_soon();
}

void MainWindow::on_other_displays_found(OtherDisplaysFound&& found) {
    const auto row = rows_.index_of(found.path);
    if (!row) return;
    RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
    if (found.scores.empty() && row_data.cvvdp_elsewhere.empty()) return;
    // The display can be supplemental and therefore absent from the primary token.
    if (nlohmann::json(row_data.cvvdp.parameters()) != found.parameters ||
        !matching_recipe(row_data, found.token, found.backfilled_rate)) return;
    row_data.cvvdp_elsewhere = std::move(found.scores);
    set_row_metrics(*row);
}

void MainWindow::show_table_menu(const QPoint& position) {
    const std::set<int> selected = videos_->selected_rows();
    // Snapshot selection, reference, and run counter before entering menu.exec().
    const RowsModel::Held selected_rows = rows_.hold({selected.begin(), selected.end()});
    const QString reference = shown_source_path();
    const int runs_before = run_number_;
    QMenu menu(this);
    const QAction* recalculate = nullptr;
    if (!run_active_ && !selected.empty()) {
        recalculate = menu.addAction(app::tr("Recalculate selected metrics (ignore saved scores)"));
        menu.addSeparator();
    }
    const int clicked = videos_->table().rowAt(position.y());
    const std::shared_ptr<RowData> clicked_row =
        clicked >= 0 ? rows_[static_cast<std::size_t>(clicked)] : std::shared_ptr<RowData>();
    const bool scored = clicked_row && window_exports_->scored_video(*clicked_row).has_value();
    const bool in_selection = selected.size() > 1 && selected.contains(clicked);
    const std::vector<std::string> items = exported_items(settings_);
    const bool anything = !export_contents(items).isEmpty();
    QAction* this_video = nullptr;
    QAction* selected_videos = nullptr;
    if (in_selection) {
        const bool any_scored = std::any_of(selected.begin(), selected.end(), [this](int row) {
            return window_exports_->scored_video(*rows_[static_cast<std::size_t>(row)]).has_value();
        });
        selected_videos = menu.addAction(export_action_text(ExportScope::selected_videos, items));
        selected_videos->setEnabled(anything && any_scored);
    } else if (scored) {
        this_video = menu.addAction(export_action_text(ExportScope::this_video, items));
        this_video->setEnabled(anything);
    }
    menu.addSeparator();
    SavedResultsPanel::add_quick_grabs(
        menu, !window_exports_->export_menu_rows().empty(),
        [this](SavedResultsPanel::Export kind) { window_exports_->export_rows_as(kind); });
    const QAction* chosen = menu.exec(videos_->table().viewport()->mapToGlobal(position));
    if (chosen != nullptr && chosen == recalculate) {
        const std::vector<int> rows = rows_to_change(selected_rows);
        if (!rows.empty() && shown_source_path() == reference && run_number_ == runs_before) {
            recompute_rows(rows);
        }
    } else if (chosen != nullptr && chosen == this_video) {
        if (const std::optional<int> row = rows_.index_of(clicked_row.get())) {
            window_exports_->export_this_video(*row);
        }
    } else if (chosen != nullptr && chosen == selected_videos) {
        window_exports_->export_rows();
    }
}

void MainWindow::recompute_rows(const std::vector<int>& rows, bool forget_saved) {
    // Clears ticked metrics on `rows` (and deletes their cached entries when
    // `forget_saved` is true), leaving unticked metrics intact.
    ScoreChanges changes;
    const auto base = forget_saved ? cache_folder() : std::filesystem::path{};
    // Cancel active lookups so cleared scores are not repopulated; re-query unaffected rows below.
    auto interrupted = interrupt_lookups();
    std::set<std::filesystem::path::string_type> cleared;
    for (const int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        row_data.analysis_status.reset();
        const auto keys = metrics_.requested_metrics(row_data);
        drop_metric_results(row, keys, changes);
        if (!interrupted.empty()) cleared.insert(same_path_key(row_data.path));
        row_data.status_detail.clear();
        if (forget_saved && rows_.reference()) {
            auto request = analysis_request_of(row_data, with_planes(keys));
            // Remember the primary keys so fallback recipes cannot restore the cleared scores.
            auto& forgotten = row_data.forgotten_metrics[request.recipe.identity().dump()];
            forgotten.insert(keys.begin(), keys.end());
            file_writes_->submit(QStringLiteral("clear cached result for %1").arg(name_of(row_data.path)),
                                 [base, source = rows_.reference()->path, identity = row_data.identity_path(),
                                  request = std::move(request)] {
                                     clear_metrics(base, source, identity, request.recipe, request.metrics);
                                 });
        }
    }
    notify_done(ntr("Cleared {count} result -- make sure it is checked, then click Calculate metrics to recompute.",
                    "Cleared {count} results -- make sure they're checked, then click Calculate metrics to recompute.",
                    static_cast<long long>(rows.size())));
    show_score_changes(changes, true);
    std::erase_if(interrupted, [&](const auto& path) { return cleared.contains(same_path_key(path)); });
    start_cache_lookup(interrupted);
}

void MainWindow::on_saved_results_cleared() {
    interrupt_lookups();  // A posted hit may still be waiting even when no row shows scores yet.
    // After cache deletion in Settings, clear on-screen cached scores so the next run recomputes them.
    std::vector<int> scored;
    for (std::size_t row = 0; row < rows_.size(); ++row) {
        auto& item_row = *rows_[row];
        const bool had_displays = !item_row.cvvdp_elsewhere.empty();
        item_row.cvvdp_elsewhere.clear();
        if (!run_active_ && item_row.completed_run) {
            scored.push_back(static_cast<int>(row));  // Recompute also refreshes the display tooltip.
        } else if (had_displays) {
            set_row_metrics(static_cast<int>(row));
        }
    }
    if (!scored.empty()) {
        recompute_rows(scored, false);
    }
}

void MainWindow::show_score_changes(const ScoreChanges& changes, bool refresh_unscored) {
    if (changes.removed.empty() && changes.updated.empty() && !refresh_unscored) return;
    if (!changes.removed.empty()) graph_panel_->remove_by_identities(changes.removed, changes.paths);
    if (!changes.updated.empty()) result_tabs_->add_to_graph(changes.updated);
    result_tabs_->sync_frame_compare();
}

void MainWindow::drop_metric_results(int row, const std::vector<std::string>& keys, ScoreChanges& changes) {
    // Removes `keys` from a row's CompletedRun while preserving all other metrics.
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    for (const std::string& key : keys) {
        row_data.metric_failures.erase(key);
    }
    const std::shared_ptr<CompletedRun> run = row_data.completed_run;
    const auto dropped = [&keys](std::string_view key) {
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    };
    if (!run || std::none_of(keys.begin(), keys.end(), [&run](const std::string& key) {
            return run->result.has_metric(key);
        })) {
        set_row_metrics(row);
        return;
    }
    row_data.analysis_status.reset();
    if (std::ranges::all_of(run->result.metric_results.keys(), dropped)) {
        changes.removed.push_back(run->graph_identity);
        changes.paths.push_back(row_data.path);
        row_data.completed_run.reset();
        row_data.status_detail.clear();
    } else {
        // The graph can still hold the previous snapshot. Only the score series are shared.
        auto rest = std::make_shared<CompletedRun>(*run);
        for (const auto& key : keys) rest->result.metric_results.remove(key);
        for (const auto& [column, key] : metric_columns()) {
            if (dropped(key)) {
                rest->scores.erase(column);
                rest->identical.erase(column);
            }
        }
        rest->picture_shift.reset();
        row_data.completed_run = rest;
        changes.updated.push_back(std::move(rest));
    }
    set_row_metrics(row);
}

QString MainWindow::cvvdp_elsewhere_note(const RowData& row_data) const {
    // Builds the tooltip note listing cached CVVDP scores available under other display presets.
    std::vector<std::pair<CvvdpSettings, double>> others;
    for (const auto& [settings, score] : row_data.cvvdp_elsewhere) {
        if (!settings.same_as(row_data.cvvdp)) {
            others.emplace_back(settings, score);
        }
    }
    if (others.empty()) {
        return {};
    }
    std::stable_sort(others.begin(), others.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    QStringList lines;
    for (const auto& [settings, score] : others) {
        const std::optional<CvvdpPreset> preset = matching_cvvdp_preset(settings, settings_.cvvdp_presets_json);
        const QString name =
            preset ? preset_label(*preset)
                   : app::tr("Custom ({display})", {{"display", display_description(settings.display)}});
        lines.append(app::tr("• {name}{scaled}: {score:.3f} JOD",
                             {{"name", name},
                              {"scaled", settings.resize_to_display ? app::tr(", video scaled to fill it") : QString()},
                              {"score", score}}));
    }
    return app::tr("\n\nNo CVVDP score for this video's display yet. Saved for other displays (choose one in CVVDP "
                   "display to show it; they are not scores for this display):\n") +
           lines.join("\n");
}

}  // namespace vml::app
