// The window's saved scores (the Python app's MainWindow, its "persistent
// result cache" part): each row's scores looked up off the window's thread
// when it is added or the reference changes, a run's saved as it finishes,
// and the table's right-click menu: Recalculate, which forgets a row's, and
// Export results.
#include <QMenu>

#include <algorithm>
#include <filesystem>
#include <map>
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
#include "vml/append.h"
#include "vml/metric_cache.h"

// The window's text is app::tr's, as in main_window.cpp.
namespace vml::app {

std::filesystem::path MainWindow::cache_folder() const { return cache_folder_of(settings_); }

void MainWindow::use_saved_scores_settings() {
    // The black bars found are kept with the saved scores, in the folder
    // Settings names now, and a remuxed test video keeps its scores while
    // Settings' "Recognize scored test videos even after they're remuxed" is on.
    session_.use_saved_scores({cache_folder()});
    session_.recognise_test_remuxes(settings_.recognise_test_remuxes);
}

AnalysisRequest MainWindow::analysis_request_of(const RowData& row_data, bool with_their_planes) const {
    // The row's request as runs save it and lookups ask for it: one place,
    // so that a lookup never asks with other settings than a run saves under.
    // Its videos as the run's result gives them (save_job_result): a
    // resampled reference's test video is the reference itself. With
    // `with_their_planes`, its metrics' planes too, shown or not, as a run
    // saves them (with_planes).
    const VideoInfo source = rows_.reference().value_or(VideoInfo{});
    const VideoInfo distorted = row_data.options.resample_test ? source : row_data.video_info.value_or(VideoInfo{});
    const std::vector<std::string> keys = metrics_.requested_metrics(row_data);
    return analysis_request(row_data.options, with_their_planes ? with_planes(keys) : keys,
                            automatic_perceptual_backends, row_data.cvvdp, source, distorted);
}

std::shared_ptr<const RunFacts> MainWindow::saved_facts(const RowData& row_data, const ComparisonResult& shown) const {
    // The row's request as it is now (its saved scores answered it when
    // they were shown, and its ticks may have changed since), with the
    // videos as the run that saved them read them: their black bars were
    // kept under those (kept_crop_answer). A score the row shows was saved,
    // by the run that made it if not before.
    auto facts = std::make_shared<RunFacts>();
    facts->settings = VideoSettings{shown.source_info,           shown.distorted_info,          row_data.options,
                                    metrics_.requested_metrics(row_data), automatic_perceptual_backends, row_data.cvvdp};
    for (const std::string& key : facts->settings.metrics) {
        facts->metrics.emplace_back(key, shown.has_metric(key) ? MetricOutcome{metric_saved, ""}
                                                               : MetricOutcome{metric_not_run, "no saved score", "no_saved_score"});
    }
    return facts;
}

SavedScoresQuery MainWindow::saved_scores_query(const RowData& row_data) const {
    const AnalysisRequest request = analysis_request_of(row_data);
    const auto forgotten = row_data.forgotten_metrics.find(request.recipe.identity().dump());
    return {row_data.identity_path(), request, displayable_metric_specs(row_data.options, row_data.cvvdp),
            forgotten == row_data.forgotten_metrics.end() ? std::set<std::string>() : forgotten->second};
}

CancelToken MainWindow::start_lookup(SavedScoresLookup lookup, LookupAnswers answers, std::function<void()> finished) {
    return tasks_.run(
        session_.work(), TaskPool::When::later,
        [lookup = std::move(lookup), answers = std::move(answers)](const BackgroundTasks::Post& post,
                                                                   const CancelToken& cancel) {
            look_up_saved_scores(lookup, answers, post, cancel);
        },
        std::move(finished));
}

bool MainWindow::start_cache_lookup(const std::vector<std::filesystem::path>& paths) {
    // Looks for the saved scores of the rows `paths`. A newer lookup replaces
    // one under way, and the older one's answers are refused (lookups_):
    // which saved scores apply depends on the reference and on each row's
    // settings, as they are now. None as the window closes: a reading
    // started then would hold up the closing.
    if (paths.empty() || !rows_.reference() || !settings_.use_cache || closing_ || rows_.reference()->is_raw_stream()) {
        return false;  // a raw stream's scores are not saved (save_job_result)
    }
    // The rows the replaced lookup or remux check had not answered for are
    // asked about again, and so are those due a remux check (for the lookup
    // this one replaces). Asked only about `paths`, editing one row while the
    // saved scores load would leave the others empty, and calculated again in
    // full.
    std::vector<std::filesystem::path> asked = interrupt_lookups();
    append(asked, paths);
    append(asked, lookups_.take_stream_check_due());
    QStringList texts;
    std::map<QString, SavedScoresQuery> queries;
    std::vector<std::filesystem::path> looked_up;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        const QString text = text_of(row_data->path);
        const bool wanted = std::any_of(asked.begin(), asked.end(), [&](const std::filesystem::path& path) {
            return same_path(path, row_data->path);
        });
        if (!wanted || queries.contains(text)) {
            continue;  // rows removed meanwhile are not asked about
        }
        texts.append(text);
        queries.emplace(text, saved_scores_query(*row_data));
        looked_up.push_back(row_data->path);
    }
    if (texts.isEmpty()) {
        return false;
    }
    lookups_.look_up(
        {texts, cache_folder(), rows_.reference()->path, std::move(queries)}, std::move(looked_up),
        {.saved_found = [this](const SavedScoresFound& found) { on_saved_found(found); },
         .other_displays_found = [this](const OtherDisplaysFound& found) { on_other_displays_found(found); }},
        [this](bool was_current) { on_cache_lookup_finished(was_current); });
    return true;
}

void MainWindow::start_stream_check() {
    // The rows whose test stream began as a saved comparison's: read whole,
    // after the other rows' lookups, by a lookup of its own that nothing
    // waits for (a run cancels it: the row is calculated instead).
    if (!lookups_.stream_check_due() || lookups_.stream_checking() || !rows_.reference() || run_active_ || closing_ ||
        !settings_.use_cache || !session_.recognises_test_remuxes()) {
        return;  // the due rows stay due
    }
    QStringList texts;
    std::map<QString, SavedScoresQuery> queries;
    std::vector<std::filesystem::path> checked;
    for (const std::filesystem::path& path : lookups_.take_stream_check_due()) {
        const std::optional<int> row = row_index_of_path(path);
        if (!row) {
            continue;  // removed meanwhile
        }
        const RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
        const QString text = text_of(row_data.path);
        if (queries.contains(text)) {
            continue;
        }
        queries.emplace(text, saved_scores_query(row_data));
        texts.append(text);
        checked.push_back(row_data.path);
    }
    if (texts.isEmpty()) {
        return;
    }
    // Its answers are the lookup's it completes: refused once another
    // replaces it.
    lookups_.check_streams(
        {texts, cache_folder(), rows_.reference()->path, std::move(queries), true}, std::move(checked),
        {.saved_found = [this](const SavedScoresFound& found) { on_saved_found(found); },
         .other_displays_found = [this](const OtherDisplaysFound& found) { on_other_displays_found(found); },
         .stream_check_started =
             [this](const QString& path) {
                 show_stream_status(
                     app::tr("Checking whether {name} is a remux of a video already scored: "
                             "reading its stream\xE2\x80\xA6",
                             {{"name", name_of(path_of(path))}}));
             }},
        [this](bool was_current) { on_stream_check_finished(was_current); });
}

void MainWindow::cancel_stream_check() {
    if (lookups_.stream_checking()) {
        end_stream_status();
    }
    lookups_.cancel_stream_check();
}

void MainWindow::on_stream_check_finished(bool was_current) {
    on_lane_probed();
    if (was_current) {  // not one cancelled, whose status went with it
        end_stream_status();
    }
}

void MainWindow::show_stream_status(const QString& text) {
    if (run_active_) {
        return;  // the run's own status says what matters then
    }
    stream_status_ = text;
    show_status(text);
}

void MainWindow::end_stream_status() {
    if (!stream_status_.isEmpty() && status_label_->full_text() == stream_status_ && !run_active_) {
        show_status(app::tr("Ready."));
    }
    stream_status_.clear();
}

void MainWindow::reload_saved_scores(const std::vector<int>& rows) {
    // Looks the rows' saved scores up again after a change to what they ask
    // for (the Python app's _reload_cached_for_rows): scores saved since the
    // last lookup come back, and the rows of a lookup whose answers the
    // change made the window refuse are asked about again.
    std::vector<std::filesystem::path> paths;
    for (const int row : rows) {
        paths.push_back(rows_[static_cast<std::size_t>(row)]->path);
    }
    start_cache_lookup(paths);
}

std::vector<std::filesystem::path> MainWindow::interrupt_lookups() {
    // A lookup is under way until its end has come (on_cache_lookup_finished),
    // not until its task stops: answers it posted may still wait in the
    // queue, and are refused from now on.
    const bool checking = lookups_.stream_checking();
    std::vector<std::filesystem::path> interrupted = lookups_.interrupt();
    if (checking) {
        end_stream_status();  // the cancelled check's end will be no one's
    }
    return interrupted;
}

void MainWindow::on_cache_lookup_finished(bool was_current) {
    // A replaced lookup ends too (cancelled). A run waiting for saved scores
    // starts once none is under way: it waits for every lookup that replaced
    // the one it asked for, and not for one a Recalculate cancelled with none
    // after it (each lookup's end comes, cancelled or not).
    on_lane_probed();
    if (waits_->waiting_for_saved_scores() && !lookups_.looking_up()) {
        waits_->stop_waiting_for_saved_scores();
        on_run_clicked(false);  // the rows' saved scores are in: the run asked for starts
    }
    if (was_current && !lookups_.looking_up()) {
        start_stream_check();  // after the others, and not before a run
    }
}

void MainWindow::on_saved_found(const SavedScoresFound& found) {
    // Shows saved scores on their row, if they are still the answer for it:
    // a lookup not replaced (lookups_ refuses the others' answers), and the
    // token of the row's request as it is now (a file replaced, or the row's
    // settings changed, while they were read).
    if (!rows_.reference()) {
        return;
    }
    const std::optional<int> row = row_index_of_path(path_of(found.path));
    if (!row) {
        return;
    }
    RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
    if (row_data.video_info && row_data.video_info->frame_rate_unknown()) {
        return;  // a raw stream not yet given its rate: its saved scores are known by it (test_rate)
    }
    const AnalysisRequest request = analysis_request_of(row_data);
    if (lookup_token(rows_.reference()->path, row_data.identity_path(), request) != found.token) {
        return;
    }
    // A comparison saved by an older version has its files recorded now, so
    // that it is found when they move: off the window's thread and after the
    // lookup, whose numbers a 4K reference's seconds of decoding would hold up.
    // And its test stream, which no older version recorded, for a remux of it
    // to keep these scores (with Settings' "Recognize scored test videos even after they're remuxed"):
    // read as after a run's save, apart from the writes; queued only where
    // none is recorded, so a video whose stream is says nothing.
    // Recorded with the test video's rate, which a remux must have to be
    // found: a row is looked up as it is added, before its video is read, and
    // its request has no rate then; the saved comparison has its video's.
    ComparisonRecipe recorded = request.recipe;
    if (!(recorded.test_rate > 0.0)) {
        recorded.test_rate = found.result.distorted_info.fps;
    }
    file_writes_->submit(
        QStringLiteral("identity %1").arg(text_of(row_data.path.stem())),
        [base = cache_folder(), source = rows_.reference()->path, distorted = row_data.identity_path(),
         recipe = std::move(recorded), records = stream_records_, recognise = settings_.recognise_test_remuxes] {
            record_saved_files(base, source, distorted, recipe);
            if (recognise && streams_wanted(base, distorted)) {
                records->add(base, distorted);
            }
        });
    const std::shared_ptr<CompletedRun> previous = row_data.completed_run;
    auto run = std::make_shared<CompletedRun>();
    run->result = found.result;
    run->saved_keys = found.result.metric_results.keys();
    // Named after the row, as a run calculated now is: the label saved with
    // the scores is that of the file they were saved for, and the result's
    // path that of the file decoded, which a companion row (a film grain
    // twin, another display's CVVDP, the other scale direction) shares with
    // the video's own row. A run file exported from the row is loaded back
    // as that row, and its graph line is not taken for the video's own.
    run->result.distorted = row_data.path;
    run->label = text_of(row_data.path.stem());
    // Its planes as a run's: saved with their metrics, shown only where their
    // columns are (PSNR Y and SSIM Y beside PSNR and SSIM otherwise, and a
    // VMAF Y never asked for).
    metrics_.drop_hidden_planes(run->result.metric_results);
    // They answer the row's request as it is now (its token): its videos as
    // read and chosen now. Saved scores keep fewer details (the lead-in the
    // frame counts follow from, the container the export names), a result
    // saved before the film grain was known lacks it, and an older version
    // may have taken the whole file's bitrate (the BD-rate tab reads it). A
    // resolution test's test video is the reference; a row not read yet takes
    // its reading when it comes (set_row_info).
    const bool test_read = row_data.video_info.has_value();  // else set_row_info below gives it the saved details
    run->result.source_info.take_current_reading(*rows_.reference());
    if (row_data.options.resample_test) {
        run->result.distorted_info.take_current_reading(*rows_.reference());
    } else if (row_data.video_info) {
        run->result.distorted_info.take_current_reading(*row_data.video_info);
    }
    if (previous) {
        // The row's line updated in place: its colour, and whether it is
        // hidden, stay. Replaced under a new identity, they were
        // reset whenever a display switched back to had a saved CVVDP score.
        run->graph_identity = previous->graph_identity;
    }
    if (row_data.completed_run) {
        // The saved scores replace what the row shows when they hold
        // something it does not, ticked or not, as saved scores are shown
        // whatever is ticked. Those the row shows and they lack stay beside
        // them: a row showing a GPU SSIMULACRA2, then set to the CPU, never
        // gets it back from the saved scores, and every later answer, such
        // as a display switched to with a saved CVVDP, would be refused.
        const MetricResultSet& shown = row_data.completed_run->result.metric_results;
        const std::vector<std::string> saved = run->result.metric_results.keys();  // as shown: planes hidden dropped
        if (std::all_of(saved.begin(), saved.end(), [&shown](const std::string& key) { return shown.has(key); })) {
            return;
        }
        for (const std::string& key : shown.keys()) {
            if (run->result.has_metric(key)) {
                continue;
            }
            run->result.metric_results.copy_from(shown, key);
        }
    }
    for (const std::string& key : run->result.metric_results.keys()) {
        row_data.metric_failures.erase(key);  // a score now answers it
    }
    run->from_saved_scores = true;
    row_data.completed_run = std::move(run);
    refresh_length_note();  // scored already: compared
    row_data.analysis_status = metrics_.has_requested_results(row_data) ? std::optional(RowState::cached) : std::nullopt;
    row_data.status_detail =
        scores_detail(row_data.completed_run->result) +
        app::tr("\nLoaded from a previous run (matching files and calculation settings) -- right-click to "
                "recompute.");
    // The scores and crops come from the saved result, the video's details
    // from reading it now: an older result lacks tags a newer read has.
    if (row_data.options.resample_test) {
        set_resample_row_info(*row, *row_data.options.resample_test);
    } else {
        set_row_info(*row, row_data.video_info ? *row_data.video_info : found.result.distorted_info);
    }
    set_row_metrics(*row);
    // The Bitrate Viewer takes the pair, as a finished run's goes there
    // (on_job_finished): the videos reopened after a relaunch get their
    // scores here. Before the graph, so that the reference takes its colour
    // first, as after a run. A file whose bitrate was read before is not
    // read again, but taken as it was saved (bitrate_store.h), off the
    // window's thread.
    std::vector<VideoInfo> files = rows_.scored_files(row_data);
    std::optional<std::filesystem::path> unread;
    if (!test_read && files.size() > 1) {
        // Not read yet, its details are the saved scores', fewer than a
        // reading's: the panel takes its saved bitrate's, or reads them.
        unread = files.back().path;
        files.pop_back();
    }
    bitrate_panel_->add_and_analyze(files);
    if (unread) {
        bitrate_panel_->add_files({*unread}, {}, true);
    }
    // The graph kept in step as scores arrive, so that the tab shows them all
    // when opened.
    const std::shared_ptr<CompletedRun>& shown = row_data.completed_run;
    graph_panel_->add_run(graph_run_of(shown));
    result_tabs_->sync_frame_compare_soon();
}

void MainWindow::on_other_displays_found(const OtherDisplaysFound& found) {
    // Keeps CVVDP's scores saved for other displays, for the CVVDP cell.
    const std::optional<int> row = row_index_of_path(path_of(found.path));
    if (!row) {
        return;
    }
    RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
    if (row_data.video_info && row_data.video_info->frame_rate_unknown()) {
        return;  // as on_saved_found
    }
    if (nlohmann::json(row_data.cvvdp.parameters()) != found.parameters) {
        return;  // the row's display changed meanwhile: its own lookup follows
    }
    row_data.cvvdp_elsewhere = found.scores;
    set_row_metrics(*row);
}

void MainWindow::show_table_menu(const QPoint& position) {
    // The table's right-click menu: Recalculate for the selected rows, but
    // not during a run (it forgets saved scores and puts rows back to
    // calculate, which would fight the run using them); and the exports, at
    // any time.
    const std::set<int> selected = videos_->selected_rows();
    // Held over the menu, as is whose scores Recalculate is asked of: against this reference, and from before any
    // run that starts and ends meanwhile.
    const RowsModel::Held selected_rows = rows_.hold({selected.begin(), selected.end()});
    const QString reference = shown_source_path();
    const int runs_before = run_number_;
    QMenu menu(this);
    const QAction* recalculate = nullptr;
    if (!run_active_ && !selected.empty()) {
        recalculate = menu.addAction(app::tr("Recalculate selected metrics (ignore saved scores)"));
        menu.addSeparator();
    }
    // The rows selected, where the row clicked is one of several selected;
    // else the video clicked, once all its metrics are scored. Each of what
    // Settings' Exports include. Every video's is the tab bar's Export
    // panel's.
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
        // Usable where one of them has every ticked metric scored, or failed
        // on its run, as the export takes only those (export_rows).
        const bool any_scored = std::any_of(selected.begin(), selected.end(), [this](int row) {
            return window_exports_->scored_video(*rows_[static_cast<std::size_t>(row)]).has_value();
        });
        selected_videos = menu.addAction(export_action_text(ExportScope::selected_videos, items));
        selected_videos->setEnabled(anything && any_scored);
    } else if (scored) {
        this_video = menu.addAction(export_action_text(ExportScope::this_video, items));
        this_video->setEnabled(anything);
    }
    // Then the quick grabs (the save button's Save as...), of the same rows.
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
        if (const std::optional<int> row = row_index_of(clicked_row.get())) {
            window_exports_->export_this_video(*row);
        }
    } else if (chosen != nullptr && chosen == selected_videos) {
        window_exports_->export_rows();
    }
}

void MainWindow::recompute_rows(const std::vector<int>& rows, bool forget_saved) {
    // Forgets the saved scores of the rows' ticked metrics, so that the next
    // run calculates them again. Those of unticked metrics are neither
    // calculated again nor forgotten, and stay on show. Without
    // `forget_saved` the saved files are left alone: already gone.
    const std::filesystem::path base = cache_folder();  // now, not as each deletion runs
    // A lookup or remux check under way must not bring back the scores just
    // forgotten; the other rows it was asked about are asked about again
    // below.
    const std::vector<std::filesystem::path> interrupted = interrupt_lookups();
    for (const int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        row_data.analysis_status.reset();
        drop_metric_results(row, metrics_.requested_metrics(row_data));
        row_data.status_detail.clear();
        if (forget_saved && rows_.reference()) {
            file_writes_->submit(QStringLiteral("clear cached result for %1").arg(name_of(row_data.path)),
                                 [base, source = rows_.reference()->path, identity = row_data.identity_path(),
                                  request = analysis_request_of(row_data, true)] {
                                     // Their hidden planes too, which the run saves with them.
                                     clear_metrics(base, source, identity, request.recipe, request.metrics);
                                 });
            // Auto's saved scores (Source only) or the whole videos' (a
            // range) would answer them again (load_result).
            const ComparisonRecipe recipe = analysis_request_of(row_data).recipe;
            if (recipe.crop_mode == CropMode::source_only || recipe.range_start > 0 || recipe.range_end > 0) {
                const std::vector<std::string> keys = metrics_.requested_metrics(row_data);
                row_data.forgotten_metrics[recipe.identity().dump()].insert(keys.begin(), keys.end());
            }
        }
        // The Scaling cell for the row's settings again, not the cleared
        // result's crops. Not a resolution test's: its Info cell describes
        // the test, not a video.
        if (row_data.video_info && !row_data.options.resample_test) {
            set_row_info(row, *row_data.video_info);
        }
    }
    notify_done(ntr("Cleared {count} result -- make sure it is checked, then click Calculate metrics to recompute.",
                    "Cleared {count} results -- make sure they're checked, then click Calculate metrics to recompute.",
                    static_cast<long long>(rows.size())));
    result_tabs_->sync_frame_compare();
    std::vector<std::filesystem::path> others;
    for (const std::filesystem::path& path : interrupted) {
        if (std::none_of(rows.begin(), rows.end(),
                         [&](int row) { return same_path(rows_[static_cast<std::size_t>(row)]->path, path); })) {
            others.push_back(path);
        }
    }
    start_cache_lookup(others);
}

void MainWindow::on_saved_results_cleared() {
    // Settings' Delete... has deleted saved scores, those of its dates or all
    // (but any in use): the rows showing scores have their ticked metrics
    // calculated again by the next run, as its question said, rather than
    // skipped for the scores on show.
    // Not during a run (Settings is locked then; a clear asked for just
    // before it started): the run's rows are being calculated afresh.
    for (std::size_t row = 0; row < rows_.size(); ++row) {
        if (!rows_[row]->cvvdp_elsewhere.empty()) {
            rows_[row]->cvvdp_elsewhere.clear();  // the other displays' saved scores may have gone too
            set_row_metrics(static_cast<int>(row));
        }
    }
    if (run_active_) {
        return;
    }
    std::vector<int> scored;
    for (std::size_t row = 0; row < rows_.size(); ++row) {
        if (rows_[row]->completed_run) {
            scored.push_back(static_cast<int>(row));
        }
    }
    if (!scored.empty()) {
        recompute_rows(scored, false);
    }
}

void MainWindow::drop_metric_results(int row, const std::vector<std::string>& keys) {
    // Takes some of the row's scores away, keeping the rest on show.
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    for (const std::string& key : keys) {
        row_data.metric_failures.erase(key);
    }
    const std::shared_ptr<CompletedRun> run = row_data.completed_run;
    const auto dropped = [&keys](const std::string& key) {
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    };
    if (!run || std::none_of(keys.begin(), keys.end(), [&run](const std::string& key) {
            return run->result.has_metric(key);
        })) {
        set_row_metrics(row);
        return;
    }
    MetricResultSet kept;
    for (const std::string& key : run->result.metric_results.keys()) {
        if (dropped(key)) {
            continue;
        }
        kept.copy_from(run->result.metric_results, key);
    }
    row_data.analysis_status.reset();
    if (kept.empty()) {
        if (!graph_panel_->remove_by_identity(run->graph_identity)) {
            graph_panel_->remove_by_path(row_data.path);
        }
        row_data.completed_run.reset();
        row_data.status_detail.clear();
    } else {
        // A copy, not the result edited: the graph holds the old one.
        auto rest = std::make_shared<CompletedRun>();
        rest->result = run->result;
        rest->label = run->label;
        rest->result.metric_results = std::move(kept);
        // The same line, updated: under a new identity it took a new colour
        // and came back even if hidden.
        rest->graph_identity = run->graph_identity;
        rest->facts = run->facts;
        rest->record = run->record;
        rest->from_saved_scores = run->from_saved_scores;
        rest->saved_keys = run->saved_keys;
        graph_panel_->add_run(
            {std::shared_ptr<const ComparisonResult>(rest, &rest->result), rest->label, rest->graph_identity});
        row_data.completed_run = std::move(rest);
    }
    set_row_metrics(row);
    result_tabs_->sync_frame_compare();
}

QString MainWindow::cvvdp_elsewhere_note(const RowData& row_data) const {
    // For an empty CVVDP cell: the scores saved for other displays. A CVVDP
    // score holds for the display it was made for only, so a video whose
    // display differs from its earlier run's shows none: this says that one
    // exists, and which display shows it again.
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
