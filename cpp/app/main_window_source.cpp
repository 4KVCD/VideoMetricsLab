// Reference video selection, asynchronous probing, drag-and-drop handling, and
// row invalidation when the reference changes.
#include "main_window.h"
#include "run_waits.h"
#include "run_status.h"
#include "result_tabs.h"
#include "remembered_videos.h"

#include <exception>
#include <utility>
#include <QDropEvent>
#include <QEvent>
#include <QFileInfo>
#include <QLabel>
#include <QLineEdit>
#include <QMouseEvent>
#include <QTimer>

#include "formatting.h"
#include "frame_compare_panel.h"
#include "graph_panel.h"
#include "i18n.h"
#include "label_widgets.h"
#ifdef VML_NATIVE_PLAYBACK
#include "native_backend.h"
#endif
#include "vml/film_grain_scoring.h"
#include "vml/platform/system.h"
#include "vml/time_format.h"
#include "window_helpers.h"

namespace vml::app {

// ------------------------------------------------------------------ Reference video

void MainWindow::on_browse_source() {
    const QString path =
        dialogs_.open_file_at(app::tr("Select reference video"), video_dialog_dir("reference"), QString());
    if (path.isEmpty() || reject_edit_during_run()) {
        return;
    }
    remember_video_dir("reference", path_of(path));
    choose_source(path_of(path));
}

void MainWindow::choose_source(const std::filesystem::path& path) {
    // Probes `path` asynchronously as the new reference (cancelling any prior probe).
    drop_opening_list_unless(path);
    waits_->drop();
    source_info_label_->setText(app::tr("Reading {name}\xE2\x80\xA6", {{"name", name_of(path)}}));
    try {
        start_read({text_of(path)}, StreamScan::every_codec,
                   {.probed = [this, path](const Probed& result) { on_source_probed(path, result); },
                    .lane_probed = [this] { on_source_lane_probed(); },
                    .rate_estimated = [this](const RateEstimated& rate) { on_rate_estimated(rate); }},
                   [this] { on_lane_probed(); });
        refresh_reading();
    } catch (const std::exception& error) {
        // No worker will send the normal failure or lane completion.
        refresh_reading();
        on_source_probed(path, Probed{text_of(path), {}, QString::fromUtf8(error.what())});
    }
}

void MainWindow::stop_reading_reference() {
    waits_->drop();
    read_batches_.cancel_reference();
}

void MainWindow::drop_opening_list_unless(const std::filesystem::path& reference) {
    if (opening_list_ && !same_path(reference, opening_list_->list.reference)) {
        opening_list_.reset();
    }
}

QString MainWindow::shown_source_path() const {
    return rows_.reference() ? text_of(rows_.reference()->path) : QString();
}

bool MainWindow::on_source_path_entered(bool asked) {
    // Parses a path typed/pasted into the reference box (stripping surrounding
    // quotes from Explorer's "Copy as path"). Ignored during runs or shutdown.
    if (run_active_ || closing_ || source_edit_->isReadOnly()) {
        return true;
    }
    QString text = source_edit_->text().trimmed();
    while (text.startsWith('"')) {
        text.remove(0, 1);
    }
    while (text.endsWith('"')) {
        text.chop(1);
    }
    text = text.trimmed();
    const QString shown = shown_source_path();
    if (text.isEmpty() || (!shown.isEmpty() && same_path(path_of(text), path_of(shown)))) {
        // Clicking Browse also finishes editing. Retire the pending read only when
        // the user explicitly returns to the current reference.
        if (!text.isEmpty() && source_edit_->isModified() && reading_reference()) {
            stop_reading_reference();
            drop_opening_list_unless(path_of(shown));
            show_source_label();
            refresh_reading();
        }
        source_edit_->setText(shown);
        return true;
    }
    const auto pending = read_batches_.pending_reference();
    if (!pending.isEmpty() && same_path(path_of(text), path_of(pending))) {
        return true;  // Already probing (editingFinished fires on both Enter and focus-out).
    }
    const std::filesystem::path path = path_of(text);
    if (!QFileInfo(text).isFile()) {
        // Only reject on explicit commit (Enter or Calculate metrics); focus-out keeps partial edits.
        if (asked || source_edit_->hasFocus()) {
            source_edit_->setText(shown_source_path());
            notify_failed(app::tr("No such video: {file}", {{"file", QFileInfo(text).fileName()}}),
                          app::tr("There is no file at {path}.", {{"path", text}}));
            return false;
        }
        return true;
    }
    choose_source(path);
    return true;
}

bool MainWindow::eventFilter(QObject* watched, QEvent* event) {
    // Handles Video Compare tab-hover pre-warming and file drops onto source_edit_
    // (intercepting QLineEdit's default URL-paste behavior).
    const QEvent::Type type = event->type();
#ifdef VML_NATIVE_PLAYBACK
    if (type == QEvent::MouseMove && watched == tabs_->tabBar() && !native_backend::loaded()) {
        const auto* move = static_cast<QMouseEvent*>(event);
        if (tabs_->tabBar()->tabAt(move->position().toPoint()) == tab_frame_compare) {
            frame_compare_panel_->prepare_playback();
        }
    }
#endif
    if (watched == source_edit_ && (type == QEvent::DragEnter || type == QEvent::DragMove || type == QEvent::Drop)) {
        auto* drop = static_cast<QDropEvent*>(event);
        // Cache dropped paths on DragEnter/Drop to avoid stat'ing disk on every DragMove.
        if (type != QEvent::DragMove) {
            reference_drop_ = FillColumnTable::dropped_files(drop->mimeData());
        }
        if (run_active_ || reference_drop_.size() != 1) {
            event->ignore();
            return true;
        }
        drop->setDropAction(Qt::CopyAction);
        drop->accept();
        if (type == QEvent::Drop) {
            // Defer handling until dropEvent returns so Explorer is not blocked (issue #202).
            const QString path = reference_drop_.front();
            QTimer::singleShot(0, this, [this, path] {
                if (run_active_) {
                    return;
                }
                if (const std::vector<std::filesystem::path> video = videos_of_drop({path}); !video.empty()) {
                    remember_video_dir("reference", video.front());
                    choose_source(video.front());
                }
            });
        }
        return true;
    }
    return QMainWindow::eventFilter(watched, event);
}

QString MainWindow::video_dialog_dir(const QString& kind) const {
    // Returns the last directory used for `kind` if it exists, falling back to the other kind.
    const std::string& own = kind == "reference" ? settings_.last_reference_dir : settings_.last_test_dir;
    const std::string& other = kind == "reference" ? settings_.last_test_dir : settings_.last_reference_dir;
    for (const std::string* folder : {&own, &other}) {
        if (!folder->empty() && QFileInfo(QString::fromStdString(*folder)).isDir()) {
            return QString::fromStdString(*folder);
        }
    }
    return {};
}

void MainWindow::remember_video_dir(const QString& kind, const std::filesystem::path& path) {
    std::string& setting = kind == "reference" ? settings_.last_reference_dir : settings_.last_test_dir;
    const std::string folder = platform::path_text(path.parent_path());
    if (folder != setting) {
        setting = folder;
        save_settings();  // Failures are logged silently (non-critical dialog state).
    }
}

void MainWindow::on_source_probed(const std::filesystem::path& path, const Probed& probed) {
    if (!probed.info) {
        source_edit_->setText(shown_source_path());
        show_source_label();
        // Cancel any deferred run waiting on this reference without flashing a "videos changed" note.
        waits_->stop_all();
        notify_failed(app::tr("Could not read {file}", {{"file", name_of(path_of(probed.path))}}),
                      tr_message(probed.error));
        return;
    }
    // Apply comparison-list or Settings film-grain preference if the reference has selectable grain.
    VideoInfo reference = *probed.info;
    const std::optional<bool> held = opening_list_ && same_path(path, opening_list_->list.reference)
                                         ? opening_list_->list.reference_film_grain
                                         : std::nullopt;
    const auto& previous = rows_.reference();
    const bool unchanged = previous && probed.stamp && probed.stamp == reference_stamp_ &&
                           same_file(previous->path, path);
    if (unchanged && previous->timed_raw && reference.frame_rate_unknown()) {
        reference.set_frame_rate(previous->fps);
    }
    const auto kept = unchanged ? previous->with_film_grain : std::nullopt;
    const auto with = film_grain_choice_on_read(held, kept, settings_.film_grain_default);
    if (with && film_grain_choosable(reference) && !reference.with_film_grain) {
        reference.with_film_grain = *with;
    }
    set_reference(reference, ReferenceFrom::its_read, probed.stamp);
    detect_bars_ahead();
}

namespace {

// A late bitrate estimate or a manually assigned raw frame rate does not replace a video.
bool changed_stream(const VideoInfo& before, const VideoInfo& after) {
    return before.width != after.width || before.height != after.height ||
           before.pix_fmt != after.pix_fmt || before.codec_name != after.codec_name ||
           (before.stream_bytes > 0 && after.stream_bytes > 0 && before.stream_bytes != after.stream_bytes) ||
           (before.nb_frames > 0 && after.nb_frames > 0 && before.nb_frames != after.nb_frames);
}

}  // namespace

void MainWindow::set_reference(const std::optional<VideoInfo>& reference, ReferenceFrom from,
                               std::optional<platform::FileStamp> stamp) {
    const std::filesystem::path path = reference ? reference->path : std::filesystem::path();
    if (from != ReferenceFrom::its_read) {  // choose_source() already stopped reads and checked opening_list_.
        stop_reading_reference();
        drop_opening_list_unless(path);
    }
    const auto& old = rows_.reference();
    const bool same = reference && old && same_file(old->path, path);
    const bool replaced = same && from == ReferenceFrom::its_read &&
                          ((stamp && reference_stamp_ && stamp != reference_stamp_) || changed_stream(*old, *reference));
    // Imported runs have no file stamp. The first actual read can retain the row setup,
    // but must verify scores through the normal saved-score lookup.
    const bool unverified = same && from == ReferenceFrom::its_read && (!stamp || !reference_stamp_);
    if (!same || replaced || unverified || from == ReferenceFrom::run_file) status_->reset_summary();
    reference_stamp_ = stamp;
    if (reference) {
        if (!same || replaced) {
            for (const auto& row : rows_) row->forgotten_metrics.clear();
        }
        if (replaced) clear_replaced_reference_alignment();
        rows_.set_reference(*reference);
    } else {
        rows_.clear_reference();
        refresh_reading();
    }
    reference_frame_rate_asked_ = false;
    source_edit_->setText(shown_source_path());
    show_source_label();
    if (from == ReferenceFrom::run_file) {
        source_info_label_->setText(app::tr("{media}, {bitrate}  ({duration})  [from saved run]",
                                            {{"media", media_info_string(*reference)},
                                             {"bitrate", bitrate_string(*reference)},
                                             {"duration", QString::fromStdString(format_hms(reference->duration, 1))}}));
    }
    check_rows_against_new_source(path, same && !replaced, replaced || unverified);
    result_tabs_->sync_frame_compare_soon();
    bitrate_viewer_follows_videos();
}

void MainWindow::show_source_label() {
    if (!rows_.reference()) {
        source_info_label_->setText(app::tr("No reference selected."));
        source_info_label_->setToolTip(QString());
        return;
    }
    const QString length = length_string(*rows_.reference());
    source_info_label_->setText(media_info_string(*rows_.reference()) + ", " + bitrate_string(*rows_.reference()) +
                                (length.isEmpty() ? QString() : "  (" + length + ")"));
    source_info_label_->setToolTip(film_grain_note(*rows_.reference()));
}

void MainWindow::check_rows_against_new_source(const std::filesystem::path& path, bool unchanged, bool invalidate) {
    // Drop synthetic resolution tests tied to the old reference, update automatic
    // CVVDP displays, invalidate scores from different references, and reload cache.
    std::vector<QString> dropped;
    if (!unchanged) dropped = remove_rows_owned_by_the_previous_source();
    follow_reference_cvvdp();  // Must run before cache lookup so CVVDP display keys match.
    const auto grain = rows_.reference() ? film_grain_route_identity(*rows_.reference()) : std::nullopt;
    // Most completed rows share one source. Resolve aliases once per group, never across switches.
    std::filesystem::path previous = path;
    bool matches = true;
    std::vector<int> stale;
    std::vector<std::filesystem::path> paths;
    paths.reserve(rows_.size());
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (row_data.options.resample_test && rows_.reference()) {
            row_data.video_info = *rows_.reference();
            set_resample_row_info(row, *row_data.options.resample_test);
        }
        paths.push_back(row_data.path);
        const auto& run = row_data.completed_run;
        if (rows_.reference() && run && run->result.source != previous) {
            previous = run->result.source;
            matches = same_file(previous, path);
        }
        if (invalidate || !rows_.reference() || !run || !matches || film_grain_route_identity(run->result.source_info) != grain) {
            stale.push_back(row);
        } else {
            set_row_metrics(row);
        }
    }
    invalidate_completed_results(stale);  // Also refreshes each invalidated row.
    start_cache_lookup(paths);
    notify_dropped_source_rows(dropped);
}

void MainWindow::notify_dropped_source_rows(const std::vector<QString>& dropped) {
    // Summarizes resolution tests and ranges/leads removed by a reference switch in the footer note.
    QStringList notes;
    QStringList tips;
    if (!dropped.empty()) {
        QStringList names;
        for (const QString& name : dropped) {
            names.append("  " + name);
        }
        const auto count = static_cast<long long>(dropped.size());
        notes.append(ntr("{count} resolution test removed: it was the previous reference's.",
                         "{count} resolution tests removed: they were the previous reference's.", count));
        tips.append(ntr("{count} resolution test belonged to the previous source and has been removed:\n\n",
                        "{count} resolution tests belonged to the previous source and have been removed:\n\n",
                        count) +
                    names.join("\n") + app::tr("\n\nAdd them again to test the new source."));
    }
    if (const QStringList lost = std::exchange(lost_pairings_, {}); !lost.isEmpty()) {
        const auto count = static_cast<long long>(lost.size());
        notes.append(ntr("{count} video's range or lead cleared: it was for the previous reference.",
                         "{count} videos' ranges or leads cleared: they were for the previous reference.", count));
        tips.append(app::tr("Cleared, as they were for the previous reference. Set them again if the new reference "
                            "needs them:") +
                    "\n\n" + lost.join("\n"));
    }
    removed_note_ = notes.join(" ");
    removed_note_tip_ = tips.join("\n\n");
    show_footer_note();
}

std::vector<QString> MainWindow::remove_rows_owned_by_the_previous_source() {
    // Removes synthetic resolution-test rows (whose target widths and identity
    // depend on the previous reference) and returns their names.
    std::vector<QString> removed;
    std::set<int, std::greater<>> rows;
    std::vector<std::string> lines;
    for (int row = static_cast<int>(rows_.size()) - 1; row >= 0; --row) {
        if (!rows_[static_cast<std::size_t>(row)]->options.resample_test) {
            continue;
        }
        if (const std::shared_ptr<CompletedRun>& run = rows_[static_cast<std::size_t>(row)]->completed_run) {
            lines.push_back(run->graph_identity);
        }
        removed.push_back(name_of(rows_[static_cast<std::size_t>(row)]->path));
        rows.insert(row);
    }
    graph_panel_->remove_by_identities(lines);
    videos_->remove_rows(rows);
    return removed;
}

void MainWindow::invalidate_completed_results(const std::vector<int>& rows,
                                              const std::optional<std::vector<std::string>>& keys,
                                              bool refresh_unscored) {
    ScoreChanges changes;
    for (int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (!keys) row_data.cvvdp_elsewhere.clear();
        if (keys && row_data.completed_run) {
            drop_metric_results(row, *keys, changes);
            continue;
        }
        row_data.analysis_status.reset();
        row_data.status_detail.clear();
        row_data.metric_failures.clear();
        if (auto run = std::exchange(row_data.completed_run, nullptr)) {
            changes.removed.push_back(run->graph_identity);
            changes.paths.push_back(row_data.path);
        }
        if (row_data.options.resample_test) {
            set_resample_row_info(row, *row_data.options.resample_test);
        }
        set_row_metrics(row);
    }
    show_score_changes(changes, refresh_unscored);
    refresh_length_note();
}

void MainWindow::show_reading(const QString& text) {
    reading_text_ = text;
    if (!run_active_ && !closing_ && !waits_->showing_status()) show_status(text);
}

void MainWindow::refresh_reading() {
    // Retired probes can still be winding down. Count only pending answers.
    const auto count = read_batches_.unread_count();
    if (count == 0) {
        const bool was_shown = !reading_text_.isEmpty() && status_label_->full_text() == reading_text_;
        reading_text_.clear();
        if (was_shown) refresh_idle_status();
    } else if (count == 1 && reading_reference()) {
        show_reading(app::tr("Reading reference video\xE2\x80\xA6"));
    } else {
        show_reading(ntr("Reading {count} video\xE2\x80\xA6", "Reading {count} videos\xE2\x80\xA6", count));
    }
}

void MainWindow::refresh_idle_status() {
    if (run_active_ || closing_ || waits_->showing_status()) return;
    if (reading_videos() && !reading_text_.isEmpty()) show_status(reading_text_);
    else if (!stream_check_status_.isEmpty()) show_status(stream_check_status_);
    else if (!stream_record_status_.isEmpty()) show_status(stream_record_status_);
    else show_status(run_summary_);
}

QString MainWindow::status_to_restore() const {
    // A wait can outlive a read, a remux check, a stream record, or a change of selection.
    // Resolve these messages when the wait ends, never from a stale snapshot.
    const QString text = status_label_->full_text();
    if (text == stream_check_status_ || text == stream_record_status_ || text == reading_text_ || text == run_summary_) {
        return {};
    }
    return text;
}

void MainWindow::restore_status(const QString& before) {
    if (closing_) return;
    if (!before.isEmpty()) show_status(before);
    else refresh_idle_status();
}

void MainWindow::on_source_lane_probed() {
    remembered_->changed();  // Persist now that probing finished.
    add_listed_variants();
    refresh_reading();
    on_table_selection_changed();
    // Defer modal frame-rate prompts out of the signal handler.
    QTimer::singleShot(0, this, [this] { ask_new_frame_rates(); });
}

}  // namespace vml::app
