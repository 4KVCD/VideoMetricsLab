// Video Compare live playback coordination, zoom/color/timestamp controls,
// and seek widget synchronization.
#include "frame_compare_panel.h"
#include "frame_compare_parts.h"
#include "quick_save.h"
#include "widgets.h"

#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "i18n.h"
#include "text_panel.h"
#include "theme.h"
#include "video_compare_view.h"
#include "window_helpers.h"
#include "vml/app_log.h"
#include "vml/time_format.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

namespace {

// Stable identifier for an entry across score updates: its row key, or its
// comparison identity if it has no row.
const std::string& row_key(const FrameComparisonEntry& entry) { return entry.row.empty() ? entry.identity : entry.row; }

}  // namespace

bool FrameComparePanel::is_video_mode() const {
    // Use playback mode whenever the pair is playable (even when paused); fall
    // back to still frames for resolution tests, missing files, and raw streams.
    const FrameComparisonEntry* entry = current_entry();
    return entry != nullptr && VideoCompareView::can_play(entry->comparison, found_).first;
}

VideoCompareView& FrameComparePanel::ensure_video_view() {
    // Lazily created on the first playable pair.
    if (video_view != nullptr) {
        return *video_view;
    }
    auto* view = new VideoCompareView([this] { return host_.ffmpeg(); }, zoom_);
    view->set_found(found_);
    view->set_decoded_videos(decoded_videos_);
    connect(view, &VideoCompareView::position_changed, this, [this](int position) { on_video_position_changed(position); });
    connect(view, &VideoCompareView::playing_changed, this, [this](bool playing) { on_video_playing_changed(playing); });
    connect(view, &VideoCompareView::status_changed, this,
            [this](const PlaybackStatus& status) { on_video_status_changed(status); });
    view->set_audio_enabled(audio_checkbox->isChecked());
    content_stack_->addWidget(view);
    // Place the lazily created view in the tab order right after viewer, above the controls.
    QWidget::setTabOrder(viewer, view);
    // Forward shortcuts and mouse gestures from the view and its children.
    view->installEventFilter(this);
    for (QWidget* child : view->findChildren<QWidget*>()) {
        child->installEventFilter(this);
    }
    video_view = view;
    return *view;
}

void FrameComparePanel::load_current_video(std::optional<bool> playing) {
    // Loads the current pair into VideoCompareView, preserving play/pause unless specified.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        if (video_view != nullptr) {
            video_view->clear();
        }
        return;
    }
    VideoCompareView& view = ensure_video_view();
    show_unplayable_error({});  // Clear any prior unplayable message (e.g. file returned).
    // Apply cached black-bar crops if already detected.
    ensure_auto_crop(entry);
    entry = current_entry();
    seek_timer_->stop();
    cancel_frame_extracts();
    content_stack_->setCurrentWidget(&view);
    const bool play = playing.value_or(view.is_playing() || view.playback_requested());
    const double fps = entry->comparison.fps;
    const int position_ms = fps > 0 ? static_cast<int>(std::nearbyint(static_cast<double>(frame_) / fps * 1000)) : 0;
    std::vector<FrameComparison> series;
    played_rows_.clear();
    for (const FrameComparisonEntry& item : entries_) {
        if (VideoCompareView::can_play(item.comparison, found_).first) {
            series.push_back(item.comparison);
            played_rows_.push_back(row_key(item));
        }
    }
    if (!view.load(entry->comparison, position_ms, play, color_settings(), std::move(series),
                   source_resolution_combo->currentData().toBool())) {
        play_button->set_playing(false);
    } else if (!play && fps > 0 && std::abs(view.position() - position_ms) * fps > 500) {
        // Re-sync position if frame_ moved (> 0.5 frames) while viewing stills.
        view.set_position(position_ms);
    }
    view.show_source(showing_source_);
    update_enabled_state();
}

void FrameComparePanel::show_unplayable_error(const QString& why) {
    if (why == unplayable_) {
        return;
    }
    unplayable_ = why;
    if (advanced_info_panel_ != nullptr) {
        advanced_info_panel_->set_text(advanced_info_text());
    }
}

void FrameComparePanel::on_play_clicked() {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    VideoCompareView& view = ensure_video_view();
    if (const auto [available, reason] = VideoCompareView::can_play(entry->comparison, found_); !available) {
        show_unplayable_error(qt_text(reason));
        return;
    }
    const bool play = !view.playback_requested();
    // Log button press alongside current view state to diagnose ignored Play presses (issue #220).
    app_log::write(app_log::Level::info, "vml.playback",
                   std::string("Video Compare: ") + (play ? "Play" : "Pause") + " pressed (playing asked for: " +
                       (view.playback_requested() ? "yes" : "no") + ", playing: " +
                       (view.is_playing() ? "yes" : "no") + ", at frame " + std::to_string(frame_) + ")");
    loop_.set_paused_by_user(!play);
    if (play && loop_checkbox->isChecked() && frame_ == loop_.centre()) {
        // Starting playback right on the loop center: jump to loop start first.
        loop_jump_to_start();
    }
    view.set_playing(play);
}

void FrameComparePanel::on_video_position_changed(int position_ms) {
    // Sync seek widgets immediately when paused, or at 10 Hz while playing.
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr || !is_video_mode() || entry->comparison.fps <= 0) {
        return;
    }
    const auto frame = static_cast<long long>(std::nearbyint(position_ms / 1000.0 * entry->comparison.fps));
    follow_loop(frame);
    const long long bounded = std::clamp(frame, 0LL, static_cast<long long>(frame_spin->maximum()));
    if (bounded == frame_) {
        return;
    }
    frame_ = bounded;
    if (video_view != nullptr && video_view->is_playing()) {
        if (!position_timer_->isActive()) {
            position_timer_->start();
        }
        return;
    }
    show_video_position();
}

void FrameComparePanel::show_video_position() {
    // Update only the seek widgets and frame readout (header and color status do not change per frame).
    position_timer_->stop();
    syncing_video_position_ = true;
    sync_seek_widgets();
    update_frame_line();
    syncing_video_position_ = false;
}

void FrameComparePanel::on_video_playing_changed(bool playing) {
    play_button->set_playing(playing);
    // Keep the detailed status already set by VideoCompareView::playing_status;
    // flush any throttled position update immediately on pause.
    const bool video = is_video_mode();
    if (!playing && position_timer_->isActive()) {
        show_video_position();  // Show the exact paused frame immediately.
    } else if (video) {
        update_frame_line(video);
    }
    if (video) update_color_status(video);
    if (!playing) {
        restart_loop_at_end();
    }
}

void FrameComparePanel::on_video_status_changed(const PlaybackStatus& status) {
    // Full status goes to Advanced info; concise summary goes to the frame line.
    if (const auto* failed = std::get_if<playback::Failed>(&status); failed != nullptr && failed->video) {
        const std::optional<int> number = number_in_tab(*failed->video);
        if (!number) {
            return;  // Row was removed; keep the existing status.
        }
        playback_status_ = playback::Failed{number, failed->error};
    } else {
        playback_status_ = status;
    }
    if (advanced_info_panel_ != nullptr) {
        advanced_info_panel_->set_text(advanced_info_text());  // Live-update if open.
    }
    if (is_video_mode()) {
        update_color_status(true);
        // Refresh the frame line now so status changes (e.g. end-of-stream or decoder switch) appear immediately.
        update_frame_line(true);
    }
}

std::optional<int> FrameComparePanel::number_in_tab(int number) const {
    const auto played = static_cast<std::size_t>(number - 1);
    if (played >= played_rows_.size()) {
        return std::nullopt;
    }
    const auto found = std::ranges::find(entries_, played_rows_[played], row_key);
    return found != entries_.end() ? std::optional(static_cast<int>(found - entries_.begin()) + 1) : std::nullopt;
}

QString FrameComparePanel::advanced_info_text() const {
    if (!unplayable_.isEmpty()) {
        return tr_message(unplayable_);
    }
    return playback_status_ ? playback_details(*playback_status_).join(QLatin1Char('\n'))
                            : app::tr("Playback details will appear here when a video is loaded.");
}

void FrameComparePanel::open_advanced_info() {
    if (advanced_info_panel_ == nullptr) {
        advanced_info_panel_ = new TextPanel(app::tr("Advanced info"), this);
    }
    advanced_info_panel_->set_text(advanced_info_text());
    advanced_info_panel_->open_under(advanced_info_button);
}

QString FrameComparePanel::concise_playback_status() const {
    return playback_status_ ? playback_line(*playback_status_, audio_checkbox->isChecked()) : QString();
}

// ------------------------------------------------------------------ Controls

void FrameComparePanel::select_video(std::size_t index) {
    current_index_ = index;
    const QSignalBlocker blocker(video_combo);
    video_combo->setCurrentIndex(static_cast<int>(index));
}

void FrameComparePanel::on_video_selected(int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= entries_.size() ||
        static_cast<std::size_t>(index) == current_index_) {
        return;
    }
    current_index_ = static_cast<std::size_t>(index);
    show_chosen_video();
}

void FrameComparePanel::show_chosen_video() {
    ++generation_;
    show_unplayable_error({});
    apply_last_frame();  // Include the newly selected pair in the frame range.
    update_labels();
    update_enabled_state();  // Playable and still-only pairs enable different controls.
    reload_current_pair();
}

void FrameComparePanel::on_zoom_chosen(int index) {
    const QVariant chosen = zoom_combo->itemData(index);
    apply_zoom(chosen.isValid() ? std::optional(chosen.toDouble()) : std::nullopt);
}

void FrameComparePanel::apply_zoom(std::optional<double> factor) {
    // Fit-to-window (nullopt) or fixed zoom factor centered on the viewport.
    const bool changed = factor != zoom_.factor;
    zoom_.factor = factor;
    show_zoom();
    if (changed) {
        viewer->zoom_changed();
        if (video_view != nullptr) {
            video_view->zoom_changed();
        }
    }
}

void FrameComparePanel::show_zoom() {
    int index = -1;
    for (int item = 0; item < zoom_combo->count(); ++item) {
        const QVariant listed = zoom_combo->itemData(item);
        if (zoom_.factor ? listed.isValid() && listed.toDouble() == *zoom_.factor : !listed.isValid()) {
            index = item;
            break;
        }
    }
    if (index >= 0) {  // Every valid zoom factor is present in zoom_steps.
        zoom_combo->setCurrentIndex(index);
    }
}

void FrameComparePanel::on_color_mode_changed(int index) {
    const PreviewColorMode mode = preview_color_mode_from(color_mode_combo->itemData(index).toString().toStdString());
    if (mode == color_mode_) {
        return;
    }
    color_mode_ = mode;
    ++generation_;
    cancel_frame_extracts();
    update_labels();
    emit color_mode_changed(qt_text(std::string(preview_color_mode_value(mode))));
    show_or_request();
}

void FrameComparePanel::on_timestamp_committed() {
    const FrameComparisonEntry* entry = current_entry();
    if (entry == nullptr) {
        return;
    }
    double seconds = 0;
    try {
        seconds = parse_timestamp(timestamp_edit->text());
    } catch (const std::invalid_argument& error) {
        theme::style(timestamp_edit, "border: 1px solid {error_border};");
        timestamp_edit->setToolTip(QString::fromUtf8(error.what()));
        timestamp_error_ = true;
        return;
    }
    clear_timestamp_error();
    time_typing_ = false;  // Committed: allow playback sync to update the field again.
    // Round half-to-even and clamp before casting to avoid overflow on huge timestamps.
    const double frame = std::nearbyint(seconds * entry->comparison.fps);
    set_frame(static_cast<long long>(std::min(frame, static_cast<double>(frame_spin->maximum()))));
}

void FrameComparePanel::sync_seek_widgets(std::optional<long long> maximum) {
    {
        const QSignalBlocker spin_blocker(frame_spin);
        const QSignalBlocker slider_blocker(timeline);
        if (maximum) {
            frame_spin->setRange(0, static_cast<int>(*maximum));
            timeline->setRange(0, static_cast<int>(*maximum));
        }
        if (maximum || !(frame_typing_ && frame_spin->hasFocus())) {
            frame_spin->setValue(static_cast<int>(frame_));
        }
        timeline->setValue(static_cast<int>(frame_));
    }
    if (time_typing_ && timestamp_edit->hasFocus()) {
        return;
    }
    const FrameComparisonEntry* entry = current_entry();
    const double seconds =
        entry != nullptr && entry->comparison.fps > 0 ? static_cast<double>(frame_) / entry->comparison.fps : 0;
    const QSignalBlocker blocker(timestamp_edit);
    timestamp_edit->setText(qt_text(format_hms(seconds, 3)));
    clear_timestamp_error();  // Displayed timestamp is now valid.
}

void FrameComparePanel::clear_timestamp_error() {
    // Guarded because sync_seek_widgets() runs on every playback tick and
    // calling theme::style() unconditionally would restyle the widget each time.
    if (timestamp_error_) {
        timestamp_error_ = false;
        theme::style(timestamp_edit, "");
        timestamp_edit->setToolTip(app::tr("Enter seconds, M:SS, or H:MM:SS.sss"));
    }
}

void FrameComparePanel::update_enabled_state() {
    const bool available = !entries_.empty();
    for (QWidget* widget : std::initializer_list<QWidget*>{video_combo, frame_spin, timestamp_edit, timeline,
                                                          previous_frame_button, next_frame_button}) {
        widget->setEnabled(available);
    }
    const bool several = entries_.size() > 1;
    previous_video_button->setEnabled(several);
    next_video_button->setEnabled(several);
    const bool playable = is_video_mode();
    play_button->setEnabled(available && playable);
    audio_checkbox->setEnabled(available && playable);
    loop_checkbox->setEnabled(available && playable);
    refresh_loop_frames();  // Recompute loop span at the current pair's frame rate.
    save_still_button->refresh();
    source_resolution_combo->setEnabled(playable);
    color_mode_combo->setEnabled(available);
}


}  // namespace vml::app
