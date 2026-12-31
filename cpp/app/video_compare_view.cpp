#include "video_compare_view.h"

#include <QtConcurrent/QtConcurrentRun>
#include <QEvent>
#include <QGuiApplication>
#include <QPainter>
#include <QPaintEvent>
#include <QPointer>
#include <QTimer>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#ifdef VML_NATIVE_PLAYBACK
#include "native_backend.h"
#endif
#include "vml/native_playback.h"
#include "video_surround.h"
#include "vml/gpu_frames.h"
#include "vml/app_log.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/video_playback.h"
#include "window_helpers.h"

#ifdef _WIN32
#include <dwmapi.h>  // DwmFlush
#endif

namespace vml::app {

namespace {

// Tick intervals: fast while playing/seeking/buffering, slower once paused
// and settled (running at 10 ms while idle would burn 2–4% of a core).
constexpr int busy_tick_ms_default = 10;
constexpr int settled_tick_ms = 100;
const QColor background = video_surround();  // black surround (video_surround.h)

}  // namespace

// --------------------------------------------------------------- StreamSurface

StreamSurface::StreamSurface(VideoCompareView* view)
    : PannableFrame(
          view, [view] { return view->can_drag_frame(); }, [view](QPointF moved) { view->drag_frame(moved); }),
      view_(view) {
    // Route clicks/focus to VideoCompareView so the video area is one Tab stop.
    setFocusProxy(view);
    // Fully opaque paint; skip Qt's background erase.
    setAttribute(Qt::WA_OpaquePaintEvent);
}

void StreamSurface::set_frame(FramePixels pixels, Size size) {
    // Defer QImage construction until paintEvent so covered surfaces pay nothing.
    pixels_ = std::move(pixels);
    size_ = size;
    image_.reset();
}

void StreamSurface::clear_frame() {
    pixels_.reset();
    size_ = {0, 0};
    image_ = QImage();
    update();
}

void StreamSurface::update_frame() {
    if (drawn_ && drawn_->first == drawn_key()) {
        update(drawn_->second);
    } else {
        update();
    }
}

StreamSurface::DrawnKey StreamSurface::drawn_key() const {
    return {width(), height(), devicePixelRatioF(), size_.first, size_.second};
}

QImage& StreamSurface::frame_image() {
    if (!image_) {
        // Use RGBX8888 (opaque) instead of RGBA8888 so QPainter blits without alpha blending.
        image_ = pixels_ ? QImage(pixels_->data(), size_.first, size_.second, size_.first * 4, QImage::Format_RGBX8888)
                         : QImage();
    }
    return *image_;
}

void StreamSurface::paintEvent(QPaintEvent* event) {
    QPainter painter(this);
    QImage& image = frame_image();
    drawn_.reset();
    if (image.isNull() || !view_->fitted()) {
        painter.fillRect(rect(), background);
        if (!image.isNull()) {
            if (const std::optional<Placement> place = view_->zoom_placement(size_)) {
                image.setDevicePixelRatio(1.0);
                painter.drawImage(QRectF(place->x, place->y, place->width, place->height), image);
            }
        }
        return;
    }
    // Fit on whole device pixels. If the decoded frame is already within 2 px
    // (even-dimension rounding), blit 1:1 without rescaling. Overlap letterbox
    // bars by 1 px under the frame so fractional DPR rounding leaves no seam.
    const double ratio = devicePixelRatioF();
    const auto view_w = static_cast<int>(std::nearbyint(width() * ratio));
    const auto view_h = static_cast<int>(std::nearbyint(height() * ratio));
    const double scale = std::min(static_cast<double>(view_w) / size_.first, static_cast<double>(view_h) / size_.second);
    auto w = static_cast<int>(std::nearbyint(size_.first * scale));
    auto h = static_cast<int>(std::nearbyint(size_.second * scale));
    if (w - size_.first >= 0 && w - size_.first <= 2 && h - size_.second >= 0 && h - size_.second <= 2) {
        w = size_.first;
        h = size_.second;
    }
    const int x = (view_w - w) / 2;
    const int y = (view_h - h) / 2;
    drawn_ = std::pair(drawn_key(), QRectF(x / ratio, y / ratio, w / ratio, h / ratio).toAlignedRect());
    if (!drawn_->second.contains(event->rect())) {  // skip bars when update_frame() only dirtied the image rect
        std::vector<QRect> bars;
        if (x > 0) {
            bars.emplace_back(0, 0, x + 1, view_h);
        }
        if (x + w < view_w) {
            bars.emplace_back(x + w - 1, 0, view_w - x - w + 1, view_h);
        }
        if (y > 0) {
            bars.emplace_back(0, 0, view_w, y + 1);
        }
        if (y + h < view_h) {
            bars.emplace_back(0, y + h - 1, view_w, view_h - y - h + 1);
        }
        for (const QRect& bar : bars) {
            painter.fillRect(QRectF(bar.x() / ratio, bar.y() / ratio, bar.width() / ratio, bar.height() / ratio),
                             background);
        }
    }
    if (w == size_.first && h == size_.second) {
        image.setDevicePixelRatio(ratio);
        painter.drawImage(QPointF(x / ratio, y / ratio), image);
    } else {  // decoded at previous size while resize debounce is pending
        image.setDevicePixelRatio(1.0);
        painter.drawImage(QRectF(x / ratio, y / ratio, w / ratio, h / ratio), image);
    }
}

// ----------------------------------------------------------- VideoCompareView

bool VideoCompareView::can_drag_frame() const {
    const std::optional<ZoomContext> context = zoom_context();
    return context && zoom_.factor && zoom_.can_drag(context->view, context->frame, context->ratio);
}

void VideoCompareView::drag_frame(QPointF moved) {
    if (const std::optional<ZoomContext> context = zoom_context();
        context && zoom_.drag(moved.x(), moved.y(), context->view, context->frame, context->ratio)) {
        zoom_changed();
    }
}

VideoCompareView::VideoCompareView(std::function<std::string()> ffmpeg, Zoom& zoom, QWidget* parent)
    : QWidget(parent), ffmpeg_(std::move(ffmpeg)), zoom_(zoom), decoded_videos_(default_compare_decoded_videos) {
    setFocusPolicy(Qt::StrongFocus);
    setAutoFillBackground(true);
    QPalette palette = this->palette();
    palette.setColor(QPalette::Window, background);
    setPalette(palette);
    setProperty("keeps_its_palette", true);  // preserve black surround across theme changes (theme.cpp)
    make_decoder = [this](const FrameComparison& comparison, FrameSide side, long long start_frame,
                          const PreviewColorSettings& colors, std::optional<Size> maximum, QObject* owner) {
        return new StreamDecodeWorker(ffmpeg_(), comparison, side, start_frame, colors, std::nullopt, maximum, owner);
    };
    ask_repeats = [](const std::string& ffprobe, const std::filesystem::path& file) {
        return timestamps_repeat_early(ffprobe, file);
    };
    clock = seconds_now;
    // Debounce resize events before restarting FFmpeg decoders at the new size.
    resize_timer_ = new QTimer(this);
    resize_timer_->setSingleShot(true);
    resize_timer_->setInterval(300);
    connect(resize_timer_, &QTimer::timeout, this, [this] { follow_decode_size(); });
    // Precise timer for half-frame playback ticks.
    pool_timer_ = new QTimer(this);
    pool_timer_->setTimerType(Qt::PreciseTimer);
    pool_timer_->setInterval(busy_tick_ms_default);
    connect(pool_timer_, &QTimer::timeout, this, [this] { tick(); });
    source_surface_ = new StreamSurface(this);
    distorted_surface_ = new StreamSurface(this);
    source_surface_->hide();
    distorted_surface_->hide();
}

VideoCompareView::~VideoCompareView() {
    stop_playback();
    stopping_.wait();
}

void VideoCompareView::resizeEvent(QResizeEvent* event) {
    for (StreamSurface* surface : {source_surface_, distorted_surface_}) {
        surface->setGeometry(rect());
        surface->refresh_cursor();
    }
    if (native_pool_) {
        native_pool_->resize();
    }
    if (pool_active_) {
        resize_timer_->start();
    }
    QWidget::resizeEvent(event);
}

bool VideoCompareView::event(QEvent* event) {
    // Moving to a monitor with a different DPR changes device-pixel dimensions.
    if (event->type() == QEvent::DevicePixelRatioChange) {
        if (pool_active_) {
            resize_timer_->start();
        }
        if (native_pool_) {
            native_pool_->resize();
        }
    }
    if (event->type() == QEvent::Paint && reveal_after_paint_) {
        // Reveal the native child surface after this paint reaches DWM; without
        // DwmFlush(), Windows shows the child surface 2 frames early over the
        // previous tab at 120 fps.
        reveal_after_paint_ = false;
        QTimer::singleShot(0, this, [this, show = shows_] {
            if (native_pool_ && on_screen_ && show == shows_) {
#ifdef _WIN32
                // Offscreen paints never reach the desktop compositor.
                if (QGuiApplication::platformName() != QStringLiteral("offscreen")) DwmFlush();
#endif
                native_pool_->reveal();
            }
        });
    }
    return QWidget::event(event);
}

void VideoCompareView::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    on_screen_ = true;
    if (has_native_backend()) {
        // Defer revealing the native surface until after the first paint.
        ++shows_;
        reveal_after_paint_ = true;
        update();
    }
    if (pool_active_ || native_pool_) {
        wake();
    }
}

void VideoCompareView::hideEvent(QHideEvent* event) {
    // Pause the tick timer while hidden so idle polling doesn't burn 2–4% CPU.
    on_screen_ = false;
    pool_timer_->stop();
    reveal_after_paint_ = false;
    if (native_pool_) {
        native_pool_->conceal();
    }
    QWidget::hideEvent(event);
}

void VideoCompareView::wake() {
    // Switch to busy tick rate if on screen, without resetting an already-active
    // busy timer (dragging the scrubber would otherwise starve ticks).
    const int busy = busy_tick_ms();
    if (on_screen_ && !(pool_timer_->isActive() && pool_timer_->interval() == busy)) {
        pool_timer_->start(busy);
    }
}

void VideoCompareView::pace(bool settled) {
    const int interval = settled ? settled_tick_ms : busy_tick_ms();
    if (pool_timer_->interval() != interval) {
        pool_timer_->setInterval(interval);
    }
}

int VideoCompareView::busy_tick_ms() const {
    // Tick at half a frame interval while playing (e.g. 4 ms at 120 fps), capped at 10 ms.
    const double fps = wanted_playing_ && !series_.empty() ? series_.front().fps : 0;
    return fps > 0 ? std::max(2, std::min(busy_tick_ms_default, static_cast<int>(500 / fps))) : busy_tick_ms_default;
}

// ----------------------------------------------------------------------- Zoom

std::optional<VideoCompareView::ZoomContext> VideoCompareView::zoom_context(std::optional<Size> frame) const {
    if (series_.empty()) {
        return std::nullopt;
    }
    const Size reference = comparison_dimensions(selected_pair());
    if (reference.first <= 0 || reference.second <= 0) {
        return std::nullopt;
    }
    const Size size = frame.value_or(reference);
    return ZoomContext{{width(), height()},
                       {size.first, size.second},
                       devicePixelRatioF() * size.first / reference.first};
}

std::optional<Placement> VideoCompareView::zoom_placement(Size frame) const {
    const std::optional<ZoomContext> context = zoom_context(frame);
    return context ? std::optional(zoom_.placement(context->view, context->frame, context->ratio)) : std::nullopt;
}

void VideoCompareView::zoom_changed() {
    if (native_pool_) {
        try {
            native_pool_->place();
        } catch (const std::exception& error) {
            native_failed(error);
        }
        return;
    }
    // When zoomed in, decode FFmpeg streams at full comparison resolution.
    follow_decode_size();
    for (StreamSurface* surface : {source_surface_, distorted_surface_}) {
        surface->refresh_cursor();
        surface->update();
    }
}

std::optional<Size> VideoCompareView::wanted_maximum() const {
    // When fit-to-view, cap FFmpeg decode size to the viewport's device pixels
    // (faster and cleaner scaling than QPainter); when zoomed, decode full size.
    if (zoom_.factor) {
        return std::nullopt;
    }
    const double ratio = devicePixelRatioF();
    return Size{std::max(2, static_cast<int>(std::nearbyint(width() * ratio))),
                std::max(2, static_cast<int>(std::nearbyint(height() * ratio)))};
}

void VideoCompareView::follow_decode_size() {
    if (!pool_active_) {
        return;
    }
    const std::optional<Size> wanted = wanted_maximum();
    if (wanted == pool_maximum_) {
        return;
    }
    if (decode_size_changes(wanted)) {
        // Keep the current frame visible while new decoders warm up (avoids a
        // 1–2 s black flash at 4K).
        stop_playback(true);
        start_ffmpeg(wanted_playing_, true);
    } else {
        pool_maximum_ = wanted;  // output dimensions unchanged; keep decoding
    }
}

bool VideoCompareView::decode_size_changes(std::optional<Size> maximum) const {
    // True if changing the max cap alters the decoded dimensions of any active stream.
    if (series_.empty() || maximum == pool_maximum_) {
        return false;
    }
    std::vector<FrameComparison> decoded;
    for (const WantedVideo& wanted : desired_) {
        decoded.push_back(wanted.comparison);
    }
    if (decoded.empty()) {
        decoded = {selected_pair(), source_recipe()};
    }
    return std::any_of(decoded.begin(), decoded.end(), [&](const FrameComparison& comparison) {
        return playback_dimensions(comparison, maximum) != playback_dimensions(comparison, pool_maximum_);
    });
}

// ------------------------------------------------------------------- Playback

bool VideoCompareView::found_on_disk(const std::filesystem::path& path) {
    std::error_code error;
    return std::filesystem::is_regular_file(path, error);
}

std::pair<bool, std::string> VideoCompareView::can_play(const FrameComparison& comparison, const Found& found) {
    if (comparison.resample_target) {
        return {false,
                "Video playback is unavailable for synthetic resolution tests; their processed frames are displayed "
                "automatically."};
    }
    for (const FrameSide side : {FrameSide::source, FrameSide::distorted}) {
        const std::filesystem::path& path = frame_input_path(comparison, side);
        if (!found(path)) {
            return {false, "Video file is missing: " + platform::path_text(path)};
        }
    }
    if (const std::optional<std::string> problem =
            untimed_pair_problem(comparison.source_info, comparison.distorted_info)) {
        return {false, *problem};
    }
    return {true, ""};
}

// Native presentation can change crops without replacing the decoder.
static bool same_playback_inputs(const FrameComparison& a, const FrameComparison& b) {
    if (a.distorted_info.path != b.distorted_info.path || a.source_info.path != b.source_info.path) return false;
    if (a == b) return true;
    // Copy non-playback metadata from `a` onto a copy of `b`, then compare.
    const auto as_a = [](VideoInfo& info, const VideoInfo& from) {
        info.take_bit_rate(from);
        info.level = from.level;
        info.writing_library = from.writing_library;
        info.encoder = from.encoder;
        info.encoder_settings = from.encoder_settings;
        // Container name only affects playback via raw-stream, rawvideo, and
        // packet-seeking behavior; ignore cosmetic container differences.
        if (info.is_raw_stream() == from.is_raw_stream() &&
            (info.format_name == "rawvideo") == (from.format_name == "rawvideo") &&
            seeks_to_any_packet(info) == seeks_to_any_packet(from)) {
            info.format_name = from.format_name;
        }
    };
    FrameComparison alike = b;
    alike.source_crop = a.source_crop;
    alike.distorted_crop = a.distorted_crop;
    alike.auto_crop_pending = a.auto_crop_pending;
    as_a(alike.source_info, a.source_info);
    as_a(alike.distorted_info, a.distorted_info);
    return alike == a;
}

bool VideoCompareView::plays_alike(const FrameComparison& a, const FrameComparison& b) {
    return a.auto_crop_pending == b.auto_crop_pending && a.source_crop == b.source_crop &&
           a.distorted_crop == b.distorted_crop && same_playback_inputs(a, b);
}

bool VideoCompareView::crops_change_nothing(const FrameComparison& pending, const FrameComparison& cropped) {
    const Size size = comparison_dimensions(pending);
    if (size != comparison_dimensions(cropped)) {
        return false;
    }
    for (const auto& [info, crop] : {std::pair(&cropped.source_info, &cropped.source_crop),
                                     std::pair(&cropped.distorted_info, &cropped.distorted_crop)}) {
        if (*crop && !(*crop)->is_noop(info->width, info->height)) {
            return false;
        }
        if (would_distort(pending, *info, std::nullopt, size.first, size.second)) {
            return false;
        }
    }
    return same_playback_inputs(pending, cropped);
}

std::vector<std::optional<int>> VideoCompareView::matched_pairs(const std::vector<FrameComparison>& playing,
                                                                std::span<const FrameComparison> wanted) {
    std::vector<std::optional<int>> places(wanted.size());
    // Rows can have the same path but different settings. Retain original order within
    // each path, and retire a match so its decoder is never assigned to two new rows.
    std::multimap<std::filesystem::path, int> available;
    for (std::size_t i = 0; i < playing.size(); ++i) {
        available.emplace(playing[i].distorted_info.path, static_cast<int>(i));
    }
    for (std::size_t index = 0; index < wanted.size(); ++index) {
        const auto [first, last] = available.equal_range(wanted[index].distorted_info.path);
        for (auto match = first; match != last; ++match) {
            const auto& old = playing[static_cast<std::size_t>(match->second)];
            if (same_playback_inputs(old, wanted[index])) {
                places[index] = match->second;
                available.erase(match);
                break;
            }
        }
    }
    return places;
}

int VideoCompareView::position() const {
    if (series_.empty() || selected_pair().fps <= 0) {
        return 0;
    }
    return static_cast<int>(std::nearbyint(static_cast<double>(frame_) / selected_pair().fps * 1000));
}

std::vector<QThread*> VideoCompareView::live_workers() const {
    std::vector<QThread*> live = stopping_.running();
    for (const auto& [key, video] : pool_) {
        if (video.decoder->isRunning()) {
            live.push_back(video.decoder);
        }
    }
    return live;
}

bool VideoCompareView::load(const FrameComparison& comparison, int position_ms, bool playing,
                            const PreviewColorSettings& colors, std::vector<FrameComparison> series,
                            bool source_native) {
    if (const auto [available, reason] = can_play(comparison, found_); !available) {
        clear();
        emit status_changed(playback::CannotPlay{QString::fromStdString(reason)});
        return false;
    }
    const auto found = std::ranges::find(series, comparison);
    const int selected = found == series.end() ? 0 : static_cast<int>(found - series.begin());
    if (found == series.end()) series = {comparison};
    // Keep the current decoders for equivalent inputs and no-op crop updates.
    const auto reusable = [](const FrameComparison& playing, const FrameComparison& wanted) {
        return plays_alike(playing, wanted) ||
               (playing.auto_crop_pending && !wanted.auto_crop_pending && crops_change_nothing(playing, wanted));
    };
    const bool same_settings = colors_ == colors && source_native_ == source_native;
    if (same_settings && std::ranges::equal(series_, series, reusable)) {
        // Switching test videos within the same series: keep decoders running.
        const int timestamp = position();
        const bool changed = selected_ != selected;
        selected_ = selected;
        frame_ = playback_frame_at_ms(timestamp, comparison.fps);
        if (native_pool_) {
            if (changed) {
                try {
                    native_pool_->sync(selected);
                } catch (const std::exception& error) {
                    native_failed(error);
                    return true;
                }
            }
            set_playing(playing);
            return true;
        }
        if (pool_active_) {
            if (changed) {
                distorted_surface_->clear_frame();
                sync_pool();
                timeline_.clear_picture();
                tick();
                wake();
            }
            if (playing != wanted_playing_) {
                set_playing(playing);
            }
            return true;
        }
        if (changed) {
            restart_decoder(playing);
        }
        return true;
    }
    std::vector<std::optional<int>> previous;
    if (native_pool_ && same_settings) {
        previous = matched_pairs(series_, series);
    }
    const int timestamp = position();
    series_ = std::move(series);
    selected_ = selected;
    // The shortest video sets the end for the entire list. Compute it once, not on each tick.
    last_frame_seconds_.reset();
    for (const auto& item : series_) {
        if (item.frame_count > 0 && item.fps > 0) {
            const double last = static_cast<double>(item.frame_count) / item.fps - 1 / series_.front().fps;
            if (!last_frame_seconds_ || last < *last_frame_seconds_) last_frame_seconds_ = last;
        }
    }
    if (!previous.empty() && previous[static_cast<std::size_t>(selected)]) {
        // The selected pair is still decoding. NativePool sees the updated series before redrawing.
        frame_ = playback_frame_at_ms(timestamp, selected_pair().fps);
        try {
            native_pool_->set_series(selected, previous);
        } catch (const std::exception& error) {
            native_failed(error);
            return true;
        }
        set_playing(playing);
        return true;
    }
    repeats_asked_.clear();  // fresh load: allow re-probing previously failed files
    source_native_ = source_native;
    colors_ = colors;
    frame_ = playback_frame_at_ms(position_ms, selected_pair().fps);
    wanted_playing_ = playing;
    restart_decoder(playing);
    return true;
}

void VideoCompareView::clear() {
    log_playback("stopped (nothing to play)");
    wanted_playing_ = false;
    is_playing_ = false;
    stop_playback();
    // A stop notification can synchronously load the next comparison.
    series_.clear();
    last_frame_seconds_.reset();
    repeats_asked_.clear();
    playing_status();
    emit playing_changed(false);
}

void VideoCompareView::set_position(int position_ms) {
    if (native_pool_) {
        native_pool_->seek(position_ms);
        frame_ = native_pool_->frame();
        wake();
        return;
    }
    if (series_.empty() || selected_pair().fps <= 0) {
        return;
    }
    frame_ = std::max(0LL, playback_frame_at_ms(position_ms, selected_pair().fps));
    // A paused FFmpeg worker has a short history and a queue of upcoming
    // frames. Reuse an exact pair without restarting the decoder processes.
    if (pool_active_ && !wanted_playing_ && timeline_.presented() >= 0 && !series_.empty()) {
        const auto target = std::max(0LL, playback_frame_at_ms(position_ms, series_.front().fps));
        const auto visible = shown_videos();
        if (timeline_.reuse(target, visible, pool_, [this, visible](long long at) { take_due_frames(visible, at, at); })) {
            show_pair(target, target);
            return;
        }
    }
    restart_decoder(wanted_playing_);
}

void VideoCompareView::set_playing(bool playing) {
    if (playing && !wanted_playing_ && (at_end() || shown_video_ended())) {
        // Restart from frame 0 if Play is pressed at the end (including when a
        // stream ended earlier than its estimated frame count).
        set_position(0);
    }
    if (native_pool_) {
        native_pool_->set_playing(playing);
        wanted_playing_ = is_playing_ = playing;
        log_playback(playing ? "playing" : "paused");
        wake();
        playing_status();
        emit playing_changed(playing);
        return;
    }
    if (!pool_active_) {
        // Decoders not running yet: start them if playing was requested.
        wanted_playing_ = playing;
        log_playback(playing ? "playing (starting the decoders)" : "paused");
        if (playing) {
            if (!is_playing_ && !series_.empty()) {
                restart_decoder(true);
            }
        } else {
            is_playing_ = false;
            playing_status();
            emit playing_changed(false);
        }
        return;
    }
    timeline_.play(playing, target_frame(), clock());
    wanted_playing_ = is_playing_ = playing;
    log_playback(playing ? (timeline_.buffering() && timeline_.presented() < 0 ? "playing, waiting for the first pair" : "playing") : "paused");
    sound_held_back_ = false;
    // Emit status immediately so pausing (e.g. on minimize) doesn't leave "Playing" stale.
    pool_status();
    if (!playing) {
        stop_audio();
    } else if (!timeline_.buffering()) {
        start_audio();
    }
    wake();
    emit playing_changed(playing);
}

void VideoCompareView::show_source(bool showing) {
    showing_source_ = showing;
    if (native_pool_) {
        native_pool_->show_source(showing);
#ifdef __linux__
        native_status();  // The other side may use a different output surface.
#endif
    }
    if (pool_active_) {
        StreamSurface* surface = showing ? source_surface_ : distorted_surface_;
        surface->raise();
        surface->update();  // repaint newly raised surface (skipped while covered)
    }
}

void VideoCompareView::set_audio_enabled(bool enabled) {
    audio_enabled_ = enabled;
    if (native_pool_) {
        native_pool_->set_audio_enabled(enabled);
        return;
    }
    if (!enabled) {
        stop_audio();
        if (std::exchange(sound_held_back_, false) && pool_active_) {
            pool_status();  // clear the audio-held-back status note
        }
    } else if (is_playing_) {
        start_audio();
    }
}

void VideoCompareView::set_color_settings(const PreviewColorSettings& colors) {
    if (colors == colors_) {
        return;
    }
    colors_ = colors;
    if (!series_.empty()) {
        restart_decoder(wanted_playing_);
    }
}

void VideoCompareView::set_decoded_videos(int count) {
    count = std::max(1, count);
    if (count == decoded_videos_) {
        return;
    }
    decoded_videos_ = count;
    if (native_pool_) {
        try {
            native_pool_->sync(selected_);
        } catch (const std::exception& error) {
            native_failed(error);
        }
        return;
    }
    if (pool_active_) {
        sync_pool();
    }
}

void VideoCompareView::check_repeats() {
    // Probe unqueried non-raw files off-thread for repeated early packet
    // timestamps; if found while native playback is active, restart so the
    // native player switches to frame-counted seeking. Track queried paths in
    // `repeats_asked_` so unreadable or slow files are not re-probed endlessly.
    std::vector<std::filesystem::path> unknown;
    const auto ask = [this, &unknown](const VideoInfo& info) {
        if (!info.is_raw_stream() && !repeats_asked_.contains(info.path) && !timestamps_repeat_known(info.path) &&
            std::ranges::find(unknown, info.path) == unknown.end()) {
            unknown.push_back(info.path);
        }
    };
    if (!series_.empty()) {
        ask(selected_pair().source_info);
        ask(selected_pair().distorted_info);
    }
    for (const FrameComparison& each : series_) {
        ask(each.distorted_info);
    }
    if (unknown.empty() || repeats_check_ != nullptr) {
        return;  // all known or probe already in flight
    }
    repeats_asked_.insert(unknown.begin(), unknown.end());
    repeats_check_ = new QFutureWatcher<bool>(this);
    connect(repeats_check_, &QFutureWatcher<bool>::finished, this, [this] {
        const bool found = repeats_check_->result();
        repeats_check_->deleteLater();
        repeats_check_ = nullptr;
        // Only restart native playback; the FFmpeg path checks timestamps itself.
        if (found && native_pool_) {
            log_playback("a video's packets repeat timestamps: played again, its frames counted");
            restart_decoder(is_playing_);
        } else {
            check_repeats();  // probe any files added while this check ran
        }
    });
    repeats_check_->setFuture(QtConcurrent::run([asks = ask_repeats, ffmpeg = ffmpeg_(), unknown] {
        bool any = false;
        for (const std::filesystem::path& path : unknown) {
            any = asks(ffmpeg, path) || any;
        }
        return any;
    }));
}

void VideoCompareView::restart_decoder(bool realtime) {
    // Restart playback from the current frame using NativePool if possible, else FFmpeg.
    if (series_.empty()) {
        return;
    }
    QString reason;
    if (has_native_backend() && start_native(realtime, reason)) return;
    stop_playback();
    native_problem_ = reason;
    start_ffmpeg(realtime);
}

bool VideoCompareView::has_native_backend() const {
#ifdef VML_NATIVE_PLAYBACK
    return true;
#else
    return static_cast<bool>(native_parts);
#endif
}

// True once playback is running or its asynchronous startup has been scheduled.
bool VideoCompareView::start_native(bool realtime, QString& reason) {
    std::optional<NativePool::Parts> parts;
    // Kick off async repeated-timestamp probing for native frame-counted seeking.
    check_repeats();
    if (const std::optional<std::string> problem = native_playback_problem(selected_pair(), colors_)) {
        reason = QString::fromStdString(*problem);
    } else if (native_parts) {
        // An injected backend supplies its own parts without loading the system player.
        parts = native_parts(colors_, reason);
    }
#ifdef VML_NATIVE_PLAYBACK
    else if (!native_backend::loaded()) {
        // Initialize native playback libraries off the UI thread on first use.
        wanted_playing_ = realtime;
        if (native_loading_ == nullptr) {
            native_loading_ = new QFutureWatcher<void>(this);
            connect(native_loading_, &QFutureWatcher<void>::finished, this, [this] {
                native_loading_->deleteLater();
                native_loading_ = nullptr;
                if (!series_.empty()) {
                    restart_decoder(wanted_playing_);
                }
            });
            native_loading_->setFuture(native_backend::load());
        }
        return true;
    } else if (const auto unavailable = native_backend::unavailable()) {
        reason = *unavailable;
    } else {
        try {
            parts = native_backend::default_parts(colors_);
        } catch (const std::exception& error) {
            reason = QString::fromUtf8(error.what());
        }
    }
#endif
    if (parts) {
        stop_playback();
        try {
            native_pool_ = std::make_unique<NativePool>(*this, selected_, position(), colors_, realtime,
                                                        source_native_, std::move(*parts));
            if (!on_screen_ || reveal_after_paint_) {
                native_pool_->conceal();  // revealed after first paint (showEvent)
            }
            is_playing_ = wanted_playing_ = realtime;
            native_pool_->show_source(showing_source_);
            wake();
            playing_status();
            emit playing_changed(realtime);
            return true;
        } catch (const std::exception& error) {
            native_pool_.reset();
            reason = QString::fromUtf8(error.what());
        }
    }
    return false;
}

void VideoCompareView::native_status() {
    const NativePool& pool = *native_pool_;
    if (!wanted_playing_ && (at_end() || pool.ended())) {
        // Report Ended (matching the FFmpeg path) rather than Paused while stopped at EOF.
        say(playback::Ended{});
    } else {
        playback::Native status = pool.status();
        status.playing = wanted_playing_;
        status.streams = {pool.decoders(), decoder_limit()};
        say(status);
    }
}

void VideoCompareView::playing_status() {
    // Emit full playback status before playing_changed so FrameComparePanel
    // keeps its detailed status line instead of flashing a bare "Playing".
    if (native_pool_) {
        native_status();
        return;
    }
    if (pool_active_) {
        pool_status();
        return;
    }
    say(playback::Idle{wanted_playing_});
}

void VideoCompareView::native_failed(const std::exception& error) {
    native_pool_.reset();
    native_problem_ = QString::fromUtf8(error.what());
    start_ffmpeg(wanted_playing_);
}

void VideoCompareView::start_ffmpeg(bool realtime, bool keep_frame) {
    pool_maximum_ = wanted_maximum();
    pool_active_ = true;
    wanted_playing_ = realtime;
    is_playing_ = realtime;
    timeline_.restart(playback_frame_at_ms(position(), series_.front().fps));
    sound_held_back_ = false;  // fresh start: audio starts with the first pair
    for (StreamSurface* surface : {source_surface_, distorted_surface_}) {
        if (!keep_frame) {
            surface->clear_frame();
        }
        surface->setGeometry(rect());
        surface->show();
    }
    show_source(showing_source_);
    say(playback::FfmpegStarting{realtime, native_problem_});
    sync_pool();
    wake();
    emit playing_changed(realtime);
}

void VideoCompareView::say(const PlaybackStatus& status) {
    if (last_status_ != status) {
        last_status_ = status;
        emit status_changed(status);
    }
}

}  // namespace vml::app
