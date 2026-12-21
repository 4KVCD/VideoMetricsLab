#include "video_compare_view.h"

#include <QtConcurrent/QtConcurrentRun>
#include <QEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPaintEvent>
#include <QPointer>
#include <QTimer>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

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
// Cooldown before restarting audio after playback falls behind, preventing
// constant audio restarts on slower-than-realtime decoding.
constexpr double audio_resume_seconds = 1.0;
const QColor background = video_surround();  // black surround (video_surround.h)

}  // namespace

// --------------------------------------------------------------- StreamSurface

StreamSurface::StreamSurface(VideoCompareView* view)
    : QWidget(view),
      view_(view),
      drag_(
          *this, [view] { return view->can_drag_frame(); }, [view](QPointF moved) { view->drag_frame(moved); }) {
    // Route clicks/focus to VideoCompareView so the video area is one Tab stop.
    setFocusPolicy(Qt::StrongFocus);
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

void StreamSurface::mousePressEvent(QMouseEvent* event) {
    setFocus(Qt::MouseFocusReason);
    if (!drag_.press(event)) {
        QWidget::mousePressEvent(event);
    }
}

void StreamSurface::mouseMoveEvent(QMouseEvent* event) {
    if (!drag_.move(event)) {
        QWidget::mouseMoveEvent(event);
    }
}

void StreamSurface::mouseReleaseEvent(QMouseEvent* event) {
    if (!drag_.release(event)) {
        QWidget::mouseReleaseEvent(event);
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
#ifdef VML_NATIVE_PLAYBACK
    native_parts = [](const PreviewColorSettings& colors, QString& why) -> std::optional<NativePool::Parts> {
        if (const std::optional<QString> problem = NativePool::unavailable()) {
            why = *problem;
            return std::nullopt;
        }
        try {
            return NativePool::default_parts(colors);
        } catch (const std::exception& error) {
            why = QString::fromUtf8(error.what());
            return std::nullopt;
        }
    };
#endif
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
    stop_decoder();
    stop_audio();
    stopping_.wait();
}

void VideoCompareView::resizeEvent(QResizeEvent* event) {
    for (StreamSurface* surface : {source_surface_, distorted_surface_}) {
        surface->setGeometry(rect());
        surface->refresh_cursor();
    }
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        native_pool_->resize();
    }
#endif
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
#ifdef VML_NATIVE_PLAYBACK
        if (native_pool_) {
            native_pool_->resize();
        }
#endif
    }
#ifdef VML_NATIVE_PLAYBACK
    if (event->type() == QEvent::Paint && reveal_after_paint_) {
        // Reveal the native child surface after this paint reaches DWM; without
        // DwmFlush(), Windows shows the child surface 2 frames early over the
        // previous tab at 120 fps.
        reveal_after_paint_ = false;
        QTimer::singleShot(0, this, [this, show = shows_] {
            if (native_pool_ && on_screen_ && show == shows_) {
#ifdef _WIN32
                DwmFlush();
#endif
                native_pool_->reveal();
            }
        });
    }
#endif
    return QWidget::event(event);
}

void VideoCompareView::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    on_screen_ = true;
#ifdef VML_NATIVE_PLAYBACK
    // Defer revealing the native surface until after the first paint.
    ++shows_;
    reveal_after_paint_ = true;
    update();
#endif
    if (pool_active_ || native_active()) {
        wake();
    }
}

void VideoCompareView::hideEvent(QHideEvent* event) {
    // Pause the tick timer while hidden so idle polling doesn't burn 2–4% CPU.
    on_screen_ = false;
    pool_timer_->stop();
#ifdef VML_NATIVE_PLAYBACK
    reveal_after_paint_ = false;
    if (native_pool_) {
        native_pool_->conceal();
    }
#endif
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
    if (!comparison_) {
        return std::nullopt;
    }
    const Size reference = comparison_dimensions(*comparison_);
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
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        try {
            native_pool_->place();
        } catch (const std::exception& error) {
            native_failed(error);
        }
        return;
    }
#endif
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
        stop_decoder(true);
        stop_audio();
        start_ffmpeg(wanted_playing_, true);
    } else {
        pool_maximum_ = wanted;  // output dimensions unchanged; keep decoding
    }
}

bool VideoCompareView::decode_size_changes(std::optional<Size> maximum) const {
    // True if changing the max cap alters the decoded dimensions of any active stream.
    if (!comparison_ || maximum == pool_maximum_) {
        return false;
    }
    std::vector<FrameComparison> decoded;
    for (const WantedVideo& wanted : desired_) {
        decoded.push_back(wanted.comparison);
    }
    if (decoded.empty()) {
        decoded = {*comparison_, source_recipe()};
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
    return true;
}

bool VideoCompareView::plays_alike(const FrameComparison& a, const FrameComparison& b) {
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
    as_a(alike.source_info, a.source_info);
    as_a(alike.distorted_info, a.distorted_info);
    return alike == a;
}

std::vector<std::optional<int>> VideoCompareView::matched_pairs(const std::vector<FrameComparison>& playing,
                                                                const std::vector<FrameComparison>& wanted) {
    std::vector<std::optional<int>> places(wanted.size());
    std::vector<bool> taken(playing.size(), false);
    for (std::size_t index = 0; index < wanted.size(); ++index) {
        for (std::size_t place = 0; place < playing.size(); ++place) {
            if (taken[place]) {
                continue;
            }
            // Compare all fields except crops and auto_crop_pending.
            FrameComparison uncropped = wanted[index];
            uncropped.source_crop = playing[place].source_crop;
            uncropped.distorted_crop = playing[place].distorted_crop;
            uncropped.auto_crop_pending = playing[place].auto_crop_pending;
            if (plays_alike(uncropped, playing[place])) {
                taken[place] = true;
                places[index] = static_cast<int>(place);
                break;
            }
        }
    }
    return places;
}

int VideoCompareView::position() const {
    if (!comparison_ || comparison_->fps <= 0) {
        return 0;
    }
    return static_cast<int>(std::nearbyint(static_cast<double>(frame_) / comparison_->fps * 1000));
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
                            const PreviewColorSettings& colors, const std::vector<FrameComparison>& series,
                            bool source_native) {
    if (const auto [available, reason] = can_play(comparison, found_); !available) {
        clear();
        emit status_changed(playback::CannotPlay{QString::fromStdString(reason)});
        return false;
    }
    std::vector<FrameComparison> played = series.empty() ? std::vector<FrameComparison>{comparison} : series;
    int selected = 0;
    if (const auto found = std::find(played.begin(), played.end(), comparison); found != played.end()) {
        selected = static_cast<int>(found - played.begin());
    } else {
        played = {comparison};
    }
    // Reuse running decoders if the series is playback-equivalent or if newly
    // detected black-bar crops are no-ops (avoids multi-second 4K restarts).
    const auto plays_as_is = [this, &played] {
        if (series_.size() != played.size()) {
            return false;
        }
        for (std::size_t index = 0; index < played.size(); ++index) {
            const FrameComparison& playing = series_[index];
            if (!plays_alike(playing, played[index]) &&
                !(playing.auto_crop_pending && !played[index].auto_crop_pending &&
                  crops_change_nothing(playing, played[index]))) {
                return false;
            }
        }
        return true;
    };
    if (colors_ == colors && comparison_ && source_native_ == source_native && plays_as_is()) {
        // Switching test videos within the same series: keep decoders running.
        const int timestamp = position();
        const bool changed = selected_ != selected;
        selected_ = selected;
        comparison_ = series_[static_cast<std::size_t>(selected)];
        frame_ = playback_frame_at_ms(timestamp, comparison.fps);
#ifdef VML_NATIVE_PLAYBACK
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
#endif
        if (pool_active_) {
            if (changed) {
                distorted_surface_->clear_frame();
                sync_pool();
                presented_ = -1;
                audio_resume_at_ = 0.0;  // allow audio immediately with the first frame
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
#ifdef VML_NATIVE_PLAYBACK
    std::vector<std::optional<int>> previous;
    if (native_pool_ && colors_ == colors && comparison_ && source_native_ == source_native) {
        previous = matched_pairs(series_, played);
    }
    if (!previous.empty() && previous[static_cast<std::size_t>(selected)]) {
        // Hot-swap the native series when the selected pair is already decoding
        // (e.g. test videos added/removed or crops updated) without blacking out.
        // Update view state first since NativePool reads it for layout/zoom.
        const int timestamp = position();
        series_ = played;
        selected_ = selected;
        comparison_ = series_[static_cast<std::size_t>(selected)];
        frame_ = playback_frame_at_ms(timestamp, comparison.fps);
        try {
            native_pool_->set_series(played, selected, previous);
        } catch (const std::exception& error) {
            native_failed(error);
            return true;
        }
        set_playing(playing);
        return true;
    }
#endif
    series_ = played;
    repeats_asked_.clear();  // fresh load: allow re-probing previously failed files
    source_native_ = source_native;
    selected_ = selected;
    comparison_ = comparison;
    colors_ = colors;
    frame_ = playback_frame_at_ms(position_ms, comparison.fps);
    wanted_playing_ = playing;
    restart_decoder(playing);
    return true;
}

void VideoCompareView::clear() {
    log_playback("stopped (nothing to play)");
    wanted_playing_ = false;
    is_playing_ = false;
    comparison_.reset();
    stop_decoder();
    stop_audio();
    playing_status();
    emit playing_changed(false);
    series_.clear();
    repeats_asked_.clear();
}

void VideoCompareView::set_position(int position_ms) {
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        native_pool_->seek(position_ms);
        frame_ = native_pool_->frame();
        wake();
        return;
    }
#endif
    if (!comparison_ || comparison_->fps <= 0) {
        return;
    }
    frame_ = std::max(0LL, playback_frame_at_ms(position_ms, comparison_->fps));
    // A paused FFmpeg worker has a short history and a queue of upcoming
    // frames. Reuse an exact pair without restarting the decoder processes.
    if (pool_active_ && !wanted_playing_ && presented_ >= 0 && !series_.empty()) {
        const auto target = std::max(0LL, playback_frame_at_ms(position_ms, series_.front().fps));
        const auto available = [target](const PlayedVideo* video) {
            return video && !video->failure &&
                   (video->frames.contains(target) || video->decoder->latest_frame_number().value_or(-1) >= target);
        };
        if (std::ranges::all_of(shown_videos(), available)) {
            take_due_frames(target, target);
            const auto contains = [target](const PlayedVideo* video) { return video->frames.contains(target); };
            // On rewind a neighbor already beyond this frame cannot catch up.
            const bool can_switch = target >= presented_ || std::ranges::all_of(pool_, [target](const auto& entry) {
                return entry.second.frames.contains(target);
            });
            if (can_switch && std::ranges::all_of(shown_videos(), contains)) {
                clock_frame_ = target;
                show_pair(target, target);
                return;
            }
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
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        native_pool_->set_playing(playing);
        wanted_playing_ = is_playing_ = playing;
        log_playback(playing ? "playing" : "paused");
        wake();
        playing_status();
        emit playing_changed(playing);
        return;
    }
#endif
    if (!pool_active_) {
        // Decoders not running yet: start them if playing was requested.
        wanted_playing_ = playing;
        log_playback(playing ? "playing (starting the decoders)" : "paused");
        if (playing) {
            if (!is_playing_ && comparison_) {
                restart_decoder(true);
            }
        } else {
            is_playing_ = false;
            playing_status();
            emit playing_changed(false);
        }
        return;
    }
    clock_frame_ = !playing && presented_ >= 0 ? presented_ : target_frame();
    wanted_playing_ = is_playing_ = playing;
    log_playback(playing ? (buffering_ && presented_ < 0 ? "playing, waiting for the first pair" : "playing") : "paused");
    sound_held_back_ = false;
    // Emit status immediately so pausing (e.g. on minimize) doesn't leave "Playing" stale.
    pool_status();
    audio_due_ = false;
    audio_resume_at_ = 0.0;
    // Start the playback clock from the currently presented frame even if
    // `buffering_` was set when paused, so Play resumes immediately instead of
    // stalling until a seek (#220). If nothing is presented yet, show_pair() starts it.
    clock_started_ = playing && (!buffering_ || presented_ >= 0) ? std::optional(clock()) : std::nullopt;
    if (!playing) {
        stop_audio();
    } else if (!buffering_) {
        start_audio(frame_);
    }
    wake();
    emit playing_changed(playing);
}

void VideoCompareView::show_source(bool showing) {
    showing_source_ = showing;
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        native_pool_->show_source(showing);
    }
#endif
    if (pool_active_) {
        StreamSurface* surface = showing ? source_surface_ : distorted_surface_;
        surface->raise();
        surface->update();  // repaint newly raised surface (skipped while covered)
    }
}

void VideoCompareView::set_audio_enabled(bool enabled) {
    audio_enabled_ = enabled;
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        native_pool_->set_audio_enabled(enabled);
        return;
    }
#endif
    if (!enabled) {
        stop_audio();
        if (std::exchange(sound_held_back_, false) && pool_active_) {
            pool_status();  // clear the audio-held-back status note
        }
    } else if (is_playing_) {
        start_audio(frame_);
    }
}

void VideoCompareView::set_color_settings(const PreviewColorSettings& colors) {
    if (colors == colors_) {
        return;
    }
    colors_ = colors;
    if (comparison_) {
        restart_decoder(wanted_playing_);
    }
}

void VideoCompareView::set_decoded_videos(int count) {
    count = std::max(1, count);
    if (count == decoded_videos_) {
        return;
    }
    decoded_videos_ = count;
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        try {
            native_pool_->sync(selected_);
        } catch (const std::exception& error) {
            native_failed(error);
        }
        return;
    }
#endif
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
    if (comparison_) {
        ask(comparison_->source_info);
        ask(comparison_->distorted_info);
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
        if (found && native_active()) {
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
    if (!comparison_) {
        return;
    }
    QString reason;
#ifdef VML_NATIVE_PLAYBACK
    std::optional<NativePool::Parts> parts;
    // Kick off async repeated-timestamp probing for native frame-counted seeking.
    check_repeats();
    if (const std::optional<std::string> problem = native_playback_problem(*comparison_, colors_)) {
        reason = QString::fromStdString(*problem);
    } else if (!NativePool::loaded()) {
        // Initialize native playback libraries off the UI thread on first use.
        wanted_playing_ = realtime;
        if (native_loading_ == nullptr) {
            native_loading_ = new QFutureWatcher<void>(this);
            connect(native_loading_, &QFutureWatcher<void>::finished, this, [this] {
                native_loading_->deleteLater();
                native_loading_ = nullptr;
                if (comparison_) {
                    restart_decoder(wanted_playing_);
                }
            });
            native_loading_->setFuture(NativePool::load());
        }
        return;
    } else {
        parts = native_parts(colors_, reason);
    }
    if (parts) {
        stop_decoder();
        stop_audio();
        try {
            native_pool_ = std::make_unique<NativePool>(*this, series_, selected_, position(), colors_, realtime,
                                                        source_native_, std::move(*parts));
            if (!on_screen_ || reveal_after_paint_) {
                native_pool_->conceal();  // revealed after first paint (showEvent)
            }
            is_playing_ = wanted_playing_ = realtime;
            native_pool_->show_source(showing_source_);
            wake();
            playing_status();
            emit playing_changed(realtime);
            return;
        } catch (const std::exception& error) {
            native_pool_.reset();
            reason = QString::fromUtf8(error.what());
        }
    }
#endif
    stop_decoder();
    stop_audio();
    native_problem_ = reason;
    start_ffmpeg(realtime);
}

void VideoCompareView::native_status() {
#ifdef VML_NATIVE_PLAYBACK
    const NativePool& pool = *native_pool_;
    if ((pool.ended() || at_end()) && !wanted_playing_) {
        // Report Ended (matching the FFmpeg path) rather than Paused while stopped at EOF.
        say(playback::Ended{});
    } else {
        playback::Native status = pool.status();
        status.playing = wanted_playing_;
        status.streams = {pool.decoders(), decoder_limit()};
#ifdef _WIN32
        status.player = QStringLiteral("FFmpeg D3D11");
#else
        status.player = QStringLiteral("FFmpeg VideoToolbox");
#endif
        say(status);
    }
#endif
}

void VideoCompareView::playing_status() {
    // Emit full playback status before playing_changed so FrameComparePanel
    // keeps its detailed status line instead of flashing a bare "Playing".
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        native_status();
        return;
    }
#endif
    if (pool_active_) {
        pool_status();
        return;
    }
    say(playback::Idle{wanted_playing_});
}

void VideoCompareView::native_failed([[maybe_unused]] const std::exception& error) {
#ifdef VML_NATIVE_PLAYBACK
    native_pool_.reset();
    native_problem_ = QString::fromUtf8(error.what());
    start_ffmpeg(wanted_playing_);
#endif
}

void VideoCompareView::start_ffmpeg(bool realtime, bool keep_frame) {
    pool_maximum_ = wanted_maximum();
    pool_active_ = true;
    wanted_playing_ = realtime;
    is_playing_ = realtime;
    clock_frame_ = playback_frame_at_ms(position(), series_.front().fps);
    clock_started_.reset();
    buffering_ = true;
    sound_held_back_ = false;  // fresh start: audio starts with the first pair
    audio_due_ = false;
    audio_resume_at_ = 0.0;
    presented_ = -1;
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

FrameComparison VideoCompareView::source_recipe() const {
    FrameComparison recipe = source_playback_comparison(*comparison_, source_native_);
    recipe.fps = series_.front().fps;
    return recipe;
}

std::array<const VideoCompareView::PlayedVideo*, 2> VideoCompareView::shown_videos() const {
    const auto played = [this](const VideoKey& key) {
        const auto found = pool_.find(key);
        return found == pool_.end() ? nullptr : &found->second;
    };
    return {desired_.empty() ? nullptr : played(desired_.front().key), played(selected_)};
}

void VideoCompareView::sync_pool() {
    // Reconcile running FFmpeg decoders with `desired_`: retire unneeded, launch missing.
    if (!pool_active_) {
        return;
    }
    const FrameComparison source = source_recipe();
    desired_.clear();
    desired_.push_back({source_key(source, playback_dimensions(source, pool_maximum_)), source, FrameSide::source});
    for (const int index : neighbour_indices(static_cast<int>(series_.size()), selected_, decoded_videos_)) {
        FrameComparison comparison = series_[static_cast<std::size_t>(index)];
        comparison.fps = series_.front().fps;
        desired_.push_back({index, comparison, FrameSide::distorted});
    }
    std::erase_if(pool_, [this](const auto& played) {
        if (std::ranges::find(desired_, played.first, &WantedVideo::key) != desired_.end()) {
            return false;
        }
        retire(played.second);
        return true;
    });
    launch_missing();
}

void VideoCompareView::launch_missing() {
    if (!pool_active_) {
        return;
    }
    // Count retiring decoders against `decoder_limit()` so rapid switching
    // cannot temporarily exceed the concurrency cap.
    int occupied = static_cast<int>(pool_.size()) + stopping_.decoders();
    // Prioritize the visible pair; hold off starting neighbor pre-decoders
    // until the first frame is presented (cuts initial 4K tab-open latency).
    bool launched = false;
    for (const auto& [key, comparison, side] : desired_) {
        if (pool_.contains(key) || occupied >= decoder_limit()) {
            continue;
        }
        if (presented_ < 0 && side != FrameSide::source && key != VideoKey(selected_)) {
            continue;
        }
        PlaybackDecoder* worker = make_decoder(comparison, side, target_frame(), colors_, pool_maximum_, this);
        // Guard against stale signals reusing a freed worker's address.
        const QPointer<PlaybackDecoder> alive(worker);
        connect(worker, &PlaybackDecoder::ready, this, [this, key, alive](const playback::FfmpegDecoding& decoding) {
            if (PlayedVideo* video = played_by(key, alive)) {
                video->decoding = decoding;
            }
        });
        connect(worker, &PlaybackDecoder::failed, this,
                [this, key, alive](const QString& error) { stream_failed(key, alive, error); });
        connect(worker, &QThread::finished, this, [this, key, alive] { stream_finished(key, alive); });
        pool_[key].decoder = worker;
        worker->start();
        ++occupied;
        launched = true;
    }
    if (launched && presented_ >= 0) {
        pool_status();  // update active stream count
    }
}

VideoCompareView::PlayedVideo* VideoCompareView::played_by(const VideoKey& key, const PlaybackDecoder* worker) {
    const auto found = pool_.find(key);
    return found != pool_.end() && found->second.decoder == worker ? &found->second : nullptr;
}

void VideoCompareView::stream_failed(const VideoKey& key, PlaybackDecoder* worker, const QString& error) {
    PlayedVideo* video = played_by(key, worker);
    if (video == nullptr) {
        return;
    }
    video->failure = error;
    // Emit directly (bypassing say()) so a neighbor failure stays visible
    // until the active pair's status changes.
    const int* place = std::get_if<int>(&key);
    emit status_changed(playback::Failed{place != nullptr ? std::optional(*place + 1) : std::nullopt, error});
}

void VideoCompareView::stream_finished(const VideoKey& key, PlaybackDecoder* worker) {
    // Keep finished workers in `pool_` for their buffered frames; free slots
    // trigger launching any pending neighbors.
    if (PlayedVideo* video = played_by(key, worker)) {
        video->finished = true;
    }
    launch_missing();
}

void VideoCompareView::retire(const PlayedVideo& video) {
    video.decoder->cancel();
    stopping_.take_decoder(video.decoder);
}

long long VideoCompareView::target_frame() const {
    // Frame index due now according to the monotonic playback clock.
    if (!clock_started_ || !wanted_playing_) {
        return clock_frame_;
    }
    return clock_frame_ + static_cast<long long>((clock() - *clock_started_) * series_.front().fps);
}

void VideoCompareView::tick() {
    // Advance playback (native or FFmpeg pool) and present the newest common frame pair.
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        native_tick();
        return;
    }
#endif
    if (!pool_active_) {
        return;
    }
    launch_missing();
    check_audio_ended();
    const long long target = target_frame();
    take_due_frames(target, paired_target(target));
    const std::optional<long long> common = newest_common_frame(target);
    if (!common) {
        wait_for_pair(target);
        return;
    }
    const long long frame = *common;
    if (frame == presented_) {
        if (wanted_playing_ && shown_video_ended()) {
            // Stream hit EOF earlier than its estimated frame count; end cleanly
            // instead of treating it as falling behind.
            check_end();
            pace(!wanted_playing_);  // loop mode may have restarted playback
            return;
        }
        if (wanted_playing_ && target - frame > 2) {
            // Pause audio when video falls >2 frames behind so sound doesn't run ahead.
            fell_behind();
            buffering_ = true;
        }
        pace(!wanted_playing_ && frame >= target);
        return;
    }
    show_pair(frame, target);
}

// Caps draining of the faster visible stream to the slower stream's latest
// available frame so frames are not dropped before they can be paired.
long long VideoCompareView::paired_target(long long target) const {
    long long paired = target;
    for (const PlayedVideo* video : shown_videos()) {
        const long long taken = video == nullptr || video->frames.empty() ? clock_frame_ : video->frames.rbegin()->first;
        paired = std::min(paired, video == nullptr ? taken : video->decoder->latest_frame_number().value_or(taken));
    }
    return paired;
}

// Drains due frames from every decoder (capped at `paired` for the visible pair)
// and bounds per-stream history to 3 frames, recycling evicted pixel buffers.
void VideoCompareView::take_due_frames(long long target, long long paired) {
    const auto [source, distorted] = shown_videos();
    for (auto& [key, video] : pool_) {
        std::map<long long, FramePixels>& history = video.frames;
        const long long due = &video == source || &video == distorted ? paired : target;
        for (PlaybackFrame& frame : video.decoder->drain_through(due)) {
            history[frame.number] = std::move(frame.pixels);
        }
        // Retain at most 3 recent frames (+ 3 queued in the worker) to bound RAM.
        while (history.size() > 3) {
            FramePixels pixels = std::move(history.begin()->second);
            history.erase(history.begin());
            if (!source_surface_->shows(pixels) && !distorted_surface_->shows(pixels)) {
                video.decoder->recycle(std::move(pixels));
            }
        }
    }
}

// Paused rewinds leave newer frames in the history for forward stepping.
std::optional<long long> VideoCompareView::newest_common_frame(long long target) const {
    const auto [source, distorted] = shown_videos();
    std::optional<long long> newest;
    if (source == nullptr || distorted == nullptr) {
        return newest;
    }
    for (const auto& [number, pixels] : source->frames) {
        if (number <= target && distorted->frames.contains(number)) {
            newest = number;  // map is ordered, so the last match is newest
        }
    }
    return newest;
}

// Handles buffering when no common frame pair is ready yet.
void VideoCompareView::wait_for_pair(long long target) {
    buffering_ = true;
    if (wanted_playing_) {
        log_playback("buffering: no pair of frames to show");
    }
    if (wanted_playing_ && target - std::max(0LL, presented_) > 2) {
        // Distinguish mid-playback underrun from initial start/seek buffering.
        if (presented_ >= 0 && clock_started_) {
            fell_behind();
        } else {
            stop_audio();
        }
    }
    for (const PlayedVideo* video : shown_videos()) {
        if (video != nullptr && video->failure) {
            say(playback::Failed{std::nullopt, *video->failure});
            pace(true);
            return;
        }
    }
    say(playback::Buffering{});
    pace(false);
}

// Presents common pair `frame`, synchronizing clock and audio state.
void VideoCompareView::show_pair(long long frame, long long target) {
    const auto [source, distorted] = shown_videos();
    presented_ = frame;
    const double fps = series_.front().fps;
    if (wanted_playing_ && target - frame > 2) {
        // Re-anchor the clock when decoding lags >2 frames behind real time.
        clock_frame_ = frame;
        clock_started_ = clock();
        fell_behind();
        buffering_ = true;
    }
    frame_ = static_cast<long long>(std::nearbyint(frame / fps * comparison_->fps));
    source_surface_->set_frame(source->frames.at(frame), playback_dimensions(desired_.front().comparison, pool_maximum_));
    distorted_surface_->set_frame(distorted->frames.at(frame), playback_dimensions(*comparison_, pool_maximum_));
    (showing_source_ ? source_surface_ : distorted_surface_)->update_frame();
    if (!clock_started_ && wanted_playing_) {
        clock_frame_ = frame;
        clock_started_ = clock();
    }
    if (buffering_ && wanted_playing_) {
        audio_due_ = true;
    }
    buffering_ = false;
    if (wanted_playing_) {
        log_playback("playing");
    }
    if (audio_due_ && wanted_playing_ && clock() >= audio_resume_at_) {
        audio_due_ = false;
        start_audio(frame_);
    }
    emit position_changed(static_cast<int>(std::nearbyint(frame / fps * 1000)));
    // Update status for whichever backend is active (Loop may have re-entered native).
    playing_status();
    check_end();
    pace(false);  // next tick launches neighbor pre-decoders
}

bool VideoCompareView::native_active() const {
#ifdef VML_NATIVE_PLAYBACK
    return native_pool_ != nullptr;
#else
    return false;
#endif
}

void VideoCompareView::native_tick() {
#ifdef VML_NATIVE_PLAYBACK
    NativePool& pool = *native_pool_;
    try {
        const int position = pool.poll();
        const auto frame = playback_frame_at_ms(position, comparison_->fps);
        if (frame != frame_) {
            frame_ = frame;
            emit position_changed(position);
        }
        if (pool.ended() && wanted_playing_) {
            set_playing(false);
        }
        native_status();
        check_end();
        if (wanted_playing_ && !pool.buffering() && !pool.ended()) {
            // Schedule the next tick for when the next frame is due (only if
            // timer is active, i.e. view is on screen).
            if (pool_timer_->isActive()) {
                const std::optional<int> due = pool.next_tick_ms();
                pool_timer_->start(due ? *due : busy_tick_ms());
            }
        } else {
            pace(!wanted_playing_ && pool.paired_on_selected());
        }
    } catch (const std::exception& error) {
        native_failed(error);
    }
#endif
}

#ifdef VML_NATIVE_PLAYBACK
NativeOutput::Placement VideoCompareView::native_placement(const NativeFrame& frame,
                                                                 const FrameComparison& comparison,
                                                                 FrameSide side) const {
    // Compute source crop and destination rect in device pixels (letterboxed
    // when auto-crop is pending, otherwise scaled to comparison dimensions).
    const Size size = comparison_dimensions(comparison);
    // Prepared frames (e.g. pre-scaled source) are already cropped; draw whole.
    const std::optional<CropBox> crop =
        frame.prepared ? std::nullopt : side == FrameSide::source ? comparison.source_crop : comparison.distorted_crop;
    const int crop_x = crop ? crop->x : 0;
    const int crop_y = crop ? crop->y : 0;
    const int crop_w = crop ? crop->w : frame.width;
    const int crop_h = crop ? crop->h : frame.height;
    const double ratio = devicePixelRatioF();
    NativeOutput::Placement placement;
    if (!zoom_.factor) {
        // Fit to viewport on whole device pixels.
        const auto window_w = static_cast<float>(std::max(1L, std::lround(width() * ratio)));
        const auto window_h = static_cast<float>(std::max(1L, std::lround(height() * ratio)));
        const auto frame_w = static_cast<float>(size.first);
        const auto frame_h = static_cast<float>(size.second);
        const float scale = std::min(window_w / frame_w, window_h / frame_h);
        float target_w = std::round(frame_w * scale);
        float target_h = std::round(frame_h * scale);
        float target_x = std::floor((window_w - target_w) / 2);
        float target_y = std::floor((window_h - target_h) / 2);
        if (comparison.auto_crop_pending) {
            const float boxed = std::min(target_w / static_cast<float>(crop_w), target_h / static_cast<float>(crop_h));
            const float inner_w = std::round(static_cast<float>(crop_w) * boxed);
            const float inner_h = std::round(static_cast<float>(crop_h) * boxed);
            target_x += std::floor((target_w - inner_w) / 2);
            target_y += std::floor((target_h - inner_h) / 2);
            target_w = inner_w;
            target_h = inner_h;
        }
        placement.source = {crop_x, crop_y, crop_w, crop_h};
        placement.target = {static_cast<int>(target_x), static_cast<int>(target_y), static_cast<int>(target_w),
                            static_cast<int>(target_h)};
        return placement;
    }
    // Zoomed: map visible comparison-space viewport back to decoded source pixels.
    const std::optional<ZoomContext> context = zoom_context(size);
    if (!context) {
        placement.source = {crop_x, crop_y, crop_w, crop_h};
        placement.target = {0, 0, 1, 1};
        return placement;
    }
    const Zoom::Visible visible = zoom_.visible(context->view, context->frame, context->ratio);
    const auto [left, top, right, bottom] = visible.fractions;
    const auto even = [](double value) { return static_cast<int>(std::nearbyint(value)); };
    placement.target = {even(visible.drawn.x * ratio), even(visible.drawn.y * ratio),
                        std::max(1, even(visible.drawn.width * ratio)), std::max(1, even(visible.drawn.height * ratio))};
    // Round width/height before clamping origin so independent edge rounding
    // does not drop a visible row/column.
    const int part_w = std::max(1, std::min(size.first, even((right - left) * size.first)));
    const int part_h = std::max(1, std::min(size.second, even((bottom - top) * size.second)));
    const int part_x = std::min(even(left * size.first), size.first - part_w);
    const int part_y = std::min(even(top * size.second), size.second - part_h);
    const double across = static_cast<double>(crop_w) / size.first;
    const double down = static_cast<double>(crop_h) / size.second;
    placement.source = {crop_x + even(part_x * across), crop_y + even(part_y * down), std::max(1, even(part_w * across)),
                        std::max(1, even(part_h * down))};
    return placement;
}
#endif

void VideoCompareView::pool_status() {
    playback::Ffmpeg status;
    status.playing = wanted_playing_;
    status.streams = {static_cast<int>(pool_.size()), decoder_limit()};
    if (const PlayedVideo* test = shown_videos()[1]) {
        status.test = test->decoding;
    }
    status.instead_of_native = !native_problem_.isEmpty();
    // FFmpeg fallback does not synthesize H.274 film grain (native playback only).
    status.grain_not_shown =
        comparison_ && (only_the_app_adds(effective_film_grain(frame_video_info(*comparison_, FrameSide::source))) ||
                        only_the_app_adds(effective_film_grain(frame_video_info(*comparison_, FrameSide::distorted))));
    if (!series_.empty() && series_.front().source_info.has_audio == false) {
        status.no_sound = playback::no_audio_track();
    } else if (sound_held_back_ && wanted_playing_) {
        // Audio paused while decoding is slower than real time (fell_behind()).
        status.no_sound = playback::NoSound{playback::NoSound::Kind::other, QStringLiteral("the video plays slower than real time")};
    }
    say(status);
}

bool VideoCompareView::at_end() const {
    std::optional<double> shortest;
    for (const FrameComparison& item : series_) {
        if (item.frame_count > 0 && item.fps > 0) {
            const double seconds = static_cast<double>(item.frame_count) / item.fps;
            shortest = shortest ? std::min(*shortest, seconds) : seconds;
        }
    }
    // Account for up to 0.5 ms rounding in integer millisecond position().
    return shortest && (position() + 0.5) / 1000.0 >= *shortest - 1 / series_.front().fps;
}

bool VideoCompareView::shown_video_ended() const {
#ifdef VML_NATIVE_PLAYBACK
    if (native_pool_) {
        return native_pool_->ended();
    }
#endif
    // FFmpeg path: true if either visible worker exited cleanly with no newer
    // frames left queued or buffered past `presented_`.
    if (!pool_active_ || presented_ < 0) {
        return false;
    }
    return std::ranges::any_of(shown_videos(), [this](const PlayedVideo* video) {
        if (video == nullptr || !video->finished || video->failure) {
            return false;
        }
        const bool newer_queued = video->decoder->latest_frame_number().value_or(presented_) > presented_;
        const bool newer_taken = !video->frames.empty() && video->frames.rbegin()->first > presented_;
        return !newer_queued && !newer_taken;
    });
}

void VideoCompareView::check_end() {
    // Stop playback when reaching the shortest stream's end (or early EOF).
    if (wanted_playing_ && (at_end() || shown_video_ended())) {
        set_playing(false);
        if (wanted_playing_) {
            return;  // loop handler restarted playback
        }
        log_playback("ended");
        say(playback::Ended{});
    }
}

void VideoCompareView::start_audio(long long frame) {
    // Play only the source's audio track across test-video switches.
    if (!audio_enabled_ || !comparison_ || series_.empty()) {
        return;
    }
    const FrameComparison& source = series_.front();
    if (pool_active_) {
        frame = std::max(0LL, static_cast<long long>(std::nearbyint(presented_ / series_.front().fps * source.fps)));
    }
    stop_audio();
    if (source.source_info.has_audio == false) {
        // Skip launching ffplay when the source has no audio stream.
        log_sound("not started: the reference has no audio track");
        return;
    }
    const std::optional<std::filesystem::path> ffplay = ffplay_beside(ffmpeg_());
    if (!ffplay) {
        // Log missing ffplay once to explain silent fallback playback (#204).
        if (!no_sound_logged_) {
            no_sound_logged_ = true;
            app_log::write(app_log::Level::info, "vml.playback",
                           "Video Compare plays no sound: the FFmpeg fallback plays it with ffplay, and there is no "
                           "ffplay beside FFmpeg");
        }
        return;
    }
    // Use cached first-picture offset for MPEG-TS/PS containers if already probed.
    const std::optional<SeekTiming> timing = seeks_to_any_packet(source.source_info)
                                                 ? known_seek_timing(source.source_info)
                                                 : std::nullopt;
    const std::optional<std::vector<std::string>> command =
        build_audio_command(*ffplay, source, frame, timing ? timing->first_picture : std::nullopt);
    if (!command) {
        return;
    }
    try {
        audio_.emplace(platform::ChildProcess::start(*command));
        sound_held_back_ = false;
        log_sound("started, with ffplay, at " + format_fixed(static_cast<double>(frame) / source.fps, 3) + " s");
    } catch (const platform::ProcessError&) {
        log_sound("could not start ffplay");
        // Continue silent video playback; omit exception text to avoid logging paths.
        if (!no_sound_logged_) {
            no_sound_logged_ = true;
            app_log::write(app_log::Level::info, "vml.playback",
                           "Video Compare plays no sound: ffplay, which the FFmpeg fallback plays it with, could not "
                           "start");
        }
    }
}

void VideoCompareView::fell_behind() {
    // Stop audio while video lags and set a cooldown before resuming.
    stop_audio("stopped: the frames fell behind the clock");
    audio_resume_at_ = clock() + audio_resume_seconds;
    if (!sound_held_back_ && audio_enabled_) {
        sound_held_back_ = true;
        pool_status();
    }
}

void VideoCompareView::stop_audio(const char* why) {
    if (audio_) {
        log_sound(why);
    }
    audio_.reset();  // terminates ffplay
}

void VideoCompareView::check_audio_ended() {
    if (!audio_ || !audio_->wait_for(std::chrono::milliseconds(0))) {
        return;
    }
    // Extract the last stderr line (if any) for diagnostics.
    std::string error = audio_->standard_error();
    while (!error.empty() && (error.back() == '\n' || error.back() == '\r')) {
        error.pop_back();
    }
    if (const std::size_t line = error.rfind('\n'); line != std::string::npos) {
        error.erase(0, line + 1);
    }
    // Process already exited (wait_for returned true), so wait_untold() won't block.
    log_sound("ended by itself (ffplay's exit code " + std::to_string(audio_->wait_untold()) + ")" +
              (error.empty() ? std::string() : ": " + error));
    audio_.reset();
}

void VideoCompareView::log_playback(const std::string& state) {
    if (state != logged_playback_) {
        logged_playback_ = state;
        app_log::write(app_log::Level::info, "vml.playback", "Video Compare: " + state);
    }
}

void VideoCompareView::log_sound(const std::string& state) {
    if (state != logged_sound_) {
        logged_sound_ = state;
        app_log::write(app_log::Level::info, "vml.playback", "Video Compare's sound: " + state);
    }
}

void VideoCompareView::stop_decoder(bool keep_frame) {
    // Stop all native and FFmpeg decoders, clearing surfaces unless `keep_frame`.
#ifdef VML_NATIVE_PLAYBACK
    native_pool_.reset();
#endif
    pool_active_ = false;
    pool_timer_->stop();
    for (const auto& [key, video] : pool_) {
        retire(video);
    }
    pool_.clear();
    desired_.clear();
    if (keep_frame) {
        return;
    }
    source_surface_->clear_frame();
    distorted_surface_->clear_frame();
    source_surface_->hide();
    distorted_surface_->hide();
}

}  // namespace vml::app
