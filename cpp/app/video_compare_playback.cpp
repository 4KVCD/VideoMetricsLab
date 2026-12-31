#include "video_compare_view.h"

#include <QPointer>
#include <QTimer>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#include "vml/app_log.h"
#include "vml/film_grain_scoring.h"
#include "vml/native_playback.h"
#include "vml/number_format.h"
#include "vml/video_playback.h"

namespace vml::app {

FrameComparison VideoCompareView::source_recipe() const {
    FrameComparison recipe = source_playback_comparison(selected_pair(), source_native_);
    recipe.fps = series_.front().fps;
    return recipe;
}

VideoCompareView::VisiblePair VideoCompareView::shown_videos() const {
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
    auto recipe = source_recipe();
    const auto size = playback_dimensions(recipe, pool_maximum_);
    plan_videos(desired_, {source_key(recipe, size), std::move(recipe), FrameSide::source},
                series_, selected_, decoded_videos_);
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
    bool launched = false;
    for (const auto& [key, comparison, side] : ready_videos(desired_, timeline_.presented() >= 0)) {
        if (occupied >= decoder_limit()) break;
        if (pool_.contains(key)) continue;
        // The worker numbers FFmpeg output consecutively from its start.
        // Its first decoded picture must keep that number across the delay.
        const long long first = first_playback_frame(comparison, side);
        PlaybackDecoder* worker = make_decoder(comparison, side, std::max(first, target_frame()), colors_,
                                               pool_maximum_, this);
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
        auto& video = pool_[key];
        video.first = first;
        video.decoder = worker;
        worker->start();
        ++occupied;
        launched = true;
    }
    if (launched && timeline_.presented() >= 0) {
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
    return wanted_playing_ && !series_.empty() ? timeline_.due(clock(), series_.front().fps, true)
                                               : timeline_.anchor_frame();
}

void VideoCompareView::tick() {
    // Advance playback (native or FFmpeg pool) and present the newest common frame pair.
    if (native_pool_) {
        native_tick();
        return;
    }
    if (!pool_active_) {
        return;
    }
    launch_missing();
    check_audio_ended();
    const long long target = target_frame();
    const auto common = drain_pair(target);
    if (!common) {
        wait_for_pair(target);
        return;
    }
    const long long frame = *common;
    if (frame == timeline_.presented()) {
        if (wanted_playing_ && shown_video_ended()) {
            // Stream hit EOF earlier than its estimated frame count; end cleanly
            // instead of treating it as falling behind.
            check_end();
            pace(!wanted_playing_);  // loop mode may have restarted playback
            return;
        }
        if (timeline_.repeated(target, wanted_playing_)) fell_behind();
        pace(!wanted_playing_ && frame >= target);
        return;
    }
    show_pair(frame, target);
}

// Caps draining of the faster visible stream to the slower stream's latest
// available frame so frames are not dropped before they can be paired.
std::optional<long long> VideoCompareView::drain_pair(long long target) {
    const auto visible = shown_videos();
    long long paired = target;
    for (const PlayedVideo* video : visible) {
        const long long taken = video == nullptr || video->frames.empty() ? timeline_.anchor_frame() : video->frames.rbegin()->first;
        paired = std::min(paired, video == nullptr ? taken : video->decoder->latest_frame_number().value_or(taken));
    }
    take_due_frames(visible, target, paired);
    return newest_common_frame(visible, target);
}

// Drains due frames from every decoder (capped at `paired` for the visible pair)
// and bounds per-stream history to 3 frames, recycling evicted pixel buffers.
void VideoCompareView::take_due_frames(VisiblePair visible, long long target, long long paired) {
    const auto [source, distorted] = visible;
    for (auto& [key, video] : pool_) {
        std::map<long long, FramePixels>& history = video.frames;
        const long long due = &video == source || &video == distorted ? paired : target;
        for (PlaybackFrame& frame : video.decoder->drain_through(video.key_at(due))) {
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

// Handles buffering when no common frame pair is ready yet.
void VideoCompareView::wait_for_pair(long long target) {
    if (wanted_playing_) log_playback("buffering: no pair of frames to show");
    const auto decision = timeline_.waiting(target, wanted_playing_);
    if (decision == PlaybackTimeline::Wait::underrun) fell_behind();
    if (decision == PlaybackTimeline::Wait::hold_audio) stop_audio();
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
    if (timeline_.present(frame, target, wanted_playing_, clock())) {
        fell_behind();  // Status callbacks can replace the pool.
        if (!pool_active_ || timeline_.presented() != frame) return;
    }
    const auto [source, distorted] = shown_videos();
    const double fps = series_.front().fps;
    frame_ = static_cast<long long>(std::nearbyint(frame / fps * selected_pair().fps));
    source_surface_->set_frame(source->at(frame), playback_dimensions(desired_.front().comparison, pool_maximum_));
    distorted_surface_->set_frame(distorted->at(frame), playback_dimensions(selected_pair(), pool_maximum_));
    (showing_source_ ? source_surface_ : distorted_surface_)->update_frame();
    const double shown_at = clock();
    timeline_.displayed(wanted_playing_, shown_at);
    if (wanted_playing_) {
        log_playback("playing");
    }
    if (timeline_.take_audio_restart(wanted_playing_, shown_at)) {
        start_audio();
    }
    emit position_changed(static_cast<int>(std::nearbyint(frame / fps * 1000)));
    // Update status for whichever backend is active (Loop may have re-entered native).
    playing_status();
    check_end();
    pace(false);  // next tick launches neighbor pre-decoders
}

void VideoCompareView::native_tick() {
    try {
        const int position = native_pool_->poll();
        const auto frame = playback_frame_at_ms(position, selected_pair().fps);
        if (frame != frame_) {
            frame_ = frame;
            emit position_changed(position);
        }
        // Position and playback signals can clear the view, replace the pool or restart a loop.
        // Never keep a reference to the old pool across them.
        if (!native_pool_ || check_end()) return;
        if (wanted_playing_ && !native_pool_->buffering()) {
            if (pool_timer_->isActive()) {
                const auto due = native_pool_->next_tick_ms();
                pool_timer_->start(due ? *due : busy_tick_ms());
            }
        } else {
            pace(!wanted_playing_ && native_pool_->paired_on_selected());
        }
        native_status();
    } catch (const std::exception& error) {
        native_failed(error);
    }
}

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
    // A full axis must match the native window. At fractional scales a half
    // pixel rounds up there, while ties-to-even can leave the last row or column blank.
    const auto extent = [ratio, even](double drawn, int viewport) {
        return std::max(1, drawn == viewport ? qRound(viewport * ratio) : even(drawn * ratio));
    };
    placement.target = {even(visible.drawn.x * ratio), even(visible.drawn.y * ratio),
                        extent(visible.drawn.width, width()), extent(visible.drawn.height, height())};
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
        !series_.empty() && (app_managed_only(effective_film_grain(frame_video_info(selected_pair(), FrameSide::source))) ||
                        app_managed_only(effective_film_grain(frame_video_info(selected_pair(), FrameSide::distorted))));
    if (!series_.empty() && series_.front().source_info.has_audio == false) {
        status.no_sound = playback::no_audio_track();
    } else if (sound_held_back_ && wanted_playing_) {
        // Audio paused while decoding is slower than real time (fell_behind()).
        status.no_sound = playback::NoSound{playback::NoSound::Kind::other, QStringLiteral("the video plays slower than real time")};
    }
    say(status);
}

bool VideoCompareView::at_end() const {
    // Account for up to 0.5 ms rounding in integer millisecond position().
    return last_frame_seconds_ && (position() + 0.5) / 1000.0 >= *last_frame_seconds_;
}

bool VideoCompareView::shown_video_ended() const {
    if (native_pool_) {
        return native_pool_->ended();
    }
    // FFmpeg path: true if either visible worker exited cleanly with no newer
    // frames left queued or buffered past `timeline_.presented()`.
    if (!pool_active_ || timeline_.presented() < 0) {
        return false;
    }
    return std::ranges::any_of(shown_videos(), [this](const PlayedVideo* video) {
        if (video == nullptr || !video->finished || video->failure) {
            return false;
        }
        return timeline_.ended(video->finished, video->decoder->latest_frame_number(),
                               video->frames.empty() ? std::nullopt : std::optional(video->frames.rbegin()->first));
    });
}

bool VideoCompareView::check_end() {
    if (!wanted_playing_ || (!at_end() && !shown_video_ended())) return false;
    // Native pause reports Ended before playing_changed. A signal handler can
    // immediately start a loop or load a different paused comparison.
    const bool ffmpeg = pool_active_;
    set_playing(false);
    if (ffmpeg && pool_active_ && !wanted_playing_ && (at_end() || shown_video_ended())) {
        log_playback("ended");
        say(playback::Ended{});
    }
    return true;
}

void VideoCompareView::start_audio() {
    // Play only the source's audio track across test-video switches.
    if (!audio_enabled_ || series_.empty()) {
        return;
    }
    const FrameComparison& source = series_.front();
    // FFmpeg frame numbers already use the reference video's clock.
    const auto frame = pool_active_ ? std::max(0LL, timeline_.presented()) : frame_;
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
    timeline_.hold_audio(clock());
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

void VideoCompareView::stop_playback(bool keep_frame) {
    native_pool_.reset();
    pool_active_ = false;
    pool_timer_->stop();
    for (const auto& [key, video] : pool_) {
        retire(video);
    }
    pool_.clear();
    desired_.clear();
    if (!keep_frame) {
        source_surface_->clear_frame();
        distorted_surface_->clear_frame();
        source_surface_->hide();
        distorted_surface_->hide();
    }
    stop_audio();
}

}  // namespace vml::app
