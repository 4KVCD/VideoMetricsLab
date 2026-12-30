#include "native_pool.h"

#include <QGuiApplication>
#include <QPainter>
#include <QThread>
#include <QWindow>

#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "native_codec.h"
#include "native_device.h"
#include "video_compare_view.h"
#include "video_surround.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "vml/video_playback.h"

namespace vml::app {

namespace {

// Grace period to catch up with the soundtrack before pausing audio to
// rebuffer (absorbs transient 55-60 ms UI-thread hiccups without audio glitches).
constexpr double catch_up_seconds = 0.2;
// Maximum time to wait for audio preroll before falling back to wall-clock playback.
constexpr double audio_preroll_seconds = 15.0;

int position_ms_of(long long frame, double fps) {
    return static_cast<int>(std::nearbyint(static_cast<double>(frame) * 1000 / fps));
}

// Helper thread that runs blocking teardown (presenter/audio) off the UI thread.
class Ender : public QThread {
public:
    Ender(std::function<void()> end, QObject* parent) : QThread(parent), end_(std::move(end)) {}

protected:
    void run() override { end_(); }

private:
    std::function<void()> end_;
};

}  // namespace

// --------------------------------------------------------- PairedFrameWidget

QRect place_in_native_parent(const QWidget& widget) {
    const QWidget* parent = widget.nativeParentWidget();
    return parent == nullptr ? widget.geometry() : QRect(widget.mapTo(parent, QPoint()), widget.size());
}

PairedFrameWidget::PairedFrameWidget(VideoCompareView* view)
    : PannableFrame(
          view, [view] { return view->can_drag_frame(); }, [view](QPointF moved) { view->drag_frame(moved); }) {
    setAttribute(Qt::WA_NativeWindow);
    setAttribute(Qt::WA_DontCreateNativeAncestors);
}

void PairedFrameWidget::paintEvent(QPaintEvent* /*event*/) {
    // Fill with the dark surround colour for the brief moment before the
    // presenter window covers it or during resize strips.
    QPainter(this).fillRect(rect(), video_surround());
}

// ---------------------------------------------------------------- NativePool

namespace {

std::atomic<bool>& native_loaded() {
    static std::atomic<bool> loaded{false};
    return loaded;
}

// Shared state for async NativePool::load() until unload().
struct Loading {
    std::mutex mutex;
    std::optional<QFuture<void>> future;
};

Loading& native_loading() {
    static Loading loading;
    return loading;
}

}  // namespace

QFuture<void> NativePool::load() {
    Loading& state = native_loading();
    const std::lock_guard lock(state.mutex);
    std::optional<QFuture<void>>& loading = state.future;
    if (!loading) {
        loading = QtConcurrent::run([] {
            if (!unavailable()) {
                try {
                    (void)NativeDevice::shared();
                    NativePresentation::prepare();
                } catch (const std::exception&) {
                    // Errors will be reported when playback actually starts.
                }
            }
            native_loaded() = true;
        });
    }
    return *loading;
}

bool NativePool::unload() {
    {
        Loading& state = native_loading();
        const std::lock_guard lock(state.mutex);
        if (state.future && !state.future->isFinished()) {
            return false;
        }
        state.future.reset();
        native_loaded() = false;
    }
    NativeDevice::release_shared();
    return true;
}

bool NativePool::loaded() {
    return native_loaded() || QGuiApplication::platformName() == QStringLiteral("offscreen");
}

std::optional<QString> NativePool::unavailable() {
    if (QGuiApplication::platformName() == QStringLiteral("offscreen")) {
        // Disable native windows on the offscreen platform (also keeps headless
        // tests from initializing GPU drivers).
        return QStringLiteral("native video output is disabled by the offscreen Qt platform");
    }
    if (const std::optional<std::string> problem = load_ffmpeg_libraries()) {
        return QString::fromStdString(*problem);
    }
    return NativePresentation::unavailable();
}

NativePool::Parts NativePool::default_parts(const PreviewColorSettings& colors) {
    const std::shared_ptr<NativeDevice> device = NativeDevice::shared();
    Parts parts;
    parts.player = device->hardware() ? QString::fromLatin1(native_codec(*device->hardware()).player)
                                      : QStringLiteral("FFmpeg");
    parts.make_video = [device](const FrameComparison& comparison, FrameSide side, const PreviewColorSettings& wanted,
                                int position_ms, QObject* owner) -> NativeVideo* {
        return new FfmpegNativeVideo(device, comparison, side, wanted, position_ms, owner);
    };
    const bool hdr_display = colors.display_hdr_enabled == true;
    parts.make_presentation = [device, hdr_display](PairedFrameWidget& surface) -> std::unique_ptr<NativeOutput> {
        return std::make_unique<NativePresentation>(device, surface, hdr_display);
    };
    parts.make_soundtrack = [](const FrameComparison& source, int position_ms,
                               bool enabled) -> std::unique_ptr<Soundtrack> {
        return std::make_unique<FfmpegSoundtrack>(frame_input_path(source, FrameSide::source), position_ms, enabled);
    };
    return parts;
}

NativePool::NativePool(VideoCompareView& view, int selected, int position_ms,
                       const PreviewColorSettings& colors, bool playing, bool source_native, Parts parts)
    : view_(view),
      colors_(colors),
      source_native_(source_native),
      parts_(std::move(parts)),
      selected_(selected),
      fps_(view_.series_.empty() ? 0.0 : view_.series_.front().fps),
      position_(position_ms),
      playing_(playing) {
    if (fps_ <= 0 || std::any_of(view_.series_.begin(), view_.series_.end(), [this](const FrameComparison& item) {
            return std::abs(item.distorted_info.fps - fps_) > .01;
        })) {
        throw std::runtime_error("Native frame lock currently requires matching frame rates");
    }
    frame_ = playback_frame_at_ms(position_ms, fps_);
    const double now = view_.clock();
    clock_ = {frame_, now};
    audio_deadline_ = now + audio_preroll_seconds;
    surface_ = new PairedFrameWidget(&view_);
    surface_->setFocusProxy(&view_);
    surface_->setGeometry(view_.rect());
    surface_->show();
    try {
        output_ = parts_.make_presentation(*surface_);
        audio_ = parts_.make_soundtrack(view_.series_.front(), position_ms, view_.audio_enabled_);
        sync(selected);
    } catch (...) {
        stop();
        throw;
    }
}

NativePool::~NativePool() { stop(); }

void NativePool::conceal() {
    if (surface_ != nullptr) {
        surface_->hide();
    }
}

void NativePool::reveal() {
    if (surface_ != nullptr && !surface_->isVisible()) {
        surface_->show();
        // Redraw at the revealed surface's current size (it may have resized while hidden).
        place();
    }
}

void NativePool::retire_video(NativeVideo* video) {
    video->cancel();
    view_.stopping_.take_decoder(video);
}

void NativePool::sync(int selected) {
    if (selected != selected_) {
        discard_pair();
        selected_ = selected;
    }
    auto recipe = source_playback_comparison(view_.series_[static_cast<std::size_t>(selected)], source_native_);
    recipe.fps = fps_;
    const auto size = source_scaled_size(recipe);
    plan_videos(desired_, {source_key(recipe, size), std::move(recipe), FrameSide::source},
                view_.series_, selected, view_.decoded_videos_);
    for (auto& [key, video] : videos_) {
        if (video.decoder != nullptr && std::ranges::find(desired_, key, &WantedVideo::key) == desired_.end()) {
            stop_video(video);
        }
    }
    for (const auto& wanted : desired_) videos_.try_emplace(wanted.key);
    // If the newly selected video was held back or fell >0.5 s behind (e.g.
    // slow CPU 4K VVC decode), seek it directly to `frame_` instead of waiting.
    PlayedVideo& chosen = shown_test();
    const auto far_behind = [&] {
        return !chosen.decoder->seeking() && !chosen.frames.empty() &&
               chosen.frames.rbegin()->first < frame_ - static_cast<long long>(fps_ / 2);
    };
    if (chosen.decoder != nullptr && (chosen.held_back || far_behind())) {
        seek_to_position(chosen);
    }
    launch_missing();
    shown_ = choose_pair(frame_);
}

void NativePool::set_series(int selected, const std::vector<std::optional<int>>& previous) {
    // A reused index can now name another video or use a different crop.
    // Keep decoded frames, but rebuild the visible pair and placement together.
    discard_pair();
    renumber_test_videos(previous);
    sync(selected);
}

void NativePool::renumber_test_videos(const std::vector<std::optional<int>>& previous) {
    // Rebuild into a new map since keys can shift to indices still occupied.
    std::map<VideoKey, PlayedVideo> kept;
    for (std::size_t index = 0; index < previous.size(); ++index) {
        if (!previous[index]) {
            continue;
        }
        if (auto moved = videos_.extract(*previous[index])) {
            moved.key() = static_cast<int>(index);
            kept.insert(std::move(moved));
        }
    }
    for (auto& [key, video] : videos_) {
        if (std::holds_alternative<std::string>(key)) {
            kept.emplace(key, std::move(video));  // Preserve source entry.
        } else if (video.decoder != nullptr) {
            retire_video(video.decoder);
        }
    }
    videos_ = std::move(kept);
}

void NativePool::launch_missing() {
    // Count retiring decoders toward the active limit.
    int occupied = decoders() + view_.stopping_.decoders();
    for (const auto& [key, comparison, side] : ready_videos(desired_, pair_.has_value())) {
        if (closed_ || occupied >= view_.decoder_limit()) break;
        PlayedVideo& video = videos_.at(key);
        if (video.decoder) continue;
        video.first = first_playback_frame(comparison, side);
        video.decoder = parts_.make_video(comparison, side, colors_, position_, &view_);
        video.shading = video.decoder->shading();
        video.decoder->start();
        ++occupied;
    }
}

int NativePool::decoders() const {
    return static_cast<int>(
        std::ranges::count_if(videos_, [](const auto& entry) { return entry.second.decoder != nullptr; }));
}

void NativePool::stop_video(PlayedVideo& video) {
    retire_video(std::exchange(video.decoder, nullptr));
    video.frames.clear();
    video.ended = video.held_back = false;
    video.decoding.reset();
}

void NativePool::discard_pair() {
    if (pair_) {
        output_->discard_pending();
        pair_.reset();
    }
    shown_ = false;
}

bool NativePool::choose_pair(long long target) {
    const auto visible = shown_videos();
    const auto frame = newest_common_frame(visible, target);
    if (!frame || *frame < frame_) return false;

    const auto& reference = visible[0]->at(*frame);
    const auto& test = visible[1]->at(*frame);
    const bool changed = *frame != frame_ || !paired_on_selected();
    if (!changed && pair_->first == reference && pair_->second == test) return true;
    frame_ = *frame;
    position_ = position_ms_of(*frame, fps_);
    pair_.emplace(reference, test);
    if (changed) present_selected();
    return true;
}

void NativePool::present_selected() {
    if (!paired_on_selected()) return;
    const auto& frame = showing_source_ ? pair_->first : pair_->second;
    const auto& wanted = desired_[showing_source_ ? 0 : 1];
    output_->present(frame, view_.native_placement(*frame, wanted.comparison, wanted.side),
                     videos_.at(wanted.key).shading);
}

void NativePool::place() {
    surface_->refresh_cursor();
    present_selected();
}

void NativePool::show_source(bool showing) {
    if (showing_source_ != showing) {
        showing_source_ = showing;
        output_->discard_pending();
        present_selected();
    }
}

void NativePool::set_audio_enabled(bool enabled) { audio_->set_enabled(enabled); }

void NativePool::seek(int position_ms) {
    // Skip seeking any decoder that already buffers `target`.
    const long long target = std::max(0LL, playback_frame_at_ms(position_ms, fps_));
    if (target == frame_) {
        return;
    }
    audio_->set_playing(false);
    audio_running_ = false;
    if (audio_timed_out()) {
        audio_->clear_failed();  // Retry audio after a previous preroll timeout.
    }
    const int position = position_ms_of(target, fps_);
    audio_->seek(position);
    log_sound("sought: prerolling", true);
    const double now = view_.clock();
    audio_deadline_ = now + audio_preroll_seconds;
    frame_ = target;
    position_ = position;
    clock_ = {target, now};
    late_since_.reset();
    discard_pair();
    // Seek the visible pair first and defer neighbor seeks until it arrives
    // (seek_held_back), avoiding GPU decoder contention during jumps.
    for (auto& [key, video] : videos_) {
        if (video.decoder == nullptr) {
            continue;
        }
        if (video.contains(target)) {
            video.held_back = false;
        } else if (key == desired_.front().key || key == VideoKey(selected_)) {
            seek_to_position(video);
        } else {
            video.frames.clear();
            video.ended = false;
            video.held_back = true;
        }
    }
    shown_ = choose_pair(target);
    buffering_ = !shown_;
    if (shown_) {
        seek_held_back();
    }
}

void NativePool::seek_to_position(PlayedVideo& video) {
    video.frames.clear();
    video.ended = video.held_back = false;
    // Seeking one frame early can force a whole extra GOP at a keyframe.
    video.decoder->seek(position_);
}

void NativePool::seek_held_back() {
    for (auto& [key, video] : videos_) {
        if (video.held_back) {
            seek_to_position(video);
        }
    }
}

bool NativePool::audio_timed_out() const {
    const std::optional<playback::NoSound> failed = audio_->failed();
    return failed && failed->kind == playback::NoSound::Kind::preroll_timed_out;
}

void NativePool::set_playing(bool playing) {
    if (playing && audio_timed_out()) {
        // Retry audio from current position after a previous preroll timeout.
        audio_->clear_failed();
        audio_->seek(position_);
        audio_deadline_ = view_.clock() + audio_preroll_seconds;
        log_sound("sought again after the preroll timed out: prerolling", true);
    }
    playing_ = playing;
    clock_ = {frame_, view_.clock()};
    late_since_.reset();
    if (!playing) {
        audio_->set_playing(false);
        audio_running_ = false;
        log_sound("paused");
    }
}

SoundSample NativePool::poll_sound() {
    auto sound = audio_->poll();
    clock_at_ = view_.clock();
    if (sound.state == SoundState::prerolling && clock_at_ > audio_deadline_) {
        audio_->set_failed({playback::NoSound::Kind::preroll_timed_out, QStringLiteral("Audio preroll timed out")});
        sound = audio_->poll();
        if (audio_timed_out()) {
            log_sound("preroll timed out: tried again at the next seek or Play");
        }
    }
    if (sound.state == SoundState::ready && !audio_running_ && sound_sought_) {
        log_sound("prerolled, ready");
    }
    return sound;
}

long long NativePool::target_frame(const SoundSample& sound) {
    if (audio_running_ && sound.state == SoundState::failed) {
        // The wall clock may have drifted while audio drove playback. Anchor
        // it once to the displayed pair, retaining any progress into it.
        const double frame_ms = 1000.0 / fps_;
        const double progress = clock_ms_.value_or(0) - static_cast<double>(frame_) * frame_ms;
        const double elapsed = std::clamp(progress, 0.0, frame_ms / 2);
        clock_ = {frame_, clock_at_ - elapsed / 1000};
        audio_running_ = false;
        late_since_.reset();
    }
    const bool advancing = playing_ && !buffering_;
    clock_ms_ = advancing && audio_running_ ? sound.position_ms : std::nullopt;
    if (!advancing) {
        return frame_;
    }
    return clock_ms_ ? playback_frame_at_ms(*clock_ms_, fps_) : clock_.due(clock_at_, fps_);
}

int NativePool::poll() {
    if (const std::optional<QString> error = output_->error()) {
        throw std::runtime_error(error->toStdString());
    }
    launch_missing();
    auto sound = poll_sound();
    long long target = target_frame(sound);
    const long long reach = shown_reach();
    for (auto& [key, video] : videos_) {
        if (video.decoder != nullptr && !video.held_back) {  // Skip held-back neighbors (frames are pre-seek).
            take_frames(video, target, reach);
        }
    }
    if (!audio_running_ && source().decoder) {
        // The decoder may have just supplied its first timestamp. A new
        // offset starts another preroll and invalidates the earlier sample.
        const auto first = source().decoder->first_frame_ms();
        if (first && *first != audio_->offset_ms()) {
            audio_->set_offset(*first, position_);
            audio_deadline_ = view_.clock() + audio_preroll_seconds;
            sound = poll_sound();
        }
    } else if (playing_ && !buffering_ && audio_running_ && view_.clock() - clock_at_ > 0.002) {
        // A slow decoder drain may have crossed a frame boundary.
        sound = poll_sound();
        target = target_frame(sound);
    }
    const bool matched = shown_ = choose_pair(target);
    if (matched) {
        seek_held_back();
    }
    keep_up(matched, target, sound);
    stop_sound_at_end();
    return position_;
}

// Minimum newest frame across both visible videos (bounds queue eviction in take_frames).
long long NativePool::shown_reach() const {
    long long reach = std::numeric_limits<long long>::max();
    for (const PlayedVideo* video : shown_videos()) {
        reach = std::min(reach, video->frames.empty() ? frame_ : video->frames.rbegin()->first);
    }
    return reach;
}

// Poll status/metadata and pull available frames from `video`'s decoder up to
// `pool_kept_frames`, evicting frames older than 2 before `min(max(frame_, target), newest, reach)`.
void NativePool::take_frames(PlayedVideo& video, long long target, long long reach) {
    NativeVideo& player = *video.decoder;
    const NativeUpdate update = player.poll();
    if (update.error) {
        throw std::runtime_error(update.error->toStdString());
    }
    if (update.decoding) {
        video.decoding = update.decoding;
    }
    video.ended = video.ended || update.ended;
    std::map<long long, NativeFramePtr>& queue = video.frames;
    // Keep 2 frames behind the active/target frame for instant step-back and S
    // swaps, bounded by `reach` so a faster decoder never evicts frames the
    // slower side hasn't reached yet.
    const long long newest = queue.empty() ? frame_ : queue.rbegin()->first;
    const long long floor = std::min({std::max(frame_, target), newest, reach}) - 2;
    std::erase_if(queue, [floor](const auto& item) { return item.first < floor; });
    // Cap buffered frames at pool_kept_frames; skip pulling while a seek is pending.
    while (queue.size() < pool_kept_frames && !player.seeking()) {
        NativeFramePtr sample = player.try_pull();
        if (!sample) {
            break;
        }
        const long long number = playback_frame_at_ns(sample->time_ns, fps_);
        if (number >= frame_) {
            queue[number] = std::move(sample);
        }
    }
}

// Transition between playing and buffering based on pair availability and audio lag.
void NativePool::keep_up(bool matched, long long target, const SoundSample& sound) {
    // Measure lag against the raw audio clock reading (not the interpolated value).
    const std::optional<double> reading = audio_running_ ? sound.reading_ms : std::nullopt;
    const long long due = reading ? playback_frame_at_ms(*reading, fps_) : target;
    bool behind = due - frame_ > 1 || (reading && *reading - position_ > 1000 / fps_);
    if (!behind) {
        late_since_.reset();
    } else if (matched && !buffering_) {  // Allow brief catch-up while audio keeps playing.
        const double now = view_.clock();
        if (!late_since_) {
            late_since_ = now;
        }
        behind = now - *late_since_ > catch_up_seconds;
    }
    if (!matched || behind) {
        late_since_.reset();
        if (!buffering_) {
            audio_->set_playing(false);
            audio_running_ = false;
            if (sound.state != SoundState::failed) {
                audio_->seek(position_);
                audio_deadline_ = view_.clock() + audio_preroll_seconds;
            }
            log_sound(matched ? "sought again for buffering: the frames fell behind the sound"
                              : "sought again for buffering: the pair due is not there",
                      true);
        }
        buffering_ = true;
    } else if (playing_ && sound.state != SoundState::prerolling) {
        if (buffering_) {
            clock_ = {frame_, view_.clock()};
        }
        buffering_ = false;
        if (!audio_running_ && sound.state == SoundState::ready) {
            audio_->set_playing(true);
            audio_running_ = true;
            log_sound("playing");
        }
    }
}

void NativePool::log_sound(const std::string& state, bool sought) {
    sound_sought_ = sought;
    if (state != logged_sound_) {
        logged_sound_ = state;
        app_log::write(app_log::Level::info, "vml.playback", "Video Compare's sound (native): " + state);
    }
}

bool NativePool::ended() const {
    return std::ranges::any_of(shown_videos(), [this](const PlayedVideo* video) {
        return video->ended && (video->frames.empty() || video->frames.rbegin()->first <= frame_);
    });
}

void NativePool::stop_sound_at_end() {
    if (ended()) {
        audio_->set_playing(false);
        log_sound("stopped: the video ended");
    }
}

std::optional<int> NativePool::next_tick_ms() const {
    // Sound uses the next midpoint. Without it we wait for a whole frame.
    const double frame_ms = 1000 / fps_;
    double wait = 0;
    if (clock_ms_) {
        wait = (static_cast<double>(frame_) + 0.5) * frame_ms - *clock_ms_ - (view_.clock() - clock_at_) * 1000;
    } else {
        wait = clock_.until_next_ms(frame_, fps_, view_.clock());
    }
    if (wait <= 0) {
        return std::nullopt;
    }
    return static_cast<int>(std::min(std::ceil(wait) + 1, std::ceil(frame_ms)));
}

playback::Native NativePool::status() const {
    const auto [reference, test] = shown_videos();
    playback::Native status;
    // Paused with a displayed pair is not buffering, even right after a seek.
    status.locked = shown_ && !(buffering_ && playing_);
    status.player = parts_.player;
    status.presenter = output_->name();
    status.no_sound = audio_->failed();
    status.source = reference->decoding;
    status.test = test->decoding;
    return status;
}

void NativePool::resize() {
    surface_->setGeometry(view_.rect());
    if (QWindow* window = surface_->windowHandle()) {
        // Also update the native QWindow geometry for DPI scaling changes.
        window->setGeometry(place_in_native_parent(*surface_));
    }
    place();
}

void NativePool::stop() {
    if (closed_) {
        return;
    }
    closed_ = true;
    for (const auto& [key, video] : videos_) {
        if (video.decoder != nullptr) {
            retire_video(video.decoder);
        }
    }
    videos_.clear();
    pair_.reset();
    PairedFrameWidget* surface = surface_;
    if (audio_) {
        audio_->set_enabled(false);
    }
    if (surface != nullptr) {
        surface->hide();
    }
    if (output_ || audio_) {
        // Destroy presenter and audio on a helper thread; delete `surface` once done.
        auto* ender = new Ender([output = std::shared_ptr<NativeOutput>(std::move(output_)),
                                 audio = std::shared_ptr<Soundtrack>(std::move(audio_))]() mutable {
            audio.reset();
            output.reset();
        }, &view_);
        if (surface != nullptr) {
            QObject::connect(ender, &QThread::finished, surface, &QObject::deleteLater);
        }
        view_.stopping_.take(ender);
        ender->start();
    } else if (surface != nullptr) {
        surface->deleteLater();
    }
    surface_ = nullptr;
}

}  // namespace vml::app
