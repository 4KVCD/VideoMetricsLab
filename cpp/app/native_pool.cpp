#include "native_pool.h"

#include <QGuiApplication>
#include <QMouseEvent>
#include <QPainter>
#include <QPointer>
#include <QThread>
#include <QWindow>

#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

#include "native_device.h"
#include "video_compare_view.h"
#include "video_surround.h"
#include "vml/app_log.h"
#include "vml/platform/system.h"
#include "vml/video_playback.h"

namespace vml::app {

namespace {

// How long playback may run behind its soundtrack, catching up while the
// sound plays on, before it stops the sound to wait for the decoders. The
// window's thread can be held up now and then (55-60 ms every 15 s on one
// PC), leaving the decoders waiting with full queues: stopping and seeking
// the sound each time would make it break off.
constexpr double catch_up_seconds = 0.2;
// How long the soundtrack may take to be ready to play.
constexpr double audio_preroll_seconds = 15.0;
// The failure a preroll that took longer is (Soundtrack::set_failed): the
// one tried again (NativePool::retry_audio).
const QString audio_preroll_timed_out = QStringLiteral("Audio preroll timed out");

// Python's round(): halves to even.
long long round_even(double value) { return static_cast<long long>(std::nearbyint(value)); }

// Ends something of native playback's (the presenter, the sound) on a thread
// of its own, so that the window does not wait for its teardown; then
// `finished` on the window's thread.
class Ender : public QThread {
public:
    Ender(std::function<void()> end, QObject* parent) : QThread(parent), end_(std::move(end)) {}

protected:
    void run() override { end_(); }

private:
    std::function<void()> end_;
};

}  // namespace

// ---------------------------------------------------------- the paired frame

QRect place_in_native_parent(const QWidget& widget) {
    const QWidget* parent = widget.nativeParentWidget();
    return parent == nullptr ? widget.geometry() : QRect(widget.mapTo(parent, QPoint()), widget.size());
}

PairedFrameWidget::PairedFrameWidget(VideoCompareView* view)
    : QWidget(view),
      drag_(
          *this, [view] { return view->can_drag_frame(); }, [view](QPointF moved) { view->drag_frame(moved); }) {
    setFocusPolicy(Qt::StrongFocus);
    setAttribute(Qt::WA_NativeWindow);
    setAttribute(Qt::WA_DontCreateNativeAncestors);
}

void PairedFrameWidget::paintEvent(QPaintEvent* /*event*/) {
    // Painted black, as the frame's surround (video_surround.h). Little of it
    // shows: under its presenter's window nothing painted here does (the
    // presenter fills its window black itself until its first frame), so
    // only before that window is made, and in a strip the view grows by until
    // the window follows at the next frame.
    QPainter(this).fillRect(rect(), video_surround());
}

void PairedFrameWidget::mousePressEvent(QMouseEvent* event) {
    setFocus(Qt::MouseFocusReason);
    if (!drag_.press(event)) {
        QWidget::mousePressEvent(event);
    }
}

void PairedFrameWidget::mouseMoveEvent(QMouseEvent* event) {
    if (!drag_.move(event)) {
        QWidget::mouseMoveEvent(event);
    }
}

void PairedFrameWidget::mouseReleaseEvent(QMouseEvent* event) {
    if (!drag_.release(event)) {
        QWidget::mouseReleaseEvent(event);
    }
}

// ------------------------------------------------------------------ the pool

namespace {

std::atomic<bool>& native_loaded() {
    static std::atomic<bool> loaded{false};
    return loaded;
}

// The loading started (NativePool::load), until unload.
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
                    // Said when playback starts, which makes them again.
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
        // Native windows: none offscreen, which also keeps headless tests from
        // starting the graphics drivers.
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
    parts.make_video = [device](const FrameComparison& comparison, FrameSide side, const PreviewColorSettings& wanted,
                                int position_ms, QObject* owner) -> NativeVideo* {
        return new FfmpegNativeVideo(device, comparison, side, wanted, position_ms, owner);
    };
    const bool hdr_display = colors.display_hdr_enabled == true;
    parts.make_presentation = [device, hdr_display](PairedFrameWidget& surface) -> std::unique_ptr<NativeOutput> {
        return std::make_unique<NativePresentation>(device, reinterpret_cast<NativeWindowHandle>(surface.winId()),
                                                    hdr_display);
    };
    parts.make_soundtrack = [](const FrameComparison& source, int position_ms,
                               bool enabled) -> std::unique_ptr<Soundtrack> {
        return std::make_unique<FfmpegSoundtrack>(frame_input_path(source, FrameSide::source), position_ms, enabled);
    };
    return parts;
}

NativePool::NativePool(VideoCompareView& view, std::vector<FrameComparison> series, int selected, int position_ms,
                       const PreviewColorSettings& colors, bool playing, bool source_native, Parts parts)
    : view_(view),
      series_(std::move(series)),
      colors_(colors),
      source_native_(source_native),
      parts_(std::move(parts)),
      selected_(selected),
      fps_(series_.empty() ? 0.0 : series_.front().fps),
      position_(position_ms),
      playing_(playing) {
    if (fps_ <= 0 || std::any_of(series_.begin(), series_.end(), [this](const FrameComparison& item) {
            return std::abs(item.distorted_info.fps - fps_) > .01;
        })) {
        throw std::runtime_error("Native frame lock currently requires matching frame rates");
    }
    frame_ = round_even(position_ms * fps_ / 1000);
    const double now = view_.clock();
    anchor_ = now;
    anchor_frame_ = frame_;
    audio_deadline_ = now + audio_preroll_seconds;
    surface_ = new PairedFrameWidget(&view_);
    surface_->setFocusProxy(&view_);
    surface_->setGeometry(view_.rect());
    surface_->show();
    try {
        output_ = parts_.make_presentation(*surface_);
        audio_ = parts_.make_soundtrack(series_.front(), position_ms, view_.audio_enabled_);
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
        // The frame again, in the presenter's window now at the surface's
        // size: a frame given while it was hidden went to the window's old
        // size (the window resized while away), or, on macOS, was held.
        place();
    }
}

void NativePool::retire_video(NativeVideo* video) {
    video->cancel();
    view_.retired_.insert(video);
    // isFinished() is true a moment before finished is sent: a video caught
    // in between is deleted below, and finished then finds it gone.
    QObject::connect(video, &QThread::finished, &view_, [view = &view_, video, alive = QPointer<NativeVideo>(video)] {
        view->retired_.erase(video);
        if (alive) {
            alive->deleteLater();
        }
    });
    if (video->isFinished()) {
        view_.retired_.erase(video);
        video->deleteLater();
    }
}

void NativePool::sync(int selected) {
    selected_ = selected;
    source_recipe_ = source_playback_comparison(series_[static_cast<std::size_t>(selected)], source_native_);
    // One source decoder for every pair whose frames it makes alike: at their
    // own size (each pair's crop is the presenter's), or scaled down, cropped
    // first, which only pairs with that crop and size share.
    source_key_ = "s:" + platform::path_text(source_recipe_.source_info.path);
    if (const std::optional<Size> scaled = source_scaled_size(source_recipe_)) {
        const std::optional<CropBox>& crop = source_recipe_.source_crop;
        source_key_ += "|" +
                       (crop ? std::to_string(crop->w) + "," + std::to_string(crop->h) + "," +
                                   std::to_string(crop->x) + "," + std::to_string(crop->y)
                             : std::string("none")) +
                       "|" + std::to_string(scaled->first) + "x" + std::to_string(scaled->second);
    }
    desired_.clear();
    desired_.push_back({source_key_, {source_recipe_, FrameSide::source}});
    for (const int index : neighbour_indices(static_cast<int>(series_.size()), selected, view_.decoded_videos_)) {
        desired_.push_back({distorted_key(index), {series_[static_cast<std::size_t>(index)], FrameSide::distorted}});
    }
    for (auto entry = entries_.begin(); entry != entries_.end();) {
        const bool wanted = std::any_of(desired_.begin(), desired_.end(),
                                        [&entry](const auto& item) { return item.first == entry->first; });
        if (wanted) {
            ++entry;
            continue;
        }
        retire_video(entry->second);
        frames_.erase(entry->first);
        eos_.erase(entry->first);
        held_back_.erase(entry->first);
        entry = entries_.erase(entry);
    }
    // A test video decoded beside the one shown, chosen now, can be far
    // behind it: a decoder slower than playback (4K VVC on the CPU) stops
    // once it falls behind, the few frames it holds kept as ones still to
    // come. Decoded on from there, it would hold playback up for as long as
    // it had been away; sought to the frame shown, it starts as a new
    // decoder does.
    const std::string chosen = distorted_key(selected_);
    if (const auto entry = entries_.find(chosen); entry != entries_.end() && held_back_.erase(chosen) > 0) {
        frames_[chosen].clear();  // chosen before its seek was made: made now
        eos_.erase(chosen);
        seek_to_position(*entry->second);
    } else if (entry != entries_.end() && !entry->second->seeking()) {
        std::map<long long, NativeFramePtr>& queue = frames_[chosen];
        if (!queue.empty() && queue.rbegin()->first < frame_ - static_cast<long long>(fps_ / 2)) {
            queue.clear();
            eos_.erase(chosen);
            // One frame early, as seek() does.
            entry->second->seek(std::max(0, position_ - static_cast<int>(round_even(1000 / fps_))));
        }
    }
    launch_missing();
    choose_pair(frame_);
}

void NativePool::set_series(std::vector<FrameComparison> series, int selected,
                            const std::vector<std::optional<int>>& previous) {
    const std::string source_before = source_key_;
    renumber_test_videos(previous);
    series_ = std::move(series);
    sync(selected);
    if (source_key_ != source_before) {
        // The source is decoded again at another size: the pair on screen
        // waits for its frames (the frame drawn last stays until then).
        pair_.reset();
        pair_index_.reset();
        shown_ = false;
        return;
    }
    // choose_pair draws only a frame that changed: paused, the new crops
    // would not show until playing on.
    if (pair_ && pair_index_ == selected_) {
        present(showing_source_);
    }
}

void NativePool::renumber_test_videos(const std::vector<std::optional<int>>& previous) {
    // The test videos' decoders are kept by their place in the series
    // (distorted_key): each kept one moves to its new place, with its frames
    // and what is known of it; the others stop. Into new maps, as a video
    // can move to a place another one still holds.
    std::map<std::string, std::string> moved;  // old key -> new key
    for (std::size_t index = 0; index < previous.size(); ++index) {
        if (previous[index]) {
            moved[distorted_key(*previous[index])] = distorted_key(static_cast<int>(index));
        }
    }
    // A test video's new key, or none if it is no longer played; any other
    // key (the source's) stays.
    const auto new_key = [&moved](const std::string& key) -> std::optional<std::string> {
        if (!key.starts_with("d:")) {
            return key;
        }
        const auto found = moved.find(key);
        return found == moved.end() ? std::nullopt : std::optional(found->second);
    };
    const auto renumbered = [&new_key](auto& keyed) {
        std::remove_reference_t<decltype(keyed)> kept;
        for (auto& [key, value] : keyed) {
            if (const std::optional<std::string> key_now = new_key(key)) {
                kept.emplace(*key_now, std::move(value));
            }
        }
        keyed = std::move(kept);
    };
    for (const auto& [key, video] : entries_) {
        if (!new_key(key)) {
            retire_video(video);
        }
    }
    renumbered(entries_);
    renumbered(frames_);
    renumbered(shadings_);
    renumbered(decodings_);
    std::set<std::string> ended;
    for (const std::string& key : eos_) {
        if (const std::optional<std::string> key_now = new_key(key)) {
            ended.insert(*key_now);
        }
    }
    eos_ = std::move(ended);
    std::set<std::string> held;
    for (const std::string& key : held_back_) {
        if (const std::optional<std::string> key_now = new_key(key)) {
            held.insert(*key_now);
        }
    }
    held_back_ = std::move(held);
    // The pair on screen, at its new place; gone with its test video, the
    // pair wanted is waited for (the frame drawn last stays until then).
    if (pair_index_) {
        const auto place = std::find(previous.begin(), previous.end(), std::optional<int>(*pair_index_));
        if (place != previous.end()) {
            pair_index_ = static_cast<int>(place - previous.begin());
        } else {
            pair_.reset();
            pair_index_.reset();
            shown_ = false;
        }
    }
}

void NativePool::launch_missing() {
    // Decoders still stopping count too.
    int occupied = static_cast<int>(entries_.size());
    for (QThread* worker : view_.retired_) {
        occupied += worker->isRunning() ? 1 : 0;
    }
    // Until a pair has been shown, only the two videos shown are started.
    // Started with them, the others take the disk and the GPU from them, and
    // the first pair comes later (132 ms against 120-124 ms, for a 4K source
    // and three test videos). They start once it is shown (poll).
    const bool pair_shown = pair_.has_value();
    for (const auto& [key, wanted] : desired_) {
        if (entries_.contains(key) || occupied >= view_.decoder_limit() || closed_) {
            continue;
        }
        if (!pair_shown && key != source_key_ && key != distorted_key(selected_)) {
            continue;
        }
        NativeVideo* player = parts_.make_video(wanted.first, wanted.second, colors_,
                                                std::max(0, position_ - static_cast<int>(round_even(1000 / fps_))),
                                                &view_);
        entries_[key] = player;
        shadings_[key] = player->shading();
        frames_[key];
        player->start();
        ++occupied;
    }
}

bool NativePool::choose_pair(long long target) {
    const std::map<long long, NativeFramePtr>& source = frames_[source_key_];
    const std::map<long long, NativeFramePtr>& distorted = frames_[distorted_key(selected_)];
    std::optional<long long> frame;
    for (const auto& [number, picture] : source) {
        if (number <= target && distorted.contains(number)) {
            frame = number;  // the newest, the map being in order
        }
    }
    if (!frame || *frame < frame_) {
        return false;
    }
    const bool changed = *frame != frame_ || pair_index_ != selected_ || !pair_;
    frame_ = *frame;
    position_ = static_cast<int>(round_even(static_cast<double>(*frame) * 1000 / fps_));
    pair_ = std::pair(source.at(*frame), distorted.at(*frame));
    pair_index_ = selected_;
    if (changed) {
        present(showing_source_);
    }
    return true;
}

void NativePool::present(bool source) {
    const NativeFramePtr& frame = source ? pair_->first : pair_->second;
    const std::string key = source ? source_key_ : distorted_key(*pair_index_);
    const auto shading = shadings_.find(key);
    const FrameComparison& comparison = source ? source_recipe_ : series_[static_cast<std::size_t>(*pair_index_)];
    output_->present(frame, view_.native_placement(*frame, comparison, source ? FrameSide::source : FrameSide::distorted),
                     shading != shadings_.end() ? shading->second : std::nullopt);
}

void NativePool::place() {
    surface_->refresh_cursor();
    if (pair_ && pair_index_ == selected_) {
        present(showing_source_);
    }
}

void NativePool::show_source(bool showing) {
    showing_source_ = showing;
    if (pair_ && pair_index_ == selected_) {
        present(showing_source_);
    }
}

void NativePool::set_audio_enabled(bool enabled) { audio_->set_enabled(enabled); }

void NativePool::seek(int position_ms) {
    // A decoder that already holds the frame wanted is not sought.
    const long long target = std::max(0LL, round_even(position_ms * fps_ / 1000));
    if (target == frame_) {
        return;
    }
    audio_->set_playing(false);
    audio_running_ = false;
    if (std::exchange(audio_timed_out_, false) && audio_->failed() == audio_preroll_timed_out) {
        audio_->clear_failed();  // tried again from here
    }
    audio_->seek(static_cast<int>(round_even(static_cast<double>(target) * 1000 / fps_)));
    log_sound("sought: prerolling");
    const double now = view_.clock();
    audio_deadline_ = now + audio_preroll_seconds;
    frame_ = target;
    position_ = static_cast<int>(round_even(static_cast<double>(target) * 1000 / fps_));
    anchor_ = now;
    anchor_frame_ = target;
    late_since_.reset();
    pair_.reset();
    pair_index_.reset();
    // The pair to be shown first: the other test videos are sought once it
    // is (seek_held_back). Sought at once, they shared the GPU's decoder with
    // it: with three 30 s HEVC clips and their reference, a jump to a worst
    // frame took nearly twice as long. Their frames are not taken
    // meanwhile, so their decoders stop once their queues are full.
    const std::string chosen = distorted_key(selected_);
    for (const auto& [key, player] : entries_) {
        std::map<long long, NativeFramePtr>& queue = frames_[key];
        if (queue.contains(target)) {
            held_back_.erase(key);
            continue;
        }
        queue.clear();
        eos_.erase(key);
        if (key == source_key_ || key == chosen) {
            held_back_.erase(key);
            seek_to_position(*player);
        } else {
            held_back_.insert(key);
        }
    }
    shown_ = choose_pair(target);
    buffering_ = !shown_;
    if (shown_) {
        seek_held_back();
    }
}

void NativePool::seek_to_position(NativeVideo& player) {
    // One frame early: rounding a fractional frame time to milliseconds must
    // not seek just beyond the frame wanted.
    player.seek(std::max(0, position_ - static_cast<int>(round_even(1000 / fps_))));
}

void NativePool::seek_held_back() {
    for (const std::string& key : std::exchange(held_back_, {})) {
        if (const auto entry = entries_.find(key); entry != entries_.end()) {
            frames_[key].clear();
            eos_.erase(key);
            seek_to_position(*entry->second);
        }
    }
}

void NativePool::retry_audio() {
    // A preroll that timed out: the soundtrack sought again where playback
    // is, given the preroll's time again; not one that failed since for
    // another reason (its file could not be read), which would not pass.
    audio_timed_out_ = false;
    if (audio_->failed() != audio_preroll_timed_out) {
        return;
    }
    audio_->clear_failed();
    audio_->seek(position_);
    audio_deadline_ = view_.clock() + audio_preroll_seconds;
    log_sound("sought again after the preroll timed out: prerolling");
}

void NativePool::set_playing(bool playing) {
    if (playing && audio_timed_out_) {
        retry_audio();
    }
    playing_ = playing;
    anchor_ = view_.clock();
    anchor_frame_ = frame_;
    late_since_.reset();
    if (!playing) {
        audio_->set_playing(false);
        audio_running_ = false;
        log_sound("paused");
    }
}

int NativePool::poll() {
    if (const std::optional<QString> error = output_->error()) {
        throw std::runtime_error(error->toStdString());
    }
    launch_missing();
    std::optional<double> audio_ms = audio_->poll();
    double polled_at = view_.clock();
    if (!audio_->ready() && !audio_->failed() && view_.clock() > audio_deadline_) {
        audio_->set_failed(audio_preroll_timed_out);
        audio_timed_out_ = true;
        log_sound("preroll timed out: tried again at the next seek or Play");
    } else if (audio_->ready() && !audio_running_ && logged_sound_.starts_with("sought")) {
        log_sound("prerolled, ready");
    }
    long long target = frame_;
    std::optional<double> clock_ms;
    if (playing_ && !buffering_) {
        if (audio_running_ && audio_ms) {
            target = round_even(*audio_ms * fps_ / 1000);
            clock_ms = audio_ms;
        } else {
            target = anchor_frame_ + static_cast<long long>((view_.clock() - anchor_) * fps_);
        }
    }
    const long long reach = shown_reach();
    for (const auto& [key, player] : entries_) {
        if (!held_back_.contains(key)) {  // their frames are from before the seek
            take_frames(key, *player, target, reach);
        }
    }
    // The work above can take time with a newly selected decoder, so the
    // soundtrack's clock is read again before the pair is chosen.
    if (playing_ && !buffering_ && audio_running_ && view_.clock() - polled_at > 0.002) {
        audio_ms = audio_->poll();
        if (audio_ms) {
            target = round_even(*audio_ms * fps_ / 1000);
            clock_ms = audio_ms;
            polled_at = view_.clock();
        }
    }
    clock_ms_ = clock_ms;
    clock_at_ = polled_at;
    const bool matched = shown_ = choose_pair(target);
    if (matched && !held_back_.empty()) {
        seek_held_back();
    }
    keep_up(matched, target);
    stop_sound_at_end();
    return position_;
}

// The newest frame both videos shown have, which limits the queues' floor
// (take_frames).
long long NativePool::shown_reach() const {
    long long reach = std::numeric_limits<long long>::max();
    for (const std::string& key : {source_key_, distorted_key(selected_)}) {
        const auto queue = frames_.find(key);
        reach = std::min(reach, queue == frames_.end() || queue->second.empty() ? frame_ : queue->second.rbegin()->first);
    }
    return reach;
}

// Takes `player`'s news (an error, how it decodes, its end) and its frames, as
// far as its queue (`key`'s) keeps them, while the frame due is `target`
// and both videos shown have come to `reach`.
void NativePool::take_frames(const std::string& key, NativeVideo& player, long long target, long long reach) {
    const NativeUpdate update = player.poll();
    if (update.error) {
        throw std::runtime_error(update.error->toStdString());
    }
    if (key == source_key_) {
        // The soundtrack's clock counts from the source's first frame
        // too, known from its first frame, before the sound starts.
        if (const std::optional<int> first_ms = player.first_frame_ms();
            first_ms && *first_ms != audio_->offset_ms() && !audio_running_) {
            audio_->set_offset(*first_ms, position_);
        }
    }
    if (update.decoding) {
        decodings_[key] = *update.decoding;
    }
    if (update.ended) {
        eos_.insert(key);
    }
    std::map<long long, NativeFramePtr>& queue = frames_[key];
    // Keep two frames before the one shown (while playing, before the one
    // about to be shown), for instant S and arrow-key swaps; the pair
    // shown holds its own. While playing, the floor counts from the
    // target: counted from the frame shown, the queue would still be full
    // of past frames when the clock moved two frames on, and one frame in
    // five would be skipped at 120 fps. The floor also stops at how far
    // both videos shown have come: counted from this queue alone, a video
    // decoded ahead of the other would drop frames the other has yet to
    // reach, so the pair waited for would never come.
    const long long newest = queue.empty() ? frame_ : queue.rbegin()->first;
    const long long floor = std::min({std::max(frame_, target), newest, reach}) - 2;
    std::erase_if(queue, [floor](const auto& item) { return item.first < floor; });
    // Two previous frames, the current one and two upcoming ones: a limit
    // on the GPU surfaces held, while a step back or forward stays
    // instant. Nothing is taken while the decoder's seek is still to be
    // made: until then it can still give frames from before the seek.
    while (queue.size() < pool_kept_frames && !player.seeking()) {
        NativeFramePtr sample = player.try_pull();
        if (!sample) {
            break;
        }
        const long long number = round_even(static_cast<double>(sample->time_ns) / 1e9 * fps_);
        if (number >= frame_) {
            queue[number] = std::move(sample);
        }
    }
}

// Plays on, or buffers: when the pair due is not there (`matched`), or
// playback fell behind its soundtrack and could not catch up, the sound
// stops and is sought again; once the pair is there and the sound ready,
// both go on.
void NativePool::keep_up(bool matched, long long target) {
    // Falling behind is judged by the soundtrack clock's own reading, not the
    // value carried on between its steps, which picks the frame.
    const std::optional<double> reading = audio_running_ ? audio_->reading_ms() : std::nullopt;
    const long long due = reading ? round_even(*reading * fps_ / 1000) : target;
    bool behind = due - frame_ > 1 || (reading && *reading - position_ > 1000 / fps_);
    if (!behind) {
        late_since_.reset();
    } else if (matched && !buffering_) {  // a moment to catch up, with the sound playing on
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
            if (!audio_->failed()) {
                audio_->seek(position_);
                audio_deadline_ = view_.clock() + audio_preroll_seconds;
            }
            log_sound(matched ? "sought again for buffering: the frames fell behind the sound"
                              : "sought again for buffering: the pair due is not there");
        }
        buffering_ = true;
    } else if (playing_ && (audio_->ready() || audio_->failed())) {
        if (buffering_) {
            anchor_ = view_.clock();
            anchor_frame_ = frame_;
        }
        buffering_ = false;
        if (!audio_running_ && !audio_->failed()) {
            audio_->set_playing(true);
            audio_running_ = true;
            log_sound("playing");
        }
    }
}

void NativePool::log_sound(const std::string& state) {
    if (state != logged_sound_) {
        logged_sound_ = state;
        app_log::write(app_log::Level::info, "vml.playback", "Video Compare's sound (native): " + state);
    }
}

bool NativePool::ended() const {
    for (const std::string& key : {source_key_, distorted_key(selected_)}) {
        if (!eos_.contains(key)) {
            continue;
        }
        const auto queue = frames_.find(key);
        if (queue == frames_.end() || queue->second.empty() || queue->second.rbegin()->first <= frame_) {
            return true;
        }
    }
    return false;
}

void NativePool::stop_sound_at_end() {
    if (ended()) {
        audio_->set_playing(false);
        log_sound("stopped: the video ended");
    }
}

std::optional<int> NativePool::next_tick_ms() const {
    // 1 ms after the next frame becomes due, which is half a frame before its
    // time, because poll rounds the clock. Ticking every half frame instead,
    // most ticks would find nothing to do (250 a second at 120 fps).
    const double frame_ms = 1000 / fps_;
    double wait = 0;
    if (clock_ms_) {
        wait = (static_cast<double>(frame_) + 0.5) * frame_ms - *clock_ms_ - (view_.clock() - clock_at_) * 1000;
    } else {
        wait = (anchor_ + static_cast<double>(frame_ + 1 - anchor_frame_) / fps_ - view_.clock()) * 1000;
    }
    if (wait <= 0) {
        return std::nullopt;
    }
    return static_cast<int>(std::min(std::ceil(wait) + 1, std::ceil(frame_ms)));
}

playback::Native NativePool::status() const {
    const auto decoding_of = [this](const std::string& key) -> std::optional<playback::NativeDecoding> {
        const auto found = decodings_.find(key);
        return found != decodings_.end() ? std::optional(found->second) : std::nullopt;
    };
    playback::Native status;
    // Paused on the pair on screen is not buffering, even after a seek.
    status.locked = shown_ && !(buffering_ && playing_);
    status.presenter = NativePresentation::name();
    status.no_sound = audio_->failed();
    status.source = decoding_of(source_key_);
    status.test = decoding_of(distorted_key(selected_));
    return status;
}

void NativePool::resize() {
    surface_->setGeometry(view_.rect());
    if (QWindow* window = surface_->windowHandle()) {
        // Its window too: on a screen of another scaling the widget keeps its
        // size, and Qt its window's pixels, smaller or larger than the view.
        window->setGeometry(place_in_native_parent(*surface_));
    }
    place();
}

void NativePool::stop() {
    if (closed_) {
        return;
    }
    closed_ = true;
    for (const auto& [key, player] : entries_) {
        retire_video(player);
    }
    entries_.clear();
    frames_.clear();
    pair_.reset();
    PairedFrameWidget* surface = surface_;
    if (audio_) {
        audio_->set_enabled(false);
    }
    if (surface != nullptr) {
        surface->hide();
    }
    if (output_ || audio_) {
        // The presenter and the sound end on a thread of their own, each
        // waiting for its thread; the presenter's window sits in the surface,
        // which goes once the presenter has.
        auto* ender = new Ender([output = std::shared_ptr<NativeOutput>(std::move(output_)),
                                 audio = std::shared_ptr<Soundtrack>(std::move(audio_))]() mutable {
            audio.reset();
            output.reset();
        }, &view_);
        view_.stopping_.insert(ender);
        QObject::connect(ender, &QThread::finished, &view_, [view = &view_, ender, surface] {
            view->stopping_.erase(ender);
            ender->deleteLater();
            if (surface != nullptr) {
                surface->deleteLater();
            }
        });
        ender->start();
    } else if (surface != nullptr) {
        surface->deleteLater();
    }
    surface_ = nullptr;
}

}  // namespace vml::app
