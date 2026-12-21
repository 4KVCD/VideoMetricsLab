// Synchronized playback view for Video Compare (source vs. test video).
//
// Uses native GPU decoding and presentation (NativePool) where available,
// including HDR. Otherwise falls back to a pool of FFmpeg decode workers
// (StreamDecodeWorker) decoding the source, active test video, and neighbors
// a few frames ahead for instant switching, with a single playback clock and
// ffplay for source audio.
#pragma once

#include <QFutureWatcher>
#include <QImage>
#include <QPointF>
#include <QRect>
#include <QString>
#include <QWidget>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "frame_drag.h"
#include "playback_status.h"
#include "playback_worker.h"
#include "stopping_threads.h"
#include "played_video.h"
#ifdef VML_NATIVE_PLAYBACK
#include "native_pool.h"
#endif
#include "vml/frame_extract.h"
#include "vml/platform/process.h"
#include "zoom.h"

class QTimer;

namespace vml::app {

class VideoCompareView;

// Software-painted surface for one side of the FFmpeg fallback playback path,
// with letterboxing and zoomed frame panning.
class StreamSurface : public QWidget {
    Q_OBJECT

public:
    explicit StreamSurface(VideoCompareView* view);

    // Stores the next frame's pixels (QImage is constructed lazily on paint).
    void set_frame(FramePixels pixels, Size size);
    void clear_frame();
    bool shows(const FramePixels& pixels) const { return pixels && pixels == pixels_; }
    // Repaints only the video rect when geometry/size are unchanged, skipping letterbox bars.
    void update_frame();
    void refresh_cursor() { drag_.refresh_cursor(); }

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;

private:
    friend class PlaybackTest;

    using DrawnKey = std::tuple<int, int, double, int, int>;
    DrawnKey drawn_key() const;
    QImage& frame_image();

    VideoCompareView* view_;
    FramePixels pixels_;
    Size size_{0, 0};
    std::optional<QImage> image_;  // lazily wrapped around `pixels_` on first paint
    // Cached (key, aligned video rect) from the last fitted paint.
    std::optional<std::pair<DrawnKey, QRect>> drawn_;
    FrameDrag drag_;
};

class VideoCompareView : public QWidget {
    Q_OBJECT

public:
    // Zoomed-frame pan callbacks used by StreamSurface::drag_.
    bool can_drag_frame() const;
    void drag_frame(QPointF moved);

    // Factory for FFmpeg decode workers (overridable in unit tests).
    using DecoderFactory = std::function<PlaybackDecoder*(const FrameComparison& comparison, FrameSide side,
                                                          long long start_frame, const PreviewColorSettings& colors,
                                                          std::optional<Size> maximum, QObject* parent)>;

    // `ffmpeg` returns the FFmpeg binary path; `zoom` is shared with still frames.
    VideoCompareView(std::function<std::string()> ffmpeg, Zoom& zoom, QWidget* parent = nullptr);
    ~VideoCompareView() override;

    // File-existence predicate (defaults to filesystem check; tab injects FileChecks).
    using Found = std::function<bool(const std::filesystem::path& path)>;
    static bool found_on_disk(const std::filesystem::path& path);
    void set_found(Found found) { found_ = std::move(found); }

    // Checks whether `comparison` is playable; on failure returns an English
    // reason string (translated via tr_message at the UI layer).
    static std::pair<bool, std::string> can_play(const FrameComparison& comparison, const Found& found);

    // True if newly detected black-bar crops leave both sides uncropped and
    // output dimensions unchanged, so running decoders can keep going.
    static bool crops_change_nothing(const FrameComparison& pending, const FrameComparison& cropped);
    // True if `a` and `b` are equivalent for playback (ignoring metadata fields
    // like bitrate, level, encoder tags, and compatible container names that
    // may arrive after probing).
    static bool plays_alike(const FrameComparison& a, const FrameComparison& b);
    // Matches each pair in `wanted` to an index in `playing` ignoring crop
    // differences (each `playing` entry matched at most once).
    static std::vector<std::optional<int>> matched_pairs(const std::vector<FrameComparison>& playing,
                                                         const std::vector<FrameComparison>& wanted);

    // Loads `comparison` (within `series`) at `position_ms`. Reuses running
    // decoders when switching within the same series, when newly detected crops
    // are no-ops, or when NativePool can hot-swap the series. Returns false if unplayable.
    bool load(const FrameComparison& comparison, int position_ms, bool playing, const PreviewColorSettings& colors,
              const std::vector<FrameComparison>& series, bool source_native);
    // Stops playback and clears the view.
    void clear();
    void set_position(int position_ms);
    // Starts/pauses playback (restarting from frame 0 if currently at the end).
    void set_playing(bool playing);
    // Switches displayed side: true = source, false = distorted test video.
    void show_source(bool showing);
    void set_audio_enabled(bool enabled);
    // Restarts decoding if preview color settings changed.
    void set_color_settings(const PreviewColorSettings& colors);
    // Updates the number of test videos kept decoded in parallel.
    void set_decoded_videos(int count);
    // Updates presentation or decode resolution after zoom/pan changes.
    void zoom_changed();

    bool is_playing() const { return is_playing_; }
    // True when running on the FFmpeg SDR fallback pool rather than NativePool.
    bool plays_with_ffmpeg() const { return pool_active_; }
    // True if playback was requested (even while still buffering).
    bool playback_requested() const { return wanted_playing_; }
    // True if either displayed stream reached EOF at the current frame (even
    // if shorter than the estimated duration).
    bool shown_video_ended() const;
    // Current playback position in milliseconds from frame 0.
    int position() const;
    // All currently running decode worker threads, including retiring ones.
    std::vector<QThread*> live_workers() const;
    // True when fit-to-view (no explicit zoom factor).
    bool fitted() const { return !zoom_.factor; }
    // Computes zoomed draw placement for `frame` scaled to the comparison's
    // reference dimensions, or nullopt if nothing is loaded.
    std::optional<Placement> zoom_placement(Size frame) const;
    // View size, frame size, and pixel ratio used for zoom calculations.
    struct ZoomContext {
        Zoom::Extent view;
        Zoom::Extent frame;
        double ratio;
    };
    std::optional<ZoomContext> zoom_context(std::optional<Size> frame = std::nullopt) const;
    Zoom& zoom() { return zoom_; }

    DecoderFactory make_decoder;
    // Off-thread probe checking whether a file has repeated early timestamps (overridable in tests).
    std::function<bool(const std::string& ffmpeg, const std::filesystem::path& file)> ask_repeats;
    // Monotonic playback clock in seconds (overridable in tests).
    std::function<double()> clock;
#ifdef VML_NATIVE_PLAYBACK
    // Factory for NativePool's decoders/presenter/audio (overridable in tests).
    std::function<std::optional<NativePool::Parts>(const PreviewColorSettings& colors, QString& why)> native_parts;
    // Computes source crop and destination rect in device pixels for native presentation.
    NativeOutput::Placement native_placement(const NativeFrame& frame, const FrameComparison& comparison,
                                             FrameSide side) const;
#endif

signals:
    void position_changed(int position_ms);
    void playing_changed(bool playing);
    void status_changed(const vml::app::PlaybackStatus& status);

protected:
    void resizeEvent(QResizeEvent* event) override;
    bool event(QEvent* event) override;
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;

private:
    friend class PlaybackTest;
    friend class NativePool;
    friend class NativePoolTest;

    // Per-stream state for the FFmpeg fallback decoder pool.
    struct PlayedVideo {
        PlaybackDecoder* decoder = nullptr;
        std::map<long long, FramePixels> frames;
        std::optional<playback::FfmpegDecoding> decoding;  // populated on first frame
        std::optional<QString> failure;
        bool finished = false;  // worker thread exited; retained for buffered frames
    };

    void wake();
    void pace(bool settled);
    int busy_tick_ms() const;
    std::optional<Size> wanted_maximum() const;
    void follow_decode_size();
    bool decode_size_changes(std::optional<Size> maximum) const;
    void check_repeats();
    void restart_decoder(bool realtime);
    void start_ffmpeg(bool realtime, bool keep_frame = false);
    // Falls back to FFmpeg playback after a native playback error.
    void native_failed(const std::exception& error);
    // True while native playback is active or initializing.
    bool native_active() const;
    void native_tick();
    void native_status();
    // Emits current playing/paused status before playing_changed.
    void playing_status();
    // Emits status_changed only when `status` differs from `last_status_`.
    void say(const PlaybackStatus& status);
    int decoder_limit() const { return 1 + decoded_videos_; }
    FrameComparison source_recipe() const;
    void sync_pool();
    void launch_missing();
    void stream_failed(const VideoKey& key, PlaybackDecoder* worker, const QString& error);
    void stream_finished(const VideoKey& key, PlaybackDecoder* worker);
    // Looks up `key` in `pool_` only if still owned by `worker`.
    PlayedVideo* played_by(const VideoKey& key, const PlaybackDecoder* worker);
    // Stops and tracks a decoder removed from `pool_`.
    void retire(const PlayedVideo& video);
    long long target_frame() const;
    void tick();
    // Helper steps for tick().
    long long paired_target(long long target) const;
    void take_due_frames(long long target, long long paired);
    std::optional<long long> newest_common_frame(long long target) const;
    void wait_for_pair(long long target);
    void show_pair(long long frame, long long target);
    void pool_status();
    void check_end();
    // True if the displayed frame is the last frame of the shortest video.
    bool at_end() const;
    void start_audio(long long frame);
    void fell_behind();
    void stop_audio(const char* why = "stopped");
    // Deduplicated diagnostic logging for playback and audio state transitions (#204, #220).
    void log_playback(const std::string& state);
    void log_sound(const std::string& state);
    // Checks if ffplay exited unexpectedly and logs the reason.
    void check_audio_ended();
    void stop_decoder(bool keep_frame = false);
    // Returns [source, distorted] PlayedVideo pointers (nullptr if not in pool).
    std::array<const PlayedVideo*, 2> shown_videos() const;

    std::function<std::string()> ffmpeg_;
    Found found_ = found_on_disk;
    Zoom& zoom_;
    std::optional<FrameComparison> comparison_;
    PreviewColorSettings colors_;
    std::vector<FrameComparison> series_;
    // Async probe checking whether loaded files have repeated early packet timestamps.
    QFutureWatcher<bool>* repeats_check_ = nullptr;
    // Files already probed for this series so unreadable/timed-out files are not retried.
    std::set<std::filesystem::path> repeats_asked_;
    int selected_ = 0;
    bool source_native_ = true;
    long long frame_ = 0;
    bool wanted_playing_ = false;
    bool is_playing_ = false;
    bool showing_source_ = false;
    bool audio_enabled_ = true;
    std::optional<platform::ChildProcess> audio_;
    // Prevents repeating the same ffplay startup failure log.
    bool no_sound_logged_ = false;
    std::string logged_playback_;
    std::string logged_sound_;
    // Audio suppressed while playback is falling behind real time (#204).
    bool sound_held_back_ = false;
    // Deferred audio restart once playback keeps up past `audio_resume_at_`.
    bool audio_due_ = false;
    double audio_resume_at_ = 0.0;
    std::map<VideoKey, PlayedVideo> pool_;  // active FFmpeg decoders
    StoppingThreads stopping_{*this};  // retiring decoders from either path still count against limit
#ifdef VML_NATIVE_PLAYBACK
    std::unique_ptr<NativePool> native_pool_;
    // Async initialization of NativePool parts.
    QFutureWatcher<void>* native_loading_ = nullptr;
#endif
    // Error string explaining fallback from native playback to FFmpeg (empty if none).
    QString native_problem_;
    std::vector<WantedVideo> desired_;  // source first, then selected and neighbor test videos
    long long clock_frame_ = 0;
    std::optional<double> clock_started_;
    long long presented_ = -1;
    bool buffering_ = true;
    bool pool_active_ = false;
    std::optional<Size> pool_maximum_;
    std::optional<PlaybackStatus> last_status_;
    int decoded_videos_;
    bool on_screen_ = false;
    // Defers NativePool::reveal() until after this widget's first paint;
    // `shows_` invalidates stale queued reveals across hide/show cycles.
    bool reveal_after_paint_ = false;
    unsigned shows_ = 0;
    QTimer* pool_timer_ = nullptr;
    QTimer* resize_timer_ = nullptr;
    StreamSurface* source_surface_ = nullptr;
    StreamSurface* distorted_surface_ = nullptr;
};

}  // namespace vml::app
