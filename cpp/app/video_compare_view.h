// Video Compare's playback view (the Python app's
// vmaf_app/ui/video_compare_view.py): the source against the test video
// shown, frame by frame in step.
//
// Natively where it can (NativePool, Windows): FFmpeg's libraries decode on
// the GPU and the app's presenter draws the pair, HDR included. Otherwise
// FFmpeg itself decodes the source, the test video shown and its neighbours,
// each in a worker of its own a few frames ahead (StreamDecodeWorker), so
// that switching to a neighbour is instant; the view keeps the one playback
// clock and shows a frame only when the source and the test video both have
// that frame's number, the neighbours following the same clock without ever
// holding up the pair shown. The source's soundtrack plays with ffplay.
#pragma once

#include <QFutureWatcher>
#include <QImage>
#include <QPointF>
#include <QRect>
#include <QString>
#include <QWidget>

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
#ifdef VML_NATIVE_PLAYBACK
#include "native_pool.h"
#endif
#include "vml/frame_extract.h"
#include "vml/platform/process.h"
#include "zoom.h"

class QTimer;

namespace vml::app {

class VideoCompareView;

// Where FFmpeg's frames of one side are drawn: fitted to the view, or where
// the zoom puts them, with dark bars around. A zoomed frame is dragged here.
class StreamSurface : public QWidget {
    Q_OBJECT

public:
    explicit StreamSurface(VideoCompareView* view);

    // The frame it shows (`size` its pixels); painted when shown.
    void set_frame(FramePixels pixels, Size size);
    void clear_frame();
    bool shows(const FramePixels& pixels) const { return pixels && pixels == pixels_; }
    // Paints its new frame: only where the last was drawn, when drawn the
    // same way (the bars beside it stay as painted).
    void update_frame();
    void refresh_cursor() { drag_.refresh_cursor(); }

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;

private:
    friend class PlaybackTest;  // the view's tests (tests/app)

    using DrawnKey = std::tuple<int, int, double, int, int>;
    DrawnKey drawn_key() const;
    QImage& frame_image();

    VideoCompareView* view_;
    FramePixels pixels_;
    Size size_{0, 0};
    std::optional<QImage> image_;  // made from the pixels when first painted
    // Where the last paint drew a fitted frame, for what view and frame size.
    std::optional<std::pair<DrawnKey, QRect>> drawn_;
    FrameDrag drag_;
};

class VideoCompareView : public QWidget {
    Q_OBJECT

public:
    // A zoomed frame being dragged on the surface showing it.
    bool can_drag_frame() const;
    void drag_frame(QPointF moved);

    // Makes the decoder of one video: the view's tests make stand-ins.
    using DecoderFactory = std::function<PlaybackDecoder*(const FrameComparison& comparison, FrameSide side,
                                                          long long start_frame, const PreviewColorSettings& colors,
                                                          std::optional<Size> maximum, QObject* parent)>;

    // `ffmpeg`: the FFmpeg to decode with, asked for each start. `zoom`: the
    // tab's, shared with its still frames.
    VideoCompareView(std::function<std::string()> ffmpeg, Zoom& zoom, QWidget* parent = nullptr);
    ~VideoCompareView() override;

    // Whether a video file is there. By default asked of the disk at each
    // call; the tab gives its FileChecks' (file_checks.h).
    using Found = std::function<bool(const std::filesystem::path& path)>;
    static bool found_on_disk(const std::filesystem::path& path);
    void set_found(Found found) { found_ = std::move(found); }

    // Whether a pair can be played, and if not, why (in English, as the
    // engine's messages are; tr_message translates it): a resolution test,
    // a file missing (by `found`), or a raw stream whose guessed frame rate
    // disagrees.
    static std::pair<bool, std::string> can_play(const FrameComparison& comparison, const Found& found);

    // Whether the black bars found for `pending` leave its pictures as they
    // are: none on either side, the size compared at unchanged, and neither
    // side boxed while they were looked for. Then the frames playing are
    // the ones the crops give.
    static bool crops_change_nothing(const FrameComparison& pending, const FrameComparison& cropped);
    // Whether `a` and `b` play alike: the same but for the files' facts
    // nothing playing reads, which come in after the videos are opened:
    // their bit rates, level, writing library and encoder, and a container
    // that changes neither whether it is a raw stream nor rawvideo.
    static bool plays_alike(const FrameComparison& a, const FrameComparison& b);
    // For each pair of `wanted`, its place in `playing` if it is there, the
    // same but for its black bars' crops (found since, or other ones); each
    // pair of `playing` counts once.
    static std::vector<std::optional<int>> matched_pairs(const std::vector<FrameComparison>& playing,
                                                         const std::vector<FrameComparison>& wanted);

    // Shows `comparison` (one of `series`, the pairs that can play) at
    // `position_ms`. Another test video of the same series keeps the
    // decoders running; so does a series whose black bars, found since,
    // change nothing (crops_change_nothing), and, played natively, one with
    // `comparison` playing already, whose other test videos or crops changed
    // (NativePool::set_series). False when it cannot be played.
    bool load(const FrameComparison& comparison, int position_ms, bool playing, const PreviewColorSettings& colors,
              const std::vector<FrameComparison>& series, bool source_native);
    // Stops playback and shows nothing.
    void clear();
    void set_position(int position_ms);
    // Playing from the last frame starts again from the first.
    void set_playing(bool playing);
    // Shows the source's frame (true) or the test video's.
    void show_source(bool showing);
    void set_audio_enabled(bool enabled);
    // Decodes again if the colours shown change.
    void set_color_settings(const PreviewColorSettings& colors);
    // How many test videos are kept decoding: extra neighbours are stopped,
    // missing ones started; the pair shown is never touched.
    void set_decoded_videos(int count);
    // Shows the frame again after the zoom, or the part in view, changed.
    void zoom_changed();

    bool is_playing() const { return is_playing_; }
    // Whether FFmpeg itself plays the pair (an SDR preview), not native
    // playback.
    bool plays_with_ffmpeg() const { return pool_active_; }
    // Whether playing was asked for (it may still be buffering).
    bool playback_requested() const { return wanted_playing_; }
    // Whether a video shown has ended at the frame shown, whatever its
    // stated length (an estimate where the file states no count): the end
    // of playback, as the last frame of the shortest video is.
    bool shown_video_ended() const;
    // The position shown, in ms from the first frame.
    int position() const;
    // The decoders still running, those stopping included.
    std::vector<QThread*> live_workers() const;
    // Whether frames are fitted to the view, not zoomed.
    bool fitted() const { return !zoom_.factor; }
    // Where a `frame`-pixel picture of the pair is drawn: at the
    // comparison's scale, so that a source decoded at its own size beside a
    // smaller encode is drawn at the encode's size, and one of another shape
    // keeps its shape. Nothing when nothing is loaded.
    std::optional<Placement> zoom_placement(Size frame) const;
    // The zoom, the view's size, the frame's size and the ratio to use for a
    // `frame`-pixel picture (by default the comparison's own size).
    struct ZoomContext {
        Zoom::Extent view;
        Zoom::Extent frame;
        double ratio;
    };
    std::optional<ZoomContext> zoom_context(std::optional<Size> frame = std::nullopt) const;
    Zoom& zoom() { return zoom_; }

    DecoderFactory make_decoder;
    // Asks whether a video's packets repeat timestamps (gpu_frames.h's
    // timestamps_repeat_early, given the FFmpeg), off the window's thread:
    // the view's tests give a stand-in.
    std::function<bool(const std::string& ffmpeg, const std::filesystem::path& file)> ask_repeats;
    // The playback clock, in seconds (a stand-in in the tests).
    std::function<double()> clock;
#ifdef VML_NATIVE_PLAYBACK
    // What native playback plays with (decoders, presenter, soundtrack), or
    // why it cannot run here: the tests give stand-ins.
    std::function<std::optional<NativePool::Parts>(const PreviewColorSettings& colors, QString& why)> native_parts;
    // Where a native frame of `comparison`'s `side` is drawn: the part of it
    // shown and where in the view, in device pixels.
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
    friend class PlaybackTest;  // the view's tests (tests/app)
    friend class NativePool;    // native playback, which plays on the view's clock and limits
    friend class NativePoolTest;  // its tests (tests/app)

    // What a decoder decodes: a pair (the source's recipe, or a test video's
    // comparison) and its side.
    struct Wanted {
        FrameComparison comparison;
        FrameSide side;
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
    // Native playback failed: FFmpeg plays on, saying why.
    void native_failed(const std::exception& error);
    // Whether native playback plays.
    bool native_active() const;
    // Advances native playback.
    void native_tick();
    // Native playback's status, as each tick says it.
    void native_status();
    // The status for playing or paused now, whichever way it plays: said
    // before each playing_changed.
    void playing_status();
    // Sends `status`, where it is not the one sent last.
    void say(const PlaybackStatus& status);
    int decoder_limit() const { return 1 + decoded_videos_; }
    FrameComparison source_recipe() const;
    void sync_pool();
    void launch_missing();
    void stream_ready(const std::string& key, PlaybackDecoder* worker, const playback::FfmpegDecoding& decoding);
    void stream_failed(const std::string& key, PlaybackDecoder* worker, const QString& error);
    void stream_finished(const std::string& key, PlaybackDecoder* worker);
    // Lets go of a decoder taken out of pool_ (cancelled first): deleted
    // once, now or when its thread's finished comes (ended_).
    void retire(PlaybackDecoder* worker);
    long long target_frame() const;
    void tick();
    // tick's steps.
    long long paired_target(long long target, const std::string& source, const std::string& distorted) const;
    void take_due_frames(long long target, long long paired, const std::string& source,
                         const std::string& distorted);
    std::optional<long long> newest_common_frame(const std::string& source, const std::string& distorted);
    void wait_for_pair(long long target, const std::string& source, const std::string& distorted);
    void show_pair(long long frame, long long target, const std::string& source,
                   const std::string& distorted);
    void pool_status();
    void check_end();
    // Whether the frame shown is the last of the shortest video (check_end's end).
    bool at_end() const;
    void start_audio(long long frame);
    void fell_behind();
    void stop_audio(const char* why = "stopped");
    // Each change of playback's state, and of the soundtrack's, said once in
    // the log, as it happens (issues #204, #220): a silent or stuck play then
    // shows where it stopped.
    void log_playback(const std::string& state);
    void log_sound(const std::string& state);
    // The soundtrack's ffplay, ended by itself: said, with why.
    void check_audio_ended();
    void stop_decoder(bool keep_frame = false);
    std::string source_key() const;

    std::function<std::string()> ffmpeg_;
    Found found_ = found_on_disk;
    Zoom& zoom_;
    std::optional<FrameComparison> comparison_;
    PreviewColorSettings colors_;
    std::vector<FrameComparison> series_;
    // The comparison's files being asked whether their packets repeat timestamps (check_repeats).
    QFutureWatcher<bool>* repeats_check_ = nullptr;
    // The files asked so far for what is loaded: one ffprobe gave no answer for (it can't read it, or ran out
    // of time) is not asked again until the next load (load, from a new series; clear).
    std::set<std::filesystem::path> repeats_asked_;
    int selected_ = 0;
    bool source_native_ = true;
    long long frame_ = 0;
    bool wanted_playing_ = false;
    bool is_playing_ = false;
    bool showing_source_ = false;
    bool audio_enabled_ = true;
    std::optional<platform::ChildProcess> audio_;
    // Why ffplay can't play the soundtrack was logged (start_audio): once.
    bool no_sound_logged_ = false;
    std::string logged_playback_;
    std::string logged_sound_;
    // The soundtrack held back while the frames are behind the clock
    // (fell_behind): said in the status, as no sound and why (issue #204).
    bool sound_held_back_ = false;
    // The soundtrack is to start (again) with the frames, not before
    // audio_resume_at_ (playback fell behind until then).
    bool audio_due_ = false;
    double audio_resume_at_ = 0.0;
    // The decoders, by key: the source's ("s:" and its file, crop and size)
    // and each test video's ("d:" and its index in the series).
    std::map<std::string, PlaybackDecoder*> pool_;
    // Decoders being stopped, which still count against the limit.
    std::set<QThread*> retired_;
    // The decoders in pool_ whose thread's finished has been handled
    // (stream_finished kept them for their frames): one retired goes at
    // once, the others when their finished comes. isRunning() cannot tell
    // the two apart: it is false a moment before finished is sent, so a
    // decoder deleted on it would be deleted again by stream_finished.
    std::set<PlaybackDecoder*> ended_;
    // Native playback's presenter being ended, which counts only as running.
    std::set<QThread*> stopping_;
#ifdef VML_NATIVE_PLAYBACK
    std::unique_ptr<NativePool> native_pool_;
    // What native playback first needs being made (NativePool::load).
    QFutureWatcher<void>* native_loading_ = nullptr;
#endif
    // Why FFmpeg plays and not the native player, for start_ffmpeg and the
    // status; empty: there is none here.
    QString native_problem_;
    std::map<std::string, std::map<long long, FramePixels>> history_;
    std::map<std::string, playback::FfmpegDecoding> decodings_;  // once a frame came
    std::map<std::string, QString> failures_;
    std::vector<std::pair<std::string, Wanted>> desired_;  // in order: the source, then the test videos
    long long clock_frame_ = 0;
    std::optional<double> clock_started_;
    long long presented_ = -1;
    bool buffering_ = true;
    bool pool_active_ = false;
    std::optional<Size> pool_maximum_;
    std::optional<PlaybackStatus> last_status_;  // nothing said yet: none
    int decoded_videos_;
    bool on_screen_ = false;
    // Shown: a pool's surface waits for the view's first paint
    // (NativePool::reveal); `shows_` counts the shows, so that a reveal
    // queued for one is not made for the next.
    bool reveal_after_paint_ = false;
    unsigned shows_ = 0;
    QTimer* pool_timer_ = nullptr;
    QTimer* resize_timer_ = nullptr;
    StreamSurface* source_surface_ = nullptr;
    StreamSurface* distorted_surface_ = nullptr;
};

}  // namespace vml::app
