// Video Compare's native playback (the Python app's LockedNativePool): one
// decoder per video (the source, and the selected test video with its
// neighbours), each test frame paired with the source frame of the same
// number before the one presenter draws either, in time with the source's
// soundtrack (with the wall clock where it cannot play). The frames are
// always paired here, never shown by separate sinks, so the two videos
// cannot drift apart.
#pragma once

#include <QFuture>
#include <QString>
#include <QWidget>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "frame_drag.h"
#include "native_decoder.h"
#include "native_presentation.h"
#include "native_soundtrack.h"
#include "played_video.h"
#include "vml/frame_extract.h"

namespace vml::app {

class NativeDevice;
class VideoCompareView;

// Where the window of `widget` (one with a window of its own) belongs: a
// window is placed in the nearest window around it, which need not be the
// widget's parent (the view has none of its own, the main window has).
QRect place_in_native_parent(const QWidget& widget);

// A native window the presenter's window sits in, painted dark by Qt, which
// shows until the presenter draws its first frame; a zoomed frame is dragged
// on it (the view's zoom).
class PairedFrameWidget : public QWidget {
    Q_OBJECT

public:
    explicit PairedFrameWidget(VideoCompareView* view);
    void refresh_cursor() { drag_.refresh_cursor(); }

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;

private:
    FrameDrag drag_;
};

class NativePool {
public:
    // The decoder of one video, from `position_ms` on: a test seam.
    using VideoFactory = std::function<NativeVideo*(const FrameComparison& comparison, FrameSide side,
                                                    const PreviewColorSettings& colors, int position_ms,
                                                    QObject* owner)>;
    // What a pool is made of, a test seam: the decoders, the presenter and
    // the soundtrack. By default FFmpeg's decoders on the session's device,
    // its presenter over the view, and the source's sound played in the app.
    struct Parts {
        VideoFactory make_video;
        std::function<std::unique_ptr<NativeOutput>(PairedFrameWidget& surface)> make_presentation;
        std::function<std::unique_ptr<Soundtrack>(const FrameComparison& source, int position_ms, bool enabled)>
            make_soundtrack;
    };

    // Plays `series` from `position_ms`, the test video `selected` shown.
    // Throws std::runtime_error when it cannot (the view then plays with
    // FFmpeg, saying why).
    NativePool(VideoCompareView& view, std::vector<FrameComparison> series, int selected, int position_ms,
               const PreviewColorSettings& colors, bool playing, bool source_native, Parts parts);
    ~NativePool();
    NativePool(const NativePool&) = delete;
    NativePool& operator=(const NativePool&) = delete;

    // The parts a pool plays with on this PC, or why native playback cannot
    // run here at all.
    static Parts default_parts(const PreviewColorSettings& colors);
    static std::optional<QString> unavailable();
    // What native playback's first start needs, made off the window's
    // thread: FFmpeg's libraries, the GPU's device and the presenter's
    // shaders. Made on the window's thread, the device alone held it up for
    // 79 ms (the display driver loading) as Video Compare first opened.
    // `load` starts it once and gives the same future after; `loaded` is
    // true once it is done, and on the offscreen platform, which has no
    // native playback.
    static QFuture<void> load();
    static bool loaded();
    // Lets go of the GPU's device: it goes once the decoders and the
    // presenter still ending have, with the rest of the GPU memory and the
    // RAM the display driver held for it (about 300 MB after 4K playback);
    // the next start makes it again (load). False, and nothing let go of,
    // while a load is under way.
    static bool unload();

    // Selects a test video: keeps the decoders still needed, stops the
    // others and starts the missing ones.
    void sync(int selected);
    // Plays `series` instead, with `selected` shown. `previous` gives each
    // of its pairs' place in the series playing, if it was there, played
    // alike but for its black bars' crops (VideoCompareView::matched_pairs).
    // The decoders of the pairs kept go on, so test videos removed or added
    // leave the others playing, and the frame shown is drawn again with its
    // new crops.
    void set_series(std::vector<FrameComparison> series, int selected, const std::vector<std::optional<int>>& previous);
    void seek(int position_ms);
    void set_playing(bool playing);
    void show_source(bool showing);
    // Off screen, or made as the view is shown, the surface (and the
    // presenter's window in it) hidden, so that the view's being shown
    // doesn't show it at once (conceal); shown once the view has been drawn,
    // the frame drawn again (reveal). Shown with the view, it would show the
    // last frame, or the new presenter's black, over the tab left, whose own
    // drawing comes a frame or two behind.
    void conceal();
    void reveal();
    void set_audio_enabled(bool enabled);
    // Draws the frame again after the zoom or the view's size changed.
    void place();
    void resize();
    // Advances playback; returns the position shown (ms). Throws
    // std::runtime_error when a decoder or the presenter failed.
    int poll();
    // How long to wait (ms) for the next tick while playing, or nothing while
    // that frame is due but not decoded yet.
    std::optional<int> next_tick_ms() const;
    // What it is doing, but for what the view knows (VideoCompareView::native_status).
    playback::Native status() const;
    // Stops every decoder, the sound and the presenter, each on a thread of
    // its own.
    void stop();

    long long frame() const { return frame_; }
    bool buffering() const { return buffering_; }
    // Whether the source or the test video shown has ended at the frame
    // shown. Asked of the two as they are: kept, the answer outlived the test
    // video it was about when another was chosen.
    bool ended() const;
    bool paired_on_selected() const { return pair_ && pair_index_ == selected_; }
    int decoders() const;

private:
    friend class NativePoolTest;

    // What is known of one video played.
    struct PlayedVideo {
        NativeVideo* decoder = nullptr;  // nothing: not decoded now
        std::map<long long, NativeFramePtr> frames;
        bool ended = false;  // its decoder has given its last frame
        // A test video not shown whose seek waits until the pair shown is there (seek): sought with it, they took
        // the GPU's decoder from it, and every jump waited for all of them.
        bool held_back = false;
        // Kept when its decoder goes, so that a test video chosen again
        // before its decoder is back is not shown unshaded, and its status
        // says how it is decoded.
        std::optional<std::array<float, 16>> shading;
        std::optional<playback::NativeDecoding> decoding;
    };

    void launch_missing();
    // set_series' first step: the test videos moved to their places in the
    // new series (`previous`), the others stopped.
    void renumber_test_videos(const std::vector<std::optional<int>>& previous);
    // poll's steps.
    long long shown_reach() const;
    void take_frames(PlayedVideo& video, bool is_source, long long target, long long reach);
    void keep_up(bool matched, long long target);
    void stop_sound_at_end();
    bool choose_pair(long long target);
    void present(bool source);
    // Seeks the test videos not shown, held back by seek(), to the frame shown.
    void seek_held_back();
    // Seeks one video to where playback is; its frames from before go.
    void seek_to_position(PlayedVideo& video);
    // Stops decoding one video.
    void stop_video(PlayedVideo& video);
    // Stops a decoder (counted against the limit while stopping), or the
    // presenter or the sound, on a thread of its own.
    void retire_video(NativeVideo* video);
    PlayedVideo& source() { return videos_.at(source_key_); }
    PlayedVideo& shown_test() { return videos_.at(selected_); }
    // The two videos shown.
    std::array<const PlayedVideo*, 2> shown_videos() const { return {&videos_.at(source_key_), &videos_.at(selected_)}; }

    VideoCompareView& view_;
    std::vector<FrameComparison> series_;
    PreviewColorSettings colors_;
    bool source_native_ = true;
    Parts parts_;
    int selected_ = 0;
    double fps_ = 0;
    int position_ = 0;
    long long frame_ = 0;
    bool playing_ = false;
    bool closed_ = false;
    bool buffering_ = true;
    // Whether the pair wanted is the one on screen.
    bool shown_ = false;
    std::optional<double> late_since_;
    // The soundtrack clock's reading (ms) the last poll chose the frame by,
    // and when it was read.
    std::optional<double> clock_ms_;
    double clock_at_ = 0;
    bool showing_source_ = false;
    VideoKey source_key_;
    FrameComparison source_recipe_;
    std::vector<WantedVideo> desired_;  // the source first
    // Every video decoded since the series came, and those wanted.
    std::map<VideoKey, PlayedVideo> videos_;
    std::optional<std::pair<NativeFramePtr, NativeFramePtr>> pair_;
    std::optional<int> pair_index_;
    double anchor_ = 0;
    long long anchor_frame_ = 0;
    bool audio_running_ = false;
    // Whether the soundtrack failed only for its preroll timing out: it is
    // tried again at the next seek or Play (it failed for good before, until
    // the video was opened again).
    bool audio_timed_out() const;
    // The soundtrack's state, logged once per change (issue #204); whether
    // it was sought by it, and is not yet said to be ready.
    std::string logged_sound_;
    bool sound_sought_ = false;
    void log_sound(const std::string& state, bool sought = false);
    double audio_deadline_ = 0;
    PairedFrameWidget* surface_ = nullptr;
    std::unique_ptr<NativeOutput> output_;
    std::unique_ptr<Soundtrack> audio_;
};

}  // namespace vml::app
