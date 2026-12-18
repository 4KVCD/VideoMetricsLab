// Native playback pool for Video Compare: runs one decoder per active video
// (reference + selected test video and neighbors), pairs frames by frame number
// before handing them to a single presenter, and syncs to the reference's
// soundtrack (falling back to wall clock). Because frames are paired centrally,
// source and test videos cannot drift apart.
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

// Geometry of `widget` in its nearest native ancestor window's coordinates.
QRect place_in_native_parent(const QWidget& widget);

// Native child host widget for the presenter window; paints the dark surround
// until the first frame renders and handles click-drag panning when zoomed.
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
    // Test seam for decoder creation.
    using VideoFactory = std::function<NativeVideo*(const FrameComparison& comparison, FrameSide side,
                                                    const PreviewColorSettings& colors, int position_ms,
                                                    QObject* owner)>;
    // Injectable dependencies (defaults to FFmpeg decoders, GPU presenter, and FfmpegSoundtrack).
    struct Parts {
        VideoFactory make_video;
        std::function<std::unique_ptr<NativeOutput>(PairedFrameWidget& surface)> make_presentation;
        std::function<std::unique_ptr<Soundtrack>(const FrameComparison& source, int position_ms, bool enabled)>
            make_soundtrack;
    };

    // Start native playback for `series` at `position_ms` showing `selected`.
    // Throws std::runtime_error if native playback cannot initialize.
    NativePool(VideoCompareView& view, std::vector<FrameComparison> series, int selected, int position_ms,
               const PreviewColorSettings& colors, bool playing, bool source_native, Parts parts);
    ~NativePool();
    NativePool(const NativePool&) = delete;
    NativePool& operator=(const NativePool&) = delete;

    // Default production dependencies, or error string if native playback is unavailable.
    static Parts default_parts(const PreviewColorSettings& colors);
    static std::optional<QString> unavailable();
    // Preload FFmpeg libraries, shared GPU device, and presenter shaders off the
    // UI thread (~79 ms driver load). Returns a shared future; loaded() is also
    // true on the offscreen Qt platform.
    static QFuture<void> load();
    static bool loaded();
    // Release the shared GPU device (freeing ~300 MB driver memory after 4K
    // playback once decoders finish). Returns false if load() is still running.
    static bool unload();

    // Switch active test video, keeping needed decoders and starting missing ones.
    void sync(int selected);
    // Replace the comparison list while preserving running decoders for matched
    // entries (`previous` maps new indices to old indices) and redrawing crops.
    void set_series(std::vector<FrameComparison> series, int selected, const std::vector<std::optional<int>>& previous);
    void seek(int position_ms);
    void set_playing(bool playing);
    void show_source(bool showing);
    // Hide/show the native surface around tab switches so the old frame or black
    // presenter doesn't flash over the previous tab while Qt repaints.
    void conceal();
    void reveal();
    void set_audio_enabled(bool enabled);
    // Redraw current frame after zoom/pan or view resize.
    void place();
    void resize();
    // Advance playback and return current position (ms); throws on decoder/presenter error.
    int poll();
    // Milliseconds until next frame is due while playing, or nullopt if already due.
    std::optional<int> next_tick_ms() const;
    // Current native playback status snapshot for VideoCompareView.
    playback::Native status() const;
    // Asynchronously stop all decoders, audio, and presenter.
    void stop();

    long long frame() const { return frame_; }
    bool buffering() const { return buffering_; }
    // True if either the source or the currently selected test video has reached EOF at `frame_`.
    bool ended() const;
    bool paired_on_selected() const { return pair_ && pair_index_ == selected_; }
    int decoders() const;

private:
    friend class NativePoolTest;

    struct PlayedVideo {
        NativeVideo* decoder = nullptr;
        std::map<long long, NativeFramePtr> frames;
        bool ended = false;
        // True for unselected neighbor videos whose seek is deferred until the
        // visible pair finishes seeking (avoids contending for GPU decode).
        bool held_back = false;
        // Retained across decoder restarts so shading/status stay valid when re-selected.
        std::optional<std::array<float, 16>> shading;
        std::optional<playback::NativeDecoding> decoding;
    };

    void launch_missing();
    void renumber_test_videos(const std::vector<std::optional<int>>& previous);
    long long shown_reach() const;
    void take_frames(PlayedVideo& video, bool is_source, long long target, long long reach);
    void keep_up(bool matched, long long target);
    void stop_sound_at_end();
    bool choose_pair(long long target);
    void present(bool source);
    void seek_held_back();
    void seek_to_position(PlayedVideo& video);
    void stop_video(PlayedVideo& video);
    void retire_video(NativeVideo* video);
    PlayedVideo& source() { return videos_.at(source_key_); }
    PlayedVideo& shown_test() { return videos_.at(selected_); }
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
    bool shown_ = false;  // True when the target pair is currently presented.
    std::optional<double> late_since_;
    // Last soundtrack clock reading (ms) and wall-clock timestamp when polled.
    std::optional<double> clock_ms_;
    double clock_at_ = 0;
    bool showing_source_ = false;
    VideoKey source_key_;
    FrameComparison source_recipe_;
    std::vector<WantedVideo> desired_;  // Source first, then selected + neighbors.
    std::map<VideoKey, PlayedVideo> videos_;
    std::optional<std::pair<NativeFramePtr, NativeFramePtr>> pair_;
    std::optional<int> pair_index_;
    double anchor_ = 0;
    long long anchor_frame_ = 0;
    bool audio_running_ = false;
    // True if audio only failed due to preroll timeout (retried on next seek/Play).
    bool audio_timed_out() const;
    // Deduplicates audio state log messages (#204).
    std::string logged_sound_;
    bool sound_sought_ = false;
    void log_sound(const std::string& state, bool sought = false);
    double audio_deadline_ = 0;
    PairedFrameWidget* surface_ = nullptr;
    std::unique_ptr<NativeOutput> output_;
    std::unique_ptr<Soundtrack> audio_;
};

}  // namespace vml::app
