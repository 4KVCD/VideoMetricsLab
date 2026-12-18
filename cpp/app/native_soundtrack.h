// Reference-video soundtrack player and master playback clock for Video Compare
// (decodes via FFmpeg; outputs via WASAPI on Windows, AudioQueue on macOS).
#pragma once

#include <QString>

#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>  // IWYU pragma: keep (used by the macOS functions below)

#include "playback_status.h"
#include "vml/soundtrack_clock.h"

struct AVChannelLayout;

namespace vml::app {

// Abstract soundtrack interface consumed by NativePool.
class Soundtrack {
public:
    virtual ~Soundtrack() = default;
    // Interpolated playback clock (ms from first frame), or nullopt if unavailable.
    virtual std::optional<double> poll() = 0;
    // Raw uninterpolated device clock reading (ms) for lag detection.
    virtual std::optional<double> reading_ms() const = 0;
    // True once prerolled for the latest seek.
    virtual bool ready() const = 0;
    // Reason audio is unavailable, if failed.
    virtual std::optional<playback::NoSound> failed() const = 0;
    virtual void set_failed(const playback::NoSound& why) = 0;
    // Clear a transient failure (e.g. preroll timeout) so the next seek/Play retries.
    virtual void clear_failed() = 0;
    virtual int offset_ms() const = 0;
    // Align audio clock to the source's first-frame file offset and re-seek to `position_ms`.
    virtual void set_offset(int first_ms, int position_ms) = 0;
    virtual void set_playing(bool playing) = 0;
    virtual void seek(int position_ms) = 0;
    // Mute/unmute output (clock keeps advancing when muted).
    virtual void set_enabled(bool enabled) = 0;
};

class FfmpegSoundtrack : public Soundtrack {
public:
    // Play audio from `path` starting at `start_ms` (muted if `!enabled`).
    FfmpegSoundtrack(std::filesystem::path path, int start_ms, bool enabled);
    ~FfmpegSoundtrack() override;
    FfmpegSoundtrack(const FfmpegSoundtrack&) = delete;
    FfmpegSoundtrack& operator=(const FfmpegSoundtrack&) = delete;

    std::optional<double> poll() override;
    std::optional<double> reading_ms() const override { return clock_.reading_ms(); }
    bool ready() const override;
    std::optional<playback::NoSound> failed() const override;
    void set_failed(const playback::NoSound& why) override;
    void clear_failed() override;
    int offset_ms() const override { return clock_.offset_ms(); }
    void set_offset(int first_ms, int position_ms) override;
    void set_playing(bool playing) override;
    void seek(int position_ms) override;
    void set_enabled(bool enabled) override;

private:
    class Player;

    void run();
    // Record failure and clear `clock_ms_` (caller holds `mutex_`) so video falls back to wall clock.
    void fail_locked(const playback::NoSound& why);
    bool stopping() const;
    static int interrupted(void* self);

    std::filesystem::path path_;

    // State shared with worker thread.
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    bool stop_ = false;
    std::optional<double> wanted_ms_;  // Pending seek target on file timeline.
    bool want_playing_ = false;
    bool enabled_ = true;
    bool ready_ = false;
    std::optional<playback::NoSound> failed_;
    std::optional<double> clock_ms_;   // Latest device clock reading on file timeline (ms).

    // UI-thread clock state relative to source's first frame.
    SoundtrackClock clock_;

    std::thread thread_;
};

#ifdef __APPLE__
// macOS CoreAudio channel-mapping and latency helpers (exposed for tests).

// Filter CoreAudio channel labels to 3-8 known FFmpeg speakers; returns empty
// (fall back to stereo) for unlabelled, unknown, duplicate, or >8-channel layouts.
std::vector<unsigned> soundtrack_output_labels(const std::vector<unsigned>& device_labels);

// Map a CoreAudio AudioChannelLabel to AVChannel, or -1 if unsupported.
int ffmpeg_channel_of(unsigned label);

// Build a custom AVChannelLayout matching `output` labels (or stereo if empty).
// Caller must free with av_channel_layout_uninit().
void soundtrack_output_layout(const std::vector<unsigned>& output, AVChannelLayout* layout);

// Combined device + stream output latency in milliseconds at `rate` Hz.
double output_latency_ms(unsigned device_frames, unsigned stream_frames, double rate);
#endif

}  // namespace vml::app
