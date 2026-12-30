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

#include "native_playback_parts.h"
#include "vml/soundtrack_clock.h"

struct AVChannelLayout;

namespace vml::app {

class FfmpegSoundtrack : public Soundtrack {
public:
    // Play audio from `path` starting at `start_ms` (muted if `!enabled`).
    FfmpegSoundtrack(std::filesystem::path path, int start_ms, bool enabled);
    ~FfmpegSoundtrack() override;
    FfmpegSoundtrack(const FfmpegSoundtrack&) = delete;
    FfmpegSoundtrack& operator=(const FfmpegSoundtrack&) = delete;

    SoundSample poll() override;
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
