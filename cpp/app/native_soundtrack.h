// The soundtrack Video Compare's native playback is timed by (the Python
// app's SingleSoundtrack): the source video's, across switches between test
// videos, played by the app itself (FfmpegSoundtrack: FFmpeg's libraries
// decode it and WASAPI plays it). Its clock, the samples the sound device
// has played, times the frames.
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

// The soundtrack as the playback pool uses it.
class Soundtrack {
public:
    virtual ~Soundtrack() = default;
    // Its clock (ms from the video's first frame), carried on between the
    // clock's steps; nothing while it has none.
    virtual std::optional<double> poll() = 0;
    // The clock's own last reading, to judge lag by.
    virtual std::optional<double> reading_ms() const = 0;
    // Whether it is ready to play from where it was last sought.
    virtual bool ready() const = 0;
    // Why it cannot play, if it cannot.
    virtual std::optional<playback::NoSound> failed() const = 0;
    // It cannot play: it stops.
    virtual void set_failed(const playback::NoSound& why) = 0;
    // To be tried again after a failure that may pass (its preroll timed
    // out): it plays once sought and ready.
    virtual void clear_failed() = 0;
    virtual int offset_ms() const = 0;
    // Where the source's first frame is on the file's timeline, so that its
    // clock counts from it; it seeks to `position_ms` again with it.
    virtual void set_offset(int first_ms, int position_ms) = 0;
    virtual void set_playing(bool playing) = 0;
    virtual void seek(int position_ms) = 0;
    // Muted (false), its clock still runs.
    virtual void set_enabled(bool enabled) = 0;
};

class FfmpegSoundtrack : public Soundtrack {
public:
    // The soundtrack of the video at `path`, from `start_ms`; muted unless
    // `enabled`.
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
    // The soundtrack played on the thread (native_soundtrack.cpp).
    class Player;

    void run();
    // It cannot play: its clock goes too, so that the frames follow the wall
    // clock rather than a clock that stopped. With the lock held.
    void fail_locked(const playback::NoSound& why);
    // Whether the thread is to stop (FFmpeg's reading asks it too).
    bool stopping() const;
    static int interrupted(void* self);

    std::filesystem::path path_;

    // Shared with the thread.
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    bool stop_ = false;
    std::optional<double> wanted_ms_;  // a seek (the file's timeline) to make
    bool want_playing_ = false;
    bool enabled_ = true;
    bool ready_ = false;
    std::optional<playback::NoSound> failed_;
    // The clock's last reading on the file's timeline (ms), once it has one.
    std::optional<double> clock_ms_;

    // The window's side: the clock's positions, counted from the source's
    // first frame.
    SoundtrackClock clock_;

    std::thread thread_;
};

#ifdef __APPLE__
// The sound device's side on macOS (native_soundtrack.cpp), for its tests.

// The channels the soundtrack is played in on a device whose channels carry
// these CoreAudio labels (AudioChannelLabel), in its order: those labels, for
// three to eight channels each with a speaker FFmpeg names; none -- stereo,
// as a stereo device is played -- for any other (unlabelled channels, as
// the Mac's own devices have, a speaker FFmpeg has no name for, more than
// eight).
std::vector<unsigned> soundtrack_output_labels(const std::vector<unsigned>& device_labels);

// FFmpeg's channel (AVChannel) for a CoreAudio speaker label; -1 for none.
int ffmpeg_channel_of(unsigned label);

// The resampler's output layout for a queue in these channels
// (soundtrack_output_labels): the speakers in the device's order, or stereo
// for none. The caller uninitialises it (av_channel_layout_uninit).
void soundtrack_output_layout(const std::vector<unsigned>& output, AVChannelLayout* layout);

// How far behind the sound queue's clock the sound is heard: the device's
// and its output stream's latencies, in frames at the device's `rate`.
double output_latency_ms(unsigned device_frames, unsigned stream_frames, double rate);
#endif

}  // namespace vml::app
