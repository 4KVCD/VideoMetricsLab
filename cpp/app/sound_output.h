#pragma once

#include <QString>

#include <cstddef>
#include <memory>
#include <optional>

struct AVChannelLayout;

namespace vml::app {

class SoundQueue;

// Owned and driven exclusively by the soundtrack thread. Each platform provides
// one factory. A new output is opened if the speaker layout changes.
class SoundOutput {
public:
    virtual ~SoundOutput() = default;
    SoundOutput(const SoundOutput&) = delete;
    SoundOutput& operator=(const SoundOutput&) = delete;

    // Empty on success. The caller owns the negotiated FFmpeg channel layout.
    virtual QString open(int source_rate, AVChannelLayout& layout) = 0;
    int rate() const { return rate_; }
    std::size_t frame_bytes() const { return frame_bytes_; }
    bool floating_point() const { return floats_; }
    virtual bool needs_reopen() { return false; }

    // A pause retains buffered audio and time. A reset discards both.
    virtual bool start(SoundQueue& samples, bool enabled, bool ended) = 0;
    virtual void pause() = 0;
    virtual void reset(bool started) = 0;

    // Bounded wait, then submit available samples. Only consume accepted frames.
    virtual bool pump(SoundQueue& samples, bool enabled, bool ended) = 0;
    // Time heard since the last reset, excluding device latency where available.
    virtual std::optional<double> elapsed_ms() const = 0;

protected:
    SoundOutput() = default;
    int rate_ = 0;
    std::size_t frame_bytes_ = 0;
    bool floats_ = true;
};

std::unique_ptr<SoundOutput> make_sound_output();

}  // namespace vml::app
