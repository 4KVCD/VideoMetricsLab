// Buffered PCM audio queue for Video Compare playback (native_soundtrack.cpp):
// tracks leading silence as a frame count (avoiding multi-GB zero buffers for
// late-starting tracks or corrupt timestamps) followed by decoded device-format samples.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vml::app {

// All counts are in audio frames (one sample per channel).
class SoundQueue {
public:
    // Clears the queue and sets the byte size of one audio frame.
    void reset(std::size_t frame_bytes);
    void clear();

    // Appends leading silence frames (only valid before any PCM samples are queued).
    void add_silence(std::size_t frames) { silent_frames_ += frames; }
    void add(const std::uint8_t* samples, std::size_t frames);

    std::size_t frames() const { return silent_frames_ + sample_frames(); }

    // Copies up to `given` frames into `data` (zero-padding any remainder, or all zeros
    // when `enabled` is false). Returns the number of queued frames copied for drop().
    std::size_t copy(std::uint8_t* data, std::size_t given, bool enabled) const;
    // Consumes the first `frames` frames (at most frames()) after the device accepts them.
    void drop(std::size_t frames);

private:
    std::size_t sample_frames() const { return (samples_.size() - start_) / frame_bytes_; }

    std::size_t frame_bytes_ = 1;
    std::size_t silent_frames_ = 0;  // Leading silent frames before `samples_`
    std::vector<std::uint8_t> samples_;
    std::size_t start_ = 0;  // Consumed byte offset into `samples_`
};

}  // namespace vml::app
