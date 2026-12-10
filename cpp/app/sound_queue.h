// The sound Video Compare's soundtrack has decoded and not yet given to the
// sound device (native_soundtrack.cpp): the silence before sound that starts
// late, then the samples, in the device's format.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vml::app {

// Counted in frames: one sample of each channel. The silence is a count, not
// samples: a track that starts half an hour in would be 2.5 GB of zeros for
// an eight-channel device, and a damaged time hours away more than there is
// memory.
class SoundQueue {
public:
    // Emptied, for a device whose frames are `frame_bytes` long.
    void reset(std::size_t frame_bytes);
    void clear();

    // Silence before the first samples: only while none are queued.
    void add_silence(std::size_t frames) { silent_frames_ += frames; }
    void add(const std::uint8_t* samples, std::size_t frames);

    std::size_t frames() const { return silent_frames_ + sample_frames(); }

    // Writes `given` frames for the device into `data`: the queue's first, as
    // many as it has, then silence; silence alone while muted (not
    // `enabled`). Returns how many came from the queue, which drop() takes
    // once the device has them.
    std::size_t copy(std::uint8_t* data, std::size_t given, bool enabled) const;
    // The first `frames` (no more than it has) given to the device.
    void drop(std::size_t frames);

private:
    std::size_t sample_frames() const { return (samples_.size() - start_) / frame_bytes_; }

    std::size_t frame_bytes_ = 1;
    std::size_t silent_frames_ = 0;  // before samples_
    std::vector<std::uint8_t> samples_;
    std::size_t start_ = 0;  // bytes of samples_ already given
};

}  // namespace vml::app
