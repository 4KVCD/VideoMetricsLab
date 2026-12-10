#include "sound_queue.h"

#include <algorithm>
#include <cstring>

namespace vml::app {

void SoundQueue::reset(std::size_t frame_bytes) {
    clear();
    frame_bytes_ = frame_bytes;
}

void SoundQueue::clear() {
    silent_frames_ = 0;
    samples_.clear();
    start_ = 0;
}

void SoundQueue::add(const std::uint8_t* samples, std::size_t frames) {
    samples_.insert(samples_.end(), samples, samples + frames * frame_bytes_);
}

std::size_t SoundQueue::copy(std::uint8_t* data, std::size_t given, bool enabled) const {
    const std::size_t silent = std::min(given, silent_frames_);
    const std::size_t sound = std::min(given - silent, sample_frames());
    std::memset(data, 0, given * frame_bytes_);
    if (enabled && sound > 0) {
        std::memcpy(data + silent * frame_bytes_, samples_.data() + start_, sound * frame_bytes_);
    }
    return silent + sound;
}

void SoundQueue::drop(std::size_t frames) {
    const std::size_t silent = std::min(frames, silent_frames_);
    silent_frames_ -= silent;
    start_ += (frames - silent) * frame_bytes_;
    // The samples given are let go of only once they are half of them, not
    // at every buffer.
    if (start_ > samples_.size() / 2) {
        samples_.erase(samples_.begin(), samples_.begin() + static_cast<std::ptrdiff_t>(start_));
        start_ = 0;
    }
}

}  // namespace vml::app
