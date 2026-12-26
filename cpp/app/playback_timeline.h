#pragma once

#include <optional>

namespace vml::app {

// The caller supplies a monotonic clock. No timer runs while the view is paused or waiting for its first pair.
class PlaybackTimeline {
public:
    void seek(long long frame) { frame_ = frame; }
    void anchor(long long frame, std::optional<double> start) {
        frame_ = frame;
        start_ = start;
    }
    bool started() const { return start_.has_value(); }
    long long anchor_frame() const { return frame_; }
    long long due(double now, double fps) const {
        return start_ ? frame_ + static_cast<long long>((now - *start_) * fps) : frame_;
    }
    template <class Pool>
    bool can_rewind(long long target, long long presented, const Pool& pool) const {
        if (target >= presented) return true;
        for (const auto& entry : pool) {
            if (!entry.second.frames.contains(target)) return false;
        }
        return true;
    }

private:
    long long frame_ = 0;
    std::optional<double> start_;
};

}  // namespace vml::app
