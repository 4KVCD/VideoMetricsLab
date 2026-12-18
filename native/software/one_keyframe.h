// Determines how many consecutive black-bar preview targets can be served from a single keyframe seek
// (`frame_previews.h`'s `decode_frames`). Plain C++ so unit tests can include it directly.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// Tracks how many sorted preview timestamps (`first_`, in stream time base) fall before the next keyframe
// so one decode pass can answer all of them. When `to_keyframes` is false (containers without seek indexes
// like MPEG-TS/PS), only the first target is answered per seek.
class OneKeyframe {
public:
    static constexpr long long no_time = INT64_MIN;  // Matches FFmpeg's `AV_NOPTS_VALUE`.

    OneKeyframe(const std::vector<long long> &first, bool to_keyframes)
        : first_(first), previews_(to_keyframes ? first.size() : 1) {}

    // Updates bounds after reading one packet (`key` = keyframe flag, `dts`, `pts`).
    void read(bool key, long long dts, long long pts) {
        if (!started_ && !key) end_at(no_time);  // Seek landed between keyframes; restrict to the first target.
        if (started_ && key) end_at(std::min(dts, pts));  // Next keyframe ends the run (no_time cuts off all later targets).
        started_ = true;
        if (dts != no_time) read_to_ = dts;
    }
    // Number of leading targets this decode pass can still answer (at least 1).
    size_t previews() const { return previews_; }
    // Number of leading targets already passed by `read_to_` so no future keyframe can exclude them.
    size_t settled() const {
        size_t certain = 1;
        while (certain < previews_ && read_to_ > first_[certain]) certain++;
        return certain;
    }

private:
    // Excludes all targets at or after `time` (they belong to a later keyframe).
    void end_at(long long time) {
        while (previews_ > 1 && first_[previews_ - 1] >= time) previews_--;
    }

    const std::vector<long long> &first_;
    size_t previews_;
    bool started_ = false;
    long long read_to_ = no_time;  // Highest observed packet DTS so far.
};
