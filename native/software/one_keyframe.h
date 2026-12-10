// Which black-bar previews one decode from a keyframe answers (frame_previews.h's
// decode_frames). Plain C++: the unit tests include it too.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// Several previews' times (`first`, in order, in the stream's time base),
// decoded in one run from the keyframe the first one's seek lands on: how
// many of them are that keyframe's. A seek lands on the last keyframe not
// after its time (by the packets' decode times or the pictures'), so another
// keyframe's packet ends it: the times from there on need a run of their own.
// In a container whose seeks land between keyframes too (`to_keyframes`
// false: MPEG-TS and MPEG-PS, which have no index), the first time alone.
class OneKeyframe {
public:
    static constexpr long long no_time = INT64_MIN;  // FFmpeg's AV_NOPTS_VALUE

    OneKeyframe(const std::vector<long long> &first, bool to_keyframes)
        : first_(first), previews_(to_keyframes ? first.size() : 1) {}

    // The packet just read: whether it is a keyframe's, its decode time and
    // its picture's time.
    void read(bool key, long long dts, long long pts) {
        if (!started_ && !key) end_at(no_time);  // the seek landed between keyframes: the others' may land elsewhere
        if (started_ && key) end_at(std::min(dts, pts));  // without a time: before all
        started_ = true;
        if (dts != no_time) read_to_ = dts;
    }
    // How many previews this run answers, from the first (always one at least).
    size_t previews() const { return previews_; }
    // How many of those no later packet can take away.
    size_t settled() const {
        size_t certain = 1;
        while (certain < previews_ && read_to_ > first_[certain]) certain++;
        return certain;
    }

private:
    // The previews from `time` on are another keyframe's.
    void end_at(long long time) {
        while (previews_ > 1 && first_[previews_ - 1] >= time) previews_--;
    }

    const std::vector<long long> &first_;
    size_t previews_;
    bool started_ = false;
    long long read_to_ = no_time;  // the last packet's decode time
};
