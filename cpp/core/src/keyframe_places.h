// Where in a film a clip may sit, judged by the film's keyframes alone: no reading here, only the arithmetic.
// Private to vml_core.
#pragma once

#include <cstdint>
#include <vector>

#include "vml/alignment_reader.h"

namespace vml::alignment_parts {

// Keyframes of a video, in order: their times in seconds from its start, and their fingerprints
// (keyframe_print_width x keyframe_print_height each), one after another.
constexpr int keyframe_print_width = 64;
constexpr int keyframe_print_height = 36;
struct KeyframePrints {
    std::vector<double> at;
    std::vector<std::uint8_t> luma;
    bool no_index = false;  // the video's file has none to find them by
};

class KeyframePlaces {
public:
    // For `clip`'s frames (at the keyframes' size), every place they could start on in a film of `film_frames`.
    KeyframePlaces(const Fingerprints& clip, const KeyframePrints& keyframes, long long film_frames, double fps);

    // The film's frames the clip may start on that are worth proving: at most three, the likest first, more than
    // `apart` seconds from one another.
    std::vector<long long> best(double apart) const;

    // A place no keyframe or only one tells anything about (a gap between keyframes, black, a still): not ruled out.
    bool any_open() const { return !open_.empty(); }
    // The times of keyframes that would tell more about them, on the finest grid, its step in seconds.
    static constexpr double finest = 5.0;
    std::vector<double> would_tell() const;

private:
    double fps_;
    long long clip_frames_;
    std::vector<float> likeness_;  // of each place: its two likest keyframes' mean
    std::vector<long long> open_;
};

}  // namespace vml::alignment_parts
