// Pure-arithmetic scoring of candidate clip start positions against sampled film keyframes (private to vml_core).
#pragma once

#include <cstdint>
#include <vector>

#include "vml/alignment_reader.h"

namespace vml::alignment_parts {

// Sampled keyframes in timestamp order: timestamps in seconds and packed 64x36 luma fingerprints.
constexpr int keyframe_print_width = 64;
constexpr int keyframe_print_height = 36;
struct KeyframePrints {
    std::vector<double> at;
    std::vector<std::uint8_t> luma;
    bool no_index = false;  // True if the container had no keyframe index.
};

class KeyframePlaces {
public:
    // Scores every possible start position of `clip` within a film of `film_frames` using `keyframes`.
    KeyframePlaces(const Fingerprints& clip, const KeyframePrints& keyframes, long long film_frames, double fps);

    // Returns up to three highest-scoring start frames worth verifying, separated by more than `apart` seconds.
    std::vector<long long> best(double apart) const;

    // True if any candidate position had fewer than two informative keyframes (not yet ruled out).
    bool any_open() const { return !open_.empty(); }
    // Sample timestamps (on a `finest`-second grid) needed to cover all still-open candidate positions.
    static constexpr double finest = 5.0;
    std::vector<double> would_tell() const;

private:
    double fps_;
    long long clip_frames_;
    std::vector<float> likeness_;  // Mean of the top two keyframe correlations per start position.
    std::vector<long long> open_;
};

}  // namespace vml::alignment_parts
