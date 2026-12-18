// Frame-number synchronization for FFmpeg two-input filters.
//
// Comparisons pair frame N of the distorted video with frame N of the source
// until either ends. Because FFmpeg's dual-input filters pair by timestamp,
// numbering_filters() restamps both streams with synthetic timestamps derived
// from frame index and the test video's rational frame rate.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video.h"

namespace vml {

// Exact rational frame rate (e.g., 24000/1001).
struct Rational {
    long long numerator = 0;
    long long denominator = 1;
    bool operator==(const Rational&) const = default;
};

// FFmpeg framesync options: stop at the shorter input without repeating EOF frames.
std::vector<std::string> framesync_opts();

// Best rational approximation to `value` with denominator <= `max_denominator`
// (matches Python's Fraction(value).limit_denominator).
Rational limit_denominator(double value, long long max_denominator = 1'000'000);

// Returns `info`'s frame rate as an exact Rational (defaults to 25/1 if unknown).
Rational frame_rate(const VideoInfo& info);

// Returns FFmpeg filters that restamp frame N to `N / rate` seconds (microsecond
// precision) prior to dual-input pairing.
std::vector<std::string> numbering_filters(Rational rate);

// Returns how many frames at `rate` fall strictly below `duration_limit`, or
// std::nullopt if unset (used to match legacy duration-limited saved scores).
std::optional<long long> frames_within(const std::optional<std::string>& duration_limit, Rational rate);

// Parses a non-negative decimal seconds string ("53", "30.042") into exact
// microseconds (truncating beyond 6 decimals, matching FFmpeg av_parse_time),
// or std::nullopt if malformed.
std::optional<long long> microseconds_of(std::string_view seconds);

// Computes floor((a * b + add) / c) using 128-bit intermediate arithmetic to
// avoid 64-bit overflow. Throws std::overflow_error if the quotient exceeds 64 bits.
unsigned long long multiply_add_divide(unsigned long long a, unsigned long long b, unsigned long long add,
                                       unsigned long long c);

}  // namespace vml
