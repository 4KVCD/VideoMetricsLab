#include "vml/range_seek.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "vml/number_format.h"

namespace vml {

namespace {

constexpr double shortest_seek_seconds = 30;  // below 30 s, linear decode is cheaper than seek verification
// Aim slightly past the target frame (< 0.5 frame) so millisecond container timestamps
// still hit a keyframe right at `decode_start` without overshooting to the next frame.
constexpr double aim_past_picture = 0.4;
// Backoff offset for the second seek attempt if the first lands past the range.
constexpr double early_seconds = 2;
// Tolerance (in frames) for matching a PTS to the constant-FPS grid; millisecond
// timestamps deviate by at most 0.5 ms (0.06 frames at 120 fps).
constexpr double grid_tolerance = 0.25;
// Break-even ratio for scanning packet headers vs decoding (~220 MB/s disk read vs
// ~300 fps 4K hardware decode); above 1.5 frames/MB, packet counting is faster.
constexpr double pictures_per_megabyte_to_count = 1.5;

double as_number(Rational rational) { return static_cast<double>(rational.numerator) / rational.denominator; }

// Converts a PTS offset from `first_pts` into a fractional frame index.
double grid_position(long long pts, long long first_pts, Rational time_base, Rational frame_rate) {
    return static_cast<double>(pts - first_pts) * as_number(time_base) * as_number(frame_rate);
}

}  // namespace

bool seek_is_worthwhile(long long decode_start, Rational frame_rate) {
    return static_cast<double>(decode_start) >= shortest_seek_seconds * as_number(frame_rate);
}

std::array<double, 2> seek_aims(double start_offset, long long decode_start, Rational frame_rate) {
    const double at_the_range =
        start_offset + (static_cast<double>(decode_start) + aim_past_picture) / as_number(frame_rate);
    return {at_the_range, std::max(0.0, at_the_range - early_seconds)};
}

bool counting_packets_pays(long long file_bytes, long long decode_start) {
    const double megabytes = static_cast<double>(file_bytes) / (1024 * 1024);
    return static_cast<double>(decode_start) >= megabytes * pictures_per_megabyte_to_count;
}

long long picture_number_at(long long pts, long long first_pts, Rational time_base, Rational frame_rate) {
    const double position = grid_position(pts, first_pts, time_base, frame_rate);
    const double nearest = std::round(position);
    return std::abs(position - nearest) <= grid_tolerance && nearest >= 0 ? static_cast<long long>(nearest) : -1;
}

bool pictures_fill_grid(long long first_pts, long long last_pts, long long pictures, Rational time_base,
                        Rational frame_rate) {
    const double last = grid_position(last_pts, first_pts, time_base, frame_rate);
    return pictures > 0 && std::abs(last - static_cast<double>(pictures - 1)) <= grid_tolerance;
}

PicturesBeforeRange::PicturesBeforeRange(long long last, Rational time_base, Rational frame_rate, int origin_packets)
    : last_(last),
      time_base_(time_base),
      frame_rate_(frame_rate),
      origin_packets_(origin_packets),
      seen_(static_cast<std::size_t>(last + 1)) {}

PicturesBeforeRange::Verdict PicturesBeforeRange::add(long long pts, bool shown) {
    if (verdict_ != Verdict::reading) {
        return verdict_;
    }
    if (!has_origin_) {
        if (shown) {
            before_origin_.push_back(pts);
        }
        if (++packets_ == origin_packets_) {
            take_origin();
        }
        return verdict_;
    }
    return shown ? number(pts) : verdict_;
}

PicturesBeforeRange::Verdict PicturesBeforeRange::end() {
    if (!has_origin_) {
        take_origin();
    }
    if (verdict_ == Verdict::reading) {
        verdict_ = complete_to_ > last_ ? Verdict::proved : Verdict::refuted;
    }
    return verdict_;
}

void PicturesBeforeRange::take_origin() {
    has_origin_ = true;
    if (before_origin_.empty()) {
        verdict_ = Verdict::refuted;
        return;
    }
    origin_ = *std::min_element(before_origin_.begin(), before_origin_.end());
    for (const long long pts : std::exchange(before_origin_, {})) {
        if (number(pts) != Verdict::reading) {
            return;
        }
    }
}

PicturesBeforeRange::Verdict PicturesBeforeRange::number(long long pts) {
    const long long at = picture_number_at(pts, origin_, time_base_, frame_rate_);
    const bool all_came = complete_to_ > last_;
    // Reject if off-grid, duplicate frame index, or too far past a missing index for
    // frame reordering to fill the gap.
    if (at < 0 || (at <= last_ && seen_[static_cast<std::size_t>(at)]) ||
        (!all_came && at > complete_to_ + reorder_pictures)) {
        return verdict_ = Verdict::refuted;
    }
    if (all_came) {
        return verdict_ = ++shown_after_ >= reorder_pictures ? Verdict::proved : Verdict::reading;
    }
    if (at <= last_) {
        seen_[static_cast<std::size_t>(at)] = true;
        while (complete_to_ <= last_ && seen_[static_cast<std::size_t>(complete_to_)]) {
            ++complete_to_;
        }
    }
    return verdict_;
}

std::vector<std::string> with_seek(std::vector<std::string> input_options, const std::optional<RangeSeek>& seek) {
    if (seek) {
        input_options.insert(input_options.end(),
                             {"-copyts", "-noaccurate_seek", "-ss", format_fixed(seek->start, 9)});
    }
    return input_options;
}

double seconds_before_picture(const RangeSeek& seek, long long number) {
    return static_cast<double>(seek.first_pts) * as_number(seek.time_base) +
           (static_cast<double>(number) - 0.5) / as_number(seek.frame_rate);
}

}  // namespace vml
