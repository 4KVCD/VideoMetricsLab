// Verified range seeking for late-video comparisons: proves that packet
// timestamps lie on a gap-free frame-rate grid so frame indices can be derived
// from timestamps after seeking. If a seeked stream violates the proof before
// scoring begins, it throws SeekRefused and the pass retries from frame 0.
#pragma once

#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "vml/frame_sync.h"

namespace vml {

// Verified seek parameters using original file timestamps (`-copyts`).
struct RangeSeek {
    double start = 0;         // `-ss` seek target in seconds
    long long first_pts = 0;  // PTS of frame 0 (first shown picture)
    Rational time_base;
    Rational frame_rate;
    long long landed = 0;     // verified frame index the seek lands on

    bool operator==(const RangeSeek&) const = default;
};

// Thrown when a seeked stream does not land on the expected frames or fails
// before reaching the range (may nest the underlying decoder error). Caller
// disables seeking for the run (turn_off_range_seek) and retries from frame 0.
class SeekRefused : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Returns true if `decode_start` is far enough into the video to justify seek checks.
bool seek_is_worthwhile(long long decode_start, Rational frame_rate);

// Returns two candidate `-ss` targets (exact range start, then 2 s earlier as
// fallback for demuxers whose first landing is rejected).
std::array<double, 2> seek_aims(double start_offset, long long decode_start, Rational frame_rate);

// Returns true if scanning a file's packets (`file_bytes`) is cheaper than
// decoding `decode_start` leading frames.
bool counting_packets_pays(long long file_bytes, long long decode_start);

// Maps `pts` to its 0-based frame index on the constant-rate grid, or -1 if off-grid.
long long picture_number_at(long long pts, long long first_pts, Rational time_base, Rational frame_rate);

// Returns true if `pictures` shown frames exactly fill the grid from `first_pts` to `last_pts`.
bool pictures_fill_grid(long long first_pts, long long last_pts, long long pictures, Rational time_base,
                        Rational frame_rate);

// Incremental prefix verifier for containers without a trusted frame count:
// reads decode-order packets up to frame `last` (plus `reorder_pictures`
// trailing packets) to prove frames [0, last] each appear exactly once on the
// timestamp grid without reading the entire file.
class PicturesBeforeRange {
public:
    enum class Verdict { reading, proved, refuted };

    PicturesBeforeRange(long long last, Rational time_base, Rational frame_rate, int origin_packets);

    // Feeds the next decode-order packet (`shown = false` counts only toward origin window).
    Verdict add(long long pts, bool shown);
    // Finalizes at EOF: returns `proved` if all frames [0, last] were seen.
    Verdict end();

    long long origin() const { return origin_; }

private:
    // Upper bound on decode-to-display reorder depth (exceeds H.264/HEVC/VVC max of 16).
    static constexpr long long reorder_pictures = 64;

    void take_origin();
    Verdict number(long long pts);

    long long last_;
    Rational time_base_;
    Rational frame_rate_;
    int origin_packets_;
    int packets_ = 0;
    std::vector<long long> before_origin_;  // shown timestamps buffered until origin_ is fixed
    bool has_origin_ = false;
    long long origin_ = 0;
    std::vector<bool> seen_;     // presence flags for frame indices [0, last_]
    long long complete_to_ = 0;  // contiguous prefix of frames already seen
    long long shown_after_ = 0;  // shown packets read after [0, last_] completed
    Verdict verdict_ = Verdict::reading;
};

// Prepends `-ss` and `-copyts` options to `input_options` when `seek` is set.
std::vector<std::string> with_seek(std::vector<std::string> input_options, const std::optional<RangeSeek>& seek);

// Returns a trim timestamp half a frame before picture `number` (safe against
// container timestamp rounding).
double seconds_before_picture(const RangeSeek& seek, long long number);

}  // namespace vml
