// Computes overall video completion percentage and ETA (VideoState::percent, seconds_left):
//
//   left    = remaining seconds along the longest chain of dependent passes
//   worked  = active scoring seconds for this video (excluding pauses and external waits)
//   percent = worked / (worked + left), capped at 99.9% until finished
//
// If `left` grows mid-run, progress continues monotonically from the last displayed percent
// over the remaining range up to 100% instead of dropping backward.
//
// Per-pass frame time comes from: (1) its own 10-second rolling pace once settled (2 s),
// or its previous attempt on the same devices; (2) recorded speeds on this machine
// (speed_history.h) scaled by this run's observed ratio; (3) typical mid-range PC speeds
// (typical_speeds.h) scaled similarly. Typical-PC estimates are used for percentage only
// (never ETA), and ETA is suppressed whenever any pass is blocked by another video.
// Private to vml_core.
#pragma once

#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <vector>

#include "vml/video_state.h"

namespace vml::job_parts {

// Looks up recorded seconds/frame on this machine for a pass at `pixels`; nullopt if never timed.
using RecordedSpeed = std::function<std::optional<double>(const PassState& pass, long long pixels)>;

class VideoProgress {
public:
    // `length`: expected frame count per pass (0 if unknown); `pixels`: frame pixel count.
    VideoProgress(RecordedSpeed recorded, long long pixels, long long length);

    // Updates `state.percent`, `state.seconds_left`, and active passes' FPS.
    // `now` is the run's monotonic active clock (excluding paused time).
    void work_out(VideoState& state, double now);

private:
    struct Count {
        double at;
        long long frames;
    };
    // Rolling frame-count samples for one pass attempt.
    struct Played {
        int attempt = 0;
        std::vector<Device> places;  // Device assignment per metric
        long long told = 0;          // Last observed frame count
        double first_told_at = 0.0;  // Timestamp of the first non-zero frame count
        bool waited = false;         // True if a long gap followed frame 1 (e.g., GPU shader compilation)
        Count first{};               // Second sample (excludes initial decoder startup)
        std::deque<Count> counts;
        std::optional<double> pace_before;  // Seconds/frame carried over from the prior attempt
    };
    // Remaining time estimate for a pass or dependency chain.
    struct Rest {
        double seconds = 0.0;  // Total estimated seconds remaining
        double timed = 0.0;    // Portion backed by real/recorded timings on this PC
    };

    void note_counts(const VideoState& state, double now);
    // Rolling seconds/frame once settled (or from the prior attempt); nullopt if not yet settled.
    std::optional<double> own_pace(const PassState& pass) const;
    // Display FPS: from own_pace(), else recent samples, else scorer FPS (0 if GPU stalled after frame 1).
    double fps_to_show(const PassState& pass) const;
    // Whole-attempt average seconds/frame (used to scale other passes without transient stalls).
    std::optional<double> average_pace(const PassState& pass) const;
    std::optional<double> recorded_pace(const PassState& pass) const;
    // True if every currently playing pass has a measured or recorded pace.
    bool speeds_known(const VideoState& state) const;
    // Ratio of current observed pace to recorded pace for `queue` (1.0 if none comparable).
    double against_recorded(const VideoState& state, Device queue) const;
    // Ratio of this machine's timed pace to typical-PC pace for `queue` (1.0 if none timed).
    double against_typical(const VideoState& state, Device queue) const;
    // Total frames expected for `pass`, or nullopt if unknown.
    std::optional<long long> length_of(const VideoState& state, const PassState& pass) const;
    // Remaining time for `pass`, or nullopt if its length is unknown.
    std::optional<Rest> rest_of(const VideoState& state, const PassState& pass) const;
    // Critical-path remaining time across all passes, or nullopt if any pass length is unknown.
    std::optional<Rest> longest_chain(const VideoState& state) const;

    RecordedSpeed recorded_;
    long long pixels_;
    long long length_;
    std::map<int, Played> played_;  // Keyed by pass ID
    bool scored_ = false;           // True once any pass has reported at least one frame
    bool under_way_ = false;        // True if any pass was active at `last_`
    std::optional<double> last_;
    double worked_ = 0.0;
    std::optional<double> percent_;
    struct Mark {
        double worked = 0.0;
        double percent = 0.0;
    };
    Mark counted_from_;  // Anchor for monotonic progress (resets to shown_at_ if remaining time grows)
    Mark shown_at_;      // Most recently displayed (worked, percent) pair
};

}  // namespace vml::job_parts
