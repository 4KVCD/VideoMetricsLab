// Manages per-metric Vship worker lanes (vship_lanes.h), pending pair ref-counts, and
// score collection. Fed by either VshipPass (vship_pass.cpp) or VshipBeside (vship_beside.h).
// Private to vml_core.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/direct_metrics.h"
#include "vml/vship.h"
#include "vship_frames.h"
#include "vship_lanes.h"
#include "vship_pass_parts.h"
#include "vship_run_parts.h"

namespace vml::vship_parts {

class VshipScorers {
public:
    // Ring slot plane pointers for one video, and whether they reside in Vship GPU memory.
    struct Slots {
        Planes planes;
        bool on_device = false;
    };

    // Launches worker lanes for `plan.keys` over `slots`. Invokes `pair_done` on a lane thread
    // once all metrics finish a pair. `first_frame` is pair 0's source frame index (for CVVDP
    // second boundaries). Referenced objects (`library`, `plan`) must outlive VshipScorers.
    VshipScorers(const VshipLibrary& library, const DirectMetricRequest& request, const PassPlan& plan,
                 const std::array<VideoPlan, 2>& videos, std::array<Slots, 2> slots, long long first_frame,
                 std::function<void(int source_slot, int distorted_slot)> pair_done);
    ~VshipScorers() { abandon(); }
    VshipScorers(const VshipScorers&) = delete;
    VshipScorers& operator=(const VshipScorers&) = delete;

    // Returns the first metric error once ALL metrics have failed; nullptr while any metric still runs.
    std::exception_ptr failure() const;

    // Dispatches sequential pair index `pair` to every metric's lane (failed lanes still release slots).
    void give(long long pair, int source_slot, int distorted_slot);

    // Drains all queued pairs and joins lane threads.
    void stop();
    // Aborts remaining queued pairs immediately and joins lane threads.
    void abandon();

    // Returns the first error per failed metric (frame metrics in order, then CVVDP).
    // Any single failed lane fails its metric to avoid gaps in the timeline.
    std::vector<std::pair<std::string, std::exception_ptr>> errors() const;

    // Collects scores for `pairs` pairs (excluding metrics in `failures`); call after stop().
    PassScores scores(long long pairs, const MetricFailures& failures) const;

    // Provenance build name (Vship-fast or stock Vship with runtime library version).
    std::string build_name() const;

private:
    // Decrements pending metric count for `pair` and invokes `pair_done_` when it reaches 0.
    void metric_done(long long pair);
    // Returns all active lanes (CVVDP first if present, followed by frame metric lanes).
    std::vector<Lane*> every_lane() const;

    struct Pending {
        int metrics_left = 0;
        int source_slot = 0;
        int distorted_slot = 0;
    };

    const VshipLibrary& library_;
    const PassPlan& plan_;
    const std::array<Slots, 2> slots_;
    const std::function<void(int, int)> pair_done_;
    std::vector<std::string> frame_keys_;  // Per-frame metrics (all except CVVDP)
    std::optional<CvvdpSettings> cvvdp_;   // Active CVVDP display settings, if requested
    std::map<std::string, std::unique_ptr<ScoreArray>, std::less<>> scores_;
    std::atomic<bool> abort_{false};
    std::mutex mutex_;
    std::map<long long, Pending> pending_;            // In-flight pairs awaiting lane completion
    std::vector<std::unique_ptr<MetricLane>> lanes_;  // Grouped by frame metric (lanes_per_metric each)
    std::unique_ptr<CvvdpLane> cvvdp_lane_;
};

}  // namespace vml::vship_parts
