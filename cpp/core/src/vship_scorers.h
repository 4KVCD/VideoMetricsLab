// Vship's metrics scored on the frames of two videos that something else decodes: each metric's lanes (vship_lanes.h),
// the pairs they hold and the scores they give. Fed by a pass of Vship's own (vship_pass.cpp) or by VMAF's
// (vship_beside.h). Private to vml_core.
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
#include "vml/perceptual.h"
#include "vml/vship.h"
#include "vship_frames.h"
#include "vship_lanes.h"
#include "vship_pass_parts.h"
#include "vship_run_parts.h"

namespace vml::vship_parts {

class VshipScorers {
public:
    // Where the frames of one video are: each slot's planes, and whether they are addresses in Vship's GPU memory.
    struct Slots {
        Planes planes;
        bool on_device = false;
    };

    // Starts the lanes of the metrics `plan.keys`, for the source's and the test video's frames (`videos`) in `slots`.
    // `pair_done` is given a pair's two slots once every metric is done with them, on a lane's thread. `first_frame`
    // is the first pair's frame in the source, which CVVDP's seconds are counted from. Everything it refers to
    // outlives it.
    VshipScorers(const VshipLibrary& library, const PerceptualRequest& request, const PassPlan& plan,
                 const std::array<VideoPlan, 2>& videos, std::array<Slots, 2> slots, long long first_frame,
                 std::function<void(int source_slot, int distorted_slot)> pair_done);
    ~VshipScorers() { abandon(); }
    VshipScorers(const VshipScorers&) = delete;
    VshipScorers& operator=(const VshipScorers&) = delete;

    // Why nothing is left to score: the first metric's error once all have failed; nothing before.
    std::exception_ptr failure() const;

    // Hands pair `pair` (they come in order, from 0) to each metric's lanes. One that has failed hands it back
    // unscored, so that its slots are never kept.
    void give(long long pair, int source_slot, int distorted_slot);

    // Ends the lanes once they have scored what they were given.
    void stop();
    // Ends the lanes, the pairs they have not begun left unscored.
    void abandon();

    // Each failed metric's first error, in the order of the frame metrics, then CVVDP's. One failed lane fails its
    // metric, because the other lane's frames alone would leave holes.
    std::vector<std::pair<std::string, std::exception_ptr>> errors() const;

    // The scores of every one of the `pairs` pairs, and CVVDP's seconds, of the metrics that are not in `failures`;
    // once stopped.
    PassScores scores(long long pairs, const PerceptualFailures& failures) const;

    // The build that calculates them, as their provenance names it: Vship-fast, or stock Vship with the version it
    // says.
    std::string build_name() const;

private:
    // One metric is done with pair `pair`.
    void metric_done(long long pair);
    // CVVDP's lane, if it has one, then the frame metrics'.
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
    std::vector<std::string> frame_keys_;  // the metrics scored per frame: all but CVVDP
    std::optional<CvvdpSettings> cvvdp_;   // with CVVDP, the display it models
    std::map<std::string, std::unique_ptr<ScoreArray>, std::less<>> scores_;
    std::atomic<bool> abort_{false};
    std::mutex mutex_;
    std::map<long long, Pending> pending_;            // the pairs the lanes hold
    std::vector<std::unique_ptr<MetricLane>> lanes_;  // each frame metric's, in turn
    std::unique_ptr<CvvdpLane> cvvdp_lane_;
};

}  // namespace vml::vship_parts
