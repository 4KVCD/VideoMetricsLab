#include "vship_scorers.h"

#include <nlohmann/json.hpp>

#include <cstddef>

namespace vml::vship_parts {

VshipScorers::VshipScorers(const VshipLibrary& library, const PerceptualRequest& request, const PassPlan& plan,
                           const std::array<VideoPlan, 2>& videos, std::array<Slots, 2> slots, long long first_frame,
                           std::function<void(int, int)> pair_done)
    : library_(library), plan_(plan), slots_(std::move(slots)), pair_done_(std::move(pair_done)) {
    const LaneSetup setup{library_,
                          plan_.device,
                          videos[0].colour,
                          videos[1].colour,
                          slots_[0].planes,
                          slots_[1].planes,
                          videos[0].layout.strides,
                          videos[1].layout.strides,
                          (slots_[0].on_device ? 1 : 0) | (slots_[1].on_device ? 2 : 0),
                          [this](long long pair) { metric_done(pair); },
                          abort_};
    for (const std::string& key : plan.keys) {
        if (key == "cvvdp") {
            // The display as a saved score says it was scored on: its identity's rounded values.
            cvvdp_ = CvvdpSettings::from_parameters(nlohmann::json(request.cvvdp.parameters()));
            cvvdp_lane_ = std::make_unique<CvvdpLane>(setup, *cvvdp_, request.source.fps, first_frame);
            continue;
        }
        frame_keys_.push_back(key);
        ScoreArray& scores = *scores_.emplace(key, std::make_unique<ScoreArray>()).first->second;
        for (std::size_t lane = 0; lane < lanes_per_metric; ++lane) {
            lanes_.push_back(std::make_unique<MetricLane>(setup, key, scores));
        }
    }
    for (Lane* lane : every_lane()) {
        lane->start();
    }
}

std::vector<Lane*> VshipScorers::every_lane() const {
    std::vector<Lane*> found;
    if (cvvdp_lane_) {
        found.push_back(cvvdp_lane_.get());
    }
    for (const std::unique_ptr<MetricLane>& lane : lanes_) {
        found.push_back(lane.get());
    }
    return found;
}

void VshipScorers::stop() {
    const std::vector<Lane*> lanes = every_lane();
    for (Lane* lane : lanes) {
        lane->stop();
    }
    for (Lane* lane : lanes) {
        lane->join();
    }
}

void VshipScorers::abandon() {
    abort_ = true;
    stop();
}

std::vector<std::pair<std::string, std::exception_ptr>> VshipScorers::errors() const {
    std::vector<std::pair<std::string, std::exception_ptr>> errors;
    for (const std::string& key : frame_keys_) {
        for (const std::unique_ptr<MetricLane>& lane : lanes_) {
            if (lane->key() == key) {
                if (std::exception_ptr error = lane->error()) {
                    errors.emplace_back(key, error);
                    break;
                }
            }
        }
    }
    if (cvvdp_lane_) {
        if (std::exception_ptr error = cvvdp_lane_->error()) {
            errors.emplace_back("cvvdp", error);
        }
    }
    return errors;
}

std::exception_ptr VshipScorers::failure() const {
    const std::vector<std::pair<std::string, std::exception_ptr>> failed = errors();
    return failed.size() == plan_.keys.size() ? failed.front().second : nullptr;
}

void VshipScorers::give(long long pair, int source_slot, int distorted_slot) {
    {
        const std::lock_guard lock(mutex_);
        pending_[pair] = {static_cast<int>(plan_.keys.size()), source_slot, distorted_slot};
    }
    const LaneJob job{pair, source_slot, distorted_slot};
    // Each frame metric's lanes are dealt pairs in turn; CVVDP's one takes every pair.
    for (std::size_t metric = 0; metric < frame_keys_.size(); ++metric) {
        scores_.at(frame_keys_[metric])->reserve(pair);
        lanes_[metric * lanes_per_metric + static_cast<std::size_t>(pair) % lanes_per_metric]->give(job);
    }
    if (cvvdp_lane_) {
        cvvdp_lane_->give(job);
    }
}

void VshipScorers::metric_done(long long pair) {
    Pending done;
    {
        const std::lock_guard lock(mutex_);
        Pending& pending = pending_.at(pair);
        if (--pending.metrics_left > 0) {
            return;
        }
        done = pending;
        pending_.erase(pair);
    }
    pair_done_(done.source_slot, done.distorted_slot);
}

PassScores VshipScorers::scores(long long pairs, const PerceptualFailures& failures) const {
    PassScores scores;
    scores.pairs = pairs;
    for (const std::string& key : frame_keys_) {
        if (failure_of(failures, key) == nullptr) {
            scores.by_metric.emplace_back(key, scores_.at(key)->values(pairs));
        }
    }
    if (cvvdp_lane_ && !cvvdp_lane_->error()) {
        scores.cvvdp = PassScores::Cvvdp{*cvvdp_, cvvdp_lane_->windows()};
    }
    return scores;
}

std::string VshipScorers::build_name() const {
    if (plan_.build == VshipBuild::fast) {
        return "Vship-fast " + plan_.device.version;
    }
    const vship_api::Version version = library_.get_version();
    const std::string api = plan_.build == VshipBuild::hip ? " HIP" : plan_.build == VshipBuild::cuda ? " CUDA" : "";
    return "Vship " + std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
           std::to_string(version.minorMinor) + api;
}

}  // namespace vml::vship_parts
