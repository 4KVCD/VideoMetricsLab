#include "vship_scorers.h"

#include <cstddef>
#include <stdexcept>

namespace vml::vship_parts {

VshipScorers::VshipScorers(const VshipLibrary& library, const DirectMetricRequest& request, const PassPlan& plan,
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
            cvvdp_ = request.cvvdp.for_scoring();
            cvvdp_lane_ = std::make_unique<CvvdpLane>(setup, *cvvdp_, request.source.fps, first_frame);
            continue;
        }
        auto& metric = metrics_.emplace_back(FrameMetric{key, {}});
        for (auto& lane : metric.lanes) lane = std::make_unique<MetricLane>(setup, key);
    }
    each_lane([](auto& lane) { lane.start(); });
}

void VshipScorers::stop() {
    each_lane([](auto& lane) { lane.stop(); });
    each_lane([](auto& lane) { lane.join(); });
}

void VshipScorers::abandon() {
    abort_ = true;
    stop();
}

std::exception_ptr VshipScorers::FrameMetric::error() const {
    for (const auto& lane : lanes)
        if (auto error = lane->error()) return error;
    return nullptr;
}

std::vector<std::pair<std::string, std::exception_ptr>> VshipScorers::errors() const {
    std::vector<std::pair<std::string, std::exception_ptr>> errors;
    for (const auto& metric : metrics_)
        if (auto error = metric.error()) errors.emplace_back(metric.key, error);
    if (cvvdp_lane_)
        if (auto error = cvvdp_lane_->error()) errors.emplace_back("cvvdp", error);
    return errors;
}

std::exception_ptr VshipScorers::failure() const {
    std::exception_ptr first;
    for (const auto& metric : metrics_) {
        const auto error = metric.error();
        if (!error) return nullptr;
        if (!first) first = error;
    }
    if (cvvdp_lane_) {
        const auto error = cvvdp_lane_->error();
        if (!error) return nullptr;
        if (!first) first = error;
    }
    return first;
}

void VshipScorers::give(long long pair, int source_slot, int distorted_slot) {
    {
        const std::lock_guard lock(mutex_);
        pending_[pair] = {static_cast<int>(plan_.keys.size()), source_slot, distorted_slot};
    }
    const LaneJob job{pair, source_slot, distorted_slot};
    // Round-robin pairs across each frame metric's lanes; CVVDP receives every pair in order.
    const auto lane = static_cast<std::size_t>(pair) % lanes_per_metric;
    for (auto& metric : metrics_) metric.lanes[lane]->give(job);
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

std::vector<float> VshipScorers::FrameMetric::take_values(std::size_t count) {
    std::vector<float> values;
    if constexpr (lanes_per_metric > 1) values.resize(count);
    for (std::size_t i = 0; i < lanes_per_metric; ++i) {
        auto part = lanes[i]->take_values();
        const auto expected = count / lanes_per_metric + (i < count % lanes_per_metric);
        if (part.size() != expected) throw std::logic_error("Incomplete Vship scores for " + key);
        if constexpr (lanes_per_metric == 1) return part;
        for (std::size_t j = 0; j < part.size(); ++j) values[j * lanes_per_metric + i] = part[j];
    }
    return values;
}

PassScores VshipScorers::scores(long long pairs, const MetricFailures& failures) {
    PassScores scores;
    scores.pairs = pairs;
    for (auto& metric : metrics_) {
        if (!failure_of(failures, metric.key))
            scores.by_metric.emplace_back(metric.key, metric.take_values(static_cast<std::size_t>(pairs)));
    }
    if (cvvdp_lane_ && !cvvdp_lane_->error())
        scores.cvvdp = PassScores::Cvvdp{*cvvdp_, cvvdp_lane_->take_windows()};
    return scores;
}

std::string VshipScorers::build_name() const {
    // Use plan_.build (plan_.device may reflect Vship-fast even during a stock Vship retry).
    return vship_build_name(plan_.build, library_.version_text());
}

}  // namespace vml::vship_parts
