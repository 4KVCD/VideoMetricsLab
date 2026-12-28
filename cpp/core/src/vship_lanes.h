// Each Vship worker owns its handler and collects its own scores in submission order.
#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/vship.h"
#include "vship_frames.h"

namespace vml::vship_parts {

// Frame pair dispatched to a lane: pair index and source/distorted ring slot indices.
struct LaneJob {
    long long index = 0;
    int source_slot = 0;
    int distorted_slot = 0;
};

// Shared configuration passed to each Vship worker lane.
struct LaneSetup {
    const VshipLibrary& library;
    const VshipDevice& device;
    vship_api::Colorspace source;
    vship_api::Colorspace distorted;
    const Planes& source_planes;
    const Planes& distorted_planes;
    std::array<std::int64_t, 3> source_strides;
    std::array<std::int64_t, 3> distorted_strides;
    int on_device;  // Bit 0: source in GPU memory; bit 1: distorted in GPU memory
    std::function<void(long long)> finished;  // Called with pair index when done
    const std::atomic<bool>& abort;
};

// Base worker running one Vship handler on a dedicated thread. On handler failure, continues
// draining jobs (calling `finished` without scoring) so other metrics in the pass can finish.
class Lane {
public:
    explicit Lane(LaneSetup setup) : setup_(std::move(setup)) {}
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    // Enqueues a frame pair for scoring.
    void give(const LaneJob& job) { jobs_.put(job); }

    // Signals the lane to exit after draining queued pairs.
    void stop() { if (thread_.joinable()) jobs_.put(std::nullopt); }

    void join() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    // One writer publishes at most one failure. The feeder may check it while
    // the worker drains the remaining jobs without touching the handler.
    std::exception_ptr error() const { return failed_.load(std::memory_order_acquire) ? error_ : nullptr; }

protected:
    // Join before destroying any state used by the worker's callbacks.
    ~Lane() = default;
    void launch(auto make, auto score) {
        thread_ = std::thread([this, make, score] {
            void* handler = nullptr;
            try {
                handler = make();
            } catch (...) {
                fail();
            }
            while (const auto job = jobs_.get()) {
                if (setup_.abort) break;
                if (!error_) {
                    try {
                        score(handler, *job);
                    } catch (...) {
                        fail();
                    }
                }
                setup_.finished(job->index);
            }
            if (handler) setup_.library.free_handler(handler);
        });
    }

    void* open_handler(auto init, const std::string& name) const {
        init.src_colorspace = setup_.source;
        init.dis_colorspace = setup_.distorted;
        init.gpu_id = setup_.device.gpu_id;
        void* handler = nullptr;
        if (setup_.library.init_handler(&handler, &init) != 0)
            throw VshipUnavailableError("Could not initialize Vship " + name + ": " +
                                        setup_.library.message(std::nullopt));
        return handler;
    }

    template <class Score>
    double compute(void* handler, const LaneJob& job, std::string_view key, double Score::*value) const {
        Score score;  // A null distortion map requests the score only.
        const int status = compute_pair(handler, &score, job);
        if (status || !std::isfinite(score.*value)) {
            const std::string label(metric_definition(key).label);
            if (status)
                throw VshipUnavailableError("Vship " + label + " failed: " + setup_.library.handler_error(handler, status));
            throw VshipUnavailableError("Vship " + label + " returned a non-finite value.");
        }
        return score.*value;
    }

    const LaneSetup setup_;

private:
    void fail() {
        error_ = std::current_exception();
        failed_.store(true, std::memory_order_release);
    }

    // Returns plane pointer arrays in Vship's channel order for `job`.
    const std::uint8_t* const* source_planes(const LaneJob& job) const {
        return setup_.source_planes[static_cast<std::size_t>(job.source_slot)].data();
    }
    const std::uint8_t* const* distorted_planes(const LaneJob& job) const {
        return setup_.distorted_planes[static_cast<std::size_t>(job.distorted_slot)].data();
    }

    // Invokes Vship compute on `job`, returning Vship's status code.
    int compute_pair(void* handler, void* score, const LaneJob& job) const {
        const VshipLibrary& library = setup_.library;
        if (setup_.on_device != 0) {
            return library.compute_handler_from_device(handler, score, source_planes(job), distorted_planes(job),
                                                       setup_.source_strides.data(),
                                                       setup_.distorted_strides.data(), setup_.on_device);
        }
        return library.compute_handler(handler, score, source_planes(job), distorted_planes(job),
                                       setup_.source_strides.data(), setup_.distorted_strides.data());
    }

    Channel<std::optional<LaneJob>> jobs_;
    std::atomic<bool> failed_{false};
    std::exception_ptr error_;
    std::thread thread_;
};

// Each lane receives every Nth pair in order. Only the collector reads the
// vector, after joining the workers, so appending needs no synchronization.
class MetricLane : public Lane {
public:
    MetricLane(LaneSetup setup, std::string key) : Lane(std::move(setup)), key_(std::move(key)) {}
    ~MetricLane() {
        stop();
        join();
    }

    void start() {
        if (key_ == "ssimulacra2") {
            score_frames(vship_api::InitSsimulacra2{}, &vship_api::ScoreSsimulacra2::score);
        } else if (key_ == "butteraugli") {
            vship_api::InitButteraugli init;
            init.Qnorm = 2;
            init.intensity_multiplier = 203.0f;
            score_frames(init, &vship_api::ScoreButteraugli::norm3);
        } else {
            launch([this]() -> void* { throw std::logic_error("no Vship handler for " + key_); },
                   [](void*, const LaneJob&) {});
        }
    }

    std::vector<float> take_values() { return std::move(values_); }

private:
    void score_frames(auto init, auto field) {
        launch([this, init] { return open_handler(init, key_); },
               [this, field](void* handler, const LaneJob& job) {
                   values_.push_back(static_cast<float>(compute(handler, job, key_, field)));
               });
    }

    std::string key_;
    std::vector<float> values_;
};

// Single sequential lane for CVVDP (temporal pooling requires strictly ordered frames).
// Resets the score accumulator each video second to record per-second JOD windows, which
// are later pooled into the overall video JOD via pool_cvvdp_windows().
class CvvdpLane : public Lane {
public:
    // `first_frame`: absolute frame index of pair 0 (range decode_start) so second boundaries align.
    CvvdpLane(LaneSetup setup, CvvdpSettings settings, double fps, long long first_frame)
        : Lane(std::move(setup)), settings_(std::move(settings)), fps_(fps), first_frame_(first_frame) {}

    ~CvvdpLane() {
        stop();
        join();
    }

    void start() {
        launch([this] { return make_handler(); },
               [this](void* handler, const LaneJob& job) {
                   const long long frame = first_frame_ + job.index;
                   const long long second = second_of_frame(frame, fps_);
                   if (windows_.empty() || second != second_) {
                       if (!windows_.empty()) reset(handler);
                       windows_.push_back({frame, 0, 0.0});
                       second_ = second;
                   }
                   // Each cumulative score replaces the previous one. The last
                   // pair therefore closes a partial second without a flush.
                   windows_.back().jod = compute(handler, job, "cvvdp", &vship_api::ScoreCvvdp::score);
                   ++windows_.back().frames;
               });
    }

    std::vector<CvvdpWindow> take_windows() { return std::move(windows_); }

private:
    // Creates a Vship CVVDP handler configured with the display model and frame rate.
    void* make_handler() {
        if (!(std::isfinite(fps_) && fps_ > 0)) {
            // CVVDP's temporal model depends directly on frame rate; never guess a missing FPS.
            throw VshipUnavailableError("CVVDP needs the video's frame rate, and none was found (it was read as " +
                                        format_general(fps_) + " fps).");
        }
        // Pass display config as inline JSON (leading '{') rather than a file path, because
        // Vship opens paths with narrow strings that break on non-ANSI Windows usernames.
        const std::string config = vship_display_json(settings_.display);
        vship_api::InitCvvdp init;
        init.fps = static_cast<float>(fps_);
        init.resizeToDisplay = settings_.resize_to_display;
        init.model_key_cstr = vship_model_key;
        init.model_config_json_cstr = config.c_str();
        return open_handler(init, "CVVDP");
    }

    // Resets the per-second JOD accumulator while preserving temporal filter history.
    void reset(void* handler) {
        if (const int error = setup_.library.reset_score(handler); error != 0) {
            throw VshipUnavailableError("Vship CVVDP failed: " + setup_.library.handler_error(handler, error));
        }
    }

    CvvdpSettings settings_;
    double fps_;
    long long first_frame_;
    long long second_ = 0;
    std::vector<CvvdpWindow> windows_;
};

}  // namespace vml::vship_parts
