// Per-metric Vship worker lanes (vship_pass.cpp): each lane wraps a Vship handler on its
// own thread and writes frame scores into a shared ScoreArray. Private to vml_core; inline
// for hot-path execution.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/vship.h"
#include "vship_frames.h"

namespace vml::vship_parts {

// ------------------------------------------------------------------- Lanes

// Thread-safe chunked array storing out-of-order per-frame scores. Fixed-size chunks never
// reallocate existing elements; the producer calls reserve() before dispatching an index.
class ScoreArray {
public:
    void reserve(long long index) {
        const std::lock_guard lock(mutex_);
        while (static_cast<std::size_t>(index) >= chunks_.size() * chunk) {
            chunks_.push_back(std::make_unique<std::array<double, chunk>>());
            chunks_.back()->fill(std::nan(""));
        }
    }

    void set(long long index, double value) {
        const std::lock_guard lock(mutex_);
        (*chunks_[static_cast<std::size_t>(index) / chunk])[static_cast<std::size_t>(index) % chunk] = value;
    }

    // Returns the first `count` scores converted to 32-bit float.
    std::vector<float> values(long long count) const {
        const std::lock_guard lock(mutex_);
        std::vector<float> found;
        found.reserve(static_cast<std::size_t>(count));
        for (std::size_t index = 0; index < static_cast<std::size_t>(count); ++index) {
            found.push_back(static_cast<float>((*chunks_[index / chunk])[index % chunk]));
        }
        return found;
    }

private:
    static constexpr std::size_t chunk = 8192;
    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<std::array<double, chunk>>> chunks_;
};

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
    // Subclasses must stop and join `thread_` in their destructors before member teardown.
    virtual ~Lane() = default;
    Lane(const Lane&) = delete;
    Lane& operator=(const Lane&) = delete;

    void start() {
        thread_ = std::thread([this] { run(); });
    }

    // Enqueues a frame pair for scoring.
    void give(const LaneJob& job) { jobs_.put(job); }

    // Signals the lane to exit after draining queued pairs.
    void stop() { jobs_.put(std::nullopt); }

    void join() {
        if (thread_.joinable()) {
            thread_.join();
        }
    }

    // Returns the first exception thrown by this lane, if any.
    std::exception_ptr error() const {
        const std::lock_guard lock(error_mutex_);
        return error_;
    }

protected:
    void fail(std::exception_ptr error) {
        const std::lock_guard lock(error_mutex_);
        error_ = std::move(error);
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

    virtual void run() = 0;

    const LaneSetup setup_;
    Channel<std::optional<LaneJob>> jobs_;

private:
    mutable std::mutex error_mutex_;
    std::exception_ptr error_;
    std::thread thread_;
};

// Worker lane for stateless per-frame metrics (SSIMULACRA2, Butteraugli). Pairs are
// round-robined across lanes and written by frame index, so completion order doesn't matter.
class MetricLane : public Lane {
public:
    MetricLane(LaneSetup setup, std::string key, ScoreArray& scores)
        : Lane(std::move(setup)), key_(std::move(key)), scores_(scores) {}

    ~MetricLane() override {
        stop();
        join();
    }

    const std::string& key() const { return key_; }

private:
    void run() override {
        void* handler = nullptr;
        try {
            handler = make_handler();
        } catch (...) {
            fail(std::current_exception());
        }
        while (true) {
            const std::optional<LaneJob> job = jobs_.get();
            if (!job || setup_.abort) {
                break;
            }
            if (!error()) {
                try {
                    scores_.set(job->index, compute(handler, *job));
                } catch (...) {
                    fail(std::current_exception());
                }
            }
            setup_.finished(job->index);
        }
        if (handler != nullptr) {
            setup_.library.free_handler(handler);
        }
    }

    // Creates a Vship handler for SSIMULACRA2 or Butteraugli.
    void* make_handler() {
        void* handler = nullptr;
        int error = 0;
        if (key_ == "ssimulacra2") {
            vship_api::InitSsimulacra2 init;
            init.src_colorspace = setup_.source;
            init.dis_colorspace = setup_.distorted;
            init.gpu_id = setup_.device.gpu_id;
            error = setup_.library.init_handler(&handler, &init);
        } else if (key_ == "butteraugli") {
            // Vship defaults (doc/BUTTERAUGLI.md): 2-norm alongside the 3-norm we display, 203-nit target.
            vship_api::InitButteraugli init;
            init.src_colorspace = setup_.source;
            init.dis_colorspace = setup_.distorted;
            init.Qnorm = 2;
            init.intensity_multiplier = 203.0f;
            init.gpu_id = setup_.device.gpu_id;
            error = setup_.library.init_handler(&handler, &init);
        } else {
            throw std::logic_error("no Vship handler for " + key_);  // Add new Vship metrics here and in compute().
        }
        if (error != 0) {
            throw VshipUnavailableError("Could not initialize Vship " + key_ + ": " +
                                        setup_.library.message(std::nullopt));
        }
        return handler;
    }

    // Scores one frame pair with the handler.
    double compute(void* handler, const LaneJob& job) {
        const VshipLibrary& library = setup_.library;
        const std::string label(metric_definition(key_).label);
        double value = 0.0;
        int error = 0;
        if (key_ == "ssimulacra2") {
            vship_api::ScoreSsimulacra2 score;
            error = compute_pair(handler, &score, job);
            value = score.score;
        } else if (key_ == "butteraugli") {
            vship_api::ScoreButteraugli score;  // dstp == nullptr: omit distortion map.
            error = compute_pair(handler, &score, job);
            value = score.norm3;
        } else {
            throw std::logic_error("no Vship score for " + key_);
        }
        if (error != 0) {
            throw VshipUnavailableError("Vship " + label + " failed: " + library.handler_error(handler, error));
        }
        if (!std::isfinite(value)) {
            throw VshipUnavailableError("Vship " + label + " returned a non-finite value.");
        }
        return value;
    }

    std::string key_;
    ScoreArray& scores_;
};

// Single sequential lane for CVVDP (temporal pooling requires strictly ordered frames).
// Resets the score accumulator each video second to record per-second JOD windows, which
// are later pooled into the overall video JOD via pool_cvvdp_windows().
class CvvdpLane : public Lane {
public:
    // `first_frame`: absolute frame index of pair 0 (range decode_start) so second boundaries align.
    CvvdpLane(LaneSetup setup, CvvdpSettings settings, double fps, long long first_frame)
        : Lane(std::move(setup)), settings_(std::move(settings)), fps_(fps), first_frame_(first_frame) {}

    ~CvvdpLane() override {
        stop();
        join();
    }

    // Per-second JOD windows collected once the lane has stopped.
    const std::vector<CvvdpWindow>& windows() const { return windows_; }

private:
    void run() override {
        void* handler = nullptr;
        try {
            handler = make_handler();
        } catch (...) {
            fail(std::current_exception());
        }
        long long start = 0;
        long long count = 0;
        long long second = 0;
        double jod = std::nan("");
        while (true) {
            const std::optional<LaneJob> job = jobs_.get();
            if (!job || setup_.abort) {
                break;
            }
            if (!error()) {
                try {
                    const long long frame = first_frame_ + job->index;
                    const long long this_second = second_of_frame(frame, fps_);
                    if (count == 0) {
                        start = frame;
                    } else if (this_second != second) {
                        windows_.push_back({start, count, jod});
                        reset(handler);
                        start = frame;
                        count = 0;
                    }
                    second = this_second;
                    jod = compute(handler, *job);
                    ++count;
                } catch (...) {
                    fail(std::current_exception());
                }
            }
            setup_.finished(job->index);
        }
        if (!error() && count != 0) {
            windows_.push_back({start, count, jod});
        }
        if (handler != nullptr) {
            setup_.library.free_handler(handler);
        }
    }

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
        init.src_colorspace = setup_.source;
        init.dis_colorspace = setup_.distorted;
        init.fps = static_cast<float>(fps_);
        init.resizeToDisplay = settings_.resize_to_display;
        init.model_key_cstr = vship_model_key;
        init.model_config_json_cstr = config.c_str();
        init.gpu_id = setup_.device.gpu_id;
        void* handler = nullptr;
        if (setup_.library.init_handler(&handler, &init) != 0) {
            throw VshipUnavailableError("Could not initialize Vship CVVDP: " + setup_.library.message(std::nullopt));
        }
        return handler;
    }

    // Scores the next frame pair, returning cumulative JOD since the last reset.
    double compute(void* handler, const LaneJob& job) {
        const VshipLibrary& library = setup_.library;
        vship_api::ScoreCvvdp score;  // dstp == nullptr: omit distortion map.
        const int error = compute_pair(handler, &score, job);
        if (error != 0) {
            throw VshipUnavailableError("Vship CVVDP failed: " + library.handler_error(handler, error));
        }
        if (!std::isfinite(score.score)) {
            throw VshipUnavailableError("Vship CVVDP returned a non-finite value.");
        }
        return score.score;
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
    std::vector<CvvdpWindow> windows_;
};

// Measures effective video FPS from the first frame pair onward (excluding startup/open
// overhead), scaled by subsampling `step` to match reported frame counts.
class PassRate {
public:
    explicit PassRate(int step) : step_(step) {}

    double frames_per_second(long long pairs) {
        const auto now = std::chrono::steady_clock::now();
        if (!first_at_) {
            first_at_ = now;
            first_pairs_ = pairs;
            return 0.0;
        }
        const double span = std::chrono::duration<double>(now - *first_at_).count();
        return span >= warmup_seconds ? static_cast<double>(pairs - first_pairs_) * step_ / span : 0.0;
    }

private:
    static constexpr double warmup_seconds = 0.5;
    int step_;
    std::optional<std::chrono::steady_clock::time_point> first_at_;
    long long first_pairs_ = 0;
};

}  // namespace vml::vship_parts
