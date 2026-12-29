#include "vml/gpu_attempt.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vml/beside_scorer.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_plan.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/pair_scorer.h"
#include "vml/run_errors.h"
#include "vml/stream_reader.h"
#include "vml/threads.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_hdr.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

std::pair<std::vector<std::string>, std::vector<std::string>> gpu_output_args(const std::string& test_pipe,
                                                                              const std::string& source_pipe) {
    const auto output = [](const char* label, const std::string& pipe) {
        return std::vector<std::string>{"-map", "[" + std::string(label) + "]", "-fps_mode", "passthrough",
                                        "-flush_packets", "1", "-f", "yuv4mpegpipe", "-strict", "-1", pipe};
    };
    return {output("vmaf_dist", test_pipe), output("vmaf_ref", source_pipe)};
}

struct GpuAttempt::State {
    std::unique_ptr<PairScorer> scorer;
    std::optional<BesideScorer> beside;  // the plan's metrics beside the pass's own
    std::unique_ptr<StreamReader> distorted;
    std::unique_ptr<StreamReader> reference;
    std::size_t frame_bytes = 0;  // of each frame the pipes carry
    // Set by the feeder once it has built the scorer, or failed to.
    std::promise<void> starting;
    std::shared_future<void> started;
    std::thread feeder;
    std::exception_ptr error;  // the feeder's once the scorer started, set before it ends
    std::optional<PairScores> result;
    bool gpu_vmaf = true;  // a GPU VMAF pass, not the CPU metrics' alone (backend "cpu")
};

GpuAttempt::GpuAttempt(const GpuPlan& plan, const PassRoster& roster, int n_subsample) : state_(std::make_unique<State>()) {
    State& s = *state_;
    s.gpu_vmaf = plan.backend != PlanRoute::cpu;
    // Every scorer takes whole packed frames of the plan's size (checked
    // once it is built), so the pipes can open before it exists.
    s.frame_bytes = PackedFrame(plan.width, plan.height, plan.bit_depth).bytes();
    s.distorted = std::make_unique<StreamReader>("distorted", s.frame_bytes);
    s.reference = std::make_unique<StreamReader>("reference", s.frame_bytes);
    s.distorted->start();
    s.reference->start();
    s.started = s.starting.get_future().share();
    // Construct the scorer on the feeder thread so GPU init (~0.1 s) overlaps
    // with FFmpeg process startup and initial frame decoding.
    s.feeder = std::thread([this, plan, n_subsample,
                            primary = s.gpu_vmaf ? std::vector<std::string>{} : roster.primary] {
        feed(plan, primary, n_subsample);
    });
}

void GpuAttempt::start_scorer(const GpuPlan& plan, const std::vector<std::string>& primary, int n_subsample) {
    State& s = *state_;
    switch (pass_kind(plan)) {
    case PassKind::cpu: {
        auto cpu = std::make_unique<CpuScorer>(plan.width, plan.height, plan.bit_depth, primary, n_subsample,
                                               plan.cpu, plan.models);
        if (plan.on_gpu_metrics) {
            plan.on_gpu_metrics(cpu->metric_keys(), cpu->gpu_metrics());
        }
        s.scorer = std::move(cpu);
        break;
    }
    case PassKind::hdr: {
        auto hdr = std::make_unique<HdrScorer>(plan.width, plan.height, plan.bit_depth, plan.hdr, n_subsample);
        hdr->report_place(plan.on_gpu_metrics);
        s.scorer = std::move(hdr);
        break;
    }
    case PassKind::v1:
        s.scorer = std::make_unique<MultiScorer>(plan, n_subsample);
        break;
    case PassKind::cuda:
        s.scorer = std::make_unique<CudaScorer>(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample);
        break;
    case PassKind::vulkan:
        s.scorer = std::make_unique<VulkanScorer>(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample,
                                                  plan.device);
        break;
    }
    start_beside(s.beside, plan, n_subsample);
    // Both read the frames FFmpeg writes: whole frames, luma first.
    if (s.scorer->frame_bytes() != s.frame_bytes || (s.beside && s.beside->frame_bytes() != s.frame_bytes)) {
        throw LibvmafError("the pass's scorers take frames of another size than its pipes carry");
    }
}

void GpuAttempt::wait_started() const { state_->started.get(); }

GpuAttempt::~GpuAttempt() {
    if (state_->feeder.joinable()) {
        stop();
        state_->feeder.join();
    }
}

std::pair<std::vector<std::string>, std::vector<std::string>> GpuAttempt::output_args() const {
    const State& s = *state_;
    return gpu_output_args(s.distorted->path(), s.reference->path());
}

// Pairs frame N of distorted with frame N of reference until either stream ends.
void GpuAttempt::feed_pairs() {
    State& s = *state_;
    StreamReader& test = *s.distorted;
    StreamReader& source = *s.reference;
    while (true) {
        std::vector<std::uint8_t>* test_frame = test.pull();
        if (test_frame == nullptr) {
            break;
        }
        std::vector<std::uint8_t>* source_frame = source.pull();
        if (source_frame == nullptr) {
            test.release(test_frame);
            break;
        }
        try {
            if (s.beside) {
                s.beside->add(*source_frame, *test_frame);
            }
            s.scorer->add(*source_frame, *test_frame);
        } catch (...) {
            test.release(test_frame);
            source.release(source_frame);
            throw;
        }
        test.release(test_frame);
        source.release(source_frame);
    }
}

void GpuAttempt::feed(const GpuPlan& plan, const std::vector<std::string>& primary, int n_subsample) {
    State& s = *state_;
    try {
        start_scorer(plan, primary, n_subsample);
    } catch (...) {
        // Propagate startup errors directly via wait_started() and close pipes to stop FFmpeg.
        s.starting.set_exception(std::current_exception());
        stop();
        return;
    }
    s.starting.set_value();
    try {
        StreamReader& test = *s.distorted;
        StreamReader& source = *s.reference;
        feed_pairs();
        test.drop_rest();
        source.drop_rest();
        test.join();
        source.join();
        s.result = s.scorer->finish();
        add_beside(*s.result, s.beside);
    } catch (...) {
        s.error = std::current_exception();
        stop();
    }
}

void GpuAttempt::stop() {
    state_->distorted->stop();
    state_->reference->stop();
}

std::optional<PairScores> GpuAttempt::finish(bool ffmpeg_succeeded) {
    State& s = *state_;
    if (!ffmpeg_succeeded) {
        stop();
    } else {
        s.distorted->ffmpeg_ended();
        s.reference->ffmpeg_ended();
    }
    if (s.feeder.joinable()) {
        s.feeder.join();
    }
    s.scorer.reset();  // its GPU memory, before anything else runs
    s.beside.reset();
    wait_started();  // a scorer that could not start fails the run as it is
    // Ignore FramesCutError when FFmpeg failed (the caller handles FFmpeg's error/fallback).
    if (s.error && !(holds<FramesCutError>(s.error) && !ffmpeg_succeeded)) {
        // Preserve GpuMetricsFailed so gpu_pass.cpp can retry the pass without GPU metrics.
        if (holds<GpuMetricsFailed>(s.error)) {
            std::rethrow_exception(s.error);
        }
        throw LibvmafError((s.gpu_vmaf ? "GPU VMAF failed: " : "") + message_of(s.error));
    }
    return ffmpeg_succeeded ? std::move(s.result) : std::nullopt;
}

std::vector<int> GpuAttempt::take_output_descriptors(std::size_t output) {
    const int writer = (output == 0 ? state_->distorted : state_->reference)->take_writer();
    return writer >= 0 ? std::vector<int>{writer} : std::vector<int>{};
}

bool GpuAttempt::closed_pipe_of(std::size_t output) const {
    return (output == 0 ? state_->distorted : state_->reference)->stopped_while_reading();
}

}  // namespace vml
