#include "vml/beside_scorer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/metrics.h"
#include "vml/pair_scorer.h"
#include "vml/platform/paths.h"
#include "vml/threads.h"
#include "vml/vmaf_hdr.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.vmaf_gpu");

}  // namespace

std::unique_ptr<HdrScorer> make_hdr_scorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared) {
    return std::make_unique<HdrScorer>(plan.width, plan.height, plan.bit_depth,
                                       platform::path_from_text(plan.hdr_model_file), plan.hdr_colours, n_subsample,
                                       plan.hdr_threads, plan.hdr_gpu, shared);
}

namespace {

// `scores` with `more`'s metrics after its own, the two scored for the same frames (`what` names `more` in the error).
void append_scores(PairScores& scores, PairScores&& more, const std::string& what) {
    if (more.frames != scores.frames) {
        throw LibvmafError(what + " were scored for other frames than the pass's own metrics (" +
                           std::to_string(more.frames.size()) + " against " + std::to_string(scores.frames.size()) +
                           ")");
    }
    for (auto& metric : more.by_metric) {
        scores.by_metric.push_back(std::move(metric));
    }
    scores.exact.merge(more.exact);
    scores.features_on_gpu.insert(scores.features_on_gpu.end(), more.features_on_gpu.begin(),
                                  more.features_on_gpu.end());
}

}  // namespace

BesideScorer::BesideScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared,
                           std::optional<ChromaFromDecoders> chroma_from_decoders) {
    std::vector<std::string> cpu_metrics;
    bool hdr = false;
    for (const std::string& key : plan.beside) {
        if (key == "vmaf_hdr") {
            hdr = true;
        } else {
            cpu_metrics.push_back(key);
        }
    }
    if (!cpu_metrics.empty()) {
        cpu_.emplace(plan.width, plan.height, plan.bit_depth, cpu_metrics, n_subsample, plan.threads,
                     plan.frame_rate, plan.cambi, plan.extra_gpu, plan.vmaf_model, plan.vmaf_on_vulkan,
                     chroma_from_decoders, nullptr, std::vector<std::pair<std::string, std::string>>{},
                     plan.kept_on_cpu);
    }
    if (hdr) {
        hdr_ = make_hdr_scorer(plan, n_subsample, shared);
    }
}

BesideScorer::~BesideScorer() = default;

std::size_t BesideScorer::frame_bytes() const { return cpu_ ? cpu_->frame_bytes() : hdr_->frame_bytes(); }

void BesideScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    if (cpu_) {
        cpu_->add(reference, distorted);
    }
    if (hdr_) {
        hdr_->add(reference, distorted);
    }
}

void BesideScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    if (cpu_) {
        cpu_->add_planes(reference, distorted);
    }
    if (hdr_) {
        hdr_->add_planes(reference, distorted);
    }
}

CpuScorer& BesideScorer::cpu_alone() {
    if (hdr_ || !cpu_) {
        throw std::logic_error("HDR VMAF beside a pass reads whole frames, not the CPU's metrics' downloads");
    }
    return *cpu_;
}

void BesideScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
    if (cpu_) {
        cpu_->add_decoded(reference, reference_slot, test, test_slot);
    }
    if (hdr_) {
        hdr_->add_decoded(reference, reference_slot, test, test_slot);
    }
}

void BesideScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot,
                               const std::function<void(Plane, Plane)>& also) {
    cpu_alone().add_decoded(reference, reference_slot, test, test_slot, also);
}

void BesideScorer::add_decoded_alongside(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test,
                                         int test_slot, const std::function<void()>& alongside) {
    const auto add = [&] { add_decoded(reference, reference_slot, test, test_slot); };
    // Only NVIDIA's library downloads on a CUDA stream of its own, apart from
    // its copies on the GPU (native/nvdec_frames.cpp's download_stream). The
    // other decoders' downloads and copies of one stream are not known to run
    // at once (vvdec-vulkan's take turns under its decoder's lock).
    if (!gpu_decoder(reference.backend()).cuda_copies || !gpu_decoder(test.backend()).cuda_copies) {
        add();
        alongside();
        return;
    }
    // At the same time, the CPU's downloads wait on the PCIe bus while the
    // GPU's scorers wait on the GPU (an RTX 5090's 4K pair with all seven
    // metrics: 4.5 ms one after the other, 3.8 at once).
    if (!side_) {
        side_ = std::make_unique<SideThread>();
    }
    side_->both(add, alongside);
}

PairScores BesideScorer::finish() {
    if (!hdr_) {
        return cpu_->finish();
    }
    if (!cpu_) {
        return hdr_->finish();
    }
    PairScores scores = cpu_->finish();
    append_scores(scores, hdr_->finish(), "HDR VMAF's scores");
    return scores;
}

void start_beside(std::optional<BesideScorer>& scorer, const GpuPlan& plan, int n_subsample,
                  GpuFrameStream* shared, std::optional<ChromaFromDecoders> chroma_from_decoders) {
    if (plan.beside.empty()) {
        return;
    }
    scorer.emplace(plan, n_subsample, shared, chroma_from_decoders);
    if (const CpuScorer* cpu = scorer->cpu(); cpu != nullptr && plan.on_gpu_metrics) {
        plan.on_gpu_metrics(cpu->metric_keys(), cpu->gpu_metrics());
    }
    // Which pass took them, so that a run shows it decoded the videos once for all of its metrics.
    const std::string pass = plan.backend == PlanRoute::hdr ? "HDR VMAF"
                             : plan.backend == PlanRoute::cpu
                                 ? "the CPU's metrics"
                                 : "VMAF on the GPU (" + std::string(plan_route_text(plan.backend)) + ")";
    logger.info(metric_labels(plan.beside, " and ") + " beside " + pass + ", from the same frames");
}

void add_beside(PairScores& scores, std::optional<BesideScorer>& beside) {
    if (beside) {
        append_scores(scores, beside->finish(), "The metrics beside them");
    }
}

}  // namespace vml
