#include "vml/vmaf_v1_pass.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vmaf_v1_parts.h"
#include "vml/app_log.h"
#include "vml/beside_scorer.h"
#include "vml/decode_plan.h"
#include "vml/decoder_choice.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/host_frames.h"
#include "vml/libvmaf.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/pair_pass.h"
#include "vml/pair_scorer.h"
#include "vml/pair_transport.h"
#include "vml/platform/paths.h"
#include "vml/threads.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vmaf_v1_model_options.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

using namespace v1_parts;

namespace {

const app_log::Logger logger("vml.vmaf_v1_gpu");

}  // namespace

MultiScorer::MultiScorer(const GpuPlan& plan, int n_subsample, GpuFrameStream* shared, bool pictures,
                         GpuFrameStream* shared_reference) {
    const int width = plan.width, height = plan.height, bit_depth = plan.bit_depth;
    GpuModels vmaf_models;
    std::optional<std::string> v1_model;
    for (const auto& [key, model] : plan.models) {
        if (key == "vmaf_v1") {
            v1_model = model;
        } else {
            vmaf_models.emplace_back(key, model);
        }
    }
    luma_row_bytes_ = static_cast<std::size_t>(width) * bytes_per_sample(bit_depth);
    luma_rows_ = static_cast<std::size_t>(height);
    const bool vulkan = plan.backend == PlanRoute::vulkan;
    const std::optional<int> device = plan.device >= 0 ? std::optional(plan.device) : std::nullopt;
    if (shared_reference != nullptr && !vulkan) {
        throw std::invalid_argument("libvmaf's CUDA code shares memory with one decoder only");
    }
    if (!vmaf_models.empty()) {
        if (vulkan) {
            vulkan_ = std::make_unique<VulkanScorer>(width, height, bit_depth, vmaf_models, n_subsample, device, shared,
                                                     shared_reference);
        } else {
            cuda_ = std::make_unique<CudaScorer>(width, height, bit_depth, vmaf_models, n_subsample, shared != nullptr);
        }
    }
    if (v1_model) {
        const std::string_view file = model_file_of(*v1_model).value_or(*v1_model);
        v1_ = std::make_unique<V1Scorer>(width, height, bit_depth, platform::path_from_text(file),
                                         V1ScorerOptions{.n_subsample = n_subsample,
                                                         .device = vulkan ? device : std::nullopt,
                                                         .shared = shared,
                                                         .shared_reference = shared_reference,
                                                         .gpu_speed = !plan.speed_on_cpu,
                                                         .pictures = pictures});
    }
    if (!vulkan_ && !cuda_ && !v1_) {
        throw std::invalid_argument("no model to score");
    }
    if (vulkan_ && v1_ && shared_reference != nullptr) {
        // Overlap VMAF v0.6.1 and VMAF v1 copies on two threads so CPU-synchronized GPU waits overlap.
        side_ = std::make_unique<SideThread>();
    }
}

MultiScorer::~MultiScorer() = default;

std::size_t MultiScorer::frame_bytes() const {
    return vulkan_ ? vulkan_->frame_bytes() : cuda_ ? cuda_->frame_bytes() : v1_->frame_bytes();
}

void MultiScorer::add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) {
    for (PairScorer* scorer : {static_cast<PairScorer*>(vulkan_.get()), static_cast<PairScorer*>(cuda_.get()),
                               static_cast<PairScorer*>(v1_.get())}) {
        if (scorer != nullptr) {
            scorer->add(reference, distorted);
        }
    }
}

void MultiScorer::add_planes(const FramePlanes& reference, const FramePlanes& distorted) {
    for (PairScorer* scorer : {static_cast<PairScorer*>(vulkan_.get()), static_cast<PairScorer*>(cuda_.get()),
                               static_cast<PairScorer*>(v1_.get())}) {
        if (scorer != nullptr) {
            scorer->add_planes(reference, distorted);
        }
    }
}

bool MultiScorer::reads_next_distorted() const {
    if (cuda_) {
        return true;
    }
    return vulkan_ ? vulkan_->scores_next() : v1_->scores_next();
}

void MultiScorer::add_decoded(GpuFrameStream& reference, int reference_slot, GpuFrameStream& test, int test_slot) {
    // VMAF v0.6.1 and NEG only need luma planes, copied on GPU.
    const auto copy_reference = [&](std::uint64_t address, std::int64_t pitch) {
        reference.copy_luma(reference_slot, address, pitch);
    };
    const auto copy_test = [&](std::uint64_t address, std::int64_t pitch) { test.copy_luma(test_slot, address, pitch); };
    const auto add_v0 = [&] {
        vulkan_->add_shared(luma_copy(*vulkan_, reference, reference_slot), luma_copy(*vulkan_, test, test_slot));
    };
    const auto add_v1 = [&] { v1_->add_decoded(reference, reference_slot, test, test_slot); };
    if (side_) {
        side_->both(add_v0, add_v1);
        return;
    }
    if (vulkan_) {
        add_v0();
    }
    if (cuda_) {
        cuda_->add_decoded({.copy = copy_reference, .write = {}}, {.copy = copy_test, .write = {}});
    }
    if (v1_) {
        add_v1();
    }
}

bool MultiScorer::start_mixed(std::string& why) {
    if (cuda_) {
        why = "libvmaf's CUDA code takes no planes the CPU writes";
        return false;
    }
    if (vulkan_ && !vulkan_->takes_host_planes()) {
        why = "this libvmaf-fast takes no host planes beside a decoder's";
        return false;
    }
    return !v1_ || v1_->start_mixed(why);
}

void MultiScorer::add_decoded_mixed(VulkanScorer::HostSide host, const FramePlanes& cpu, GpuFrameStream& gpu,
                                    int gpu_slot) {
    if (vulkan_) {
        // Write packed luma (VulkanScorer repacks row-by-row if the engine pads row stride).
        const auto write = [&](std::uint8_t* plane) {
            copy_rows(cpu[0], luma_row_bytes_, luma_rows_, plane, static_cast<std::ptrdiff_t>(luma_row_bytes_));
        };
        vulkan_->add_shared_mixed(host, write, luma_copy(*vulkan_, gpu, gpu_slot));
    }
    if (v1_) {
        v1_->add_decoded_mixed(host, cpu, gpu, gpu_slot);
    }
}

bool MultiScorer::pictures() const { return v1_ && v1_->pictures(); }

void MultiScorer::release_later(GpuFrameStream& stream, int slot, bool reference) {
    v1_->release_later(stream, slot, reference);
}

PairScores MultiScorer::finish() {
    PairScores result;
    bool first = true;
    for (PairScorer* scorer : {static_cast<PairScorer*>(vulkan_.get()), static_cast<PairScorer*>(cuda_.get()),
                               static_cast<PairScorer*>(v1_.get())}) {
        if (scorer == nullptr) {
            continue;
        }
        PairScores scored = scorer->finish();
        if (!first && scored.frames != result.frames) {
            throw VmafV1Error("the GPU's scorers scored different frames");
        }
        result.frames = std::move(scored.frames);
        for (auto& metric : scored.by_metric) {
            result.by_metric.push_back(std::move(metric));
        }
        first = false;
    }
    return result;
}

PairScores score_decoded_v1(const PairRequest& request, const GpuPlan& plan) {
    const int n_subsample = request.n_subsample;
    const PassRequirements req = pass_requirements(request, plan);
    std::vector<DecodePlan> plans = pair_plans(request, !req.needs_420_chroma);
    // Determine how decoded frames reach the scorers (pair_transport.h).
    const PairEngine engine = plan.backend == PlanRoute::vulkan ? PairEngine::v1_vulkan : PairEngine::v1_cuda;
    const StreamFacts asked = stream_facts_for(engine, plan, req, plans, request.want_vvdec);
    const StreamChoice stream_choice = choose_streams(asked, plans, request.decoders);
    PairStreams streams(request, std::move(plans), stream_choice);
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    TransportFacts opened = opened_pair(asked, stream_choice, test, reference, request.decoders.second);
    // Alongside CPU metrics and HDR VMAF sharing the same decoded frames. Declared after
    // streams so it releases imported decoder memory before streams close.
    std::optional<BesideScorer> beside;
    start_beside(beside, plan, n_subsample, opened.may_share ? &test : nullptr);
    opened.beside_takes_decoded = beside && beside->takes_decoded();
    // Log scorer creation time (includes first-run Vulkan shader compilation).
    const auto making = std::chrono::steady_clock::now();
    // Declared after streams so it releases imported decoder memory before streams close.
    std::optional<MultiScorer> scorer;
    const TransportChoice choice = choose_transport(asked, stream_choice, opened);
    const auto make = [&](Transport transport) {
        switch (transport) {
        case Transport::both_copy:  // Both decoders import scorer memory; rejected if SpEED runs on CPU.
            scorer.emplace(plan, n_subsample, &test, false, &reference);
            return;
        case Transport::mixed_reference_on_cpu:
        case Transport::mixed_test_on_cpu: {
            // Throws VmafV1Error/VmafVulkanError if the GPU decoder failed to hand over.
            GpuFrameStream& handing_over = transport == Transport::mixed_reference_on_cpu ? test : reference;
            scorer.emplace(plan, n_subsample, &handing_over);
            if (std::string why; !scorer->start_mixed(why)) {
                scorer.reset();
                throw VmafV1Error(why);
            }
            return;
        }
        case Transport::shared:  // Test decoder imports scorer memory (and reference shares it).
            scorer.emplace(plan, n_subsample, &test, choice.pictures);
            return;
        case Transport::host_pairs:
        case Transport::beside_writes:
        case Transport::download:
            scorer.emplace(plan, n_subsample);
            return;
        }
    };
    const Transport transport =
        make_scorers<LibvmafError>(choice, make, [](const std::string& line) { logger.info(line); });
    const bool on_gpu = stays_on_gpu(transport);
    const std::optional<VulkanScorer::HostSide> mixed = cpu_written_side(transport);
    if (!on_gpu && beside && beside->takes_shared()) {
        // Main scorers fell back to host memory; switch alongside GPU scorers to host too.
        beside.reset();
        start_beside(beside, plan, n_subsample);
    }
    start_side_scorers(beside, request, reference, test, !on_gpu);
    logger.info("The GPU's scorers were made in " +
                format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - making).count(), 1) +
                " s");
    // In mixed mode, borrow software decoder planes directly when possible, else download into `cpu_frame`.
    GpuFrameStream& on_cpu = mixed == VulkanScorer::HostSide::reference ? reference : test;
    const PackedFrame cpu_layout(plan.width, plan.height, plan.bit_depth);
    std::vector<std::uint8_t> cpu_frame;
    if (mixed && !on_cpu.gives_planes()) {
        cpu_frame.resize(cpu_layout.bytes());
    }
    SlotReleases releases;
    if (on_gpu && scorer->pictures()) {  // Defer slot release until Vulkan finishes sampling the texture.
        releases.test = [&](int slot) { scorer->release_later(test, slot, false); };
        releases.reference = [&](int slot) { scorer->release_later(reference, slot, true); };
    }
    const auto add_mixed = [&](int test_slot, int reference_slot) {
        const bool reference_on_cpu = *mixed == VulkanScorer::HostSide::reference;
        const int cpu_slot = reference_on_cpu ? reference_slot : test_slot;
        FramePlanes cpu_planes{};  // Empty for skipped distorted frames when subsampling.
        if (reference_on_cpu || scorer->reads_next_distorted()) {
            if (cpu_frame.empty()) {
                cpu_planes = on_cpu.slot_planes(cpu_slot);
            } else {
                on_cpu.download(cpu_slot, cpu_frame);
                cpu_planes = cpu_layout.planes(cpu_frame.data());
            }
        }
        scorer->add_decoded_mixed(*mixed, cpu_planes, reference_on_cpu ? test : reference,
                                  reference_on_cpu ? test_slot : reference_slot);
    };
    run_shared_pass(
        streams, *scorer, beside, !on_gpu,
        [&](int test_slot, int reference_slot) {
            if (mixed) {
                add_mixed(test_slot, reference_slot);
            } else {
                scorer->add_decoded(reference, reference_slot, test, test_slot);
            }
        },
        releases, [&] { return scorer->reads_next_distorted(); });
    PairScores scores = scorer->finish();
    add_beside(scores, beside);
    return scores;
}

}  // namespace vml
