#include "vml/gpu_vmaf.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "structural_beside.h"
#include "vml/app_log.h"
#include "vml/beside_scorer.h"
#include "vml/decode_errors.h"
#include "vml/decode_plan.h"
#include "vml/decoder_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/host_frames.h"
#include "vml/libvmaf_cpu.h"
#include "vml/pair_pass.h"
#include "vml/pair_scorer.h"
#include "vml/pair_transport.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

namespace {

// Packed luma plane size in bytes for `plan`.
std::size_t luma_bytes_of(const GpuPlan& plan) {
    return static_cast<std::size_t>(plan.width) * static_cast<std::size_t>(plan.height) *
           bytes_per_sample(plan.bit_depth);
}

}  // namespace

bool copies_at_once(const GpuFrameStream& reference, const GpuFrameStream& test) {
    return gpu_decoder(reference.backend()).cuda_copies && gpu_decoder(test.backend()).cuda_copies;
}

bool both_copy_on_gpu(const GpuFrameStream& test, const GpuFrameStream& reference) {
    const auto copies = [](const GpuFrameStream& stream) {
        return stream.handover() && (decodes_with_vulkan(stream.backend()) || stream.backend() == nvidia_decoder);
    };
    return copies(test) && copies(reference) &&
           (decodes_with_vulkan(test.backend()) || decodes_with_vulkan(reference.backend()));
}

PairScores score_decoded_cuda(const PairRequest& request, const GpuPlan& plan) {
    const auto& [source_backend, test_backend] = request.decoders;
    if (!plan.beside.empty()) {
        throw std::invalid_argument("libvmaf's CUDA code is not given CPU metrics to score beside it");
    }
    // libvmaf CUDA accepts NVIDIA GPU frames directly and uploads software/FFmpeg-Vulkan frames.
    for (const std::string& library : {source_backend, test_backend}) {
        if (!libvmaf_cuda_takes(library)) {
            throw GpuDecodeUnavailableError("libvmaf's CUDA code takes NVIDIA's, the software and FFmpeg's Vulkan decoder's");
        }
    }
    std::vector<DecodePlan> plans = pair_plans(request, true);
    // Declared before `streams` so streams close before libvmaf tears down; constructed after `streams`
    // so NVIDIA's decoder initializes the shared CUDA context with blocking sync first.
    std::optional<CudaScorer> scorer;
    // Four slots per stream, no vvdec-vulkan (unsupported by CUDA VMAF), no Vulkan handover.
    const StreamChoice choice = plain_streams(plans, false, false);
    PairStreams streams(request, std::move(plans), choice);
    scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, request.n_subsample,
                   gpu_decoder(source_backend).cuda_copies && gpu_decoder(test_backend).cuda_copies);
    const std::size_t luma_bytes = luma_bytes_of(plan);
    // Adapts a decoded slot into the CUDA scorer's copy/write callback.
    const auto side = [luma_bytes](GpuFrameStream& stream, int slot) {
        CudaScorer::Decoded decoded;
        if (gpu_decoder(stream.backend()).cuda_copies) {  // GPU-to-GPU copy.
            decoded.copy = [&stream, slot](std::uint64_t address, std::int64_t pitch) {
                stream.copy_luma(slot, address, pitch);
            };
        } else {  // Download into host staging memory for upload.
            decoded.write = [&stream, slot, luma_bytes](std::uint8_t* plane) {
                stream.download(slot, {plane, luma_bytes});
            };
        }
        return decoded;
    };
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    streams.run([&](int test_slot, int reference_slot) {
        scorer->add_decoded(side(reference, reference_slot), side(test, test_slot));
    });
    return scorer->finish();
}

std::optional<VulkanScorer::HostSide> gpu_beside_cpu(const DecodePlan& test, std::string_view test_library,
                                                     const DecodePlan& source, std::string_view source_library) {
    const auto copies_on_gpu = [](const DecodePlan& plan, std::string_view library) {
        return (library == nvidia_decoder || library == amd_decoder || library == vulkan_decoder) &&
               can_hand_over(plan, library);
    };
    if (copies_on_gpu(test, test_library) && source_library == software_decoder) {
        return VulkanScorer::HostSide::reference;
    }
    if (copies_on_gpu(source, source_library) && test_library == software_decoder) {
        return VulkanScorer::HostSide::distorted;
    }
    return std::nullopt;
}

PairScores score_decoded(const PairRequest& request, const GpuPlan& plan) {
    const int n_subsample = request.n_subsample;
    // HDR VMAF and 6:1:1/Vship/HDR-structural metrics beside VMAF need chroma planes; otherwise decode luma only.
    const bool hdr_beside = std::ranges::find(plan.beside, "vmaf_hdr") != plan.beside.end();
    const bool structural_beside = request.structural != nullptr;
    const bool structural_chroma = structural_beside && !request.structural->luma_only();
    const bool chroma_beside = cpu_metrics_read_chroma(plan.beside) || structural_chroma;
    const bool vship_beside = request.vship != nullptr;
    std::vector<DecodePlan> plans = pair_plans(request, !hdr_beside && !chroma_beside);
    // Select stream configuration and GPU/CPU frame transport (pair_transport.h).
    const StreamFacts asked{.engine = PairEngine::vulkan,
                            .beside = !plan.beside.empty(),
                            .hdr_beside = hdr_beside,
                            .may_hand_over_beside = pass_may_hand_over_beside(plan),
                            .vship_beside = vship_beside || structural_beside,
                            .test_vvdec = vvdec_chosen(plans[0], request.want_vvdec),
                            .reference_vvdec = vvdec_chosen(plans[1], request.want_vvdec),
                            .v1_model = false,
                            .device = plan.device,
                            .decoder_gives_textures = hands_over_textures};
    const StreamChoice stream_choice = choose_streams(asked, plans, request.decoders);
    PairStreams streams(request, std::move(plans), stream_choice);
    // Check cancellation before initializing the Vulkan engine (which can take seconds).
    request.cancel.throw_if_cancelled();
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    // Query Vulkan devices after streams start so driver loading overlaps with decoder startup (~194 ms on RTX 5090).
    if (std::ranges::none_of(vulkan_devices(),
                             [&plan](const VulkanDevice& device) { return device.index == plan.device; })) {
        throw VmafVulkanError("no GPU that Vulkan can calculate VMAF on");
    }
    TransportFacts opened = opened_pair(asked, stream_choice, test, reference, request.decoders.second);
    // Co-scheduled beside scorer (HDR VMAF or CPU/Vulkan extra metrics). Declared after `streams`
    // so it destroys first and unpins/unimports memory before decoders close.
    std::optional<BesideScorer> beside;
    start_beside(beside, plan, n_subsample, opened.may_share ? &test : nullptr);
    opened.beside_takes_decoded = beside && beside->takes_decoded();
    request.cancel.throw_if_cancelled();  // Check cancellation before VulkanScorer setup.
    // Declared after `streams` so it releases imported decoder memory before streams close.
    std::optional<VulkanScorer> scorer;
    // Mixed transport: one stream hands over on GPU, the other is written by CPU into engine memory.
    const auto start_mixed = [&](GpuFrameStream& on_gpu) {
        scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.device, &on_gpu);
        if (!scorer->takes_host_planes()) {
            scorer.reset();
            throw VmafVulkanError("this libvmaf-fast takes no host planes beside a decoder's");
        }
    };
    const auto make = [&](Transport transport) {
        switch (transport) {
        case Transport::both_copy:  // Both decoders import the scorer's memory.
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.device, &test,
                           &reference);
            return;
        case Transport::mixed_reference_on_cpu:
            start_mixed(test);
            return;
        case Transport::mixed_test_on_cpu:
            start_mixed(reference);
            return;
        case Transport::shared:  // Test decoder imports the scorer's memory (shared with reference).
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.device, &test);
            return;
        case Transport::host_pairs:
        case Transport::beside_writes:
        case Transport::download:
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.device);
            return;
        }
    };
    const Transport transport = make_scorers<VmafVulkanError>(
        choose_transport(asked, stream_choice, opened), make,
        [](const std::string& line) { app_log::write(app_log::Level::info, "vml.vmaf_vulkan", line); });
    // True when frames stay on the GPU (shared or mixed GPU/CPU transport).
    const bool shared = stays_on_gpu(transport);
    const std::optional<VulkanScorer::HostSide> mixed = cpu_written_side(transport);
    const bool in_memory = transport == Transport::host_pairs;
    if (!shared && beside && beside->takes_shared()) {
        // Beside scorer opened for GPU handover but VMAF fell back to host memory; reopen beside on host memory.
        beside.reset();
        start_beside(beside, plan, n_subsample);
    }
    start_vship_beside(beside, request, reference, test, in_memory);
    start_structural_beside(beside, request, reference, test, in_memory);
    // Declared last so it destroys first and unpins host buffers before streams close.
    std::optional<HostPairs> pairs;
    if (in_memory) {
        pairs.emplace(reference, streams.reference_plan(), test, streams.test_plan());
    }
    // For mixed transport, extract luma from full frames when the CPU-side decoder produces chroma too.
    GpuFrameStream& on_cpu = mixed == VulkanScorer::HostSide::reference ? reference : test;
    const DecodePlan& cpu_plan = &on_cpu == &reference ? streams.reference_plan() : streams.test_plan();
    std::optional<HostFrames> cpu_frames;
    if (mixed && !cpu_plan.luma_only) {
        cpu_frames.emplace(on_cpu, cpu_plan);
    }
    // Issue both luma copies concurrently when running alongside Vship on CUDA decoders.
    const bool lumas_at_once = vship_beside && copies_at_once(reference, test);
    const std::size_t luma_bytes = luma_bytes_of(plan);
    const auto write_luma = [&](int slot, std::uint8_t* plane) {
        if (!cpu_frames) {
            on_cpu.download(slot, {plane, luma_bytes});
            return;
        }
        const std::size_t row = static_cast<std::size_t>(plan.width) * bytes_per_sample(plan.bit_depth);
        copy_rows(cpu_frames->take(slot)[0], row, static_cast<std::size_t>(plan.height), plane,
                  static_cast<std::ptrdiff_t>(row));
    };
    const auto score_pair = [&](int test_slot, int reference_slot) {
        if (pairs) {
            // Unscored frames only need the reference (for motion), unless a beside metric reads them.
            pairs->score(reference_slot, test_slot, *scorer, beside ? &*beside : nullptr,
                         (beside && beside->reads_next()) || scorer->scores_next());
            return;
        }
        if (transport == Transport::beside_writes) {
            // Download luma once into the beside scorer's buffer and share it with VulkanScorer.
            beside->add_decoded(reference, reference_slot, test, test_slot,
                                [&](Plane source_plane, Plane test_plane) {
                                    scorer->add_planes(FramePlanes{source_plane}, FramePlanes{test_plane});
                                });
            return;
        }
        const auto add_to_scorer = [&] {
            if (mixed) {
                const bool reference_on_cpu = *mixed == VulkanScorer::HostSide::reference;
                const int cpu_slot = reference_on_cpu ? reference_slot : test_slot;
                scorer->add_shared_mixed(*mixed, [&](std::uint8_t* plane) { write_luma(cpu_slot, plane); },
                                         reference_on_cpu ? luma_copy(*scorer, test, test_slot)
                                                          : luma_copy(*scorer, reference, reference_slot));
            } else if (shared) {
                scorer->add_shared(luma_copy(*scorer, reference, reference_slot),
                                   luma_copy(*scorer, test, test_slot), lumas_at_once);
            } else {
                scorer->add_decoded(
                    [&](std::uint8_t* plane) { reference.download(reference_slot, {plane, luma_bytes}); },
                    [&](std::uint8_t* plane) { test.download(test_slot, {plane, luma_bytes}); });
            }
        };
        if (beside) {
            beside->add_decoded_alongside(reference, reference_slot, test, test_slot, add_to_scorer);
        } else {
            add_to_scorer();
        }
    };
    streams.run(score_pair);
    PairScores scores = scorer->finish();
    add_beside(scores, beside);
    return scores;
}

}  // namespace vml
