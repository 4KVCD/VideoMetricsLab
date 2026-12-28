#include "vml/gpu_vmaf.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

GpuPair GpuPair::open(const PairRequest& request, const GpuPlan& plan, PairEngine engine) {
    const PassRequirements req = pass_requirements(request, plan);
    std::vector<DecodePlan> plans = pair_plans(request, !req.needs_420_chroma);
    const StreamFacts asked = stream_facts_for(engine, plan, req, plans, request.want_vvdec);
    const StreamChoice choice = choose_streams(asked, plans, request.decoders);
    return {request, plan, req, asked, choice, PairStreams(request, std::move(plans), choice), {}};
}

TransportFacts GpuPair::open_beside() {
    TransportFacts opened = opened_pair(asked, choice, streams.test(), streams.reference(), request.decoders.second);
    start_beside(beside, plan, request.n_subsample, opened.may_share ? &streams.test() : nullptr);
    opened.beside_takes_decoded = beside && beside->takes_decoded();
    return opened;
}

std::pair<GpuFrameStream*, GpuFrameStream*> GpuPair::imports(Transport transport) {
    if (!stays_on_gpu(transport)) {
        return {};
    }
    // The GPU side imports in mixed mode. Both decoders import only when copying independently.
    return {transport == Transport::mixed_test_on_cpu ? &streams.reference() : &streams.test(),
            transport == Transport::both_copy ? &streams.reference() : nullptr};
}

void GpuPair::attach_sides(Transport transport, bool in_memory) {
    if (!stays_on_gpu(transport) && beside && beside->takes_shared()) {
        beside.reset();  // Primary scorer fell back to host memory.
        start_beside(beside, plan, request.n_subsample);
    }
    start_side_scorers(beside, request, streams.reference(), streams.test(), in_memory);
}

PairScores score_decoded(const PairRequest& request, const GpuPlan& plan) {
    auto pair = GpuPair::open(request, plan, PairEngine::vulkan);
    // Check cancellation before initializing the Vulkan engine (which can take seconds).
    request.cancel.throw_if_cancelled();
    auto& streams = pair.streams;
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    // Query Vulkan devices after streams start so driver loading overlaps with decoder startup (~194 ms on RTX 5090).
    if (std::ranges::none_of(vulkan_devices(),
                             [&plan](const VulkanDevice& device) { return device.index == plan.device; })) {
        throw VmafVulkanError("no GPU that Vulkan can calculate VMAF on");
    }
    const TransportFacts opened = pair.open_beside();
    auto& beside = pair.beside;
    request.cancel.throw_if_cancelled();  // Check cancellation before VulkanScorer setup.
    std::optional<VulkanScorer> scorer;
    const auto make = [&](Transport transport) {
        const auto [shared, second] = pair.imports(transport);
        scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, request.n_subsample, plan.device,
                       shared, second);
        if (cpu_written_side(transport) && !scorer->takes_host_planes()) {
            scorer.reset();
            throw VmafVulkanError("this libvmaf-fast takes no host planes beside a decoder's");
        }
    };
    const Transport transport = make_scorers<VmafVulkanError>(
        choose_transport(pair.asked, pair.choice, opened), make,
        [](const std::string& line) { app_log::write(app_log::Level::info, "vml.vmaf_vulkan", line); });
    // True when frames stay on the GPU (shared or mixed GPU/CPU transport).
    const bool shared = stays_on_gpu(transport);
    const std::optional<VulkanScorer::HostSide> mixed = cpu_written_side(transport);
    const bool in_memory = transport == Transport::host_pairs;
    pair.attach_sides(transport, in_memory);
    // For mixed transport, extract luma from full frames when the CPU-side decoder produces chroma too.
    GpuFrameStream& on_cpu = mixed == VulkanScorer::HostSide::reference ? reference : test;
    const DecodePlan& cpu_plan = &on_cpu == &reference ? streams.reference_plan() : streams.test_plan();
    std::optional<HostFrames> cpu_frames;
    if (mixed && !cpu_plan.luma_only) {
        cpu_frames.emplace(on_cpu, cpu_plan);
    }
    // Issue both luma copies concurrently when running alongside Vship on CUDA decoders.
    const bool lumas_at_once = pair.requirements.has_vship && copies_at_once(reference, test);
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
    if (transport == Transport::beside_writes) {
        // Download luma once into the beside scorer's buffer and share it with VulkanScorer.
        streams.run([&](int test_slot, int reference_slot) {
            beside->add_decoded(reference, reference_slot, test, test_slot,
                                [&](Plane source_plane, Plane test_plane) {
                                    scorer->add_planes(FramePlanes{source_plane}, FramePlanes{test_plane});
                                });
        });
    } else {
        run_shared_pass(
            streams, *scorer, beside, in_memory,
            [&](int test_slot, int reference_slot) {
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
            },
            {}, [&] { return scorer->scores_next(); });
    }
    PairScores scores = scorer->finish();
    add_beside(scores, beside);
    return scores;
}

}  // namespace vml
