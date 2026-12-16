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

// The bytes of a luma plane as the plan's pass compares it, packed: the room an engine gives for one.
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
    // libvmaf's CUDA code takes NVIDIA's pictures on the GPU and uploads
    // the software decoder's and FFmpeg's Vulkan one's.
    for (const std::string& library : {source_backend, test_backend}) {
        if (!libvmaf_cuda_takes(library)) {
            throw GpuDecodeUnavailableError("libvmaf's CUDA code takes NVIDIA's, the software and FFmpeg's Vulkan decoder's");
        }
    }
    std::vector<DecodePlan> plans = pair_plans(request, true);
    // Declared before the decoders, so that they close first and their threads stop before libvmaf closes; made after
    // them, as NVIDIA's decoder sets the GPU's CUDA context, in which libvmaf works too, to sleep while it waits rather
    // than spin.
    std::optional<CudaScorer> scorer;
    // Four slots each, no vvdec-vulkan (libvmaf's CUDA code takes none of its pictures), no hand-over asked.
    const StreamChoice choice = plain_streams(plans, false, false);
    PairStreams streams(request, std::move(plans), choice);
    scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, request.n_subsample,
                   gpu_decoder(source_backend).cuda_copies && gpu_decoder(test_backend).cuda_copies);
    const std::size_t luma_bytes = luma_bytes_of(plan);
    // A decoded picture as the scorer takes it.
    const auto side = [luma_bytes](GpuFrameStream& stream, int slot) {
        CudaScorer::Decoded decoded;
        if (gpu_decoder(stream.backend()).cuda_copies) {  // copied on the GPU
            decoded.copy = [&stream, slot](std::uint64_t address, std::int64_t pitch) {
                stream.copy_luma(slot, address, pitch);
            };
        } else {  // into the upload's memory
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
    // HDR VMAF beside reads whole frames (its colour conversion takes the chroma too).
    const bool hdr_beside = std::ranges::find(plan.beside, "vmaf_hdr") != plan.beside.end();
    // The 6:1:1 metrics beside read the chroma too: the decoders decode whole
    // frames, and the engine is given their luma.
    const bool chroma_beside = cpu_metrics_read_chroma(plan.beside);
    const bool vship_beside = request.vship != nullptr;  // reads the chroma too: pair_plans sees to it
    std::vector<DecodePlan> plans = pair_plans(request, !hdr_beside && !chroma_beside);
    // How the pictures reach the engine (choose_streams, choose_transport: pair_transport.h)
    const StreamFacts asked{.engine = PairEngine::vulkan,
                            .beside = !plan.beside.empty(),
                            .hdr_beside = hdr_beside,
                            .may_hand_over_beside = pass_may_hand_over_beside(plan),
                            .vship_beside = vship_beside,
                            .test_vvdec = vvdec_chosen(plans[0], request.want_vvdec),
                            .reference_vvdec = vvdec_chosen(plans[1], request.want_vvdec),
                            .v1_model = false,
                            .device = plan.device,
                            .decoder_gives_textures = hands_over_textures};
    const StreamChoice stream_choice = choose_streams(asked, plans, request.decoders);
    PairStreams streams(request, std::move(plans), stream_choice);
    // A Cancel while the decoders opened (each a driver's call that cannot be stopped) is answered before the engine
    // opens: a process asked to stop (isolated.h's ChildGpu) answers once its GPU work is closed, and the engine
    // takes up to seconds to make.
    request.cancel.throw_if_cancelled();
    GpuFrameStream& test = streams.test();
    GpuFrameStream& reference = streams.reference();
    // Whether Vulkan lists the engine's GPU, asked once the decoders have started: the GPU's Vulkan driver loads
    // meanwhile (scoring_task), which took 194 ms (RTX 5090).
    if (std::ranges::none_of(vulkan_devices(),
                             [&plan](const VulkanDevice& device) { return device.index == plan.device; })) {
        throw VmafVulkanError("no GPU that Vulkan can calculate VMAF on");
    }
    TransportFacts opened = opened_pair(asked, stream_choice, test, reference, request.decoders.second);
    // The metrics beside. Where the decoders and Vulkan share memory (below), their scorers on the GPU take the
    // pictures from the decoders too: HDR VMAF's, if it converts them (the pass's scorer then does as well), or
    // without it the CPU scorer's (CIEDE2000, CAMBI, MS-SSIM, VMAF YUV's U and V), whose pairs all go to
    // add_decoded. After the streams, so that it goes before them: it gives back the memory NVIDIA's decoder
    // page-locked for it, and the decoders' memory it imported.
    std::optional<BesideScorer> beside;
    start_beside(beside, plan, n_subsample, opened.may_share ? &test : nullptr);
    opened.beside_takes_decoded = beside && beside->takes_decoded();
    request.cancel.throw_if_cancelled();  // before the engine opens, as above
    // Declared after the streams so that it goes first: it holds on to the
    // decoder's memory.
    std::optional<VulkanScorer> scorer;
    // `on_gpu`'s pictures handed over, the other video's written by the CPU into the engine's memory, as they are
    // decoded there or downloaded
    const auto start_mixed = [&](GpuFrameStream& on_gpu) {
        scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.device, &on_gpu);
        if (!scorer->takes_host_planes()) {
            scorer.reset();
            throw VmafVulkanError("this libvmaf-fast takes no host planes beside a decoder's");
        }
    };
    const auto make = [&](Transport transport) {
        switch (transport) {
        case Transport::both_copy:  // each imports the scorer's memory
            scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, n_subsample, plan.device, &test,
                           &reference);
            return;
        case Transport::mixed_reference_on_cpu:
            start_mixed(test);
            return;
        case Transport::mixed_test_on_cpu:
            start_mixed(reference);
            return;
        case Transport::shared:  // the scorer's memory imported by the test video's decoder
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
    // The planes stay on the GPU when the decoders and Vulkan share memory, or one video's are mixed with the
    // other's the CPU writes.
    const bool shared = stays_on_gpu(transport);
    const std::optional<VulkanScorer::HostSide> mixed = cpu_written_side(transport);
    const bool in_memory = transport == Transport::host_pairs;
    if (!shared && beside && beside->takes_shared()) {
        // A scorer beside took the decoders' pictures, the pass's could not: all read them in system memory.
        beside.reset();
        start_beside(beside, plan, n_subsample);
    }
    start_vship_beside(beside, request, reference, test, in_memory);
    // Last, so that it goes first: it unlocks memory with the streams.
    std::optional<HostPairs> pairs;
    if (in_memory) {
        pairs.emplace(reference, streams.reference_plan(), test, streams.test_plan());
    }
    // Where one video's luma is written by the CPU: out of its whole frame, where the decoder makes those.
    GpuFrameStream& on_cpu = mixed == VulkanScorer::HostSide::reference ? reference : test;
    const DecodePlan& cpu_plan = &on_cpu == &reference ? streams.reference_plan() : streams.test_plan();
    std::optional<HostFrames> cpu_frames;
    if (mixed && !cpu_plan.luma_only) {
        cpu_frames.emplace(on_cpu, cpu_plan);
    }
    // Beside Vship's copies of the same pictures, each copy waits for its turn on the GPU: the lumas' at the same time
    // (VshipBeside::add_alongside).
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
            // A frame that is not scored needs only the source's (motion), unless a metric beside reads it.
            pairs->score(reference_slot, test_slot, *scorer, beside ? &*beside : nullptr,
                         (beside && beside->reads_next()) || scorer->scores_next());
            return;
        }
        if (transport == Transport::beside_writes) {
            // Each luma plane written out once, into the CPU's picture,
            // and read from there by the engine.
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
