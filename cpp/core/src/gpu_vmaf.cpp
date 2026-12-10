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
#include "vml/libvmaf.h"
#include "vml/libvmaf_cpu.h"
#include "vml/pair_pass.h"
#include "vml/pair_scorer.h"
#include "vml/pair_transport.h"
#include "vml/vmaf_cuda.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

bool both_copy_on_gpu(const GpuFrameStream& test, const GpuFrameStream& reference) {
    const auto copies = [](const GpuFrameStream& stream) {
        return stream.handover() && (stream.backend() == vvdec_decoder || stream.backend() == nvidia_decoder);
    };
    return copies(test) && copies(reference) &&
           (test.backend() == vvdec_decoder || reference.backend() == vvdec_decoder);
}

PairScores score_decoded_cuda(const PairRequest& request, const GpuPlan& plan) {
    const auto& [source_backend, test_backend] = request.decoders;
    if (!plan.beside.empty()) {
        throw std::invalid_argument("libvmaf's CUDA code is not given CPU metrics to score beside it");
    }
    // libvmaf's CUDA code takes NVIDIA's pictures on the GPU and uploads
    // the software decoder's.
    for (const std::string& library : {source_backend, test_backend}) {
        if (!libvmaf_cuda_takes(library)) {
            throw GpuDecodeUnavailableError("libvmaf's CUDA code takes NVIDIA's and the software decoder's");
        }
    }
    for (const std::string& library : {source_backend, test_backend}) {
        if (library.empty() || !decoder_available(library)) {
            throw GpuDecodeUnavailableError("no decoder library for NVIDIA's GPU");
        }
    }
    std::vector<DecodePlan> plans = pair_plans(request, true);
    require_frames_of_size(plans, request.size, request.bit_depth);
    // Declared before the decoders, so that they close first and their
    // threads stop before libvmaf closes; made after them. Both are the
    // Python app's order: NVIDIA's decoder sets the GPU's CUDA context, in
    // which libvmaf works too, to sleep while it waits rather than spin.
    std::optional<CudaScorer> scorer;
    // Four slots each, no vvdec-vulkan (libvmaf's CUDA code takes none of its pictures), no hand-over asked.
    const StreamChoice choice = plain_streams(plans, false, false);
    PairStreams streams(request, std::move(plans), choice);
    scorer.emplace(plan.width, plan.height, plan.bit_depth, plan.models, request.n_subsample,
                   gpu_decoder(source_backend).cuda_copies && gpu_decoder(test_backend).cuda_copies);
    // A decoded picture as the scorer takes it.
    const auto side = [](GpuFrameStream& stream, int slot) {
        CudaScorer::Decoded decoded;
        if (gpu_decoder(stream.backend()).cuda_copies) {  // copied on the GPU
            decoded.copy = [&stream, slot](std::uint64_t address, std::int64_t pitch) {
                stream.copy_luma(slot, address, pitch);
            };
        } else {  // into the upload's memory
            decoded.write = [&stream, slot](std::uint8_t* plane) { stream.download(slot, plane); };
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
        return (library == nvidia_decoder || library == amd_decoder) && can_hand_over(plan, library);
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
    const auto& [source_backend, test_backend] = request.decoders;
    const int n_subsample = request.n_subsample;
    // HDR VMAF beside reads whole frames (its colour conversion takes the chroma too).
    const bool hdr_beside = std::ranges::find(plan.beside, "vmaf_hdr") != plan.beside.end();
    // The 6:1:1 metrics beside read the chroma too: the decoders decode whole
    // frames, and the engine is given their luma.
    const bool chroma_beside = cpu_metrics_read_chroma(plan.beside);
    // The Vulkan engine's GPU's name; throws VmafVulkanError where Vulkan lists none such. Asked for once the
    // decoders have started: the GPU's Vulkan driver loads meanwhile (scoring_task), which took 194 ms (RTX 5090).
    const auto vulkan_gpu = [&plan] {
        const std::vector<VulkanDevice> found = vulkan_devices();
        const auto chosen = std::find_if(found.begin(), found.end(),
                                         [&](const VulkanDevice& device) { return device.index == plan.device; });
        if (chosen == found.end()) {
            throw VmafVulkanError("no GPU that Vulkan can calculate VMAF on");
        }
        return chosen->name;
    };
    for (const std::string& library : {source_backend, test_backend}) {
        if (library.empty() || !decoder_available(library)) {
            throw GpuDecodeUnavailableError("no decoder library for " + vulkan_gpu());
        }
    }
    std::vector<DecodePlan> plans = pair_plans(request, !hdr_beside && !chroma_beside);
    if (!hdr_beside) {
        require_frames_of_size(plans, request.size, request.bit_depth);
    }
    // How the pictures reach the engine (choose_streams, choose_transport: pair_transport.h)
    const StreamFacts asked{.engine = PairEngine::vulkan,
                            .beside = !plan.beside.empty(),
                            .hdr_beside = hdr_beside,
                            .may_hand_over_beside = pass_may_hand_over_beside(plan),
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
    static_cast<void>(vulkan_gpu());  // that Vulkan lists the engine's GPU, now its driver has had time to load
    TransportFacts opened = opened_pair(asked, stream_choice, test, reference, test_backend);
    // The metrics beside. Where the decoders and Vulkan share memory (below), HDR VMAF's GPU takes the pictures
    // from the decoders too, if it converts them (HdrScorer's `shared`); the pass's scorer then does as well.
    // After the streams, so that it goes before them: it gives back the memory NVIDIA's decoder page-locked for
    // it, and the decoders' memory it imported.
    // VMAF YUV's U and V are copied on the GPU from the decoders' memory too, where both copy their planes there
    // (NVIDIA's and AMD's, where they hand over): the CPU then downloads no chroma for them. Not
    // beside HDR VMAF, whose pairs may go through system memory (HostPairs); without it every pair goes to the metrics
    // beside through add_decoded.
    std::optional<ChromaFromDecoders> chroma_from_decoders;
    if (opened.may_share && !hdr_beside && test.copies_planes() && reference.copies_planes()) {
        chroma_from_decoders = ChromaFromDecoders{&test, plan.device};
    }
    std::optional<BesideScorer> beside;
    start_beside(beside, plan, n_subsample, opened.may_share ? &test : nullptr, chroma_from_decoders);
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
    if (!shared && hdr_beside && beside->takes_decoded()) {
        // HDR VMAF took the decoders' pictures, the pass's scorer could not: both read them in system memory.
        beside.reset();
        start_beside(beside, plan, n_subsample);
    }
    if (beside && beside->reads_whole_frames() &&
        std::any_of(streams.plans().begin(), streams.plans().end(),
                    [&](const DecodePlan& decoded) { return decoded.frame_bytes() != beside->frame_bytes(); })) {
        throw LibvmafError("the decoders' frames are not the size HDR VMAF's scorer takes");
    }
    // Last, so that it goes first: it unlocks memory with the streams.
    std::optional<HostPairs> pairs;
    if (transport == Transport::host_pairs) {
        pairs.emplace(reference, streams.reference_plan(), test, streams.test_plan());
    }
    streams.run([&](int test_slot, int reference_slot) {
        if (pairs) {
            // A frame that is not scored needs only the source's (motion), unless the CPU's metrics read it.
            pairs->score(reference_slot, test_slot, *scorer, beside ? &*beside : nullptr,
                         beside || scorer->scores_next());
            return;
        }
        if (beside && !shared) {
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
                GpuFrameStream& on_cpu = reference_on_cpu ? reference : test;
                const int cpu_slot = reference_on_cpu ? reference_slot : test_slot;
                scorer->add_shared_mixed(*mixed, [&](std::uint8_t* plane) { on_cpu.download(cpu_slot, plane); },
                                         reference_on_cpu ? luma_copy(*scorer, test, test_slot)
                                                          : luma_copy(*scorer, reference, reference_slot));
            } else if (shared) {
                scorer->add_shared(luma_copy(*scorer, reference, reference_slot),
                                   luma_copy(*scorer, test, test_slot));
            } else {
                scorer->add_decoded([&](std::uint8_t* plane) { reference.download(reference_slot, plane); },
                                    [&](std::uint8_t* plane) { test.download(test_slot, plane); });
            }
        };
        if (beside) {
            beside->add_decoded_alongside(reference, reference_slot, test, test_slot, add_to_scorer);
        } else {
            add_to_scorer();
        }
    });
    PairScores scores = scorer->finish();
    add_beside(scores, beside);
    return scores;
}

}  // namespace vml
