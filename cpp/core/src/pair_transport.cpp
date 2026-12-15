// The way a VMAF pass on the GPU gets its two videos' pictures to its scorers (pair_transport.h). The log lines
// name the pass: "VMAF with Vulkan" (the engine's memory) and "VMAF v1 with the GPU" (the scorers' memory).

#include "vml/pair_transport.h"

#include "vml/gpu_decoders.h"
#include "vml/gpu_vmaf.h"

namespace vml {

namespace {

using HostSide = VulkanScorer::HostSide;

// The mixed way for the side the CPU writes.
Transport mixed_with_cpu_writing(HostSide side) {
    return side == HostSide::reference ? Transport::mixed_reference_on_cpu : Transport::mixed_test_on_cpu;
}

// VMAF with Vulkan. Where wanted (Settings' VVC decoder): an 8- or 10-bit VVC video, unscaled and scored without
// film grain, decoded on the GPU by vvdec-vulkan (vvdec_use). Where the other video's decoder copies on the GPU too
// (vvdec-vulkan's or NVIDIA's) and no metric runs beside (they need both pictures in system memory anyway: the extra
// copies on the GPU made the six metrics of a 1080p pair about 30 % slower on an RTX 5090), both videos' pictures
// are copied into the engine's memory by the GPU (both_copy_on_gpu). Otherwise a test video's pictures handed over
// to the engine, the reference written into its slots by the CPU (mixed); else copied by the GPU into host memory,
// which the engine and the CPU's metrics read (a handed-over frame's planes may not be read, vvdec.h's hand-over).
// Without vvdec-vulkan, NVIDIA's or AMD's decoder for one video and the software decoder for the other go the mixed
// way too, with nothing beside (gpu_beside_cpu).
StreamChoice vulkan_streams(const StreamFacts& facts, const std::vector<DecodePlan>& plans,
                            const std::pair<std::string, std::string>& decoders) {
    const auto& [source_backend, test_backend] = decoders;
    StreamChoice choice;
    choice.vvdec = vvdec_use(facts.test_vvdec, facts.reference_vvdec, facts.beside);
    const VvdecUse& vvdec = choice.vvdec;
    const std::string test_library = vvdec.test ? std::string(vvdec_decoder) : test_backend;
    const std::string source_library = vvdec.reference ? std::string(vvdec_decoder) : source_backend;
    // AMD's decoder hands its pictures over on the GPU where neither video is scaled or widened for the other
    // (can_hand_over); NVIDIA's always does. Not beside vvdec-vulkan's pictures in host memory, where nothing hands
    // over, nor beside the CPU's metrics; beside VMAF YUV's U and V and HDR VMAF it does (pass_may_hand_over_beside).
    const bool hand_over = facts.may_hand_over_beside && (vvdec.mixed || !vvdec.any()) &&
                           can_hand_over(plans[0], test_library) && can_hand_over(plans[1], source_library);
    // A GPU decoder's video beside the software decoder's: it hands over alone (the other side's from the CPU)
    if (!vvdec.any() && !facts.beside) {
        choice.cpu_side = gpu_beside_cpu(plans[0], test_library, plans[1], source_library);
    }
    choice.test_hands_over = hand_over || choice.cpu_side == HostSide::reference;
    choice.reference_hands_over = hand_over || choice.cpu_side == HostSide::distorted;
    // vvdec-vulkan on the scorer's Vulkan device (plan.device), as its pictures go into the scorer's memory; the
    // other decoders on CUDA device 0. (Where this runs in the run's own process, vvdec-vulkan keeps the device it
    // first opened on: vvdecvk_frames sets it once a process.)
    choice.vvdec_device = facts.device;
    return choice;
}

// VMAF v1. When the engine reads pictures where the decoder left them (V1Scorer's pictures mode), they stay the
// decoder's until the GPU is done with them: two pairs being matched up, the frames in flight (3), and the previous
// source picture for motion. That takes six of a decoder's slots, and is faster (measured before v2.1, 4K HEVC: 98.2 ->
// 106.1 fps). It is used for two H.264 videos too. Windows' H.264 decoder gives layers of a texture array, which are
// copied into textures of their own anyway (native/mf_frames.cpp), so the speed is the same (1080p: 251.0 -> 251.3
// fps), but it uses less GPU memory, because the engine's buffers for the planes are not made (1080p: 342 -> 291 MB
// committed).
StreamChoice v1_streams(const StreamFacts& facts, const std::vector<DecodePlan>& plans,
                        const std::pair<std::string, std::string>& decoders) {
    const auto& [source_backend, test_backend] = decoders;
    const bool on_vulkan = facts.engine == PairEngine::v1_vulkan;
    StreamChoice choice;
    const bool hand_over = facts.may_hand_over_beside;
    choice.pool = hand_over && on_vulkan && facts.v1_model && source_backend == test_backend &&
                          facts.decoder_gives_textures(test_backend)
                      ? 6
                      : 4;
    // A VVC video decoded by vvdec-vulkan where wanted, on the scorers' GPU (else the one it picks), its pictures
    // copied into host memory (the scorers' GPU memory is not imported into it)
    choice.vvdec = {.test = facts.test_vvdec, .reference = facts.reference_vvdec, .mixed = false};
    choice.vvdec_device = on_vulkan ? facts.device : -1;
    choice.test_hands_over = hand_over;
    choice.reference_hands_over = hand_over;
    // NVIDIA's or AMD's decoder for one video (handing over) and the software decoder for the other, where Vulkan
    // scores and nothing runs beside (it would read both pictures in system memory)
    // (not FFmpeg's Vulkan decoder: it copies the luma alone)
    if (!choice.vvdec.any() && hand_over && on_vulkan && !facts.beside && test_backend != vulkan_decoder &&
        source_backend != vulkan_decoder) {
        choice.cpu_side = gpu_beside_cpu(plans[0], test_backend, plans[1], source_backend);
    }
    return choice;
}

// The mixed way's step for a GPU decoder's video beside the software decoder's (cpu_side).
TransportStep mixed_step(std::string_view pass, std::string_view memory, HostSide cpu_side,
                         const TransportFacts& opened) {
    const bool reference_on_cpu = cpu_side == HostSide::reference;
    const std::string video = reference_on_cpu ? "test video's" : "source's";
    const std::string& decoder = reference_on_cpu ? opened.test_decoder : opened.reference_decoder;
    const std::string start = std::string(pass) + ": the " + video + " pictures ";
    return {.transport = mixed_with_cpu_writing(cpu_side),
            .made = start + "copied on the GPU by its decoder (" + decoder + ") into the " + std::string(memory) +
                    ", the other video's written there by the CPU",
            .failed = start + "go through system memory ("};
}

TransportChoice vulkan_transport(const StreamFacts& facts, const StreamChoice& streams,
                                 const TransportFacts& opened) {
    const std::string pass = "VMAF with Vulkan";
    const VvdecUse& vvdec = streams.vvdec;
    TransportChoice choice;
    if (!facts.beside && opened.both_copy_on_gpu) {
        choice.tries.push_back(
            {.transport = Transport::both_copy,
             .made = pass + ": the two videos' pictures copied on the GPU by their decoders into the engine's memory",
             .failed = pass + ": the two videos' pictures are not both copied on the GPU ("});
    }
    if (vvdec.mixed) {
        // Else vvdec-vulkan's pictures through system memory (HostPairs)
        choice.tries.push_back({.transport = Transport::mixed_reference_on_cpu,
                                .made = pass + ": the test video decoded by vvdec-vulkan on the GPU and handed over "
                                               "there, the source's frames through system memory",
                                .failed = pass + ": vvdec-vulkan's pictures go through system memory ("});
    } else if (vvdec.any()) {
        choice.note = pass + ": vvdec-vulkan's pictures go through system memory (" +
                      (facts.beside ? "the metrics beside it read them"
                                    : "only a test video's are handed over to the engine") +
                      ")";
    } else if (streams.cpu_side) {
        // Fails (VmafVulkanError) where the decoder did not hand over after all, as its memory is not imported
        choice.tries.push_back(mixed_step(pass, "engine's memory", *streams.cpu_side, opened));
    } else if (opened.decoders_apart) {
        choice.note = pass + ": the frames go through system memory (the videos' decoders share no GPU memory)";
    } else if (opened.may_share && (!facts.beside || opened.beside_takes_decoded)) {
        choice.tries.push_back(
            {.transport = Transport::shared, .made = "", .failed = pass + ": the frames go through system memory ("});
    }
    // Without the CPU's metrics, where neither video's picture needs a copy on the CPU of its own to reach the
    // engine (the software decoder's read where it holds them, NVIDIA's downloaded by its GPU into page-locked
    // memory), the engine copies them on its copy threads (HostPairs). Pictures of other decoders are written
    // straight into the engine's memory instead. vvdec-vulkan's not handed over are always taken so, as its GPU
    // copies them only into its own buffer, and the CPU's metrics read them there too. So are all pictures beside
    // HDR VMAF where the decoders do not copy them on the GPU, as it reads whole frames; and beside Vship, which reads
    // them too: each frame is downloaded once for all, and never into a memory made for its luma alone, the engine's
    // or the CPU metrics'. But where the decoders' pictures are read as planes (as_planes_both), the CPU's metrics
    // take theirs and Vship its own.
    const bool planes = facts.hdr_beside || (opened.as_planes_both ? !facts.beside : facts.vship_beside);
    choice.fallback = vvdec.any() || planes ? Transport::host_pairs
                      : facts.beside        ? Transport::beside_writes
                                            : Transport::download;
    return choice;
}

// With vvdec-vulkan's for one video and its own or NVIDIA's for the other, each decoder imports the scorers' memory
// (both_copy_on_gpu), where Vulkan scores and calculates every VMAF v1 feature (V1Scorer), but only with nothing
// beside it, as for VMAF: the metrics beside (VMAF YUV's U and V, HDR VMAF, the CPU's) do not take vvdec-vulkan's
// pictures from the decoders, and read them in system memory only from buffers its stream pinned (HostPairs).
// Beside the CPU's metrics, the extra copies on the GPU also made the six metrics of a 1080p pair about 30 % slower
// on an RTX 5090. Otherwise the decoder's pictures stay on the GPU with NVIDIA's decoder, and with AMD's when it
// hands over to Vulkan (not to libvmaf's CUDA code), when the same decoder library decodes both videos: the
// scorers' memory is imported by the test video's, and the source's copies go into it.
TransportChoice v1_transport(const StreamFacts& facts, const StreamChoice& streams, const TransportFacts& opened) {
    const std::string pass = "VMAF v1 with the GPU";
    TransportChoice choice;
    if (streams.vvdec.any()) {
        if (!streams.test_hands_over || facts.beside) {
            choice.note = pass + ": vvdec-vulkan's pictures go through system memory (the metrics beside read them)";
        } else if (facts.engine == PairEngine::v1_vulkan && opened.both_copy_on_gpu) {
            choice.tries.push_back(
                {.transport = Transport::both_copy,
                 .made = pass + ": vvdec-vulkan's pictures and the other video's copied on the GPU into the scorers' "
                                "memory",
                 .failed = pass + ": vvdec-vulkan's pictures go through system memory ("});
        } else {
            choice.note = pass + ": vvdec-vulkan's pictures go through system memory";
        }
    } else if (streams.cpu_side) {
        // Fails where the decoder did not hand over after all, or the scorers take no planes the CPU writes
        choice.tries.push_back(mixed_step(pass, "scorers' memory", *streams.cpu_side, opened));
    } else if (opened.decoders_apart) {
        choice.note = pass + ": the frames go through system memory (the videos' decoders share no GPU memory)";
    } else if (opened.may_share && (!facts.beside || opened.beside_takes_decoded)) {
        choice.tries.push_back(
            {.transport = Transport::shared, .made = "", .failed = pass + ": the frames go through system memory ("});
    }
    choice.fallback = Transport::host_pairs;  // the software decoder's read where it holds them
    choice.pictures = streams.pool > 4 && opened.gives_textures_both;
    return choice;
}

}  // namespace

StreamChoice choose_streams(const StreamFacts& facts, const std::vector<DecodePlan>& plans,
                            const std::pair<std::string, std::string>& decoders) {
    return facts.engine == PairEngine::vulkan ? vulkan_streams(facts, plans, decoders)
                                              : v1_streams(facts, plans, decoders);
}

TransportFacts opened_pair(const StreamFacts& facts, const StreamChoice& streams, const GpuFrameStream& test,
                           const GpuFrameStream& reference, std::string_view test_backend) {
    // The pictures stay on the GPU where the decoders and the scorers share memory: one decoder library for both
    // videos, NVIDIA's or AMD's handing over (the scorers' memory is imported by the test video's decoder, and the
    // source's copies go into it). The v1 pass's libvmaf CUDA code takes them only from NVIDIA's.
    const bool shares = !streams.vvdec.any() && test.shares_gpu_memory_with(reference);
    const bool may_share = facts.engine == PairEngine::vulkan
                               ? shares
                               : shares && (gpu_decoder(test_backend).cuda_copies || facts.engine == PairEngine::v1_vulkan);
    const auto as_planes = [](const GpuFrameStream& stream) {
        return stream.gives_planes() || gpu_decoder(stream.backend()).cuda_copies;
    };
    return {.may_share = may_share,
            .beside_takes_decoded = false,
            .both_copy_on_gpu = both_copy_on_gpu(test, reference),
            .decoders_apart = test.handover() && reference.handover() && !test.shares_gpu_memory_with(reference),
            .as_planes_both = as_planes(reference) && as_planes(test),
            .gives_textures_both = test.gives_textures() && reference.gives_textures(),
            .test_decoder = test.backend(),
            .reference_decoder = reference.backend()};
}

bool stays_on_gpu(Transport transport) {
    switch (transport) {
    case Transport::both_copy:
    case Transport::mixed_reference_on_cpu:
    case Transport::mixed_test_on_cpu:
    case Transport::shared:
        return true;
    case Transport::host_pairs:
    case Transport::beside_writes:
    case Transport::download:
        return false;
    }
    return false;
}

std::optional<VulkanScorer::HostSide> cpu_written_side(Transport transport) {
    switch (transport) {
    case Transport::mixed_reference_on_cpu:
        return HostSide::reference;
    case Transport::mixed_test_on_cpu:
        return HostSide::distorted;
    default:
        return std::nullopt;
    }
}

TransportChoice choose_transport(const StreamFacts& facts, const StreamChoice& streams,
                                 const TransportFacts& opened) {
    return facts.engine == PairEngine::vulkan ? vulkan_transport(facts, streams, opened)
                                              : v1_transport(facts, streams, opened);
}

}  // namespace vml
