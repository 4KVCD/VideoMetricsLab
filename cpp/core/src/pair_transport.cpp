// Frame transport selection for GPU VMAF passes (pair_transport.h). Log messages
// distinguish "VMAF with Vulkan" (engine memory) from "VMAF v1 with the GPU" (scorer memory).

#include "vml/pair_transport.h"

#include <algorithm>

#include "vml/gpu_decoders.h"
#include "vml/gpu_vmaf.h"
#include "vml/libvmaf_cpu.h"

namespace vml {

namespace {

using HostSide = VulkanScorer::HostSide;

// Maps the CPU-written side to the corresponding mixed GPU/CPU transport.
Transport mixed_with_cpu_writing(HostSide side) {
    return side == HostSide::reference ? Transport::mixed_reference_on_cpu : Transport::mixed_test_on_cpu;
}

// Chooses decoder and handover settings for the Vulkan VMAF pass:
// - Uses vvdec-vulkan for unscaled 8/10-bit VVC without film grain when enabled.
// - If both decoders copy on the GPU and no side metrics run, copies both into engine
//   memory on the GPU (extra GPU copies slowed 6-metric 1080p runs by ~30% on RTX 5090
//   because side metrics need system-memory frames anyway).
// - Otherwise uses mixed transport (test handed over on GPU, reference via CPU) or host
//   memory copies so CPU metrics can read the planes.
// - Without vvdec-vulkan, pairs one NVIDIA/AMD GPU decoder with one software decoder in
//   mixed mode when no side metrics are active.
StreamChoice vulkan_streams(const StreamFacts& facts, const std::vector<DecodePlan>& plans,
                            const std::pair<std::string, std::string>& decoders) {
    const auto& [source_backend, test_backend] = decoders;
    StreamChoice choice;
    choice.vvdec = vvdec_use(facts.test_vvdec, facts.reference_vvdec, facts.beside || facts.host_vvdec);
    const VvdecUse& vvdec = choice.vvdec;
    const std::string test_library = vvdec.test ? std::string(vvdec_decoder) : test_backend;
    const std::string source_library = vvdec.reference ? std::string(vvdec_decoder) : source_backend;
    // Hand over on the GPU when supported by both decoders and compatible with side metrics
    // (allowed beside VMAF YUV U/V and HDR VMAF, but not beside CPU metrics or host-copied vvdec-vulkan).
    const bool hand_over = facts.may_hand_over_beside && (facts.external_vvdec || vvdec.mixed || !vvdec.any()) &&
                           can_hand_over(plans[0], test_library) && can_hand_over(plans[1], source_library);
    // One GPU decoder + one software decoder with no side metrics: GPU side hands over, CPU writes the other.
    if (!vvdec.any() && !facts.beside) {
        choice.cpu_side = gpu_beside_cpu(plans[0], test_library, plans[1], source_library);
    }
    choice.test_hands_over = hand_over || choice.cpu_side == HostSide::reference ||
                             (facts.external_vvdec && vvdec.mixed);
    choice.reference_hands_over = hand_over || choice.cpu_side == HostSide::distorted;
    // Match vvdec-vulkan to the scorer's Vulkan device so frames can land in scorer memory
    // (in an isolated child process, vvdecvk_frames pins the device on first open).
    choice.vvdec_device = facts.device;
    return choice;
}

// Chooses decoder and pool settings for VMAF v1 on the GPU. Direct texture mode
// (V1Scorer) needs 6 decoder slots (2 matching pairs, 3 in flight, 1 previous source
// frame for motion) and avoids engine plane buffers (~8% faster on 4K HEVC and saves
// ~51 MB VRAM at 1080p on H.264).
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
    // Use vvdec-vulkan on the scorer's Vulkan device when requested; frames copy to host memory
    // unless both_copy_on_gpu succeeds in v1_transport().
    choice.vvdec = {.test = facts.test_vvdec, .reference = facts.reference_vvdec, .mixed = false};
    choice.vvdec_device = on_vulkan ? facts.device : -1;
    choice.test_hands_over = choice.reference_hands_over = hand_over && !(facts.host_vvdec && choice.vvdec.any());
    // Mixed GPU + software decode on Vulkan when no side metrics need host frames
    // (excluded for FFmpeg's Vulkan decoder, which only copies luma).
    if (!choice.vvdec.any() && hand_over && on_vulkan && !facts.beside && test_backend != vulkan_decoder &&
        source_backend != vulkan_decoder) {
        choice.cpu_side = gpu_beside_cpu(plans[0], test_backend, plans[1], source_backend);
    }
    return choice;
}

// Builds the mixed-transport attempt step for one GPU decoder paired with one software decoder.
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

// Adds what a pass without vvdec-vulkan tries: one video handed over beside one that the CPU writes, or both from one
// decoder library that shares its GPU memory. `memory` names the scorers' side of it in the log.
void add_steps_without_vvdec(TransportChoice& choice, const std::string& pass, std::string_view memory,
                             const StreamFacts& facts, const StreamChoice& streams, const TransportFacts& opened) {
    if (streams.cpu_side) {
        // Fails if the decoder did not hand over its GPU memory or the scorers take no planes the CPU writes.
        choice.tries.push_back(mixed_step(pass, memory, *streams.cpu_side, opened));
    } else if (opened.decoders_apart) {
        choice.note = pass + ": the frames go through system memory (the videos' decoders share no GPU memory)";
    } else if (opened.may_share && (!facts.beside || opened.beside_takes_decoded)) {
        choice.tries.push_back(
            {.transport = Transport::shared, .made = "", .failed = pass + ": the frames go through system memory ("});
    }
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
        // Fallback if handover fails: vvdec-vulkan frames go through system memory (HostPairs).
        choice.tries.push_back({.transport = Transport::mixed_reference_on_cpu,
                                .made = pass + ": the test video decoded by vvdec-vulkan on the GPU and handed over "
                                               "there, the source's frames through system memory",
                                .failed = pass + ": vvdec-vulkan's pictures go through system memory ("});
    } else if (vvdec.any() && facts.host_vvdec) {
        choice.note = pass + ": vvdec-vulkan returns pictures in system memory";
    } else if (vvdec.any()) {
        choice.note = pass + ": vvdec-vulkan's pictures go through system memory (" +
                      (facts.beside ? "the metrics beside it read them"
                                    : "only a test video's are handed over to the engine") +
                      ")";
    } else {
        add_steps_without_vvdec(choice, pass, "engine's memory", facts, streams, opened);
    }
    // Select the host-memory fallback transport:
    // - host_pairs: engine copy threads read from pinned/software buffers (always used for
    //   vvdec-vulkan, HDR VMAF, and full-frame Vship downloads so each frame downloads once).
    // - beside_writes: side metrics write frames directly into engine memory.
    // - download: decoder downloads straight into engine memory.
    // Pictures raised to 12 bits are read back once downloaded, so they stay out of the engine's memory until then.
    const bool raised_alone = facts.raises_to_12 && !facts.beside;
    const bool planes = facts.hdr_beside || raised_alone || (opened.as_planes_both ? !facts.beside : facts.vship_beside);
    choice.fallback = vvdec.any() || planes ? Transport::host_pairs
                      : facts.beside        ? Transport::beside_writes
                                            : Transport::download;
    return choice;
}

// Selects transport attempts for VMAF v1 on the GPU:
// - With vvdec-vulkan and no side metrics on Vulkan, tries both_copy into scorer memory;
//   otherwise vvdec-vulkan goes through pinned host buffers (side metrics need host frames
//   anyway, and extra GPU copies slowed 6-metric 1080p runs by ~30% on RTX 5090).
// - Without vvdec-vulkan, tries mixed mode or shared GPU memory (CUDA only accepts NVIDIA;
//   Vulkan accepts NVIDIA or AMD when both videos use the same decoder library).
TransportChoice v1_transport(const StreamFacts& facts, const StreamChoice& streams, const TransportFacts& opened) {
    const std::string pass = "VMAF v1 with the GPU";
    TransportChoice choice;
    if (streams.vvdec.any()) {
        if (facts.host_vvdec) {
            choice.note = pass + ": vvdec-vulkan returns pictures in system memory";
        } else if (!streams.test_hands_over || facts.beside) {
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
    } else {
        add_steps_without_vvdec(choice, pass, "scorers' memory", facts, streams, opened);
    }
    choice.fallback = Transport::host_pairs;  // read directly from software/pinned host buffers
    choice.pictures = streams.pool > 4 && opened.gives_textures_both;
    return choice;
}

}  // namespace

PassRequirements pass_requirements(const GpuPlan& plan, const PassRoster& roster, bool has_vship,
                                   bool has_structural,
                                   bool structural_luma_only) {
    const PassKind kind = pass_kind(plan);
    const bool has_hdr_beside = std::ranges::find(plan.beside, "vmaf_hdr") != plan.beside.end();
    const bool structural_chroma = has_structural && !structural_luma_only;
    bool needs_420_chroma = false;
    switch (kind) {
    case PassKind::v1:
    case PassKind::hdr:
        needs_420_chroma = true;
        break;
    case PassKind::cpu:
        needs_420_chroma = cpu_metrics_read_chroma(roster.primary) || structural_chroma;
        break;
    case PassKind::vulkan:
    case PassKind::cuda:
        needs_420_chroma = has_hdr_beside || cpu_metrics_read_chroma(plan.beside) || structural_chroma;
        break;
    }
    return {.needs_420_chroma = needs_420_chroma,
            .has_beside = !plan.beside.empty(),
            .has_hdr_beside = has_hdr_beside,
            .has_vship = has_vship,
            .has_structural = has_structural,
            .has_attached_side = has_vship || has_structural,
            .may_hand_over = kind == PassKind::hdr ? pass_may_hand_over(plan) : pass_may_hand_over_beside(plan)};
}

StreamFacts stream_facts_for(PairEngine engine, const GpuPlan& plan, const PassRequirements& requirements,
                             const std::vector<DecodePlan>& plans, bool want_vvdec,
                             bool (*decoder_gives_textures)(std::string_view)) {
    const bool v1_model = engine != PairEngine::vulkan &&
                          std::ranges::any_of(plan.models, [](const auto& model) { return model.first == "vmaf_v1"; });
    return {.engine = engine,
            .beside = requirements.has_beside,
            .hdr_beside = engine == PairEngine::vulkan && requirements.has_hdr_beside,
            .raises_to_12 = std::ranges::any_of(plans, &DecodePlan::raised_to_12),
            .may_hand_over_beside = requirements.may_hand_over,
            .vship_beside = engine == PairEngine::vulkan && requirements.has_attached_side,
            .host_vvdec = vvdec_host_pictures && (requirements.has_beside || !requirements.may_hand_over ||
                                                  engine == PairEngine::v1_cuda),
            .external_vvdec = vvdec_host_pictures && !requirements.has_beside && requirements.may_hand_over &&
                              engine != PairEngine::v1_cuda,
            .test_vvdec = vvdec_chosen(plans[0], want_vvdec),
            .reference_vvdec = vvdec_chosen(plans[1], want_vvdec),
            .v1_model = v1_model,
            .device = plan.device,
            .decoder_gives_textures = decoder_gives_textures};
}

StreamChoice choose_streams(const StreamFacts& facts, const std::vector<DecodePlan>& plans,
                            const std::pair<std::string, std::string>& decoders) {
    return facts.engine == PairEngine::vulkan ? vulkan_streams(facts, plans, decoders)
                                              : v1_streams(facts, plans, decoders);
}

TransportFacts opened_pair(const StreamFacts& facts, const StreamChoice& streams, const GpuFrameStream& test,
                           const GpuFrameStream& reference, std::string_view test_backend) {
    // Shared GPU memory works when both streams use the same compatible decoder library
    // (libvmaf CUDA only accepts NVIDIA; Vulkan accepts NVIDIA or AMD handover).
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
