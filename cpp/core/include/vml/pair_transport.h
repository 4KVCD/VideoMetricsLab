// Pure decision logic for GPU VMAF pass decoder configuration (`choose_streams`)
// and frame-transport fallback ordering (`choose_transport`), kept side-effect-free
// so every GPU vendor's path is unit-testable on any machine (pair_transport_test).
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/gpu_frames.h"
#include "vml/gpu_plan.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

// Aggregated frame-layout and transport requirements derived once from a pass's
// GpuPlan and attached side scorers, so pair_plans() and choose_transport() never
// disagree on luma-only vs full YUV420 frames.
struct PassRequirements {
    bool needs_420_chroma = false;  // Decode 4:2:0 chroma (excludes Vship-only, which uses keeps_own_chroma)
    bool has_beside = false;        // GpuPlan::beside non-empty
    bool has_hdr_beside = false;    // "vmaf_hdr" in GpuPlan::beside
    bool has_vship = false;         // VshipBeside attached
    bool has_structural = false;    // StructuralBeside attached
    bool has_attached_side = false; // Any attached SideScorer (Vship, structural, ...)
    bool may_hand_over = false;     // Pass permits GPU frame handover to beside metrics
};

// Computes PassRequirements for `plan` plus attached side-scorer flags.
PassRequirements pass_requirements(const GpuPlan& plan, const PassRoster& roster, bool has_vship,
                                   bool has_structural,
                                   bool structural_luma_only);

// Primary GPU VMAF scorer family for a pass.
enum class PairEngine {
    vulkan,     // Vulkan VMAF/NEG (score_decoded)
    v1_vulkan,  // VMAF v1 + Vulkan VMAF (score_decoded_v1)
    v1_cuda,    // VMAF v1 + CUDA VMAF
};

// Pre-open facts used to configure decoder pool size and handover requests.
struct StreamFacts {
    PairEngine engine = PairEngine::vulkan;
    bool beside = false;                // GpuPlan::beside non-empty
    bool hdr_beside = false;            // HDR VMAF included in `beside`
    bool raises_to_12 = false;          // DecodePlan::raised_to_12 of either video
    bool may_hand_over_beside = false;  // pass_may_hand_over_beside()
    bool vship_beside = false;          // VshipBeside sharing this pass
    bool host_vvdec = false;           // Request ordinary decoded planes
    bool external_vvdec = false;       // Request external buffers from a dual-mode decoder
    bool test_vvdec = false;            // vvdec_chosen() for test video
    bool reference_vvdec = false;       // vvdec_chosen() for reference video
    bool v1_model = false;              // VMAF v1 model enabled
    int device = 0;                     // target Vulkan device index
    // Injectable predicate for hands_over_textures() (queried only when v1 would take 6 slots).
    bool (*decoder_gives_textures)(std::string_view backend) = hands_over_textures;
};

// Decoder opening parameters selected by choose_streams().
struct StreamChoice {
    int pool = 4;                  // frame slots per decoder
    VvdecUse vvdec;                // vvdec-vulkan assignment
    int vvdec_device = 0;          // Vulkan device for vvdec-vulkan (-1 = auto)
    bool test_hands_over = false;  // request GPU handover on test decoder
    bool reference_hands_over = false;
    // CPU-decoded side when pairing one GPU handover decoder with software decode.
    std::optional<VulkanScorer::HostSide> cpu_side;
};

// Selects StreamChoice from `facts`, `{test, source}` plans, and `{source, test}` decoders.
StreamChoice choose_streams(const StreamFacts& facts, const std::vector<DecodePlan>& plans,
                            const std::pair<std::string, std::string>& decoders);

// Builds StreamFacts for a Vulkan or VMAF v1 pass from its PassRequirements and DecodePlans.
StreamFacts stream_facts_for(PairEngine engine, const GpuPlan& plan, const PassRequirements& requirements,
                             const std::vector<DecodePlan>& plans, bool want_vvdec,
                             bool (*decoder_gives_textures)(std::string_view) = hands_over_textures);

// Frame transport path from decoders to scorers.
enum class Transport {
    both_copy,               // each decoder GPU-copies into its own imported scorer memory
    mixed_reference_on_cpu,  // test on GPU handover, reference uploaded by CPU
    mixed_test_on_cpu,       // reference on GPU handover, test uploaded by CPU
    shared,                  // shared GPU import owned by test decoder, copied by both
    host_pairs,              // both videos via host memory (HostPairs)
    beside_writes,           // beside scorer downloads both; Vulkan engine reads its luma
    download,                // direct decoder download into Vulkan engine staging memory
};

// Returns true if `transport` keeps at least one stream on the GPU, and
// identifies the CPU-uploaded side for mixed transports.
bool stays_on_gpu(Transport transport);
std::optional<VulkanScorer::HostSide> cpu_written_side(Transport transport);

// Post-open capabilities gathered from the opened decoders and beside scorer.
struct TransportFacts {
    bool may_share = false;             // decoders and scorers are eligible to share memory
    bool beside_takes_decoded = false;  // BesideScorer::takes_decoded()
    bool both_copy_on_gpu = false;      // both_copy_on_gpu()
    bool decoders_apart = false;        // both hand over, but on separate libraries (e.g., MF + AMF)
    bool as_planes_both = false;        // both decoders lend host planes in place
    bool gives_textures_both = false;   // both decoders expose D3D11 shared textures
    std::string test_decoder{};         // opened test backend name
    std::string reference_decoder{};    // opened reference backend name
};

// Extracts TransportFacts from opened streams (caller fills beside_takes_decoded afterward).
TransportFacts opened_pair(const StreamFacts& facts, const StreamChoice& streams, const GpuFrameStream& test,
                           const GpuFrameStream& reference, std::string_view test_backend);

// One candidate transport attempt with its success/failure log prefixes.
struct TransportStep {
    Transport transport = Transport::host_pairs;
    std::string made;
    std::string failed;
};

// Ordered transport fallback plan: tries each entry in `tries`, then falls back
// to `fallback` (logging `note` if non-empty). `pictures` enables V1Scorer's
// direct D3D11 texture mode.
struct TransportChoice {
    std::vector<TransportStep> tries;
    std::string note;
    Transport fallback = Transport::host_pairs;
    bool pictures = false;
};

TransportChoice choose_transport(const StreamFacts& facts, const StreamChoice& streams,
                                 const TransportFacts& opened);

// Executes `make(transport)` across `choice.tries` until one succeeds (catching
// `Error` and logging failures), falling back to `choice.fallback`.
template <class Error, class Make, class Log>
Transport make_scorers(const TransportChoice& choice, const Make& make, const Log& log) {
    for (const TransportStep& step : choice.tries) {
        try {
            make(step.transport);
        } catch (const Error& error) {
            log(step.failed + error.what() + ")");
            continue;
        }
        if (!step.made.empty()) {
            log(step.made);
        }
        return step.transport;
    }
    if (!choice.note.empty()) {
        log(choice.note);
    }
    make(choice.fallback);
    return choice.fallback;
}

}  // namespace vml
