// How a VMAF pass on the GPU that decodes its two videos in the app (score_decoded: VMAF with Vulkan;
// score_decoded_v1: VMAF v1 with Vulkan's or CUDA's VMAF) gets their pictures to its scorers: what it asks of the
// two decoders before it opens them (choose_streams), and, once they and the metrics beside are open, the ways it
// tries to make its scorer, in order, with the log line of each (choose_transport). Both decide from facts alone,
// so that every maker's branch, AMD's and Apple's too, is checked on any PC (pair_transport_test).
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/gpu_frames.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

// The pass and the scorers it makes.
enum class PairEngine {
    vulkan,     // VMAF with Vulkan (score_decoded)
    v1_vulkan,  // VMAF v1, its VMAF with Vulkan (score_decoded_v1)
    v1_cuda,    // VMAF v1, its VMAF with libvmaf's CUDA code
};

// What the pass knows before it opens the decoders.
struct StreamFacts {
    PairEngine engine = PairEngine::vulkan;
    bool beside = false;                // metrics beside the pass (GpuPlan::beside)
    bool hdr_beside = false;            // HDR VMAF among them
    bool may_hand_over_beside = false;  // pass_may_hand_over_beside
    bool vship_beside = false;          // SSIMULACRA2 by Vship too (PairRequest::vship), which reads whole frames
    bool test_vvdec = false;            // vvdec_chosen for each video
    bool reference_vvdec = false;
    bool v1_model = false;  // VMAF v1's model is scored (the v1 pass scores VMAF alone without it)
    int device = 0;         // the plan's Vulkan device
    // Whether the test video's decoder gives its pictures as textures (hands_over_textures, which loads Windows'
    // decoder): asked only where the v1 pass would take six slots for it.
    bool (*decoder_gives_textures)(std::string_view backend) = hands_over_textures;
};

// What the pass asks of each decoder.
struct StreamChoice {
    int pool = 4;  // the slots of each decoder
    VvdecUse vvdec;  // the videos vvdec-vulkan decodes (the v1 pass never hands them over `mixed`)
    int vvdec_device = 0;  // the Vulkan device vvdec-vulkan decodes on (-1: the one it picks)
    bool test_hands_over = false;  // each decoder asked to hand its pictures over on the GPU
    bool reference_hands_over = false;
    // A GPU decoder's video beside the software decoder's: the side whose pictures the CPU writes (gpu_beside_cpu),
    // where the pass would take them so.
    std::optional<VulkanScorer::HostSide> cpu_side;
};

// The decoders' plans (the test video's first) and their libraries (the source's first), as the pass opens them.
StreamChoice choose_streams(const StreamFacts& facts, const std::vector<DecodePlan>& plans,
                            const std::pair<std::string, std::string>& decoders);

// The way a pass's pictures reach its scorers.
enum class Transport {
    both_copy,               // each decoder copies its pictures on the GPU into the scorers' memory it imported
    mixed_reference_on_cpu,  // the test video's handed over on the GPU, the reference's written there by the CPU
    mixed_test_on_cpu,       // the reference's handed over on the GPU, the test video's written there by the CPU
    shared,                  // the scorers' memory imported by the test video's decoder, the reference's copied in
    host_pairs,              // both videos' pictures through system memory, pair by pair (HostPairs)
    beside_writes,           // the metrics beside download both; the engine reads their luma (VMAF with Vulkan)
    download,                // each picture downloaded into the engine's memory (VMAF with Vulkan)
};

// Whether the pictures stay on the GPU, and where they are mixed, the side the CPU writes.
bool stays_on_gpu(Transport transport);
std::optional<VulkanScorer::HostSide> cpu_written_side(Transport transport);

// What the pass knows once its decoders, and the metrics beside, are open.
struct TransportFacts {
    bool may_share = false;             // the decoders and the scorers may share memory (the pass's may_share)
    bool beside_takes_decoded = false;  // BesideScorer::takes_decoded
    bool both_copy_on_gpu = false;      // both_copy_on_gpu
    bool decoders_apart = false;        // both hand over, but share no GPU memory (Windows' decoder and AMF's)
    bool as_planes_both = false;        // each decoder's pictures read as planes where they are (VMAF with Vulkan)
    bool gives_textures_both = false;   // each decoder gives its pictures as textures (GpuFrameStream::gives_textures)
    std::string test_decoder;           // the decoders that opened (GpuFrameStream::backend)
    std::string reference_decoder;
};

// The facts of the pass's open decoders, from what it asked of them and the test video's decoder library as asked
// (`test_backend`); all but beside_takes_decoded, known once the metrics beside are made (with may_share).
TransportFacts opened_pair(const StreamFacts& facts, const StreamChoice& streams, const GpuFrameStream& test,
                           const GpuFrameStream& reference, std::string_view test_backend);

// One way to make the scorers: logged with `made` once made ("" nothing), or with `failed`, the error and ")"
// where making it fails.
struct TransportStep {
    Transport transport = Transport::host_pairs;
    std::string made;
    std::string failed;
};

// The ways tried in order until one is made; where none is, `note` is logged ("" nothing) and the scorers made
// the `fallback` way, whose failure fails the pass. `pictures`: the v1 pass's shared scorers read the pictures
// where the decoders leave them, as textures (V1Scorer's pictures mode, in the six slots choose_streams took).
struct TransportChoice {
    std::vector<TransportStep> tries;
    std::string note;
    Transport fallback = Transport::host_pairs;
    bool pictures = false;
};

TransportChoice choose_transport(const StreamFacts& facts, const StreamChoice& streams,
                                 const TransportFacts& opened);

// Makes the scorers the first way of `choice` that `make` makes without an Error, writing each step's line with
// `log`, else the fallback way; returns the way taken. `make` leaves no scorer behind where it throws.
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
