// In-app decoded GPU VMAF and VMAF NEG scoring passes (Vulkan and CUDA),
// pairing frame N with frame N. (See vmaf_v1_pass.h for VMAF v1 and
// gpu_attempt.h for FFmpeg-pipe decoding.)
#pragma once

#include <optional>
#include <string_view>
#include <utility>

#include "vml/beside_scorer.h"
#include "vml/gpu_attempt.h"
#include "vml/gpu_plan.h"
#include "vml/gpu_vmaf_backend.h"
#include "vml/pair_pass.h"
#include "vml/pair_scorer.h"
#include "vml/stream_reader.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

// Shared setup for Vulkan and VMAF v1. Declare the primary scorer after the pair so both
// scorers release imported decoder memory before the streams close.
struct GpuPair {
    const PairRequest& request;
    const GpuPlan& plan;
    PassRequirements requirements;
    StreamFacts asked;
    StreamChoice choice;
    PairStreams streams;
    std::optional<BesideScorer> beside;

    static GpuPair open(const PairRequest& request, const GpuPlan& plan, PairEngine engine);
    TransportFacts open_beside();
    std::pair<GpuFrameStream*, GpuFrameStream*> imports(Transport transport);
    void attach_sides(Transport transport, bool in_memory);
};

// Returns true if both decoders can independently GPU-copy into a Vulkan
// scorer's exported memory (NVIDIA + vvdec-vulkan or two vvdec-vulkan streams;
// two NVIDIA streams share one import instead). Used only when pass_may_hand_over().
bool both_copy_on_gpu(const GpuFrameStream& test, const GpuFrameStream& reference);
// Returns true if both decoders support concurrent multi-threaded GPU copies
// (currently only NVIDIA NVDEC, which allocates a per-copy event).
bool copies_at_once(const GpuFrameStream& reference, const GpuFrameStream& test);

// For a mixed GPU/CPU pair (one NVIDIA or handover-capable AMD decoder and one
// software decoder), returns which side is CPU-decoded so the GPU side can use
// add_shared_mixed() without round-tripping through host memory; else std::nullopt.
std::optional<VulkanScorer::HostSide> gpu_beside_cpu(const DecodePlan& test, std::string_view test_library,
                                                     const DecodePlan& source, std::string_view source_library);

// Runs a PassKind::vulkan VMAF/NEG pass with in-process decoding (PairStreams)
// plus any `plan.beside` metrics sharing the same decoded frames. Routes frames
// via choose_transport() (GPU handover or host upload) and uses vvdec-vulkan
// for VVC when requested and supported. Throws GpuDecodeUnavailableError,
// GpuDecodeFailedError, LibvmafError, or Cancelled.
PairScores score_decoded(const PairRequest& request, const GpuPlan& plan);

// Runs a PassKind::cuda VMAF/NEG pass with in-process luma-only decoding
// (NVIDIA GPU copy or software upload; no `beside` metrics supported). Throws
// as score_decoded() does, or std::invalid_argument if `plan.beside` is non-empty.
PairScores score_decoded_cuda(const PairRequest& request, const GpuPlan& plan);

}  // namespace vml
