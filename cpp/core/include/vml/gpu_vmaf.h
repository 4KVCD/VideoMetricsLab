// VMAF and VMAF NEG on the GPU: the passes whose videos the app decodes, and the
// frames' way to the scorer (the Vulkan engine, vmaf_vulkan.h, or libvmaf's CUDA
// code, vmaf_cuda.h), paired frame N with frame N. (VMAF v1 with them: vmaf_v1_pass.h;
// from one FFmpeg per video: gpu_attempt.h.)
#pragma once

#include <optional>
#include <string_view>

#include "vml/beside_scorer.h"
#include "vml/gpu_attempt.h"
#include "vml/gpu_plan.h"
#include "vml/gpu_vmaf_backend.h"
#include "vml/pair_scorer.h"
#include "vml/stream_reader.h"
#include "vml/vmaf_vulkan.h"

namespace vml {

struct DecodePlan;
struct PairRequest;  // pair_pass.h

// Whether both videos' decoders can copy their pictures on the GPU into a
// Vulkan scorer's memory that each imports (SharedSlots with the source's
// decoder too): vvdec-vulkan's and NVIDIA's, one for each video, at least one
// vvdec-vulkan's (two NVIDIA ones share one import). AMD's and Intel's
// decoders keep their own routes. Taken only where pass_may_hand_over.
bool both_copy_on_gpu(const GpuFrameStream& test, const GpuFrameStream& reference);
// Whether the two decoders' pictures may be copied on the GPU at the same time, from several threads: NVIDIA's alone
// is known to take that (native/nvdec_frames.cpp: an event for each copy under way).
bool copies_at_once(const GpuFrameStream& reference, const GpuFrameStream& test);

// For a pair of which a GPU decoder that can copy its pictures into the Vulkan engine's memory (NVIDIA's, or AMD's
// where it hands them over: can_hand_over) decodes one video and the software decoder the other: the side whose
// pictures come from the CPU, as the GPU decoder's can then be copied on the GPU into the engine's memory
// (add_shared_mixed) instead of going down to system memory and back up. Else none. Each video's plan with its
// decoder's name (gpu_decoders.h).
std::optional<VulkanScorer::HostSide> gpu_beside_cpu(const DecodePlan& test, std::string_view test_library,
                                                     const DecodePlan& source, std::string_view source_library);

// VMAF and NEG of a plan with the Vulkan backend (PassKind::vulkan), both
// videos of `request` decoded in this process (PairStreams) instead of by
// FFmpeg: the frames GpuAttempt's FFmpegs would give, cropped, scaled and
// widened by the decoders, and paired frame N with frame N, those the
// request's range decodes (score_frame_pairs). The request's decoders are
// the source's and the test video's (decoders_here); its FFmpeg copies their
// packets out of their containers. The pictures reach the Vulkan engine as
// choose_transport (pair_transport.h) decides: on the GPU where the decoders
// copy them into the memory the engine reads, otherwise written by the CPU
// into the memory the engine copies to the GPU. The metrics beside the GPU's
// (GpuPlan::beside) are scored from the same decoded pictures. A VVC video,
// either one, is decoded on the GPU by vvdec-vulkan where the request wants
// it and it can (vvdec_chosen, vvdec_use), its on_vvdec_opening called
// before it opens. Throws
// GpuDecodeUnavailableError before the first picture when the app cannot
// decode a video (backend() vvdec_decoder where vvdec-vulkan refused),
// GpuDecodeFailedError after it, LibvmafError (VmafVulkanError), and
// Cancelled.
PairScores score_decoded(const PairRequest& request, const GpuPlan& plan);

// VMAF and NEG of a plan with libvmaf's CUDA code (PassKind::cuda), both
// videos of `request` decoded in this process (PairStreams) as score_decoded
// decodes them, luma only, by NVIDIA's decoder or the software decoder alone
// (libvmaf's CUDA code takes no other's pictures, and no metrics beside):
// NVIDIA's pictures are copied on the GPU into libvmaf's, the software
// decoder's written into the memory they are uploaded from. Throws as
// score_decoded does (std::invalid_argument for a plan with metrics beside).
PairScores score_decoded_cuda(const PairRequest& request, const GpuPlan& plan);

}  // namespace vml
