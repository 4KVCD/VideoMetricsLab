// What a run scores outside FFmpeg, and how: the plan of a pass, made by
// plan_routing.cpp and sent to the process that scores it (gpu_pass.cpp).
#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/libvmaf_cpu.h"
#include "vml/vmaf_hdr.h"

namespace vml {

// The models a run scores on the GPU: each metric's key ("vmaf",
// "vmaf_neg") with the libvmaf model it is scored with ("vmaf_v0.6.1"), and
// VMAF v1's ("vmaf_v1") with its model's "path=<file>".
using GpuModels = std::vector<std::pair<std::string, std::string>>;

// How a GpuPlan scores its frames: VMAF v0.6.1 and NEG with the Vulkan engine
// or libvmaf's CUDA code (VMAF v1 is Vulkan's on every GPU); PSNR, SSIM and
// XPSNR with libvmaf's CPU extractors (libvmaf_cpu.h), which take their
// frames the same way; or HDR VMAF (HdrScorer), whole frames.
enum class PlanRoute { vulkan, cuda, cpu, hdr };

// As the plan's JSON, the log and a score's implementation ("libvmaf/cuda")
// write it.
constexpr std::string_view plan_route_text(PlanRoute route) {
    switch (route) {
    case PlanRoute::cuda:
        return "cuda";
    case PlanRoute::cpu:
        return "cpu";
    case PlanRoute::hdr:
        return "hdr";
    case PlanRoute::vulkan:
        break;
    }
    return "vulkan";
}

// The route plan_route_text() writes as `text`; nothing for other text.
constexpr std::optional<PlanRoute> plan_route_named(std::string_view text) {
    for (const PlanRoute route : {PlanRoute::vulkan, PlanRoute::cuda, PlanRoute::cpu, PlanRoute::hdr}) {
        if (text == plan_route_text(route)) {
            return route;
        }
    }
    return std::nullopt;
}

// JSON holds a route as its words (plan_route_text); reading other text throws
// std::invalid_argument.
inline void to_json(nlohmann::json& json, PlanRoute route) { json = plan_route_text(route); }
inline void from_json(const nlohmann::json& json, PlanRoute& route) {
    const std::string text = json.get<std::string>();
    const std::optional<PlanRoute> named = plan_route_named(text);
    if (!named) {
        throw std::invalid_argument("Not a GPU plan's route: '" + text + "'");
    }
    route = *named;
}

// What a run scores outside FFmpeg, and how (the Python app's _GpuPlan):
// VMAF, NEG and VMAF v1 on the GPU, or PSNR, SSIM and XPSNR with libvmaf's
// CPU extractors, or HDR VMAF in the app (vmaf_hdr.h).
struct GpuPlan {
    // With PlanRoute::cpu: each metric's key with itself; with hdr:
    // "vmaf_hdr" with its model's file.
    GpuModels models;
    int width = 0;     // the size and depth frames are compared at
    int height = 0;
    int bit_depth = 8;
    // Vulkan's number for the GPU; -1 for the best one, for VMAF v1 where
    // the Vulkan engine does not score VMAF v0.6.1.
    int device = 0;
    PlanRoute backend = PlanRoute::vulkan;
    // With HDR VMAF (backend "hdr", or "vmaf_hdr" in `beside`): how the
    // videos' pictures are coded (hdr_colours), its model's file, and its
    // libvmaf threads.
    HdrColours hdr_colours;
    std::string hdr_model_file;
    int hdr_threads = 0;
    // The GPU its features go on (HdrScorer's `gpu`: Vulkan's number, -1 for
    // the best one), or nothing for libvmaf's on the CPU.
    std::optional<int> hdr_gpu;
    // What is scored beside the plan's own metrics from the frames decoded for
    // them (a run that decodes each video once for all): PSNR, SSIM and XPSNR
    // with libvmaf's CPU extractors, and "vmaf_hdr", HDR VMAF (HdrScorer).
    // `threads` and `frame_rate` are the CPU extractors'.
    std::vector<std::string> beside;
    int threads = 0;     // the CPU extractors' libvmaf threads
    int frame_rate = 0;  // XPSNR's, in whole frames per second
    CambiInput cambi;    // CAMBI's test video (libvmaf_cpu.h)
    // The GPU the CPU metrics' CIEDE2000, CAMBI and MS-SSIM go on (CpuScorer's `gpu`:
    // Vulkan's number, -1 for the one VMAF runs on) where the Vulkan engine
    // scores this PC's GPU VMAF, or nothing (cpu_plan); not those of them set to the CPU (`kept_on_cpu`:
    // kept_on_cpu_of).
    std::optional<int> extra_gpu;
    std::vector<std::string> kept_on_cpu;
    // With VMAF YUV's U and V among the CPU metrics: the run's VMAF model
    // (its model= value), and whether they go on extra_gpu too, where the
    // Vulkan engine scores this PC's GPU VMAF (not libvmaf's CUDA code).
    std::string vmaf_model;
    bool vmaf_on_vulkan = false;
    // Told, as each of the plan's CPU scorers starts (its own, the one beside),
    // which of its metrics the GPU calculates. Set by the process that scores
    // the plan, for its run line; not in the plan's JSON (plan_json).
    GpuMetricsReport on_gpu_metrics;
};

// The scorer of a plan's pass, the same whether FFmpeg decodes its videos (GpuAttempt) or the app does
// (score_decoded_cpu, score_decoded_hdr, score_decoded_v1, score_decoded_cuda, score_decoded): the CPU metrics,
// HDR VMAF, VMAF v1 (with either backend's VMAF), or VMAF with libvmaf's CUDA code or the Vulkan engine.
enum class PassKind { cpu, hdr, v1, cuda, vulkan };
PassKind pass_kind(const GpuPlan& plan);

// Whether a pass (HDR VMAF's own) may ask for its pictures to stay on the GPU. Not with CPU metrics
// beside it: they read the frames in system memory anyway, and AMD's decoder then
// gives AMF's own download rather than Windows' decoder's pictures, the ones
// those metrics read in their own run. NVIDIA's and vvdec-vulkan's streams hand
// over whatever they are asked (GpuFrameStream).
inline bool pass_may_hand_over(const GpuPlan& plan) { return plan.beside.empty(); }

// The same for the VMAF passes (score_decoded, score_decoded_v1), which may also hand over beside metrics that take
// the decoders' pictures on the GPU themselves: VMAF YUV's U and V (ChromaVmaf copies them from the decoders' memory,
// ChromaFromDecoders) and HDR VMAF (HdrScorer converts them there, `shared`). Where those cannot, they download
// them from the same decoders' pictures. Not beside any other metric (pass_may_hand_over). It matters for AMD's
// decoder only: NVIDIA's and vvdec-vulkan's always hand over, the others never.
bool pass_may_hand_over_beside(const GpuPlan& plan);

}  // namespace vml
