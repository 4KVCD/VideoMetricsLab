// Pass specification for non-FFmpeg scoring (built by plan_routing.cpp and
// serialized to the scoring process in gpu_pass.cpp).
#pragma once

#include <nlohmann/json.hpp>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cvvdp.h"
#include "vml/libvmaf_cpu.h"
#include "vml/vmaf_hdr.h"
#include "vml/vship.h"

namespace vml {

// Pairs of {metric_key, model_spec} (e.g., {"vmaf", "vmaf_v0.6.1"},
// {"vmaf_v1", "path=<file>"}).
using GpuModels = std::vector<std::pair<std::string, std::string>>;

// Primary scoring route for a GpuPlan: Vulkan or CUDA VMAF, in-app CPU
// libvmaf extractors (PSNR/SSIM/XPSNR), or in-app HDR VMAF.
enum class PlanRoute { vulkan, cuda, cpu, hdr };

// Serialized route name used in JSON, logs, and provenance ("libvmaf/cuda").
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

// Parses a PlanRoute name produced by plan_route_text(), or std::nullopt.
constexpr std::optional<PlanRoute> plan_route_named(std::string_view text) {
    for (const PlanRoute route : {PlanRoute::vulkan, PlanRoute::cuda, PlanRoute::cpu, PlanRoute::hdr}) {
        if (text == plan_route_text(route)) {
            return route;
        }
    }
    return std::nullopt;
}

// JSON serialization as route name strings (throws std::invalid_argument on unknown text).
inline void to_json(nlohmann::json& json, PlanRoute route) { json = plan_route_text(route); }
inline void from_json(const nlohmann::json& json, PlanRoute& route) {
    const std::string text = json.get<std::string>();
    const std::optional<PlanRoute> named = plan_route_named(text);
    if (!named) {
        throw std::invalid_argument("Not a GPU plan's route: '" + text + "'");
    }
    route = *named;
}

// Vship metrics piggybacking on a GPU VMAF or Vulkan engine pass (VshipBeside) using shared decoding.
struct VshipPart {
    std::vector<std::string> keys;
    VshipDevice device;
    CvvdpSettings cvvdp;  // CVVDP display model
};

// Structural metrics (3-SSIM, HDR PSNR/SSIM/MS-SSIM) piggybacking on a shared pass (StructuralBeside): those on the
// GPU, or those on the CPU.
struct StructuralPart {
    std::vector<std::string> keys;
    bool on_gpu = false;
};

// Complete configuration for an in-app / GPU scoring pass.
struct GpuPlan {
    // Primary models (for cpu: {key, key}; for hdr: {"vmaf_hdr", model_file}).
    GpuModels models;
    int width = 0;     // comparison frame dimensions and bit depth
    int height = 0;
    int bit_depth = 8;
    // VmafOptions::n_threads, for the scorers that choose their own number of CPU threads when it is 0 (VMAF v1's CPU
    // features, structural metrics). `cpu.threads` and `hdr.threads` are already chosen by the plan.
    int asked_threads = 0;
    // Vulkan device index (-1 = auto, used for VMAF v1 without Vulkan VMAF v0.6.1).
    int device = 0;
    PlanRoute backend = PlanRoute::vulkan;
    // Compute VMAF v1 SpEED on CPU while other VMAF v1 features run on GPU.
    bool speed_on_cpu = false;
    // Secondary metrics sharing this pass's decoded frames (PSNR/SSIM/XPSNR,
    // CAMBI/CIEDE2000/MS-SSIM, or "vmaf_hdr").
    std::vector<std::string> beside;
    CpuPart cpu;  // configuration for primary or `beside` CPU/libvmaf metrics
    HdrPart hdr;  // configuration for primary or `beside` HDR VMAF
    // Optional Vship metrics sharing a Vulkan VMAF or engine pass (failures isolated from primary).
    std::optional<VshipPart> vship;
    // Structural metrics (3-SSIM, HDR PU21) sharing decoded frames, if any (failures isolated from primary).
    std::vector<StructuralPart> structural;
    // Runtime callback reporting which CPU-route, HDR VMAF and structural metrics run on the GPU
    // (populated by the scoring process; not serialized in plan_json).
    GpuMetricsReport on_gpu_metrics;

    bool gpu_vmaf() const { return backend == PlanRoute::vulkan || backend == PlanRoute::cuda; }
    bool has_sides() const { return vship || !structural.empty(); }
    // Start each combination from the requested devices, even after an unsuccessful GPU retry.
    GpuPlan with_sides(bool keep_vship, bool keep_structural) const;
};

// Resolved once after standby refusals. All consumers of a running attempt
// see the same participants. Never store these derived keys in the wire plan.
struct PassRoster {
    explicit PassRoster(const GpuPlan& plan);
    std::vector<std::string> primary;
    std::vector<std::string> all;
};

// Returns the primary metric keys in `plan.models` (excluding `beside`).
std::vector<std::string> plan_keys(const GpuPlan& plan);
// Returns the keys of every part of `plan.structural`.
std::vector<std::string> structural_keys(const GpuPlan& plan);
// Tells plan.on_gpu_metrics, if set, which of the structural metrics sharing the pass are scored on the GPU.
void report_structural_places(const GpuPlan& plan);

// Serializes/deserializes GpuPlan for child-process IPC (throws nlohmann errors
// on missing required keys).
nlohmann::json plan_json(const GpuPlan& plan);
GpuPlan plan_from(const nlohmann::json& text);

// Classifies which scorer executes `plan` (shared by FFmpeg-pipe and in-app decode paths).
enum class PassKind { cpu, hdr, v1, cuda, vulkan };
PassKind pass_kind(const GpuPlan& plan);

// Returns true if an HDR VMAF pass can request GPU handover (only when no
// `beside` metrics require host frames; matters for AMD, as NVIDIA/vvdec always hand over).
inline bool pass_may_hand_over(const GpuPlan& plan) { return plan.beside.empty(); }

// Like pass_may_hand_over() for VMAF passes: also allows handover when all
// `beside` metrics consume GPU frames directly (VMAF YUV chroma, HDR VMAF).
bool pass_may_hand_over_beside(const GpuPlan& plan);

}  // namespace vml
