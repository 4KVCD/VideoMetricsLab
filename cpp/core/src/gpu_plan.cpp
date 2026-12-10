#include "vml/gpu_plan.h"

#include <algorithm>
#include <string>

namespace vml {

bool pass_may_hand_over_beside(const GpuPlan& plan) {
    const auto takes_decoded = [](const std::string& key) {
        return key == "vmaf_yuv_u" || key == "vmaf_yuv_v" || key == "vmaf_hdr";
    };
    return std::ranges::all_of(plan.beside, takes_decoded);
}

PassKind pass_kind(const GpuPlan& plan) {
    if (plan.backend == PlanRoute::cpu) {
        return PassKind::cpu;
    }
    if (plan.backend == PlanRoute::hdr) {
        return PassKind::hdr;
    }
    if (std::any_of(plan.models.begin(), plan.models.end(),
                    [](const auto& model) { return model.first == "vmaf_v1"; })) {
        return PassKind::v1;  // with the Vulkan engine's VMAF or libvmaf's CUDA code (MultiScorer)
    }
    return plan.backend == PlanRoute::cuda ? PassKind::cuda : PassKind::vulkan;
}

}  // namespace vml
