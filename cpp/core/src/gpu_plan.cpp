#include "vml/gpu_plan.h"

#include "ipc_json.h"

#include <algorithm>
#include <string>

#include "vml/metrics.h"
#include "vml/append.h"
#include "vml/chroma_vmaf.h"

namespace vml {

namespace {

// Serializes VmafColor as [range, primaries, transfer, matrix] using libvmaf enum values.
nlohmann::json colour_json(const VmafColor& colour) {
    return {colour.range, colour.primaries, colour.trc, colour.matrix};
}

VmafColor colour_from(const nlohmann::json& text) {
    return {static_cast<VmafColorRange>(text.at(0).get<int>()),
            static_cast<VmafColorPrimaries>(text.at(1).get<int>()),
            static_cast<VmafColorTransferCharacteristic>(text.at(2).get<int>()),
            static_cast<VmafColorMatrixCoefficients>(text.at(3).get<int>())};
}

// Serializes an optional GPU device index (or JSON null).
nlohmann::json gpu_json(const std::optional<int>& gpu) {
    return gpu ? nlohmann::json(*gpu) : nlohmann::json(nullptr);
}

std::optional<int> gpu_from(const nlohmann::json& text) {
    return text.is_null() ? std::nullopt : std::optional(text.get<int>());
}

template <class Visit, class Plan>
void visit_plan(Visit& field, Plan& plan) {
    field("models", plan.models);
    field("width", plan.width);
    field("height", plan.height);
    field("bit_depth", plan.bit_depth);
    field("asked_threads", plan.asked_threads);
    field("device", plan.device);
    field("backend", plan.backend);
    field("beside", plan.beside);
    field("threads", plan.cpu.threads);
    field("frame_rate", plan.cpu.frame_rate);
    field("ssim_step", plan.cpu.ssim_step);
    field.custom(
        "cambi", plan.cpu.cambi,
        [](const CambiInput& c) { return nlohmann::json{c.width, c.height, c.bit_depth, c.pq}; },
        [](const nlohmann::json& j) {
            return CambiInput{j.at(0).get<int>(), j.at(1).get<int>(), j.at(2).get<int>(), j.at(3).get<bool>()};
        });
    field.custom("extra_gpu", plan.cpu.gpu, gpu_json, gpu_from);
    field("kept_on_cpu", plan.cpu.kept_on_cpu);
    field("vmaf_model", plan.cpu.vmaf_model);
    field("vmaf_on_vulkan", plan.cpu.vmaf_on_vulkan);
    field.custom(
        "hdr_colours", plan.hdr.colours,
        [](const HdrColours& c) { return nlohmann::json{colour_json(c.source), colour_json(c.distorted)}; },
        [](const nlohmann::json& j) { return HdrColours{colour_from(j.at(0)), colour_from(j.at(1))}; });
    field("hdr_model_file", plan.hdr.model_file);
    field("hdr_threads", plan.hdr.threads);
    field("hdr_asked_threads", plan.hdr.asked_threads);
    field.custom("hdr_gpu", plan.hdr.gpu, gpu_json, gpu_from);
    field("speed_on_cpu", plan.speed_on_cpu);
    field("hdr_speed_on_cpu", plan.hdr.speed_on_cpu);
    field.optional(
        "vship", plan.vship,
        [](const VshipPart& v) {
            return nlohmann::json{
                {"keys", v.keys}, {"device", vship_device_json(v.device)}, {"cvvdp", v.cvvdp.parameters()}};
        },
        [](const nlohmann::json& j) {
            return VshipPart{j.at("keys").get<std::vector<std::string>>(),
                             vship_device_from(j.at("device")).value(),
                             CvvdpSettings::from_parameters(j.at("cvvdp"))};
        });
    field.custom(
        "structural", plan.structural,
        [](const std::vector<StructuralPart>& parts) {
            nlohmann::json list = nlohmann::json::array();
            for (const StructuralPart& part : parts) {
                list.push_back({{"keys", part.keys}, {"on_gpu", part.on_gpu}});
            }
            return list;
        },
        [](const nlohmann::json& list) {
            std::vector<StructuralPart> parts;
            for (const nlohmann::json& part : list) {
                parts.push_back({part.at("keys").get<std::vector<std::string>>(), part.at("on_gpu").get<bool>()});
            }
            return parts;
        });
}

}  // namespace

std::vector<std::string> plan_keys(const GpuPlan& plan) {
    std::vector<std::string> keys;
    for (const auto& [key, model] : plan.models) {
        keys.push_back(key);
    }
    return keys;
}

std::vector<std::string> structural_keys(const GpuPlan& plan) {
    std::vector<std::string> keys;
    for (const StructuralPart& part : plan.structural) {
        append(keys, part.keys);
    }
    return keys;
}

void retain_sides(GpuPlan& plan, bool vship, bool structural) {
    if (!vship) plan.vship.reset();
    if (!structural) plan.structural.clear();
}

PassRoster::PassRoster(const GpuPlan& plan) : primary(plan_keys(plan)), all(primary) {
    if (plan.vship) sides = plan.vship->keys;
    append(sides, structural_keys(plan));
    for (const auto* group : {&plan.beside, &std::as_const(sides)}) {
        for (const auto& key : *group) {
            if (std::ranges::find(all, key) == all.end()) all.push_back(key);
        }
    }
    temporal = std::ranges::any_of(all, needs_every_frame);
}

nlohmann::json plan_json(const GpuPlan& plan) {
    ipc_json::Out out;
    visit_plan(out, plan);
    return std::move(out.text);
}

GpuPlan plan_from(const nlohmann::json& text) {
    GpuPlan plan;
    ipc_json::In in{text};
    visit_plan(in, plan);
    return plan;
}

bool pass_may_hand_over_beside(const GpuPlan& plan) {
    const auto takes_decoded = [](const std::string& key) {
        return is_chroma_vmaf(key) || key == "vmaf_hdr";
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
        return PassKind::v1;  // Pairs VMAF v1 with Vulkan or CUDA VMAF via MultiScorer.
    }
    return plan.backend == PlanRoute::cuda ? PassKind::cuda : PassKind::vulkan;
}

}  // namespace vml
