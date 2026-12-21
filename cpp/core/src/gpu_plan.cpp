#include "vml/gpu_plan.h"

#include <algorithm>
#include <string>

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

}  // namespace

std::vector<std::string> plan_keys(const GpuPlan& plan) {
    std::vector<std::string> keys;
    for (const auto& [key, model] : plan.models) {
        keys.push_back(key);
    }
    return keys;
}

nlohmann::json plan_json(const GpuPlan& plan) {
    nlohmann::json models = nlohmann::json::array();
    for (const auto& [key, version] : plan.models) {
        models.push_back({key, version});
    }
    const CambiInput& cambi = plan.cpu.cambi;
    nlohmann::json text{
        {"models", models},
        {"width", plan.width},
        {"height", plan.height},
        {"bit_depth", plan.bit_depth},
        {"device", plan.device},
        {"backend", plan.backend},
        {"beside", plan.beside},
        {"threads", plan.cpu.threads},
        {"frame_rate", plan.cpu.frame_rate},
        {"ssim_step", plan.cpu.ssim_step},
        {"cambi", {cambi.width, cambi.height, cambi.bit_depth, cambi.pq}},
        {"extra_gpu", gpu_json(plan.cpu.gpu)},
        {"kept_on_cpu", plan.cpu.kept_on_cpu},
        {"vmaf_model", plan.cpu.vmaf_model},
        {"vmaf_on_vulkan", plan.cpu.vmaf_on_vulkan},
        {"hdr_colours", {colour_json(plan.hdr.colours.source), colour_json(plan.hdr.colours.distorted)}},
        {"hdr_model_file", plan.hdr.model_file},
        {"hdr_threads", plan.hdr.threads},
        {"hdr_gpu", gpu_json(plan.hdr.gpu)},
    };
    // Only emit CPU-SpEED flags when set (e.g. on a Mac whose GPU failed the SpEED check).
    if (plan.speed_on_cpu) {
        text["speed_on_cpu"] = true;
    }
    if (plan.hdr.speed_on_cpu) {
        text["hdr_speed_on_cpu"] = true;
    }
    if (plan.vship) {
        text["vship"] = {{"keys", plan.vship->keys},
                         {"device", vship_device_json(plan.vship->device)},
                         {"cvvdp", plan.vship->cvvdp.parameters()}};
    }
    return text;
}

GpuPlan plan_from(const nlohmann::json& text) {
    GpuPlan plan;
    for (const nlohmann::json& model : text.at("models")) {
        plan.models.emplace_back(model.at(0).get<std::string>(), model.at(1).get<std::string>());
    }
    text.at("width").get_to(plan.width);
    text.at("height").get_to(plan.height);
    text.at("bit_depth").get_to(plan.bit_depth);
    text.at("device").get_to(plan.device);
    text.at("backend").get_to(plan.backend);
    text.at("beside").get_to(plan.beside);
    text.at("threads").get_to(plan.cpu.threads);
    text.at("frame_rate").get_to(plan.cpu.frame_rate);
    plan.cpu.ssim_step = text.value("ssim_step", 1);
    const nlohmann::json& cambi = text.at("cambi");
    plan.cpu.cambi = {cambi.at(0).get<int>(), cambi.at(1).get<int>(), cambi.at(2).get<int>(),
                      cambi.at(3).get<bool>()};
    plan.cpu.gpu = gpu_from(text.at("extra_gpu"));
    text.at("kept_on_cpu").get_to(plan.cpu.kept_on_cpu);
    text.at("vmaf_model").get_to(plan.cpu.vmaf_model);
    text.at("vmaf_on_vulkan").get_to(plan.cpu.vmaf_on_vulkan);
    const nlohmann::json& colours = text.at("hdr_colours");
    plan.hdr.colours = {colour_from(colours.at(0)), colour_from(colours.at(1))};
    text.at("hdr_model_file").get_to(plan.hdr.model_file);
    text.at("hdr_threads").get_to(plan.hdr.threads);
    plan.hdr.gpu = gpu_from(text.at("hdr_gpu"));
    plan.speed_on_cpu = text.value("speed_on_cpu", false);
    plan.hdr.speed_on_cpu = text.value("hdr_speed_on_cpu", false);
    if (const auto vship = text.find("vship"); vship != text.end()) {
        plan.vship = {vship->at("keys").get<std::vector<std::string>>(),
                      vship_device_from(vship->at("device")).value(),
                      CvvdpSettings::from_parameters(vship->at("cvvdp"))};
    }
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
