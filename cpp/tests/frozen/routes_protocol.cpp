#include "routes_protocol.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "vml/isolated.h"

namespace vml::routes {

namespace {

using Json = nlohmann::json;

// The CPU metrics the engine can take, and VMAF YUV's planes it scores with VMAF. Said here: asked of the app, a
// wrong answer of the app's would make the stand-in give a matching one.
constexpr std::array<std::string_view, 23> engine_metrics{
    "ciede2000", "cambi", "ms_ssim", "ms_ssim_yuv", "ms_ssim_yuv_y", "ms_ssim_yuv_u", "ms_ssim_yuv_v",
    "psnr", "ssim", "xpsnr", "psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v", "psnr_yuv_mse",
    "ssim_yuv", "ssim_yuv_y", "ssim_yuv_u", "ssim_yuv_v", "psnr_hvs", "psnr_hvs_y", "psnr_hvs_u", "psnr_hvs_v"};
constexpr std::array<std::string_view, 2> chroma_metrics{"vmaf_yuv_u", "vmaf_yuv_v"};

template <typename List>
bool holds(const List& list, std::string_view key) {
    return std::find(list.begin(), list.end(), key) != list.end();
}

bool on_gpu(std::string_view key, const Json& plan) {
    if (key == "vmaf_hdr") {
        return !plan.at("hdr_gpu").is_null();
    }
    if (holds(chroma_metrics, key)) {
        return plan.at("vmaf_on_vulkan").get<bool>();
    }
    return holds(engine_metrics, key) && !plan.at("extra_gpu").is_null() &&
           !holds(plan.at("kept_on_cpu").get<std::vector<std::string>>(), key);
}

void send_result(const Json& result) { send_isolated_message({{"result", result}}); }

}  // namespace

Work work_of(std::string_view task) {
    if (task == "gpu-run" || task == "cpu-metrics") {
        return Work::scores;
    }
    if (task == "vship-pass" || task == "cpu-perceptual") {
        return Work::perceptual;
    }
    return task == "grain-feed" ? Work::pictures : Work::check;
}

Json asked(std::string_view, const Json& request) {
    Json shown = request;
    // Match the older sparse IPC schema. Keep unknown fields and any
    // non-default values visible so changes still fail the route check.
    const auto omit = [](Json& object, const char* name, const Json& value) {
        const auto found = object.find(name);
        if (found != object.end() && *found == value) {
            object.erase(found);
        }
    };
    for (const char* side : {"source", "distorted", "video"}) {
        if (auto video = shown.find(side); video != shown.end()) {
            for (const char* name : {"bit_rate_estimated", "coded_at_another_size", "keeps_its_size",
                                     "monochrome_h264", "soft_pulldown", "vvc_palette"}) {
                omit(*video, name, false);
            }
            omit(*video, "rotation", 0);
            omit(*video, "content_light", Json::object());
            omit(*video, "mastering_display", Json::object());
        }
    }
    if (auto plan = shown.find("plan"); plan != shown.end()) {
        omit(*plan, "speed_on_cpu", false);
        omit(*plan, "hdr_speed_on_cpu", false);
        omit(*plan, "ssim_step", 1);
    }
    if (auto options = shown.find("options"); options != shown.end() && options->is_object()) {
        for (const char* name : {"compute_ms_ssim_yuv_u", "compute_ms_ssim_yuv_v", "compute_ms_ssim_yuv_y",
                                 "compute_psnr_hvs_u", "compute_psnr_hvs_v", "compute_psnr_hvs_y",
                                 "compute_psnr_yuv_u", "compute_psnr_yuv_v", "compute_psnr_yuv_y",
                                 "compute_ssim_yuv_u", "compute_ssim_yuv_v", "compute_ssim_yuv_y",
                                 "compute_vmaf_yuv_u", "compute_vmaf_yuv_v", "compute_vmaf_yuv_y"}) {
            omit(*options, name, false);
        }
        omit(*options, "ssim_step", 1);
        omit(*options, "source_lead_near", 0.0);
        omit(*options, "test_lead_near", 0.0);
        if (options->contains("source_lead_frames") && options->at("source_lead_frames") == 0 &&
            options->contains("test_lead_frames") && options->at("test_lead_frames") == 0) {
            options->erase("source_lead_frames");
            options->erase("test_lead_frames");
        }
        Json features = Json::array();
        if (const auto psnr = options->find("compute_psnr"); psnr != options->end()) {
            if (psnr->get<bool>()) {
                features.push_back("name=psnr");
            }
            options->erase(psnr);
        }
        if (const auto ssim = options->find("compute_ssim"); ssim != options->end()) {
            if (ssim->get<bool>()) {
                features.push_back("name=float_ssim");
            }
            options->erase(ssim);
        }
        (*options)["extra_features"] = std::move(features);
    }
    return shown;
}

bool answer_check(std::string_view task, const Json& request, Gpu gpu) {
    if (task == "vulkan-probe") {
        const bool found = gpu == Gpu::vulkan;
        send_result(
            {{"available", found}, {"device", found ? Json(0) : Json()}, {"text", "stand-in"}, {"failed", false}});
    } else if (task == "cuda-probe") {
        send_result({{"available", gpu == Gpu::cuda}, {"text", "stand-in"}});
    } else if (task == "vmaf-v1-probe") {
        send_result({{"available", gpu != Gpu::none}, {"text", "stand-in"}, {"failed", false}});
    } else if (task == "vship-probe") {
        Json device;
        if (gpu != Gpu::none) {
            device = {{"backend", "Vulkan"},  {"name", "stand-in"}, {"gpu_id", 0},
                      {"version", "0"},       {"vendor", "nvidia"}, {"build", request.at("vship_build")},
                      {"gpus", Json::array()}};
        }
        send_result({{"device", device}, {"reason", gpu == Gpu::none ? "no GPU" : ""}});
    } else {
        return false;
    }
    return true;
}

void answer_pass(const Json& request, const std::filesystem::path& folder, int frames) {
    const Json& plan = request.at("plan");
    std::vector<std::string> order;
    for (const Json& model : plan.at("models")) {
        order.push_back(model.at(0));
    }
    for (const Json& key : plan.at("beside")) {
        order.push_back(key);
    }
    std::vector<std::string> features_on_gpu;
    std::copy_if(order.begin(), order.end(), std::back_inserter(features_on_gpu),
                 [&plan](const std::string& key) { return on_gpu(key, plan); });
    // The frames' numbers, then each metric's scores in `order`.
    std::ofstream file(folder / "scores.bin", std::ios::binary);
    for (int frame = 0; frame < frames; ++frame) {
        file.write(reinterpret_cast<const char*>(&frame), sizeof(frame));
    }
    const std::vector<float> scores(static_cast<std::size_t>(frames) * order.size(), 50.0F);
    file.write(reinterpret_cast<const char*>(scores.data()),
               static_cast<std::streamsize>(scores.size() * sizeof(float)));
    file.close();
    if (!file) {
        throw std::runtime_error("the made-up scores could not be written");
    }
    send_result({{"frames", frames}, {"order", order}, {"features_on_gpu", features_on_gpu}, {"exact", Json::array()}});
}

void answer_pictures(int frames) {
    send_isolated_message({{"ready", true}});  // its pipe is there: no FFmpeg opens it here
    send_result({{"frames", frames}, {"reader_gone", false}, {"fed", Json::array()}});
}

void fail_pass() { send_isolated_message({{"error", "failed on purpose"}}); }

}  // namespace vml::routes
