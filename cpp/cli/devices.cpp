#include "devices.h"

#include <algorithm>
#include <future>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common.h"
#include "compare.h"
#include "vml/ffmpeg_run.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_choice.h"
#include "vml/isolated.h"
#include "vml/gpu_vmaf_backend.h"
#include "vml/vmaf_v1_check.h"
#include "vml/libvmaf.h"
#include "vml/metric_places.h"
#include "vml/metrics.h"
#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/results_summary.h"
#include "vml/settings.h"
#include "vml/vship_run.h"

namespace vml::cli {

namespace {

// Metrics scored only inside the app (not by FFmpeg filters), excluding Vship metrics, in registry order.
std::vector<const MetricDefinition*> app_only_metrics() {
    std::vector<const MetricDefinition*> found;
    for (const MetricDefinition& metric : metrics()) {
        if (!metric.is_plane() && (scored_in_app(metric.key) || metric.scorer == MetricScorer::hdr_vmaf)) {
            found.push_back(&metric);
        }
    }
    return found;
}

// Returns whether the Vulkan engine computes `key` (i.e. when VMAF itself runs on Vulkan).
bool on_the_engine(const DeviceFindings& found, std::string_view key) {
    return found.vmaf.backend == GpuApi::vulkan && follows_vulkan_engine(key);
}

// The Vulkan engine's GPU as the lines and the JSON name it.
std::string engine_gpu(const DeviceFindings& found) {
    return "Vulkan, GPU " + std::to_string(found.vmaf.device.value_or(0));
}

// What was found for `build`.
VshipFound vship_found(const DeviceFindings& found, VshipBuild build) {
    const auto probed = found.vships.find(build);
    return probed != found.vships.end() ? probed->second : VshipFound{};
}

// "Vship-fast 5.1.2 (Vulkan)" as the lines and the JSON have it: "Vship-fast 5.1.2, Vulkan".
std::string build_and_api(const VshipDevice& device) {
    return vship_build_name(device) + ", " + vship_build_api(device.build);
}

// A probed build that no metric is set to, if any.
std::optional<VshipBuild> other_vship(const DeviceFindings& found) {
    for (const auto& [build, probed] : found.vships) {
        const bool chosen = std::ranges::any_of(metrics(), [&, build](const MetricDefinition& metric) {
            return is_vship_metric(metric.key) && found.devices.vship_build(metric.key) == build;
        });
        if (!chosen) {
            return build;
        }
    }
    return std::nullopt;
}

// How the CPU scores 3-SSIM and the HDR (PU21) metrics.
const std::string built_in = "built-in SIMD";

// Describes which parts of a Vulkan-eligible metric still fall back to CPU (see `gpu_metrics_of`), or empty if none.
std::string engine_exception(const MetricDefinition& metric) {
    if (metric.key == "cambi") {
        return "CPU with some of its options";
    }
    if (metric.key == "vmaf_yuv") {  // See chroma_vmaf_fits_gpu.
        return "its U and V on the CPU above 10 bits or with a model file";
    }
    return "";
}

// The line for 3-SSIM and the HDR (PU21) metrics, which are scored together.
std::string structural_line(const DeviceFindings& found) {
    std::string names;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.scorer == MetricScorer::structural) {
            names += (names.empty() ? "" : ", ") + std::string(metric.short_label);
        }
    }
    return names + ": " +
           (found.vmaf.backend == GpuApi::vulkan ? "GPU (" + engine_gpu(found) + ")" : "CPU (" + built_in + ")");
}

// Formats device_lines() output for app_only_metrics(), split into Vulkan GPU and CPU lines.
std::vector<std::string> app_only_lines(const DeviceFindings& found, const std::string& in_app) {
    std::string on_gpu;
    std::string on_cpu;
    for (const MetricDefinition* metric : app_only_metrics()) {
        const bool engine = found.cpu_metrics_in_app && on_the_engine(found, metric->key);
        const std::string exception = engine ? engine_exception(*metric) : "";
        std::string& names = engine ? on_gpu : on_cpu;
        names += (names.empty() ? "" : ", ") + std::string(metric->short_label) +
                 (exception.empty() ? "" : " (" + exception + ")");
    }
    if (!found.cpu_metrics_in_app) {
        return {on_cpu + ": not available (they need the app's libvmaf)"};
    }
    std::vector<std::string> lines;
    if (!on_gpu.empty()) {
        lines.push_back(on_gpu + ": GPU (" + engine_gpu(found) + ")");
    }
    if (!on_cpu.empty()) {
        lines.push_back(on_cpu + ": CPU (" + in_app + ")");
    }
    return lines;
}

}  // namespace

std::vector<std::string> device_lines(const DeviceFindings& found) {
    std::vector<std::string> lines;
    if (found.chosen_gpu) {
        lines.push_back("GPU chosen: " + *found.chosen_gpu);
    }
    if (found.tools.ok()) {
        const std::string& build = found.tools.ffmpeg.build;
        lines.push_back("FFmpeg: " + format_version(found.tools.ffmpeg.version) +
                        (build.empty() ? "" : " (" + build + ")"));
    } else {
        for (const std::string& problem : found.tools.problems()) {
            lines.push_back("FFmpeg: NOT USABLE: " + problem);
        }
    }
    const auto vship_text = [](const VshipFound& vship, const std::string& without) {
        const auto& [device, reason] = vship;
        return device ? "GPU: " + device->name + " (" + build_and_api(*device) + ")" : without;
    };
    for (const MetricScorer scorer : {MetricScorer::vship_only, MetricScorer::vship_or_cpu}) {
        for (const MetricDefinition& metric : metrics()) {
            if (metric.scorer == scorer) {
                const VshipFound vship = vship_found(found, found.devices.vship_build(metric.key));
                lines.push_back(std::string(metric.label) + ": " +
                                vship_text(vship, scorer == MetricScorer::vship_only ? "not available (" + vship.second + ")"
                                                                                     : "CPU"));
            }
        }
    }
    if (const std::optional<VshipBuild> other = other_vship(found)) {
        const VshipFound vship = vship_found(found, *other);
        lines.push_back("With --vship " + std::string(vship_build_value(*other)) + ": " +
                        vship_text(vship, "not available (" + vship.second + ")"));
    }
    if (found.vmaf.backend != GpuApi::none) {
        lines.push_back("VMAF v0.6.1, VMAF NEG: GPU (" +
                        (found.vmaf.backend == GpuApi::cuda
                             ? std::string("libvmaf CUDA")
                             : engine_gpu(found)) +
                        ")");
    }
    // On CPU, VMAF uses the same engine as PSNR, SSIM, and XPSNR: bundled libvmaf-fast if available, otherwise FFmpeg's libvmaf.
    const std::string in_app = "libvmaf-fast " + found.libvmaf_fast_version + " in the app";
    const auto on_cpu = [&](const std::string& why) {
        return "CPU (" + (found.cpu_metrics_in_app ? in_app + "; " : std::string()) + why + ")";
    };
    if (found.vmaf.backend == GpuApi::none) {
        lines.push_back("VMAF v0.6.1, VMAF NEG: " + on_cpu(found.vmaf.text));
    }
    lines.push_back("VMAF v1: " + (found.v1.available ? "GPU (" + found.v1.text + ")" : on_cpu(found.v1.text)));
    lines.push_back("PSNR, SSIM, XPSNR: " + (!found.cpu_metrics_in_app        ? std::string("CPU (FFmpeg)")
                                             : on_the_engine(found, "psnr") ? "GPU (" + engine_gpu(found) + ")"
                                                                            : "CPU (" + in_app + ")"));
    for (std::string& line : app_only_lines(found, in_app)) {
        lines.push_back(std::move(line));
    }
    lines.push_back(structural_line(found));
    return lines;
}

nlohmann::ordered_json devices_json(const DeviceFindings& found, const std::vector<std::string>& gpus) {
    using Json = nlohmann::ordered_json;
    const auto where = [](const char* on, const std::optional<std::string>& gpu, const std::string& detail) {
        return Json{{"on", on == nullptr ? Json(nullptr) : Json(on)},
                    {"gpu", gpu ? Json(*gpu) : Json(nullptr)},
                    {"detail", detail}};
    };
    Json json = document_head(devices_format);
    json["gpus"] = gpus;
    json["gpu_chosen"] = found.chosen_gpu ? Json(*found.chosen_gpu) : Json(nullptr);
    json["ffmpeg"] =
        Json{{"usable", found.tools.ok()},
             {"version", found.tools.ffmpeg.version ? Json(format_version(found.tools.ffmpeg.version)) : Json(nullptr)},
             {"build", found.tools.ffmpeg.build.empty() ? Json(nullptr) : Json(found.tools.ffmpeg.build)},
             {"path", found.tools.ffmpeg.path.empty() ? Json(nullptr) : Json(found.tools.ffmpeg.path)},
             {"problems", found.tools.problems()}};
    Json metrics = Json::object();
    const std::string vmaf_detail = found.vmaf.backend == GpuApi::none ? found.vmaf.text
                                    : found.vmaf.backend == GpuApi::cuda
                                        ? std::string("libvmaf CUDA")
                                        : engine_gpu(found);
    const char* vmaf_on = found.vmaf.backend == GpuApi::none ? "cpu" : "gpu";
    const std::optional<std::string> vmaf_gpu =
        found.vmaf.backend == GpuApi::none ? std::nullopt : found.chosen_gpu;  // Selected GPU, if any.
    metrics["vmaf"] = where(vmaf_on, vmaf_gpu, vmaf_detail);
    metrics["vmaf_neg"] = metrics["vmaf"];
    metrics["vmaf_v1"] = where(found.v1.available ? "gpu" : "cpu", std::nullopt, found.v1.text);
    const std::string cpu_detail = found.cpu_metrics_in_app ? "libvmaf-fast " + found.libvmaf_fast_version + " in the app"
                                                            : std::string("FFmpeg");
    for (const char* key : {"psnr", "ssim", "xpsnr"}) {
        metrics[key] = found.cpu_metrics_in_app && on_the_engine(found, key) ? where("gpu", vmaf_gpu, vmaf_detail)
                                                                             : where("cpu", std::nullopt, cpu_detail);
    }
    for (const MetricDefinition* metric : app_only_metrics()) {
        const std::string exception = engine_exception(*metric);
        metrics[std::string(metric->key)] =
            !found.cpu_metrics_in_app ? where(nullptr, std::nullopt, "not available: needs the app's libvmaf")
            : on_the_engine(found, metric->key)
                ? where("gpu", vmaf_gpu, vmaf_detail + (exception.empty() ? "" : "; " + exception))
                : where("cpu", std::nullopt, cpu_detail);
    }
    for (const MetricDefinition& metric : vml::metrics()) {
        if (metric.scorer == MetricScorer::structural) {
            metrics[std::string(metric.key)] = found.vmaf.backend == GpuApi::vulkan
                                                   ? where("gpu", vmaf_gpu, vmaf_detail)
                                                   : where("cpu", std::nullopt, built_in);
        } else if (is_direct_metric(metric.key)) {
            const auto [device, no_vship] = vship_found(found, found.devices.vship_build(metric.key));
            metrics[std::string(metric.key)] =
                device ? where("gpu", device->name, build_and_api(*device))
                : metric.scorer == MetricScorer::vship_or_cpu
                    ? where("cpu", std::nullopt, "no GPU for Vship: " + no_vship)
                    : where(nullptr, std::nullopt, "not available: " + no_vship);
        }
    }
    json["metrics"] = std::move(metrics);
    if (const std::optional<VshipBuild> other = other_vship(found)) {
        const auto [device, reason] = vship_found(found, *other);
        json["other_vship"] = Json{{"vship", vship_build_value(*other)},
                                   {"gpu", device ? Json(device->name) : Json(nullptr)},
                                   {"detail", device ? build_and_api(*device) : "not available: " + reason}};
    }
    return json;
}

int devices(const DevicesArguments& arguments, const Settings& settings) {
    std::vector<InputFile> inputs;
    add_settings_input(inputs, arguments.profile);
    if (const std::optional<std::string> wrong = output_files_refusal({{"--json", arguments.json_path}}, inputs)) {
        print_error(*wrong);
        return exit_usage;
    }
    // Exit immediately with code 130 on Ctrl+C, aborting any probe in progress.
    platform::on_interrupt([] { platform::end_process_now(exit_cancelled); });
    // Clear cached GPU probe results so `devices` always reports current hardware state; passing probes are re-cached.
    forget_gpu_checks();
    // Run GPU probes in parallel since each spawns a subprocess (Vship ~1.8 s, VMAF and VMAF v1 ~0.5 s).
    DeviceFindings found;
    found.devices = with_bundled_vships(settings.default_devices);
    // Each metric's line is of the Vship it is set to; a bundled one that none is set to has its own line.
    std::map<VshipBuild, std::future<VshipFound>> vship_checks;
    const auto check_vship = [&vship_checks](VshipBuild build) {
        if (!vship_checks.contains(build)) {
            vship_checks[build] =
                std::async(std::launch::async, [build] { return detect_vship_device(build, gpu_probes_token()); });
        }
    };
    for (const MetricDefinition& metric : metrics()) {
        if (is_vship_metric(metric.key)) {
            check_vship(found.devices.vship_build(metric.key));
        }
    }
    check_vship(VshipBuild::fast);
    if (vship_build_bundled(VshipBuild::stock)) {
        check_vship(VshipBuild::stock);
    }
    std::future<GpuVmafBackend> vmaf_check = std::async(std::launch::async, [] { return gpu_vmaf_backend(gpu_probes_token()); });
    std::future<V1Probe> v1_check = std::async(std::launch::async, [] { return v1_available(gpu_probes_token()); });
    found.chosen_gpu = chosen_gpu();
    found.tools = check_tools(settings);
    for (auto& [build, check] : vship_checks) {
        found.vships[build] = check.get();
    }
    found.vmaf = vmaf_check.get();
    found.v1 = v1_check.get();
    found.cpu_metrics_in_app = cpu_metrics_in_app();
    found.libvmaf_fast_version = libvmaf_fast_version();
    const int code = found.tools.ok() ? exit_ok : exit_usage;
    nlohmann::ordered_json document;
    if (arguments.json_path) {
        std::vector<std::string> gpus;
        for (const platform::GpuAdapter& adapter : platform::gpu_adapters()) {
            gpus.push_back(adapter.name);
        }
        document = devices_json(found, gpus);
    }
    std::string text = version_line() + "\n";
    for (const std::string& line : device_lines(found)) {
        text += line + "\n";
    }
    return write_answer(arguments.json_path, document, text) ? code : exit_failed;
}

}  // namespace vml::cli
