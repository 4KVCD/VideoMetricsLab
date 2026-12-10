#include "devices.h"

#include <future>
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

// The metrics that only the app scores (FFmpeg's filters do not), but for Vship's, in the registry's order.
std::vector<const MetricDefinition*> app_only_metrics() {
    std::vector<const MetricDefinition*> found;
    for (const MetricDefinition& metric : metrics()) {
        if (!metric.is_plane() && (scored_in_app(metric.key) || metric.scorer == MetricScorer::hdr_vmaf)) {
            found.push_back(&metric);
        }
    }
    return found;
}

// Whether the Vulkan engine calculates `key`: where VMAF is on it.
bool on_the_engine(const DeviceFindings& found, std::string_view key) {
    return found.vmaf.backend == GpuApi::vulkan && follows_vulkan_engine(key);
}

// What the Vulkan engine leaves to the CPU of a metric it calculates; empty for nothing. Whether it takes odd sizes is
// asked where a run asks it (gpu_metrics_of).
std::string engine_exception(const MetricDefinition& metric) {
    const std::string key(metric.key);
    if (key == "cambi") {
        return "CPU with some of its options";
    }
    if (key == "vmaf_yuv") {  // chroma_vmaf_fits_gpu
        return "its U and V on the CPU above 10 bits, with a model file, or where half the width or height is odd";
    }
    if (engine_takes_cpu_metric(key) && gpu_metrics_of({key}, true, {}).empty()) {
        return "CPU at an odd size";
    }
    if (key == "ms_ssim" && gpu_metrics_of({"ms_ssim", "ms_ssim_yuv"}, true, {}).empty()) {
        return "CPU at an odd size where MS-SSIM YUV is calculated too";
    }
    return "";
}

// device_lines' lines for app_only_metrics(): those the engine calculates, those the CPU does.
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
        lines.push_back(on_gpu + ": GPU (Vulkan, GPU " + std::to_string(found.vmaf.device.value_or(0)) + ")");
    }
    lines.push_back(on_cpu + ": CPU (" + in_app + ")");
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
    const std::string vship = found.vship ? "GPU: " + found.vship->name + " (" + vship_build_name(*found.vship) + ", " +
                                                vship_build_api(found.vship->build) + ")"
                                          : "";
    for (const MetricScorer scorer : {MetricScorer::vship_only, MetricScorer::vship_or_cpu}) {
        for (const MetricDefinition& metric : metrics()) {
            if (metric.scorer == scorer) {
                lines.push_back(std::string(metric.label) + ": " +
                                (found.vship                         ? vship
                                 : scorer == MetricScorer::vship_only ? "not available (" + found.no_vship + ")"
                                                                      : "CPU"));
            }
        }
    }
    if (found.other_vship) {
        const auto& [device, reason] = *found.other_vship;
        lines.push_back("With --vship " + std::string(vship_build_value(found.other_build)) + ": " +
                        (device ? "GPU: " + device->name + " (" + vship_build_name(*device) + ", " +
                                      vship_build_api(device->build) + ")"
                                : "not available (" + reason + ")"));
    }
    if (found.vmaf.backend != GpuApi::none) {
        lines.push_back("VMAF v0.6.1, VMAF NEG: GPU (" +
                        (found.vmaf.backend == GpuApi::cuda
                             ? std::string("libvmaf CUDA")
                             : "Vulkan, GPU " + std::to_string(found.vmaf.device.value_or(0))) +
                        ")");
    }
    // On the CPU, VMAF goes where PSNR, SSIM and XPSNR do: the app's libvmaf-fast, else FFmpeg's libvmaf.
    const std::string in_app = "libvmaf-fast " + found.libvmaf_fast_version + " in the app";
    const auto on_cpu = [&](const std::string& why) {
        return "CPU (" + (found.cpu_metrics_in_app ? in_app + "; " : std::string()) + why + ")";
    };
    if (found.vmaf.backend == GpuApi::none) {
        lines.push_back("VMAF v0.6.1, VMAF NEG: " + on_cpu(found.vmaf.text));
    }
    lines.push_back("VMAF v1: " + (found.v1.available ? "GPU (" + found.v1.text + ")" : on_cpu(found.v1.text)));
    lines.push_back(found.cpu_metrics_in_app ? "PSNR, SSIM, XPSNR: CPU (" + in_app + ")"
                                             : "PSNR, SSIM, XPSNR: CPU (FFmpeg)");
    for (std::string& line : app_only_lines(found, in_app)) {
        lines.push_back(std::move(line));
    }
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
                                        : "Vulkan, GPU " + std::to_string(found.vmaf.device.value_or(0));
    const char* vmaf_on = found.vmaf.backend == GpuApi::none ? "cpu" : "gpu";
    const std::optional<std::string> vmaf_gpu =
        found.vmaf.backend == GpuApi::none ? std::nullopt : found.chosen_gpu;  // (the GPU chosen, where one is)
    metrics["vmaf"] = where(vmaf_on, vmaf_gpu, vmaf_detail);
    metrics["vmaf_neg"] = metrics["vmaf"];
    metrics["vmaf_v1"] = where(found.v1.available ? "gpu" : "cpu", std::nullopt, found.v1.text);
    const std::string cpu_detail = found.cpu_metrics_in_app ? "libvmaf-fast " + found.libvmaf_fast_version + " in the app"
                                                            : std::string("FFmpeg");
    for (const char* key : {"psnr", "ssim", "xpsnr"}) {
        metrics[key] = where("cpu", std::nullopt, cpu_detail);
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
        if (is_perceptual_metric(metric.key)) {
            metrics[std::string(metric.key)] =
                found.vship ? where("gpu", found.vship->name,
                                    vship_build_name(*found.vship) + ", " + vship_build_api(found.vship->build))
                : metric.scorer == MetricScorer::vship_or_cpu
                    ? where("cpu", std::nullopt, "no GPU for Vship: " + found.no_vship)
                    : where(nullptr, std::nullopt, "not available: " + found.no_vship);
        }
    }
    json["metrics"] = std::move(metrics);
    if (found.other_vship) {
        const auto& [device, reason] = *found.other_vship;
        json["other_vship"] = Json{
            {"vship", vship_build_value(found.other_build)},
            {"gpu", device ? Json(device->name) : Json(nullptr)},
            {"detail", device ? vship_build_name(*device) + ", " + vship_build_api(device->build)
                              : "not available: " + reason}};
    }
    return json;
}

int devices(const DevicesArguments& arguments, const Settings& settings) {
    std::vector<InputFile> inputs;
    add_settings_input(inputs, arguments.profile);
    if (const std::optional<std::string> wrong = output_names_an_input({{"--json", arguments.json_path}}, inputs)) {
        print_error(*wrong);
        return exit_usage;
    }
    // Ctrl+C ends the command at once with exit code 130, as the Python
    // app's KeyboardInterrupt ends it; a check under way ends with it.
    platform::on_interrupt([] { platform::end_process_now(exit_cancelled); });
    // Checked anew, not answered by an earlier start: a user asks to know
    // how the GPU does now. What passes is saved again.
    forget_gpu_checks();
    // The GPU checks together rather than one after another: each starts a
    // process of its own (Vship's takes 1.8 s, VMAF's and VMAF v1's 0.5 s).
    // The metrics' lines are for the app's Vship build; the other bundled
    // build is checked for a line of its own.
    const VshipBuild build = default_vship_build(settings.default_vship_build);
    const VshipBuild other = build == VshipBuild::fast ? VshipBuild::stock : VshipBuild::fast;
    std::future<std::pair<std::optional<VshipDevice>, std::string>> vship_check =
        std::async(std::launch::async, [build] { return detect_vship_device(build, gpu_probes_token()); });
    std::future<std::pair<std::optional<VshipDevice>, std::string>> other_check;
    if (vship_build_bundled(VshipBuild::stock)) {
        other_check = std::async(std::launch::async, [other] { return detect_vship_device(other, gpu_probes_token()); });
    }
    std::future<GpuVmafBackend> vmaf_check = std::async(std::launch::async, [] { return gpu_vmaf_backend(gpu_probes_token()); });
    std::future<V1Probe> v1_check = std::async(std::launch::async, [] { return v1_available(gpu_probes_token()); });
    DeviceFindings found;
    found.chosen_gpu = chosen_gpu();
    found.tools = check_tools(settings);
    const auto [vship, no_vship] = vship_check.get();
    found.vship = vship;
    found.no_vship = no_vship;
    if (other_check.valid()) {
        found.other_vship = other_check.get();
        found.other_build = other;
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
