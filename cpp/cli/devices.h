// The `devices` subcommand: probes FFmpeg, GPU backends, and metric execution devices.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"
#include "vml/ffmpeg_tools.h"
#include "vml/gpu_vmaf.h"
#include "vml/settings.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vship.h"

namespace vml::cli {

// Probed hardware, FFmpeg, and metric backend capabilities on this machine.
struct DeviceFindings {
    std::optional<std::string> chosen_gpu;  // Selected GPU name (gpu_choice.h), if any.
    ToolsStatus tools;
    std::optional<VshipDevice> vship;  // Active Vship build's GPU, if available.
    std::string no_vship;              // Reason Vship is unavailable.
    // Probe result for the secondary bundled Vship build (if both builds ship).
    std::optional<std::pair<std::optional<VshipDevice>, std::string>> other_vship;
    VshipBuild other_build = VshipBuild::stock;
    GpuVmafBackend vmaf;
    V1Probe v1;
    bool cpu_metrics_in_app = false;  // True if PSNR/SSIM/XPSNR run in-process via libvmaf-fast.
    std::string libvmaf_fast_version;
};

// Formats human-readable device summary lines (printed after app name/version).
std::vector<std::string> device_lines(const DeviceFindings& found);

// Serializes device findings as JSON (docs/schemas/devices.schema.json):
// document_head, listed GPUs, chosen GPU, FFmpeg status, and per-metric target/detail.
nlohmann::ordered_json devices_json(const DeviceFindings& found, const std::vector<std::string>& gpus);

// JSON format version tag for `devices --json`.
inline constexpr const char* devices_format = "devices-1";

// Runs `devices` using `settings`; returns 0 on success, 1 on write failure,
// or 2 if `--json` collides with the settings file or FFmpeg is unusable.
int devices(const DevicesArguments& arguments, const Settings& settings);

}  // namespace vml::cli
