#include "vml/vship.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <system_error>
#include <tuple>

#include "vml/app_log.h"
#include "vml/colour.h"
#include "vml/geometry.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/resources.h"
#include "vship_builds.h"

namespace vml {

namespace {

// Probe optional Linux libraries by path, just like the other desktop builds.
#if defined(_WIN32) || defined(__APPLE__) || defined(__linux__)
constexpr bool vship_bundled = true;
#else
constexpr bool vship_bundled = false;
#endif

// Per-vendor/metric resolution caps. Vship 5.1.2 Vulkan CVVDP hung Intel GPUs above 1080p
// (Core Ultra 9 285K TDR after 3-6 4K frames; 1080p passed 240 frames). Kept for Vship-fast too.
struct PixelLimit {
    GpuVendor vendor;
    const char* metric;
    long long pixels;
    const char* gpus;
};
const std::vector<PixelLimit> gpu_pixel_limits{
    {GpuVendor::intel, "cvvdp", 1920LL * 1080, "Intel GPUs above 1920x1080"},
};

// Maps integer bit depth to Vship_Sample_t enum value.
int sample_of(int depth) {
    switch (depth) {
    case 8:
        return 2;
    case 9:
        return 3;
    case 10:
        return 5;
    case 12:
        return 7;
    case 14:
        return 9;
    case 16:
        return 11;
    default:
        throw std::invalid_argument("no Vship sample for " + std::to_string(depth) + " bits");
    }
}

// Returns (subw, subh) log2 chroma shifts for FFmpeg planar YUV layouts.
// 4:1:0 is (2, 2) (one chroma sample per 4x4 block), fixing FFVship 5.1.1 issue #21.
std::pair<int, int> subsampling_of(const std::string& sampling) {
    static const std::map<std::string, std::pair<int, int>, std::less<>> shifts{
        {"410", {2, 2}}, {"411", {2, 0}}, {"420", {1, 1}}, {"422", {1, 0}}, {"440", {0, 1}}, {"444", {0, 0}}};
    return shifts.at(sampling);
}

// Builds a planar YUV VshipImageFormat for a subsampling string (e.g., "420") and bit depth.
VshipImageFormat format_yuv(const std::string& sampling, int depth) {
    const auto [subw, subh] = subsampling_of(sampling);
    VshipImageFormat image;
    image.pixel_format = "yuv" + sampling + "p" + (depth == 8 ? "" : std::to_string(depth) + "le");
    image.family = 0;
    image.sample = sample_of(depth);
    image.subw = subw;
    image.subh = subh;
    return image;
}

// ----------------------------------------------------- Loaded library

// Process-wide loaded Vship library (never unloaded once a GPU driver has been initialized).
struct LoadedLibrary {
    std::mutex mutex;
    std::unique_ptr<VshipLibrary> library;
    VshipBuild build = VshipBuild::fast;
};

LoadedLibrary& loaded_library() {
    static LoadedLibrary loaded;
    return loaded;
}

// Required Vship 5.1+ C API exports.
constexpr std::array<const char*, 13> api_functions{
    "Vship_GetVersion",         "Vship_GetDeviceCount",         "Vship_GetDeviceInfo",
    "Vship_GPUFullCheck",       "Vship_GetErrorMessage",        "Vship_GetDetailedLastError",
    "Vship_PinnedMalloc2",      "Vship_PinnedFree2",            "Vship_InitHandler",
    "Vship_FreeHandler",        "Vship_ComputeHandler",         "Vship_GetDetailedLastErrorHandler",
    "Vship_ResetScore",
};

bool has_api(const platform::DynamicLibrary& library) {
    return std::all_of(api_functions.begin(), api_functions.end(),
                       [&library](const char* name) { return library.find(name) != nullptr; });
}

// Returns the process-wide Vship library (loading it on first use). Only one build may be
// loaded per process; throws VshipUnavailableError on build mismatch or older API.
const VshipLibrary& kept_library(VshipBuild build) {
    LoadedLibrary& loaded = loaded_library();
    const std::lock_guard lock(loaded.mutex);
    if (!loaded.library) {
        loaded.library = std::make_unique<VshipLibrary>(build);
        loaded.build = build;
    } else if (loaded.build != build) {
        throw VshipUnavailableError("this process has loaded " + std::string(vship_build_label(loaded.build)) +
                                    " already");
    }
    return *loaded.library;
}

// ----------------------------------------------------- Probe state

// Cached probe state for one VshipBuild (detect_vship_device).
struct ProbeState {
    std::timed_mutex mutex;  // Held for the duration of a probe
    std::optional<std::pair<std::optional<VshipDevice>, std::string>> probed;
    bool failed = false;  // True if the probe crashed or errored (vship_check_failed)
    std::chrono::steady_clock::time_point probed_at;
    // Snapshot of the last completed probe, readable without blocking on an in-flight probe.
    std::mutex known_mutex;
    std::optional<std::pair<std::optional<VshipDevice>, std::string>> known;
};

// Callback invoked when any build's probe completes (on_vship_probe_finished).
struct ProbeListener {
    std::mutex mutex;
    std::function<void()> on_finished;
};

// Cooldown before retrying a probe that found no usable GPU (forget_failed_vship_probe).
constexpr std::chrono::seconds failed_probe_retry{60};

ProbeState& probe_state(VshipBuild build) {
    static std::array<ProbeState, 4> states;
    return states.at(static_cast<std::size_t>(build));
}

ProbeListener& probe_listener() {
    static ProbeListener listener;
    return listener;
}

std::string vendor_text(const std::optional<GpuVendor>& vendor) {
    if (!vendor) {
        return "";
    }
    const GpuDecoder* decoder = decoder_of_vendor(*vendor);
    return decoder ? std::string(decoder->name) : "none";
}

std::optional<GpuVendor> vendor_from(const std::string& text) {
    return text == "none" ? std::optional(GpuVendor::none) : gpu_vendor_named(text);
}

// Runs the Vship GPU probe in an isolated child process so driver crashes (e.g., Vship 5.1.1
// Intel Vulkan exit crashes) cannot terminate the app. If a GPU crashes or prevents checking
// later GPUs (`others_unchecked_after`), retries with that GPU skipped so remaining GPUs are
// still tested. Rethrows Cancelled without caching.
std::pair<std::optional<VshipDevice>, std::string> probe_isolated(VshipBuild build, bool& failed,
                                                                  const CancelToken& cancel) {
    const std::string what = std::string(vship_build_label(build)) + "'s GPU probe";
    SkippedGpus skipped;
    const auto is_skipped = [&skipped](int gpu_id) {
        return std::any_of(skipped.begin(), skipped.end(),
                           [gpu_id](const SkippedGpu& skip) { return skip.first == gpu_id; });
    };
    while (true) {
        std::optional<std::pair<int, std::string>> checking;
        nlohmann::json request{{"vship_build", std::string(vship_build_value(build))}};
        if (!skipped.empty()) {
            nlohmann::json skip = nlohmann::json::array();
            for (const auto& [gpu_id, why] : skipped) {
                skip.push_back({gpu_id, why});
            }
            request["skip"] = std::move(skip);
        }
        try {
            const nlohmann::json result = run_gpu_check(
                "vship-probe", what, request, cancel, [&checking](const nlohmann::json& message) {
                    if (message.contains("checking")) {
                        checking = std::pair(message["checking"].at(0).get<int>(),
                                             message["checking"].at(1).get<std::string>());
                    }
                });
            if (const auto left = result.find("others_unchecked_after"); left != result.end()) {
                SkippedGpu failed_gpu = left->get<SkippedGpu>();
                if (!is_skipped(failed_gpu.first)) {  // Guaranteed to terminate: skip list strictly grows.
                    app_log::write(app_log::Level::warning, "vml.vship",
                                   std::string(vship_build_label(build)) +
                                       " checks the other GPUs without one that failed: " + failed_gpu.second);
                    skipped.push_back(std::move(failed_gpu));
                    continue;
                }
            }
            return {vship_device_from(result.at("device")), result.at("reason").get<std::string>()};
        } catch (const IsolatedCrashError& error) {
            if (!checking || is_skipped(checking->first)) {
                failed = true;
                return {std::nullopt, error.what()};
            }
            const std::string why = vship_build_api(build) + " GPU " + std::to_string(checking->first) + " (" +
                                    checking->second + "): its check crashed (" + error.what() + ")";
            app_log::write(app_log::Level::warning, "vml.vship",
                           std::string(vship_build_label(build)) + " leaves out " + checking->second +
                               ": its check crashed; the other GPUs are checked without it");
            skipped.emplace_back(checking->first, why);
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception& error) {
            failed = true;
            return {std::nullopt, std::string("the GPU probe failed: ") + error.what()};
        }
    }
}

}  // namespace

// ------------------------------------------------------------------ library

VshipLibrary::VshipLibrary(VshipBuild build) : library(vship_library_path(build)) {
    if (!has_api(library)) {
        throw VshipUnavailableError("Vship's " + vship_build_api(build) + " library is older than 5.1");
    }
    get_version = library.function<decltype(get_version)>("Vship_GetVersion");
    get_device_count = library.function<decltype(get_device_count)>("Vship_GetDeviceCount");
    get_device_info = library.function<decltype(get_device_info)>("Vship_GetDeviceInfo");
    gpu_full_check = library.function<decltype(gpu_full_check)>("Vship_GPUFullCheck");
    get_error_message = library.function<decltype(get_error_message)>("Vship_GetErrorMessage");
    get_detailed_last_error = library.function<decltype(get_detailed_last_error)>("Vship_GetDetailedLastError");
    pinned_malloc = library.function<decltype(pinned_malloc)>("Vship_PinnedMalloc2");
    pinned_free = library.function<decltype(pinned_free)>("Vship_PinnedFree2");
    init_handler = library.function<decltype(init_handler)>("Vship_InitHandler");
    free_handler = library.function<decltype(free_handler)>("Vship_FreeHandler");
    compute_handler = library.function<decltype(compute_handler)>("Vship_ComputeHandler");
    get_detailed_last_error_handler =
        library.function<decltype(get_detailed_last_error_handler)>("Vship_GetDetailedLastErrorHandler");
    reset_score = library.function<decltype(reset_score)>("Vship_ResetScore");
    device_input_malloc = reinterpret_cast<decltype(device_input_malloc)>(library.find("Vship_DeviceInputMalloc"));
    device_input_free = reinterpret_cast<decltype(device_input_free)>(library.find("Vship_DeviceInputFree"));
    shared_device_info = reinterpret_cast<decltype(shared_device_info)>(library.find("Vship_SharedDeviceInfo"));
    compute_handler_from_device =
        reinterpret_cast<decltype(compute_handler_from_device)>(library.find("Vship_ComputeHandlerFromDevice"));
}

std::string VshipLibrary::version_text() const {
    const vship_api::Version version = get_version();
    return std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
           std::to_string(version.minorMinor);
}

std::string VshipLibrary::message(std::optional<int> code) const {
    std::array<char, 1024> buffer{};
    if (code) {
        get_error_message(*code, buffer.data(), static_cast<int>(buffer.size()));
    } else {
        get_detailed_last_error(buffer.data(), static_cast<int>(buffer.size()));
    }
    const std::string text(python_strip(replace_invalid_utf8(std::string(buffer.data(), strnlen(buffer.data(), buffer.size())))));
    return !text.empty() ? text : "Vship error " + (code ? std::to_string(*code) : std::string("None"));
}

std::string VshipLibrary::handler_error(void* handler, int code) const {
    std::array<char, 1024> detail{};
    get_detailed_last_error_handler(handler, detail.data(), static_cast<int>(detail.size()));
    if (detail[0] != '\0') {
        return std::string(
            python_strip(replace_invalid_utf8(std::string(detail.data(), strnlen(detail.data(), detail.size())))));
    }
    return message(code);
}

std::filesystem::path vship_library_path(VshipBuild build) {
    return resource_folder() / "tools" / "vship" / vship_build_facts(build).folder /
           platform::shared_library_name("libvship");
}

GpuVendor vship_build_vendor(VshipBuild build) { return vship_build_facts(build).vendor; }

std::string vship_build_api(VshipBuild build) {
    return std::string(vship_build_facts(build).api);
}

bool vship_build_bundled(VshipBuild build) {
    std::error_code missing;
    return vship_bundled && std::filesystem::is_regular_file(vship_library_path(build), missing);
}

std::vector<VshipBuild> bundled_vship_builds() {
    std::vector<VshipBuild> builds{VshipBuild::fast};
    for (const VshipBuild build : {VshipBuild::stock, VshipBuild::hip, VshipBuild::cuda}) {
        if (vship_build_bundled(build)) {
            builds.push_back(build);
        }
    }
    return builds;
}

DeviceChoices with_bundled_vships(DeviceChoices choices) {
    for (const std::string_view key : metrics_with_a_device()) {
        const VshipBuild build = choices.vship_build(key);
        if (build != VshipBuild::fast && !vship_build_bundled(build)) {
            choices.set(key, MetricDevice::gpu);
        }
    }
    return choices;
}

const VshipLibrary& vship_library(VshipBuild build) {
    try {
        return kept_library(build);
    } catch (const platform::LibraryError& error) {
        throw VshipUnavailableError(error.what());
    }
}

// ------------------------------------------------------------------ the GPU

std::optional<std::string> size_refusal(const VshipDevice& device, const std::string& key, std::pair<int, int> size,
                                        std::optional<std::pair<int, int>> computed) {
    const auto limit = std::find_if(gpu_pixel_limits.begin(), gpu_pixel_limits.end(), [&](const PixelLimit& entry) {
        return device.vendor && *device.vendor == entry.vendor && key == entry.metric;
    });
    const std::pair<int, int> at = computed.value_or(size);
    if (limit == gpu_pixel_limits.end() || static_cast<long long>(at.first) * at.second <= limit->pixels) {
        return std::nullopt;
    }
    const std::string shown = std::to_string(size.first) + "x" + std::to_string(size.second);
    const std::string detail = at == size ? "this comparison is " + shown
                                          : "this comparison is " + shown + ", scaled to the display: " +
                                                std::to_string(at.first) + "x" + std::to_string(at.second);
    return "on " + std::string(limit->gpus) + " it is not calculated, as Vship's Vulkan build hangs the GPU (" +
           detail + ")";
}

std::string vship_build_name(VshipBuild build, const std::string& version) {
    const VshipBuildFacts& facts = vship_build_facts(build);
    return std::string(facts.name) + version + std::string(facts.name_end);
}

std::string vship_build_name(const VshipDevice& device) { return vship_build_name(device.build, device.version); }

VshipProbe probe_vship_device(VshipBuild build, const SkippedGpus& skipped,
                              const std::function<void(int gpu_id, const std::string& name)>& checking) {
    // Keep the rest compiled on all platforms so Linux/other builds stay in sync.
    if constexpr (!vship_bundled) {
        return {std::nullopt, "Vship GPU acceleration is only bundled for Windows and macOS."};
    }
    const std::string api = vship_build_api(build);
    std::error_code missing;
    if (!std::filesystem::is_regular_file(vship_library_path(build), missing)) {
        return {std::nullopt, (build == VshipBuild::stock ? "stock Vship's " : "Vship's ") + api + " library is missing"};
    }
    if (vship_build_on_vulkan(build)) {
        if (const std::optional<std::string> unavailable = vulkan_unavailable()) {
            return {std::nullopt, "Vulkan: " + *unavailable};
        }
    }
    const VshipLibrary* library = nullptr;
    try {
        library = &kept_library(build);
    } catch (const VshipUnavailableError& error) {
        return {std::nullopt, error.what()};
    } catch (const platform::LibraryError& error) {
        return {std::nullopt, "Vship's " + api + " library could not be loaded" +
                                  std::string(vship_build_facts(build).needs) + ": " + error.what()};
    }
    int count = 0;
    if (const int error = library->get_device_count(&count); error != 0) {
        return {std::nullopt, api + ": " + library->message(error)};
    }
    // Sort discrete GPUs ahead of integrated, then by Vship index. Query info for all
    // candidates first (cheap), then run shader checks in priority order until one passes.
    std::vector<std::tuple<bool, int, std::string>> candidates;
    std::vector<std::string> failures;
    for (const auto& [gpu_id, why] : skipped) {
        failures.push_back(why);
    }
    for (int gpu_id = 0; gpu_id < count; ++gpu_id) {
        vship_api::DeviceInfo info;
        if (const int error = library->get_device_info(&info, gpu_id); error != 0) {
            failures.push_back(api + " GPU " + std::to_string(gpu_id) + ": " + library->message(error));
            continue;
        }
        const std::string name = replace_invalid_utf8(std::string(info.name, strnlen(info.name, sizeof info.name)));
#ifdef __linux__
        // Mesa Dozen exposes the adapter but can lack these mandatory
        // features. Vship 5.1 reports this as a kernel failure even though
        // it rejected the device before dispatching a kernel.
        if (vship_build_on_vulkan(build) && name.starts_with("Microsoft Direct3D12 (")) {
            const auto& features = info.vulkanFeatureMatrix;
            constexpr int variable_pointers = 3, storage_buffer_8 = 5, shader_int_8 = 9;
            std::string missing_features;
            if (!features[variable_pointers]) missing_features += " variablePointers";
            if (!features[storage_buffer_8]) missing_features += " storageBuffer8BitAccess";
            if (!features[shader_int_8]) missing_features += " shaderInt8";
            if (!missing_features.empty()) {
                failures.push_back(name + " lacks Vulkan features:" + missing_features);
                continue;
            }
        }
#endif
        candidates.emplace_back(info.integrated != 0, gpu_id,
                                name.empty() ? api + " GPU " + std::to_string(gpu_id) : name);
    }
    std::sort(candidates.begin(), candidates.end());
    // If the user pinned a specific GPU (gpu_choice.h), test only that GPU; don't fall back to another.
    if (const std::optional<std::string> chosen = chosen_gpu(); chosen && !candidates.empty()) {
        std::vector<std::string> names;
        for (const auto& [integrated, gpu_id, name] : candidates) {
            names.push_back(name);
        }
        if (const std::optional<std::size_t> index = chosen_among(names, *chosen)) {
            candidates = {candidates[*index]};
        } else {
            failures.push_back("the GPU chosen, " + *chosen + ", is not one of " + api + "'s");
            candidates.clear();
        }
    }
    // Exclude GPUs that crashed or blocked earlier isolated probe attempts (reasons already recorded).
    std::erase_if(candidates, [&skipped](const auto& candidate) {
        return std::any_of(skipped.begin(), skipped.end(),
                           [&candidate](const auto& skip) { return skip.first == std::get<1>(candidate); });
    });
    std::optional<SkippedGpu> others_unchecked_after;
    std::vector<std::tuple<bool, int, std::string>> usable;
    for (const auto& candidate : candidates) {
        const auto& [integrated, gpu_id, name] = candidate;
        if (checking) {
            checking(gpu_id, name);
        }
        if (const int error = library->gpu_full_check(gpu_id); error != 0) {
            failures.push_back(api + " GPU " + std::to_string(gpu_id) + " (" + name + "): " + library->message(error));
            if (build == VshipBuild::stock && &candidate != &candidates.back()) {
                others_unchecked_after = SkippedGpu(gpu_id, failures.back());
                break;
            }
            continue;
        }
        usable.push_back(candidate);
        break;
    }
    if (usable.empty()) {
        if (count == 0) {
            failures.push_back(api + ": no GPU was found");
        }
        std::string reasons;
        for (const std::string& failure : failures) {
            reasons += (reasons.empty() ? "" : "; ") + failure;
        }
        return {std::nullopt, reasons, others_unchecked_after};
    }
    const auto& [integrated, gpu_id, name] = usable.front();
    const VshipBuildFacts& facts = vship_build_facts(build);
    const std::optional<GpuVendor> vendor =
        facts.vendor != GpuVendor::none ? std::optional(facts.vendor) : vulkan_vendor_of(name);
    VshipDevice device{std::string(facts.backend), name, gpu_id, library->version_text(), vendor, build};
    device.gpus = vulkan_gpus();
    return {device, ""};
}

namespace {

nlohmann::json gpu_json(const VulkanGpu& gpu) {
    return {{"name", gpu.name},
            {"vendor", gpu.vendor},
            {"driver_version", gpu.driver_version},
            {"driver_version_number", gpu.driver_version_number},
            {"driver_name", gpu.driver_name},
            {"driver_info", gpu.driver_info}};
}

VulkanGpu gpu_from(const nlohmann::json& text) {
    return {text.at("name").get<std::string>(),         text.at("vendor").get<std::string>(),
            text.at("driver_version_number").get<std::uint32_t>(), text.at("driver_version").get<std::string>(),
            text.at("driver_name").get<std::string>(),  text.at("driver_info").get<std::string>()};
}

}  // namespace

nlohmann::json vship_device_json(const VshipDevice& device) {
    nlohmann::json gpus = nlohmann::json::array();
    for (const VulkanGpu& gpu : device.gpus) {
        gpus.push_back(gpu_json(gpu));
    }
    return {{"backend", device.backend}, {"name", device.name},
            {"gpu_id", device.gpu_id},   {"version", device.version},
            {"vendor", vendor_text(device.vendor)}, {"build", std::string(vship_build_value(device.build))},
            {"gpus", gpus}};
}

std::optional<VshipDevice> vship_device_from(const nlohmann::json& text) {
    if (text.is_null()) {
        return std::nullopt;
    }
    VshipDevice device;
    text.at("backend").get_to(device.backend);
    text.at("name").get_to(device.name);
    text.at("gpu_id").get_to(device.gpu_id);
    text.at("version").get_to(device.version);
    device.vendor = vendor_from(text.at("vendor").get<std::string>());
    device.build = vship_build_from(text.value("build", std::string()));
    for (const nlohmann::json& gpu : text.value("gpus", nlohmann::json::array())) {
        device.gpus.push_back(gpu_from(gpu));
    }
    return device;
}

nlohmann::json vship_probe_result(const VshipProbe& probed) {
    nlohmann::json result{{"device", probed.device ? vship_device_json(*probed.device) : nlohmann::json()},
                          {"reason", probed.reason}};
    if (const std::optional<SkippedGpu>& failed_gpu = probed.others_unchecked_after) {
        result["others_unchecked_after"] = *failed_gpu;
    }
    return result;
}

std::pair<std::optional<VshipDevice>, std::string> detect_vship_device(VshipBuild build, const CancelToken& cancel) {
    // Cache one probe per build process-wide; concurrent callers wait on the same probe.
    ProbeState& state = probe_state(build);
    const std::unique_lock lock = lock_unless_cancelled(state.mutex, cancel);
    if (!state.probed) {
        bool failed = false;
        // Store result only after completion so a Cancelled probe remains uncached.
        std::pair<std::optional<VshipDevice>, std::string> probed;
        if (isolation_program()) {
            probed = probe_isolated(build, failed, cancel);
        } else {
            VshipProbe here = probe_vship_device(build);
            probed = {std::move(here.device), std::move(here.reason)};
        }
        if (build == VshipBuild::fast && !probed.first && isolation_program() &&
            vship_build_bundled(VshipBuild::stock)) {
            // If Vship-fast's shaders fail/crash on this driver, fall back to stock Vship 5.1.2.
            // Keep Vship-fast's failure reason if stock also finds no GPU.
            std::pair<std::optional<VshipDevice>, std::string> stock = detect_vship_device(VshipBuild::stock, cancel);
            if (stock.first) {
                app_log::write(app_log::Level::warning, "vml.vship",
                               "Vship-fast can use no GPU (" + probed.second + "); Vship 5.1.2 can");
                stock.first->fast_failure = probed.second;
                probed = std::move(stock);
            } else {
                failed = failed || vship_check_failed(VshipBuild::stock);
            }
        }
#ifdef __linux__
        // WSLg's Vulkan driver may lack mandatory 8-bit storage and
        // variable pointers even though the same board can run CUDA.
        // Keep explicitly chosen engines and the isolated worker unchanged.
        if (build == VshipBuild::fast && !probed.first && isolation_program()) {
            for (const auto fallback : {VshipBuild::cuda, VshipBuild::hip}) {
                if (!vship_build_bundled(fallback)) continue;
                auto result = detect_vship_device(fallback, cancel);
                if (result.first) {
                    app_log::write(app_log::Level::info, "vml.vship",
                                   "Vship Vulkan unavailable (" + probed.second + "), using " + vship_build_api(fallback));
                    probed = std::move(result);
                    break;
                }
                failed = failed || vship_check_failed(fallback);
            }
        }
#endif
        state.probed = std::move(probed);
        state.failed = failed && !state.probed->first;
        state.probed_at = std::chrono::steady_clock::now();
        const auto& [device, reason] = *state.probed;
        if (device) {
            app_log::write(app_log::Level::info, "vml.vship",
                           vship_build_name(*device) + (vship_build_on_vulkan(device->build) ? " (Vulkan)" : "") +
                               " GPU: " + device->name);
            if (vship_build_on_vulkan(device->build)) {
                note_vulkan_proven();
            }
        } else {
            app_log::write(app_log::Level::warning, "vml.vship",
                           std::string(vship_build_label(build)) + " GPU unavailable: " + reason);
        }
        {
            const std::lock_guard known_lock(state.known_mutex);
            state.known = state.probed;
        }
        ProbeListener& listener = probe_listener();
        const std::lock_guard listener_lock(listener.mutex);
        if (listener.on_finished) {
            listener.on_finished();
        }
    }
    return *state.probed;
}

bool vship_check_failed(VshipBuild build) {
    ProbeState& state = probe_state(build);
    const std::lock_guard lock(state.mutex);
    return state.probed && state.failed;
}

void on_vship_probe_finished(std::function<void()> callback) {
    ProbeListener& listener = probe_listener();
    const std::lock_guard lock(listener.mutex);
    listener.on_finished = std::move(callback);
}

std::optional<std::pair<std::optional<VshipDevice>, std::string>> known_vship_device(VshipBuild build) {
    ProbeState& state = probe_state(build);
    const std::lock_guard lock(state.known_mutex);
    return state.known;
}

bool vship_probe_ready(VshipBuild build) {
    ProbeState& state = probe_state(build);
    const std::unique_lock lock(state.mutex, std::try_to_lock);
    return lock.owns_lock() && state.probed.has_value();
}

void forget_failed_vship_probe() {
    for (const VshipBuild build : vship_builds) {
        ProbeState& state = probe_state(build);
        const std::lock_guard lock(state.mutex);
        if (state.probed && !state.probed->first &&
            std::chrono::steady_clock::now() - state.probed_at >= failed_probe_retry) {
            state.probed.reset();
        }
    }
}

VshipBuild vship_build_in_use(VshipBuild chosen) {
    if (chosen == VshipBuild::fast) {
        const auto known = known_vship_device(VshipBuild::fast);
        if (known && known->first) {
            return known->first->build;
        }
    }
    return chosen;
}

// ------------------------------------------------------------- frame layouts

VshipImageFormat::Layout VshipImageFormat::frame_layout(int width, int height) const {
    const std::size_t sample_bytes = wide() ? 2 : 1;
    const auto w = static_cast<std::size_t>(width), h = static_cast<std::size_t>(height);
    Layout layout;
    if (family == 1) {
        layout.plane_bytes = {w * h * sample_bytes, w * h * sample_bytes, w * h * sample_bytes};
        const auto stride = static_cast<std::int64_t>(w * sample_bytes);
        layout.strides = {stride, stride, stride};
    } else {
        const std::size_t chroma_width = (w + (std::size_t{1} << subw) - 1) >> subw;
        const std::size_t chroma_height = (h + (std::size_t{1} << subh) - 1) >> subh;
        const std::size_t chroma = chroma_width * chroma_height * sample_bytes;
        layout.plane_bytes = {w * h * sample_bytes, chroma, chroma};
        layout.strides = {static_cast<std::int64_t>(w * sample_bytes),
                          static_cast<std::int64_t>(chroma_width * sample_bytes),
                          static_cast<std::int64_t>(chroma_width * sample_bytes)};
    }
    layout.frame_bytes = layout.plane_bytes[0] + layout.plane_bytes[1] + layout.plane_bytes[2];
    return layout;
}

bool VshipImageFormat::wide() const { return sample != sample_of(8); }

VshipImageFormat vship_image_format(const VideoInfo& info) {
    const std::string name = ascii_lower(python_strip(info.pix_fmt));
    if (name == "nv12" || name == "nv21") {
        return format_yuv("420", 8);
    }
    static const std::map<std::string, std::pair<std::string, int>, std::less<>> semi_planar{
        {"p010le", {"420", 10}}, {"p010be", {"420", 10}}, {"p012le", {"420", 12}}, {"p016le", {"420", 16}},
        {"p016be", {"420", 16}}, {"nv16", {"422", 8}},     {"p210le", {"422", 10}}, {"p212le", {"422", 12}},
        {"p216le", {"422", 16}}, {"nv24", {"444", 8}},     {"p410le", {"444", 10}}, {"p412le", {"444", 12}},
        {"p416le", {"444", 16}},
    };
    if (const auto found = semi_planar.find(name); found != semi_planar.end()) {
        return format_yuv(found->second.first, found->second.second);
    }
    std::smatch match;
    // Planar YUV: yuv, yuvj (full range if untagged), and yuva (alpha dropped).
    static const std::regex yuv("yuv(j|a)?(410|411|420|422|440|444)p(?:(9|10|12|14|16)(?:le|be)?)?");
    if (std::regex_match(name, match, yuv)) {
        VshipImageFormat image = format_yuv(match[2].str(), match[3].matched ? std::stoi(match[3].str()) : 8);
        image.full_range = match[1].matched && match[1].str() == "j";
        return image;
    }
    // Grayscale (e.g., monochrome AV1): preserve luma and synthesize neutral 4:2:0 chroma.
    static const std::regex gray("gray(?:(9|10|12|14|16)(?:le|be)?)?");
    if (std::regex_match(name, match, gray)) {
        return format_yuv("420", match[1].matched ? std::stoi(match[1].str()) : 8);
    }
    int depth = 0;
    static const std::regex planar_rgb("gbra?p(?:(9|10|12|14|16)(?:le|be)?)?");
    static const std::vector<std::string> rgb8{"rgb24", "bgr24", "rgba", "bgra", "argb",
                                               "abgr",  "rgb0",  "bgr0", "0rgb", "0bgr"};
    static const std::vector<std::string> rgb16{"rgb48le",   "rgb48be",   "bgr48le",   "bgr48be",
                                                "rgba64le",  "rgba64be",  "bgra64le",  "bgra64be"};
    if (std::regex_match(name, match, planar_rgb)) {
        depth = match[1].matched ? std::stoi(match[1].str()) : 8;
    } else if (std::find(rgb8.begin(), rgb8.end(), name) != rgb8.end()) {
        depth = 8;
    } else if (std::find(rgb16.begin(), rgb16.end(), name) != rgb16.end()) {
        depth = 16;
    } else {
        throw VshipUnavailableError("The GPU metrics cannot read the decoded pixel format " +
                                    (info.pix_fmt.empty() ? std::string("(unknown)") : info.pix_fmt) + ".");
    }
    VshipImageFormat image;
    image.pixel_format = "gbrp" + (depth > 8 ? std::to_string(depth) + "le" : std::string());
    image.family = 1;
    image.sample = sample_of(depth);
    image.full_range = true;
    image.plane_order = {2, 0, 1};
    return image;
}

std::optional<std::pair<VshipImageFormat, std::string>> passthrough_format(const VideoInfo& info,
                                                                           const std::optional<std::string>& hwaccel) {
    if (!hwaccel || hwaccel->empty()) {
        return std::nullopt;
    }
    const VshipImageFormat image = vship_image_format(info);
    const std::string native = hw_native_format(info.pix_fmt);
    if (image.pixel_format == "yuv420p" && native == "nv12") {
        return std::pair(image, std::string("nv12"));
    }
    // P010 stores 10-bit samples in the high bits of uint16. For limited range, declaring it
    // as 16-bit to Vship is exact: (v << 6) / 256 == v / 4. Full range divides by (2^depth - 1)
    // and would differ, so passthrough is restricted to limited range.
    const std::string range = ascii_lower(info.color_range);
    if (image.pixel_format == "yuv420p10le" && native == "p010le" && !image.full_range && !is_full_range_name(range)) {
        VshipImageFormat sixteen = format_yuv("420", 16);
        return std::pair(sixteen, std::string("p010le"));
    }
    return std::nullopt;
}

namespace {

// Maps FFmpeg chroma location string to Vship_ChromaLocation_t (defaults to left; bottom/bottom-left unsupported).
std::optional<int> vship_siting(const std::string& location) {
    std::string name = ascii_lower(location.empty() ? "left" : location);
    std::erase(name, '-');
    static const std::map<std::string, int, std::less<>> locations{
        {"left", 0}, {"center", 1}, {"topleft", 2}, {"top", 3}, {"unspecified", 0}, {"unknown", 0}};
    const auto found = locations.find(name);
    return found == locations.end() ? std::nullopt : std::optional(found->second);
}

bool siting_given(const std::string& location) {
    const std::string name = ascii_lower(location);
    return !name.empty() && name != "unspecified" && name != "unknown";
}

}  // namespace

std::pair<std::string, std::string> shared_chroma_location(const std::string& source, const std::string& distorted) {
    const bool source_given = siting_given(source);
    const bool distorted_given = siting_given(distorted);
    return {source_given || !distorted_given ? source : distorted,
            distorted_given || !source_given ? distorted : source};
}

bool chroma_location_shared(const std::string& source, const std::string& distorted) {
    const auto [source_read, distorted_read] = shared_chroma_location(source, distorted);
    return vship_siting(source_read) != vship_siting(source) || vship_siting(distorted_read) != vship_siting(distorted);
}

vship_api::Colorspace vship_colorspace(const VideoInfo& info, const VshipImageFormat& image, int width, int height) {
    VideoColour colour;
    try {
        colour = video_colour(info, image.family == 1, image.full_range);
    } catch (const UnsupportedColourError& error) {
        const std::string& kind = error.kind();
        throw VshipUnavailableError(
            kind == "matrix"      ? "Vship does not support the " + error.value() + " color matrix."
            : kind == "transfer"  ? "Vship does not support the " + error.value() + " transfer function."
            : kind == "primaries" ? "Vship does not support the " + error.value() + " color primaries."
                                  : "Vship does not support the " + error.value() + " range tag.");
    }
    const std::optional<int> siting = vship_siting(info.chroma_location);
    if (!siting) {
        throw VshipUnavailableError("Vship does not support " + info.chroma_location + " chroma siting.");
    }
    vship_api::Colorspace space;
    space.width = width;
    space.height = height;
    space.target_width = -1;
    space.target_height = -1;
    space.sample = image.sample;
    space.range = colour.full_range ? 1 : 0;
    space.subsampling = {image.subw, image.subh};
    space.chromaLocation = *siting;
    space.colorFamily = image.family;
    space.YUVMatrix = colour.matrix;
    space.transferFunction = colour.transfer;
    space.primaries = colour.primaries;
    return space;
}

std::pair<std::pair<int, int>, std::pair<int, int>> vship_scaled_sizes(const VideoInfo& source,
                                                                       const VideoInfo& distorted,
                                                                       ScaleDirection direction,
                                                                       const std::optional<CropBox>& source_crop,
                                                                       const std::optional<CropBox>& distorted_crop) {
    const Size source_size = content_size(source, source_crop);
    const Size distorted_size = content_size(distorted, distorted_crop);
    if (source_size == distorted_size) {
        return {source_size, distorted_size};
    }
    if (direction == ScaleDirection::distorted_to_source) {
        return {source_size, source_size};
    }
    return {distorted_size, distorted_size};
}

std::string vship_filter_chain(const VideoInfo& info, const std::optional<CropBox>& crop,
                               std::pair<int, int> target_size, const std::string& pixel_format, int step,
                               const std::string& algorithm, const std::optional<std::string>& hwaccel,
                               Rational numbered_at, bool full_range) {
    std::vector<std::string> operations = numbering_filters(numbered_at);
    if (step > 1) {
        // Place select before hwdownload/crop/scale to skip work on dropped frames; later filters don't drop frames.
        operations.push_back("select=not(mod(n\\," + std::to_string(step) + "))");
    }
    if (hwaccel && !hwaccel->empty()) {
        // Download hardware frames in their native layout so crop/scale/format match software decode.
        operations.push_back("hwdownload,format=" + hw_native_format(info.pix_fmt));
    }
    if (const std::optional<std::string> scale = size_change_scale(info, algorithm)) {
        operations.push_back(*scale);  // Normalize mid-stream resolution changes first (size_changes.h).
    }
    if (crop && !crop->is_noop(info.frame_size().first, info.frame_size().second)) {
        operations.push_back(crop->as_filter());
    }
    const auto scale_to = [&](std::pair<int, int> size) {
        operations.push_back("scale=" + std::to_string(size.first) + ":" + std::to_string(size.second) +
                             ":flags=" + algorithm);
    };
    if (info.resample_via) {
        // Resolution test (downscale then upscale): convert out of NV12 first because swscale
        // scales NV12 differently from planar YUV.
        operations.push_back("format=" + pixel_format);
        scale_to(*info.resample_via);
        scale_to(target_size);
    } else if (content_size(info, crop) != target_size) {
        scale_to(target_size);
    }
    if (full_range) {
        // Prevent FFmpeg from silently converting full-range gray to limited range when adding
        // 4:2:0 chroma; full-range YUV/NV12 are unaffected.
        operations.push_back("scale=out_range=pc");
    }
    operations.push_back("format=" + pixel_format);
    std::string chain;
    for (const std::string& operation : operations) {
        chain += (chain.empty() ? "" : ",") + operation;
    }
    return chain;
}

std::vector<std::string> vship_piped_as(const std::string& pixel_format) {
    // Prefer yuv4mpegpipe for supported planar YUV formats: it writes frame planes directly
    // without rawvideo's extra packet copy (~23 ms vs 35 ms FFmpeg CPU/frame at 4K 10-bit).
    static const std::regex y4m("yuv(411|420|422|444)p(?:(9|10|12|14|16)le)?");
    if (std::regex_match(pixel_format, y4m)) {
        return {"-pix_fmt", pixel_format, "-f", "yuv4mpegpipe", "-strict", "-1", "pipe:1"};
    }
    return {"-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1"};
}

}  // namespace vml
