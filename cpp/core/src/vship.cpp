#include "vml/vship.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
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
#include "vml/model_select.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// Whether the app bundles Vship's builds for this system: Windows', and
// macOS's Vulkan build on MoltenVK (scripts/build_vship_macos.sh).
#if defined(_WIN32) || defined(__APPLE__)
constexpr bool vship_bundled = true;
#else
constexpr bool vship_bundled = false;
#endif

// The build the metrics run on, in tools/vship/vulkan: Vship-fast's Vulkan
// build (scripts/build_vship_vulkan.ps1), whose metrics compute as libjxl's
// and pycvvdp's do, and the fastest: on an RTX 5090, over 600 pairs of 4K
// 10-bit frames, it scored SSIMULACRA2, Butteraugli and CVVDP together at
// 45 pairs a second, where Vship 5.1.2 scored 36 with CUDA and 35 with
// Vulkan. In tools/vship/vship51, stock Vship 5.1.2's Vulkan build (v2.1's),
// which a metric Vship-fast failed is calculated with again. In tools/vship/hip
// and cuda, Vship's own releases for a GPU whose Vulkan driver has problems:
// 5.1.1's HIP, as 5.1.2 has none, and 5.1.2's CUDA (v2.0's).
const char* vship_folder(VshipBuild build) {
    switch (build) {
    case VshipBuild::stock:
        return "vship51";
    case VshipBuild::hip:
        return "hip";
    case VshipBuild::cuda:
        return "cuda";
    default:
        return "vulkan";
    }
}

// The API a build runs on, as scores record it.
const char* vship_backend(VshipBuild build) {
    return build == VshipBuild::hip ? "hip" : build == VshipBuild::cuda ? "cuda" : "vulkan";
}
// Whose GPU a HIP or CUDA build needs, for the reason it will not load elsewhere.
std::string vship_needs(VshipBuild build) {
    return build == VshipBuild::hip ? " (it needs an AMD GPU and its driver)"
           : build == VshipBuild::cuda ? " (it needs an NVIDIA GPU and its driver)"
                                       : "";
}

// The largest frame, in pixels, a (GPU maker, metric) combination is given,
// with the GPUs it covers for the reason shown. Vship 5.1.2's Vulkan
// CVVDP hung Intel's GPU above 1080p (a Core Ultra 9 285K: Windows reset
// the GPU after 3 to 6 4K frames; 1920x1080 scored all 240). Vship-fast's
// is kept to the same limit: it has not been tried there, as a hang resets
// the GPU.
struct PixelLimit {
    GpuVendor vendor;
    const char* metric;
    long long pixels;
    const char* gpus;
};
const std::vector<PixelLimit> gpu_pixel_limits{
    {GpuVendor::intel, "cvvdp", 1920LL * 1080, "Intel GPUs above 1920x1080"},
};

// Vship_Sample_t for each integer bit depth. Vship takes any of these for
// any chroma subsampling; the layouts are FFmpeg's.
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

// Subsampling shifts (width, height) of FFmpeg's planar YUV layouts. 4:1:0
// (yuv410p) has one chroma sample per 4x4 block, so (2, 2): not (2, 1) as
// FFVship 5.1.1 has it (Vship issue 21), which reads chroma planes twice
// the height FFmpeg wrote.
std::pair<int, int> subsampling_of(const std::string& sampling) {
    static const std::map<std::string, std::pair<int, int>, std::less<>> shifts{
        {"410", {2, 2}}, {"411", {2, 0}}, {"420", {1, 1}}, {"422", {1, 0}}, {"440", {0, 1}}, {"444", {0, 0}}};
    return shifts.at(sampling);
}

// The planar YUV format for a subsampling ("420") and bit depth.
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

// ----------------------------------------------------- the Vulkan loader

// Vulkan's structures for starting an instance, as vulkan_core.h lays them
// out, to ask the loader before Vship's Vulkan build is loaded.
struct VkApplicationInfo {
    int sType = 0;  // VK_STRUCTURE_TYPE_APPLICATION_INFO
    const void* pNext = nullptr;
    const char* pApplicationName = "VideoMetricsLab";
    std::uint32_t applicationVersion = 1;
    const char* pEngineName = nullptr;
    std::uint32_t engineVersion = 0;
    std::uint32_t apiVersion = 1u << 22;  // Vulkan 1.0
};

struct VkInstanceCreateInfo {
    int sType = 1;  // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    const void* pNext = nullptr;
    std::uint32_t flags = 0;
    const VkApplicationInfo* pApplicationInfo = nullptr;
    std::uint32_t enabledLayerCount = 0;
    const char* const* ppEnabledLayerNames = nullptr;
    std::uint32_t enabledExtensionCount = 0;
    const char* const* ppEnabledExtensionNames = nullptr;
};

// Vulkan's versions as VK_MAKE_API_VERSION packs them.
constexpr std::uint32_t vulkan_1_0 = 1u << 22;
constexpr std::uint32_t vulkan_1_2 = (1u << 22) | (2u << 12);

// The offsets of what the GPU description reads, as vulkan_core.h lays the
// structures out. VkPhysicalDeviceProperties: apiVersion, driverVersion,
// vendorID, deviceID, deviceType (4 bytes each), then deviceName[256].
// VkPhysicalDeviceProperties2: sType, the pNext pointer (8-aligned), then
// VkPhysicalDeviceProperties. VkPhysicalDeviceDriverProperties: sType, pNext,
// driverID, then driverName[256] and driverInfo[256].
constexpr std::size_t driver_version_at = 4;
constexpr std::size_t vendor_id_at = 8;
constexpr std::size_t device_name_at = 20;
constexpr std::size_t driver_name_at = 20;
constexpr std::size_t driver_info_at = driver_name_at + 256;
constexpr int physical_device_properties_2 = 1000059001;      // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
constexpr int physical_device_driver_properties = 1000196000;  // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES

std::uint32_t read_u32(const unsigned char* bytes) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes, sizeof value);
    return value;
}

// A NUL-terminated text of at most 256 bytes, as Vulkan's names are.
std::string read_name(const unsigned char* bytes) {
    const char* text = reinterpret_cast<const char*>(bytes);
    return replace_invalid_utf8(std::string(text, strnlen(text, 256)));
}

// The maker of a GPU with this PCI vendor ID, or the ID in hex.
std::string gpu_maker_name(std::uint32_t vendor) {
    switch (vendor) {
    case 0x10DE:
        return "NVIDIA";
    case 0x1002:
    case 0x1022:
        return "AMD";
    case 0x8086:
        return "Intel";
    case 0x106B:
        return "Apple";
    default: {
        char hex[16];
        std::snprintf(hex, sizeof hex, "0x%04X", vendor);
        return hex;
    }
    }
}

// The Vulkan loader, with an instance started, or why not. `api_version` is
// the Vulkan the instance asks for: 1.0 for whether a GPU is usable, which
// every driver answers.
class VulkanLoader {
public:
    explicit VulkanLoader(std::uint32_t api_version = vulkan_1_0) {
#ifdef __APPLE__
        // macOS has no Vulkan of its own: the app bundles Khronos' loader with
        // MoltenVK, Vulkan on Metal, as its driver, which Vship is linked to,
        // and loads the loader by its path.
        const std::filesystem::path vulkan = vulkan_library_path();
        try {
            library_.emplace(vulkan);
        } catch (const platform::LibraryError&) {
            problem_ = "Vulkan (MoltenVK) is not bundled (" + platform::path_text(vulkan.filename()) +
                       " was not found)";
            return;
        }
#else
#ifdef _WIN32
        const std::string loader = "vulkan-1.dll";
#else
        const std::string loader = "libvulkan.so.1";
#endif
        try {
            library_.emplace(platform::DynamicLibrary::system(loader));
        } catch (const platform::LibraryError&) {
            problem_ = "no Vulkan driver is installed (" + loader + " was not found)";
            return;
        }
#endif
        create_ = library_->function<int (*)(const VkInstanceCreateInfo*, const void*, void**)>("vkCreateInstance");
        enumerate_ =
            library_->function<int (*)(void*, std::uint32_t*, void**)>("vkEnumeratePhysicalDevices");
        properties_ = library_->function<void (*)(void*, void*)>("vkGetPhysicalDeviceProperties");
        destroy_ = library_->function<void (*)(void*, const void*)>("vkDestroyInstance");
        if (api_version >= vulkan_1_2) {
            // Core since Vulkan 1.1; a loader without it gives no driver names.
            properties2_ = reinterpret_cast<void (*)(void*, void*)>(library_->find("vkGetPhysicalDeviceProperties2"));
        }
        VkApplicationInfo application;
        application.apiVersion = api_version;
        VkInstanceCreateInfo info;
        info.pApplicationInfo = &application;
#ifdef __APPLE__
        // MoltenVK is a portability driver: the loader shows its GPUs only to
        // an instance that asks for them, as Vship's does.
        static const char* const portability = "VK_KHR_portability_enumeration";
        info.flags = 0x00000001;  // VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &portability;
#endif
        const int result = create_(&info, nullptr, &instance_);
        if (result != 0) {
            instance_ = nullptr;
            problem_ = "no Vulkan driver answered (VkResult " + std::to_string(result) + ")";
        }
    }

    ~VulkanLoader() {
        if (instance_ != nullptr) {
            destroy_(instance_, nullptr);
        }
    }

    VulkanLoader(const VulkanLoader&) = delete;
    VulkanLoader& operator=(const VulkanLoader&) = delete;

    // Why no GPU is usable through Vulkan here, or nothing if one is.
    std::optional<std::string> unavailable() {
        if (problem_) {
            return problem_;
        }
        if (devices().empty()) {
            return "no GPU with a Vulkan driver was found";
        }
        return std::nullopt;
    }

    // Who made the GPU called `name` (Vship names a GPU by its
    // VkPhysicalDeviceProperties.deviceName): GpuVendor::none for another
    // maker, nothing if no GPU has the name.
    std::optional<GpuVendor> vendor_of(const std::string& name) {
        if (problem_) {
            return std::nullopt;
        }
        for (void* device : devices()) {
            std::array<unsigned char, 1024> properties{};  // VkPhysicalDeviceProperties, 824 bytes
            properties_(device, properties.data());
            if (read_name(properties.data() + device_name_at) == name) {
                return vendor_of_pci_id(read_u32(properties.data() + vendor_id_at));
            }
        }
        return std::nullopt;
    }

    // Each GPU the loader lists, with its driver.
    std::vector<VulkanGpu> gpus() {
        std::vector<VulkanGpu> found;
        if (problem_) {
            return found;
        }
        for (void* device : devices()) {
            std::array<unsigned char, 1024> properties{};
            properties_(device, properties.data());
            VulkanGpu& gpu = found.emplace_back();
            gpu.name = read_name(properties.data() + device_name_at);
            const std::uint32_t vendor = read_u32(properties.data() + vendor_id_at);
            gpu.vendor = gpu_maker_name(vendor);
            gpu.driver_version_number = read_u32(properties.data() + driver_version_at);
#ifdef _WIN32
            constexpr bool windows = true;
#else
            constexpr bool windows = false;
#endif
            gpu.driver_version = driver_version_text(vendor, gpu.driver_version_number, windows);
            if (read_u32(properties.data()) >= vulkan_1_2) {  // the GPU's own Vulkan (apiVersion)
                add_driver_names(device, gpu);
            }
        }
        return found;
    }


private:
    // The driver's own name and version text (VkPhysicalDeviceDriverProperties,
    // core in Vulkan 1.2), where the instance has the call. Asked through
    // VkPhysicalDeviceProperties2 with the driver's structure chained to it.
    void add_driver_names(void* device, VulkanGpu& gpu) {
        if (properties2_ == nullptr) {
            return;
        }
        alignas(8) std::array<unsigned char, 1024> properties2{};  // 16 + 824 bytes
        alignas(8) std::array<unsigned char, 600> driver{};        // 536 bytes
        void* chained = driver.data();
        std::memcpy(properties2.data(), &physical_device_properties_2, sizeof(int));
        std::memcpy(properties2.data() + 8, &chained, sizeof chained);  // pNext
        std::memcpy(driver.data(), &physical_device_driver_properties, sizeof(int));
        properties2_(device, properties2.data());
        gpu.driver_name = read_name(driver.data() + driver_name_at);
        gpu.driver_info = read_name(driver.data() + driver_info_at);
    }

    std::vector<void*> devices() {
        std::uint32_t count = 0;
        if (enumerate_(instance_, &count, nullptr) != 0 || count == 0) {
            return {};
        }
        std::vector<void*> found(count);
        enumerate_(instance_, &count, found.data());
        found.resize(count);
        return found;
    }

    std::optional<platform::DynamicLibrary> library_;
    std::optional<std::string> problem_;
    int (*create_)(const VkInstanceCreateInfo*, const void*, void**) = nullptr;
    int (*enumerate_)(void*, std::uint32_t*, void**) = nullptr;
    void (*properties_)(void*, void*) = nullptr;
    void (*properties2_)(void*, void*) = nullptr;  // only on an instance of Vulkan 1.2
    void (*destroy_)(void*, const void*) = nullptr;
    void* instance_ = nullptr;
};

// ----------------------------------------------------- the loaded library

// The library once this process has loaded it, kept until it ends: a
// library that started a GPU driver is never unloaded, as Python's ctypes
// never unloads one.
struct LoadedLibrary {
    std::mutex mutex;
    std::unique_ptr<VshipLibrary> library;
    VshipBuild build = VshipBuild::fast;
};

LoadedLibrary& loaded_library() {
    static LoadedLibrary loaded;
    return loaded;
}

// The API's functions, all of which a library must have.
constexpr std::array<const char*, 13> api_functions{
    "Vship_GetVersion",         "Vship_GetDeviceCount",         "Vship_GetDeviceInfo",
    "Vship_GPUFullCheck",       "Vship_GetErrorMessage",        "Vship_GetDetailedLastError",
    "Vship_PinnedMalloc2",      "Vship_PinnedFree2",            "Vship_InitHandler",
    "Vship_FreeHandler",        "Vship_ComputeHandler",         "Vship_GetDetailedLastErrorHandler",
    "Vship_ResetScore",
};

// A build without Vship 5.1's API, refused by the probe.
class OldVshipError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

bool has_api(const platform::DynamicLibrary& library) {
    return std::all_of(api_functions.begin(), api_functions.end(),
                       [&library](const char* name) { return library.find(name) != nullptr; });
}

// The library this process has loaded, or else `load`ed and kept: of the
// build asked for, as a process keeps only one.
const VshipLibrary& kept_library(const std::function<platform::DynamicLibrary()>& load, VshipBuild build) {
    LoadedLibrary& loaded = loaded_library();
    const std::lock_guard lock(loaded.mutex);
    if (!loaded.library) {
        loaded.library = std::make_unique<VshipLibrary>(load());
        loaded.build = build;
    } else if (loaded.build != build) {
        throw VshipUnavailableError("this process has loaded " + std::string(vship_build_label(loaded.build)) +
                                    " already");
    }
    return *loaded.library;
}

// ----------------------------------------------------- the probe's state

// One Vship build's probe (detect_vship_device).
struct ProbeState {
    std::timed_mutex mutex;  // held for the whole of a probe
    std::optional<std::pair<std::optional<VshipDevice>, std::string>> probed;
    bool failed = false;  // no GPU, as a check crashed or failed (vship_check_failed)
    std::chrono::steady_clock::time_point probed_at;
    // The last finished probe's result, under a lock of its own that a probe
    // in progress does not hold (known_vship_device).
    std::mutex known_mutex;
    std::optional<std::pair<std::optional<VshipDevice>, std::string>> known;
};

// Who is told as either build's probe finishes (on_vship_probe_finished).
struct ProbeListener {
    std::mutex mutex;
    std::function<void()> on_finished;
};

// How long a probe that found no GPU is kept before a run probes again
// (forget_failed_vship_probe).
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

// The probe, in a process of its own (a crash there would end the run:
// Vship 5.1.1's Vulkan build crashed as it closed, on a PC whose only GPU
// is Intel's). Any failure is an answer, no GPU, as VMAF's and VMAF v1's
// probes take one: one that escaped would leave the probe unasked, and a
// run that waits for it (MainWindow::wait_for_gpu_checks) asking again for
// good. `failed` is set when the probe
// crashed or failed rather than answering. A probe stopped by `cancel` (the
// run's Cancel, or the app ending: stop_gpu_probes) is no answer: Cancelled
// goes on.
// A crash on one GPU's check (its driver's fault) leaves the others: the
// probe runs again without the GPU it said it was checking, which the
// answer's reason then names. So it does after a check that failed where the
// build can check no other GPU in the same process
// (VshipProbe::others_unchecked_after). A pass found so is saved for the first
// request too (gpu_check_key), so the next start does not crash or fail on
// that GPU again.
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
                if (!is_skipped(failed_gpu.first)) {  // each round leaves out one more, so they end
                    app_log::write(app_log::Level::warning, "vml.perceptual_vship",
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
            app_log::write(app_log::Level::warning, "vml.perceptual_vship",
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

VshipLibrary::VshipLibrary(platform::DynamicLibrary loaded) : library(std::move(loaded)) {
    if (!has_api(library)) {
        throw VshipUnavailableError(platform::path_text(library.path()) + " is older than Vship 5.1");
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

namespace {

// The bundled Vulkan's folder (macOS).
std::filesystem::path vulkan_folder() { return resource_folder() / "tools" / "vulkan"; }

}  // namespace

void point_vulkan_at_bundled_moltenvk() {
#ifdef __APPLE__
    // The loader's driver is MoltenVK, from its manifest beside it, which says
    // only its errors on standard error. Its fast math stays on its default,
    // on demand: Vship-fast turns it off in the kernels that need Metal's safe
    // math and keeps it in CVVDP's and its YUV-to-RGB step (an M1 Pro: CVVDP
    // 1.24x faster than with it off everywhere, scores within 2e-6;
    // libvmaf-fast's Vulkan VMAF the same to the byte either way). A value the
    // user set stays (setenv's 0), the loader's older name for its drivers
    // (VK_ICD_FILENAMES) too, which VK_DRIVER_FILES would otherwise override.
    if (std::getenv("VK_ICD_FILENAMES") == nullptr) {
        setenv("VK_DRIVER_FILES", platform::path_text(vulkan_folder() / "MoltenVK_icd.json").c_str(), 0);
    }
    setenv("MVK_CONFIG_LOG_LEVEL", "1", 0);
#endif
}

std::filesystem::path vulkan_library_path() { return vulkan_folder() / "libvulkan.1.dylib"; }

std::filesystem::path vship_library_path(VshipBuild build) {
    return resource_folder() / "tools" / "vship" / vship_folder(build) / platform::shared_library_name("libvship");
}

std::string vship_build_api(VshipBuild build) {
    return build == VshipBuild::hip ? "HIP" : build == VshipBuild::cuda ? "CUDA" : "Vulkan";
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

VshipBuild default_vship_build(std::string_view setting) {
    const VshipBuild chosen = vship_build_from(setting);
    return vship_build_bundled(chosen) ? chosen : VshipBuild::fast;
}

const VshipLibrary& vship_library(VshipBuild build) {
    try {
        return kept_library([build] { return platform::DynamicLibrary(vship_library_path(build)); }, build);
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

std::string vship_build_name(const VshipDevice& device) {
    switch (device.build) {
    case VshipBuild::stock:
        return "Vship " + device.version;
    case VshipBuild::hip:
        return "Vship " + device.version + " HIP";
    case VshipBuild::cuda:
        return "Vship " + device.version + " CUDA";
    default:
        return "Vship-fast " + device.version;
    }
}

VshipProbe probe_vship_device(VshipBuild build, const SkippedGpus& skipped,
                              const std::function<void(int gpu_id, const std::string& name)>& checking) {
    // The rest is built on every system all the same, so that it stays
    // ready for the builds of the others.
    if constexpr (!vship_bundled) {
        return {std::nullopt, "Vship GPU acceleration is only bundled for Windows and macOS."};
    }
    const std::string api = vship_build_api(build);
    const std::filesystem::path path = vship_library_path(build);
    std::error_code missing;
    if (!std::filesystem::is_regular_file(path, missing)) {
        return {std::nullopt, (build == VshipBuild::stock ? "stock Vship's " : "Vship's ") + api + " library is missing"};
    }
    if (vship_build_on_vulkan(build)) {
        if (const std::optional<std::string> unavailable = VulkanLoader().unavailable()) {
            return {std::nullopt, "Vulkan: " + *unavailable};
        }
    }
    const VshipLibrary* library = nullptr;
    try {
        library = &kept_library(
            [&path, &api] {
                platform::DynamicLibrary loaded(path);
                if (!has_api(loaded)) {
                    throw OldVshipError("Vship's " + api + " library is older than 5.1");
                }
                return loaded;
            },
            build);
    } catch (const OldVshipError& error) {
        return {std::nullopt, error.what()};
    } catch (const VshipUnavailableError& error) {  // the other build is loaded in this process
        return {std::nullopt, error.what()};
    } catch (const platform::LibraryError& error) {
        return {std::nullopt, "Vship's " + api + " library could not be loaded" + vship_needs(build) + ": " + error.what()};
    }
    int count = 0;
    if (const int error = library->get_device_count(&count); error != 0) {
        return {std::nullopt, api + ": " + library->message(error)};
    }
    // (integrated, number, name): a discrete GPU first, then Vship's order.
    // Each GPU's details first, which ask the driver nothing of its compiler,
    // then the checks in that order until one passes.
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
        candidates.emplace_back(info.integrated != 0, gpu_id,
                                name.empty() ? api + " GPU " + std::to_string(gpu_id) : name);
    }
    std::sort(candidates.begin(), candidates.end());
    // A chosen GPU (gpu_choice.h) is the only one checked: one that fails its
    // check leaves this build no GPU rather than taking another (the one the
    // choice keeps free, say).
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
    // A GPU whose check crashed an earlier probe, or failed in one that could
    // check no other after it (VshipProbe::others_unchecked_after), is not
    // checked again (its reason is among the failures already).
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
    const vship_api::Version version = library->get_version();
    const std::optional<GpuVendor> vendor = build == VshipBuild::hip    ? std::optional(GpuVendor::amd)
                                            : build == VshipBuild::cuda ? std::optional(GpuVendor::nvidia)
                                                                        : VulkanLoader().vendor_of(name);
    VshipDevice device{vship_backend(build), name, gpu_id,
                       std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
                           std::to_string(version.minorMinor),
                       vendor, build};
    device.gpus = VulkanLoader(vulkan_1_2).gpus();
    if (device.gpus.empty()) {
        device.gpus = VulkanLoader().gpus();  // a driver that refuses an instance of Vulkan 1.2
    }
    return {device, ""};
}

std::string driver_version_text(std::uint32_t vendor_id, std::uint32_t version, bool windows) {
    char text[32];
    if (vendor_id == 0x10DE) {
        std::snprintf(text, sizeof text, "%u.%02u", (version >> 22) & 0x3FFu, (version >> 14) & 0xFFu);
    } else if (vendor_id == 0x8086 && windows) {
        std::snprintf(text, sizeof text, "%u.%u", version >> 14, version & 0x3FFFu);
    } else {
        std::snprintf(text, sizeof text, "%u.%u.%u", (version >> 22) & 0x7Fu, (version >> 12) & 0x3FFu,
                      version & 0xFFFu);
    }
    return text;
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
    // One probe of each build serves the whole process: callers that arrive
    // while it runs wait for it rather than starting their own.
    ProbeState& state = probe_state(build);
    const std::unique_lock lock = lock_unless_cancelled(state.mutex, cancel);
    if (!state.probed) {
        bool failed = false;
        // Kept only once whole: a probe cancelled (Cancelled, 5.1.2's below
        // too) leaves this build unasked, not without a GPU.
        std::pair<std::optional<VshipDevice>, std::string> probed;
        if (isolation_program()) {
            probed = probe_isolated(build, failed, cancel);
        } else {
            VshipProbe here = probe_vship_device(build);
            probed = {std::move(here.device), std::move(here.reason)};
        }
        if (build == VshipBuild::fast && !probed.first && isolation_program() &&
            vship_build_bundled(VshipBuild::stock)) {
            // Vship-fast compiles every shader as it starts on a GPU: one of
            // its own that the driver refuses, or crashes on, leaves it no
            // GPU where stock Vship 5.1.2 may have one. Its reason stays the
            // answer if 5.1.2 finds none either. 5.1.2's own probe answers,
            // so that it runs once for both builds.
            std::pair<std::optional<VshipDevice>, std::string> stock = detect_vship_device(VshipBuild::stock, cancel);
            if (stock.first) {
                app_log::write(app_log::Level::warning, "vml.perceptual_vship",
                               "Vship-fast can use no GPU (" + probed.second + "); Vship 5.1.2 can");
                stock.first->fast_failure = probed.second;
                probed = std::move(stock);
            } else {
                failed = failed || vship_check_failed(VshipBuild::stock);
            }
        }
        state.probed = std::move(probed);
        state.failed = failed && !state.probed->first;
        state.probed_at = std::chrono::steady_clock::now();
        const auto& [device, reason] = *state.probed;
        if (device) {
            app_log::write(app_log::Level::info, "vml.perceptual_vship",
                           vship_build_name(*device) + (vship_build_on_vulkan(device->build) ? " (Vulkan)" : "") +
                               " GPU: " + device->name);
            if (vship_build_on_vulkan(device->build)) {
                note_vulkan_proven();
            }
        } else {
            app_log::write(app_log::Level::warning, "vml.perceptual_vship",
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
    for (const VshipBuild build : {VshipBuild::fast, VshipBuild::stock, VshipBuild::hip, VshipBuild::cuda}) {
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
        if (known && known->first && known->first->build == VshipBuild::stock) {
            return VshipBuild::stock;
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
    // yuv, yuvj (full range when untagged) and yuva (alpha dropped).
    static const std::regex yuv("yuv(j|a)?(410|411|420|422|440|444)p(?:(9|10|12|14|16)(?:le|be)?)?");
    if (std::regex_match(name, match, yuv)) {
        VshipImageFormat image = format_yuv(match[2].str(), match[3].matched ? std::stoi(match[3].str()) : 8);
        image.full_range = match[1].matched && match[1].str() == "j";
        return image;
    }
    // Monochrome (AV1 can be): the luma as it is, with neutral chroma.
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
    // P010 keeps each 10-bit sample in the top bits of 16. Declared to Vship
    // as 16-bit and limited range, that is exactly the same picture: Vship
    // brings limited-range samples to 8-bit scale by dividing by
    // 2^(depth-8), so (v << 6) / 256 and v / 4 are the same float. Full
    // range divides by 2^depth - 1, where the two differ.
    const std::string range = ascii_lower(info.color_range);
    if (image.pixel_format == "yuv420p10le" && native == "p010le" && !image.full_range && !is_full_range_name(range)) {
        VshipImageFormat sixteen = format_yuv("420", 16);
        return std::pair(sixteen, std::string("p010le"));
    }
    return std::nullopt;
}

namespace {

// A chroma siting as Vship's Vship_ChromaLocation_t, which has no bottom or
// bottom-left siting; none given is read as left.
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
        // select comes before the rest, so that the frames it drops are not
        // downloaded, cropped or scaled. Nothing after it drops a frame, so n
        // counts the same frames wherever it stands.
        operations.push_back("select=not(mod(n\\," + std::to_string(step) + "))");
    }
    if (hwaccel && !hwaccel->empty()) {
        // A hardware-decoded surface is brought to system memory in its
        // native layout first; crop, scale and the final conversion then run
        // as they do for a software-decoded input, so the pictures Vship
        // scores do not depend on which decoder made them.
        operations.push_back("hwdownload,format=" + hw_native_format(info.pix_fmt));
    }
    if (const std::optional<std::string> scale = size_change_scale(info, algorithm)) {
        operations.push_back(*scale);  // every frame of a video whose size changes, first (size_changes.h)
    }
    if (crop && !crop->is_noop(info.frame_size().first, info.frame_size().second)) {
        operations.push_back(crop->as_filter());
    }
    const auto scale_to = [&](std::pair<int, int> size) {
        operations.push_back("scale=" + std::to_string(size.first) + ":" + std::to_string(size.second) +
                             ":flags=" + algorithm);
    };
    if (info.resample_via) {
        // A resolution test's picture: down, then back. Out of a GPU's NV12 first, as swscale scales NV12 otherwise
        // than planes (other pictures, other scores), and the two scales would stay in NV12 between them.
        operations.push_back("format=" + pixel_format);
        scale_to(*info.resample_via);
        scale_to(target_size);
    } else if (content_size(info, crop) != target_size) {
        scale_to(target_size);
    }
    if (full_range) {
        // FFmpeg brings full-range gray to the limited range as it gives it
        // chroma for Vship's 4:2:0 (and as scale resizes it), though Vship is
        // told it is full range: it read 30-219 where the video held 16-236.
        // Asked for the full range, the conversion keeps it; full-range 4:2:0,
        // NV12 and 4:2:0 with alpha kept theirs either way, and are untouched.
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
    // The planar layouts FFmpeg's YUV4MPEG muxer writes (with -strict -1
    // above 8 bits). YUV4MPEG holds the same planes as raw video, each frame
    // after a "FRAME" line, and FFmpeg writes it straight from its frames,
    // while the rawvideo encoder first copies every frame into a packet: on
    // a 4K 10-bit HEVC video, 23 ms of FFmpeg's CPU per frame against 35.
    static const std::regex y4m("yuv(411|420|422|444)p(?:(9|10|12|14|16)le)?");
    if (std::regex_match(pixel_format, y4m)) {
        return {"-pix_fmt", pixel_format, "-f", "yuv4mpegpipe", "-strict", "-1", "pipe:1"};
    }
    return {"-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1"};
}

}  // namespace vml
