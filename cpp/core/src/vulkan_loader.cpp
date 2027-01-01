#include "vml/vulkan_loader.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/platform/library.h"
#include "vml/gpu_choice.h"
#include "vml/platform/paths.h"
#include "vml/python_text.h"
#include "vml/resources.h"
#include "vml/video.h"
#include "vulkan_instance.h"

namespace vml {
VulkanLibrary open_vulkan_library() {
#ifdef __APPLE__
    const auto file = vulkan_library_path();
    try {
        return {platform::DynamicLibrary(file), true};
    } catch (const platform::LibraryError&) {
        throw platform::LibraryError("Vulkan (MoltenVK) is not bundled (" + platform::path_text(file.filename()) + " was not found)");
    }
#else
#ifdef _WIN32
    const std::string loader = "vulkan-1.dll";
#else
    const std::string loader = "libvulkan.so.1";
#endif
    try {
        return {platform::DynamicLibrary::system(loader), false};
    } catch (const platform::LibraryError&) {
        throw platform::LibraryError("no Vulkan driver is installed (" + loader + " was not found)");
    }
#endif
}

VulkanInstance::VulkanInstance(const VkApplicationInfo& application) {
    const auto& library = runtime_.library;
    const auto create = library.function<PFN_vkCreateInstance>("vkCreateInstance");
    const auto resolve = library.function<PFN_vkGetInstanceProcAddr>("vkGetInstanceProcAddr");
    // Resolve destruction before acquiring the handle. The other commands
    // are looked up for this instance and never shared with another loader.
    destroy_ = library.function<PFN_vkDestroyInstance>("vkDestroyInstance");
    VkInstanceCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &application;
    const char* portability = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    if (runtime_.portability) {
        info.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        info.enabledExtensionCount = 1;
        info.ppEnabledExtensionNames = &portability;
    }
    status_ = create(&info, nullptr, &instance_);
    if (status_ != VK_SUCCESS) {
        instance_ = VK_NULL_HANDLE;
        return;
    }
    enumerate_ = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(resolve(instance_, "vkEnumeratePhysicalDevices"));
    properties_ = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(resolve(instance_, "vkGetPhysicalDeviceProperties"));
    if (!enumerate_ || !properties_) {
        status_ = VK_ERROR_INITIALIZATION_FAILED;
        return;
    }
    if (application.apiVersion >= VK_API_VERSION_1_1) {
        properties2_ = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            resolve(instance_, "vkGetPhysicalDeviceProperties2"));
    }
}

VulkanInstance::~VulkanInstance() {
    if (instance_) {
        destroy_(instance_, nullptr);
    }
}

VkResult VulkanInstance::devices(std::vector<VkPhysicalDevice>& found) const {
    if (status_ != VK_SUCCESS) {
        found.clear();
        return status_;
    }
    return enumerate_vulkan_devices(
        [this](std::uint32_t* count, VkPhysicalDevice* devices) { return enumerate_(instance_, count, devices); }, found);
}

VkPhysicalDeviceProperties VulkanInstance::properties(VkPhysicalDevice device) const {
    VkPhysicalDeviceProperties properties{};
    properties_(device, &properties);
    return properties;
}

std::uint64_t VulkanInstance::adapter_luid(VkPhysicalDevice device) const {
    VkPhysicalDeviceIDProperties id{};
    id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 info{};
    info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    info.pNext = &id;
    if (!properties2(device, info) || !id.deviceLUIDValid) return 0;

    std::uint64_t luid;
    static_assert(sizeof(luid) == sizeof(id.deviceLUID));
    std::memcpy(&luid, id.deviceLUID, sizeof(luid));
    return luid;
}

bool VulkanInstance::properties2(VkPhysicalDevice device, VkPhysicalDeviceProperties2& details) const {
    if (!properties2_) {
        return false;
    }
    properties2_(device, &details);
    return true;
}

namespace {

template <std::size_t N>
std::string read_name(const char (&field)[N]) {
    return replace_invalid_utf8(std::string(field, strnlen(field, N)));
}

VkDriverId read_driver(const VulkanInstance& instance, VkPhysicalDevice device, VulkanGpu& gpu) {
    VkPhysicalDeviceDriverProperties driver{};
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    VkPhysicalDeviceProperties2 details{};
    details.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    details.pNext = &driver;
    if (instance.properties2(device, details)) {
        gpu.driver_name = read_name(driver.driverName);
        gpu.driver_info = read_name(driver.driverInfo);
        return driver.driverID;
    }
    return {};
}

// Maps a PCI vendor ID to a display name (or "0xXXXX" hex fallback).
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

// Keep each probe independent of the scorer and release its instance as
// soon as the query returns. Older loaders may only accept Vulkan 1.0.
class DriverProbe {
public:
    explicit DriverProbe(std::uint32_t version = VK_API_VERSION_1_0) {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "VideoMetricsLab";
        app.applicationVersion = 1;
        app.apiVersion = version;
        try {
            instance_.emplace(app);
        } catch (const platform::LibraryError& error) {
            problem = error.what();
            return;
        }
        if (const auto result = instance_->status(); result != VK_SUCCESS) {
            problem = "no Vulkan driver answered (VkResult " + std::to_string(result) + ")";
        } else if (instance_->devices(devices_) != VK_SUCCESS || devices_.empty()) {
            problem = "no GPU with a Vulkan driver was found";
        }
    }

    std::optional<GpuVendor> vendor_of(const std::string& name) const {
        for (const auto device : devices_) {
            const auto properties = instance_->properties(device);
            if (read_name(properties.deviceName) == name) {
                return vendor_of_pci_id(properties.vendorID);
            }
        }
        return std::nullopt;
    }

    std::vector<platform::GpuAdapter> adapters() const {
        std::vector<platform::GpuAdapter> result;
        for (const auto device : devices_) {
            const auto info = instance_->properties(device);
            if (info.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
            result.push_back({static_cast<unsigned>(result.size()), info.vendorID,
                              display_adapter_name(read_name(info.deviceName)), instance_->adapter_luid(device)});
        }
        return result;
    }

#ifdef __linux__
    std::optional<std::string> render_node(std::string_view chosen) const {
        const auto index = chosen_among(adapter_names(adapters()), chosen);
        if (!index) return std::nullopt;
        std::size_t current = 0;
        for (const auto device : devices_) {
            if (instance_->properties(device).deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
            if (current++ != *index) continue;
            VkPhysicalDeviceDrmPropertiesEXT drm{};
            drm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 properties{};
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            properties.pNext = &drm;
            if (instance_->properties2(device, properties) && drm.hasRender && drm.renderMajor == 226) {
                return "/dev/dri/renderD" + std::to_string(drm.renderMinor);
            }
            break;
        }
        return std::nullopt;
    }
#endif

    std::vector<VulkanGpu> gpus() const {
        std::vector<VulkanGpu> found;
        found.reserve(devices_.size());
        for (const auto device : devices_) {
            const auto properties = instance_->properties(device);
            VulkanGpu& gpu = found.emplace_back();
            gpu.name = read_name(properties.deviceName);
            gpu.vendor = gpu_maker_name(properties.vendorID);
            gpu.driver_version_number = properties.driverVersion;
#ifdef _WIN32
            constexpr bool windows = true;
#else
            constexpr bool windows = false;
#endif
            const VkDriverId driver = properties.apiVersion >= VK_API_VERSION_1_2
                                          ? read_driver(*instance_, device, gpu)
                                          : VkDriverId{};
            gpu.driver_version = driver_version_text(properties.vendorID, properties.driverVersion, windows, driver);
        }
        return found;
    }

    std::optional<std::string> problem;

private:
    std::optional<VulkanInstance> instance_;
    std::vector<VkPhysicalDevice> devices_;
};

// Directory containing bundled Vulkan/MoltenVK binaries (macOS).
std::filesystem::path vulkan_folder() { return resource_folder() / "tools" / "vulkan"; }

}  // namespace

void point_vulkan_at_bundled_moltenvk() {
#ifdef __APPLE__
    // Point the Khronos loader at the bundled MoltenVK ICD (errors-only logging), preserving
    // any user-set VK_DRIVER_FILES/VK_ICD_FILENAMES/MVK_CONFIG_LOG_LEVEL. Leave MoltenVK fast
    // math on its default (on-demand): Vship-fast disables it per kernel where needed while
    // keeping it for CVVDP/YUV->RGB (~1.24x faster on M1 Pro, scores within 2e-6; Vulkan VMAF identical).
    if (std::getenv("VK_ICD_FILENAMES") == nullptr) {
        setenv("VK_DRIVER_FILES", platform::path_text(vulkan_folder() / "MoltenVK_icd.json").c_str(), 0);
    }
    setenv("MVK_CONFIG_LOG_LEVEL", "1", 0);
#endif
}

std::filesystem::path vulkan_library_path() { return vulkan_folder() / "libvulkan.1.dylib"; }

std::string driver_version_text(std::uint32_t vendor_id, std::uint32_t version, bool windows,
                                VkDriverId driver) {
    char text[32];
    if (driver == VK_DRIVER_ID_NVIDIA_PROPRIETARY || (!driver && vendor_id == 0x10DE)) {
        std::snprintf(text, sizeof text, "%u.%02u", (version >> 22) & 0x3FFu, (version >> 14) & 0xFFu);
    } else if (driver == VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS || (!driver && vendor_id == 0x8086 && windows)) {
        std::snprintf(text, sizeof text, "%u.%u", version >> 14, version & 0x3FFFu);
    } else if (driver == VK_DRIVER_ID_MOLTENVK) {
        // MVK_MAKE_VERSION uses two decimal digits each for minor and patch.
        std::snprintf(text, sizeof text, "%u.%u.%u", version / 10000, (version / 100) % 100, version % 100);
    } else {
        std::snprintf(text, sizeof text, "%u.%u.%u", (version >> 22) & 0x7Fu, (version >> 12) & 0x3FFu,
                      version & 0xFFFu);
    }
    return text;
}

std::optional<std::string> vulkan_unavailable() {
#ifdef __linux__
    // WSL can unload Intel's compiler while retaining its LLVM runtime.
    // Keep the probe instance alive when Vship opens its own instance so
    // the compiler cannot register the same LLVM options a second time.
    if (std::getenv("WSL_DISTRO_NAME")) {
        static const DriverProbe probe;
        return probe.problem;
    }
#endif
    return DriverProbe().problem;
}

std::optional<GpuVendor> vulkan_vendor_of(const std::string& name) { return DriverProbe().vendor_of(name); }

#ifdef __linux__
std::optional<std::string> vulkan_render_node(std::string_view chosen) {
    // WSLg's synthetic node can serve a different adapter than requested.
    // Intel via Mesa D3D12 also returned wrong pixels without a decode error.
    if (std::getenv("WSL_DISTRO_NAME")) return std::nullopt;
    return DriverProbe(VK_API_VERSION_1_2).render_node(chosen);
}
#endif

std::vector<platform::GpuAdapter> vulkan_adapters() {
    DriverProbe probe(VK_API_VERSION_1_2);
    return probe.problem ? DriverProbe().adapters() : probe.adapters();
}

std::vector<VulkanGpu> vulkan_gpus() {
    std::vector<VulkanGpu> found = DriverProbe(VK_API_VERSION_1_2).gpus();
    if (found.empty()) {
        found = DriverProbe().gpus();  // Retry with Vulkan 1.0 if driver rejects 1.2 instance.
    }
    return found;
}

}  // namespace vml
