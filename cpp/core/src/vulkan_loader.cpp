#include "vml/vulkan_loader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "vml/model_select.h"
#include "vml/platform/library.h"
#include "vml/platform/paths.h"
#include "vml/python_text.h"
#include "vml/video.h"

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


namespace {

// Minimal Vulkan C structs (matching vulkan_core.h) to probe the Vulkan loader before loading Vship.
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

// Packed VK_MAKE_API_VERSION values.
constexpr std::uint32_t vulkan_1_0 = 1u << 22;
constexpr std::uint32_t vulkan_1_2 = (1u << 22) | (2u << 12);

// Field byte offsets in VkPhysicalDeviceProperties (apiVersion, driverVersion, vendorID,
// deviceID, deviceType, deviceName[256]) and VkPhysicalDeviceDriverProperties
// (sType, pNext, driverID, driverName[256], driverInfo[256]).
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

// Reads a NUL-terminated Vulkan name field (max 256 bytes), sanitizing invalid UTF-8.
std::string read_name(const unsigned char* bytes) {
    const char* text = reinterpret_cast<const char*>(bytes);
    return replace_invalid_utf8(std::string(text, strnlen(text, 256)));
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

// Loads the Vulkan loader and creates a temporary VkInstance at `api_version`
// (default 1.0 so every Vulkan driver responds).
class VulkanLoader {
public:
    explicit VulkanLoader(std::uint32_t api_version = vulkan_1_0) {
        try {
            library_.emplace(open_vulkan_library().library);
        } catch (const platform::LibraryError& error) {
            problem_ = error.what();
            return;
        }
        create_ = library_->function<int (*)(const VkInstanceCreateInfo*, const void*, void**)>("vkCreateInstance");
        enumerate_ =
            library_->function<int (*)(void*, std::uint32_t*, void**)>("vkEnumeratePhysicalDevices");
        properties_ = library_->function<void (*)(void*, void*)>("vkGetPhysicalDeviceProperties");
        destroy_ = library_->function<void (*)(void*, const void*)>("vkDestroyInstance");
        if (api_version >= vulkan_1_2) {
            // Core since Vulkan 1.1; absent on 1.0-only loaders (driver names omitted).
            properties2_ = reinterpret_cast<void (*)(void*, void*)>(library_->find("vkGetPhysicalDeviceProperties2"));
        }
        VkApplicationInfo application;
        application.apiVersion = api_version;
        VkInstanceCreateInfo info;
        info.pApplicationInfo = &application;
#ifdef __APPLE__
        // Enable portability enumeration so the loader exposes MoltenVK GPUs.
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

    // Returns why no Vulkan GPU is available, or nullopt if at least one exists.
    std::optional<std::string> unavailable() {
        if (problem_) {
            return problem_;
        }
        if (devices().empty()) {
            return "no GPU with a Vulkan driver was found";
        }
        return std::nullopt;
    }

    // Returns the PCI vendor of the physical device matching `name`, or nullopt if not found.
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

    // Enumerates all Vulkan physical devices with their vendor and driver metadata.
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
            if (read_u32(properties.data()) >= vulkan_1_2) {  // Check device apiVersion >= 1.2.
                add_driver_names(device, gpu);
            }
        }
        return found;
    }

private:
    // Queries VkPhysicalDeviceDriverProperties (Vulkan 1.2+) via VkPhysicalDeviceProperties2 pNext chain.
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
    void (*properties2_)(void*, void*) = nullptr;  // Populated only for Vulkan 1.2+ instances
    void (*destroy_)(void*, const void*) = nullptr;
    void* instance_ = nullptr;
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

std::optional<std::string> vulkan_unavailable() { return VulkanLoader().unavailable(); }

std::optional<GpuVendor> vulkan_vendor_of(const std::string& name) { return VulkanLoader().vendor_of(name); }

std::vector<VulkanGpu> vulkan_gpus() {
    std::vector<VulkanGpu> found = VulkanLoader(vulkan_1_2).gpus();
    if (found.empty()) {
        found = VulkanLoader().gpus();  // Retry with Vulkan 1.0 if driver rejects 1.2 instance.
    }
    return found;
}

}  // namespace vml
