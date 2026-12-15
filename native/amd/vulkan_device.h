// The Vulkan device AMD's two decoder libraries hand their pictures over on (slots.h): one in each library (a process
// that has loaded both has two, with nothing in common), made on first use on the decoder's GPU (shared()), with its
// queues, its shaders' pipelines and the timeline semaphore that copies not waited for signal. It is never freed: every
// decoder of the library uses it, in every run of the process. software_frames.dll puts the Vulkan device FFmpeg makes
// in its place (software/vulkan_pictures.h), and uses only the imports, the pins and the timeline semaphore.
//
// Vulkan is loaded at run time (vulkan-1.dll, with the graphics driver).

#pragma once

#define VK_USE_PLATFORM_WIN32_KHR
#define VK_NO_PROTOTYPES
#include "vulkan/vulkan.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "amf_handover_spv.h"

// Vulkan's structures are made as {sType}, the rest zero.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"

namespace handover {

#define HANDOVER_INSTANCE_FUNCTIONS(X)                                                                                \
    X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceQueueFamilyProperties)       \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceProperties2)          \
    X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr)

#define HANDOVER_DEVICE_FUNCTIONS(X)                                                                                  \
    X(vkGetDeviceQueue) X(vkQueueSubmit) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements)        \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkCreateCommandPool)                    \
    X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer)                 \
    X(vkResetCommandBuffer) X(vkCreateFence) X(vkDestroyFence) X(vkWaitForFences) X(vkResetFences)                    \
    X(vkCmdCopyImageToBuffer) X(vkCmdCopyBuffer) X(vkCmdPipelineBarrier) X(vkCmdBindPipeline)                        \
    X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCreateShaderModule) X(vkDestroyShaderModule) \
    X(vkCreateDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkCreateComputePipelines) X(vkCreateDescriptorPool)    \
    X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkUpdateDescriptorSets)                                  \
    X(vkGetMemoryHostPointerPropertiesEXT) X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements)      \
    X(vkBindImageMemory) X(vkGetMemoryWin32HandlePropertiesKHR) X(vkCreateImageView) X(vkDestroyImageView)

// This library's Vulkan device, made once (shared()).
struct Device {
    std::mutex mutex;  // making it; and every vkQueueSubmit on `queue`
    bool tried = false, ready = false;  // ready: made whole
    std::string error;  // why there is none
    HMODULE library = nullptr;
    PFN_vkGetInstanceProcAddr getInstanceProc = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    // The copies into other memory (nvf_copy_luma, nvf_download_planes): on
    // a transfer-only queue (the GPU's copy engine) where there is one, which
    // works beside the compute queues. Don't put them on the compute queue:
    // they wait there behind Vulkan VMAF's frame, as long as it takes (10 ms
    // a 4K copy).
    uint32_t copy_family = 0;
    VkQueue copy_queue = VK_NULL_HANDLE;
    bool copy_compute = true;  // whether the copy queue also computes (the stages it may wait on)
    VkPhysicalDeviceMemoryProperties memory{};
    uint8_t luid[VK_LUID_SIZE] = {};  // the GPU's: Direct3D 11's adapter
    uint8_t device_uuid[VK_UUID_SIZE] = {}, driver_uuid[VK_UUID_SIZE] = {};  // what an exporter must match
    VkDeviceSize host_alignment = 4096;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipelines[2] = {};  // 8-bit, 16-bit samples
    // amf_direct.slang (Slots::direct_plane): set 0 a picture's two plane
    // views, set 1 the buffer it writes; no pipelines if they could not be made.
    VkDescriptorSetLayout direct_layouts[2] = {};
    VkPipelineLayout direct_layout = VK_NULL_HANDLE;
    VkPipeline direct_pipelines[2] = {};  // 8-bit, 16-bit samples
    // A timeline semaphore the copies into other APIs' memory signal when
    // they are not waited for (Slots::copy_luma's `signal`), which Vulkan
    // VMAF imports (nvf_timeline) and waits for on the GPU; none if the GPU
    // cannot share one. `timeline_value`: the last value signalled (under `mutex`).
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t timeline_value = 0;
    // A batch did not end in the time it was given: the GPU may still run it.
    std::atomic<bool> stuck{false};
    // The timeline's Win32 handle, exported once (under `mutex`): Vulkan lets
    // a semaphore be exported as an NT handle only once, so every caller of
    // nvf_timeline, in every run of the process, gets a duplicate of this one.
    HANDLE timeline_handle = nullptr;
    PFN_vkGetSemaphoreWin32HandleKHR vkGetSemaphoreWin32HandleKHR = nullptr;
    PFN_vkGetSemaphoreCounterValue vkGetSemaphoreCounterValue = nullptr;
    PFN_vkCreateSemaphore vkCreateSemaphore = nullptr;
    PFN_vkDestroySemaphore vkDestroySemaphore = nullptr;
#define X(name) PFN_##name name = nullptr;
    HANDOVER_INSTANCE_FUNCTIONS(X)
    HANDOVER_DEVICE_FUNCTIONS(X)
#undef X
};

inline Device g_device;

inline int memory_type(uint32_t bits, VkMemoryPropertyFlags wanted) {
    for (uint32_t i = 0; i < g_device.memory.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (g_device.memory.memoryTypes[i].propertyFlags & wanted) == wanted) return static_cast<int>(i);
    return -1;
}

inline bool has_extension(const std::vector<VkExtensionProperties> &listed, const char *name) {
    for (const VkExtensionProperties &extension : listed)
        if (!strcmp(extension.extensionName, name)) return true;
    return false;
}

// amf_direct.slang's pipelines, for Slots::direct_plane; none if any part
// cannot be made (the hand-over then copies by Direct3D 11, as before).
inline void make_direct(Device &g) {
    VkDescriptorSetLayoutBinding views[2] = {};
    for (uint32_t i = 0; i < 2; ++i) {
        views[i].binding = i;
        views[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        views[i].descriptorCount = 1;
        views[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutBinding outputs[2] = {};  // the buffer, as samples and as 16 bytes at a time
    for (uint32_t i = 0; i < 2; ++i) {
        outputs[i].binding = i;
        outputs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        outputs[i].descriptorCount = 1;
        outputs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_info.bindingCount = 2;
    set_info.pBindings = views;
    if (g.vkCreateDescriptorSetLayout(g.device, &set_info, nullptr, &g.direct_layouts[0]) != VK_SUCCESS) return;
    set_info.bindingCount = 2;
    set_info.pBindings = outputs;
    if (g.vkCreateDescriptorSetLayout(g.device, &set_info, nullptr, &g.direct_layouts[1]) != VK_SUCCESS) return;
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 9 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 2;
    layout_info.pSetLayouts = g.direct_layouts;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (g.vkCreatePipelineLayout(g.device, &layout_info, nullptr, &g.direct_layout) != VK_SUCCESS) return;
    const uint32_t *code[2] = {kDirectSpirv8, kDirectSpirv16};
    const size_t bytes[2] = {sizeof kDirectSpirv8, sizeof kDirectSpirv16};
    VkPipeline made[2] = {};
    for (int i = 0; i < 2; ++i) {
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = bytes[i];
        module_info.pCode = code[i];
        VkShaderModule module = VK_NULL_HANDLE;
        if (g.vkCreateShaderModule(g.device, &module_info, nullptr, &module) != VK_SUCCESS) return;
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module = module;
        pipeline_info.stage.pName = "main";
        pipeline_info.layout = g.direct_layout;
        const VkResult compiled = g.vkCreateComputePipelines(g.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &made[i]);
        g.vkDestroyShaderModule(g.device, module, nullptr);
        if (compiled != VK_SUCCESS) return;
    }
    g.direct_pipelines[0] = made[0];
    g.direct_pipelines[1] = made[1];
}

// The device's timeline semaphore, exportable as an opaque Win32 handle; none
// if it cannot be made (every copy is then waited for).
inline void make_timeline(Device &g) {
    g.vkCreateSemaphore = reinterpret_cast<PFN_vkCreateSemaphore>(g.vkGetDeviceProcAddr(g.device, "vkCreateSemaphore"));
    g.vkDestroySemaphore = reinterpret_cast<PFN_vkDestroySemaphore>(g.vkGetDeviceProcAddr(g.device, "vkDestroySemaphore"));
    g.vkGetSemaphoreWin32HandleKHR = reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(
        g.vkGetDeviceProcAddr(g.device, "vkGetSemaphoreWin32HandleKHR"));
    g.vkGetSemaphoreCounterValue = reinterpret_cast<PFN_vkGetSemaphoreCounterValue>(
        g.vkGetDeviceProcAddr(g.device, "vkGetSemaphoreCounterValue"));
    if (!g.vkCreateSemaphore || !g.vkGetSemaphoreWin32HandleKHR || !g.vkGetSemaphoreCounterValue) return;
    VkExportSemaphoreCreateInfo exported{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    exported.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.pNext = &exported;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    info.pNext = &type;
    if (g.vkCreateSemaphore(g.device, &info, nullptr, &g.timeline) != VK_SUCCESS) g.timeline = VK_NULL_HANDLE;
}

// Whether the timeline semaphore has reached `value` (0: nothing to wait for).
inline bool timeline_reached(uint64_t value) {
    if (!value) return true;
    uint64_t now = 0;
    return g_device.vkGetSemaphoreCounterValue(g_device.device, g_device.timeline, &now) == VK_SUCCESS && now >= value;
}

// `failed`: the semaphore cannot be waited for any more (a lost device), which is answered at once and every time.
enum class TimelineWait { reached, timed_out, failed };

// Waits until the timeline semaphore reaches `value`, `ns` nanoseconds at most (blocked, not spinning).
inline TimelineWait timeline_wait(uint64_t value, uint64_t ns) {
    Device &g = g_device;
    static PFN_vkWaitSemaphores wait =  // (every Vulkan 1.3 device has it, and shared() takes no older one)
        reinterpret_cast<PFN_vkWaitSemaphores>(g.vkGetDeviceProcAddr(g.device, "vkWaitSemaphores"));
    if (!value || timeline_reached(value)) return TimelineWait::reached;
    VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    info.semaphoreCount = 1;
    info.pSemaphores = &g.timeline;
    info.pValues = &value;
    switch (wait(g.device, &info, ns)) {
    case VK_SUCCESS: return TimelineWait::reached;
    case VK_TIMEOUT: return TimelineWait::timed_out;
    default: return TimelineWait::failed;
    }
}

// Waits for every copy submitted so far that was not waited for, 10 s at most. False if one may still run after that,
// or if any batch ever went unfinished (`stuck`): what the copies write into must then not be freed. A lost device
// runs nothing any more.
inline bool copies_ended() {
    Device &g = g_device;
    if (g.stuck) return false;
    uint64_t last = 0;
    {
        std::lock_guard<std::mutex> lock(g.mutex);
        last = g.timeline_value;
    }
    if (timeline_wait(last, 10ull * 1000 * 1000 * 1000) == TimelineWait::timed_out) g.stuck = true;
    return !g.stuck;
}

// The timeline semaphore as a new opaque Win32 handle the caller imports and
// closes: a duplicate of one export, made by the first call (Vulkan lets a
// semaphore be exported as an NT handle only once). Every caller (VMAF's and
// VMAF v1's Vulkan contexts, in every run) gets its own. 0, or -1 if it
// cannot be exported.
inline int export_timeline(void **win32) {
    Device &g = g_device;
    *win32 = nullptr;
    std::lock_guard<std::mutex> lock(g.mutex);
    if (!g.timeline_handle) {
        VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
        info.semaphore = g.timeline;
        info.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        HANDLE exported = nullptr;
        if (g.vkGetSemaphoreWin32HandleKHR(g.device, &info, &exported) != VK_SUCCESS || !exported) return -1;
        g.timeline_handle = exported;
    }
    HANDLE copy = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), g.timeline_handle, GetCurrentProcess(), &copy, 0, FALSE,
                         DUPLICATE_SAME_ACCESS)) {
        return -1;
    }
    *win32 = copy;
    return 0;
}

// The device, made on first use on the GPU whose LUID (DXGI's adapter LUID)
// is `luid` (the GPU of the Direct3D 11 device AMF decodes on), or null with
// g_device.error saying why.
inline Device *shared(const uint8_t *luid) {
    Device &g = g_device;
    std::lock_guard<std::mutex> lock(g.mutex);
    if (g.ready) {
        if (!memcmp(luid, g.luid, VK_LUID_SIZE)) return &g;
        g.error = "the hand-over's Vulkan device is on another GPU";
        return nullptr;
    }
    if (g.tried) return nullptr;  // and failed: g.error says why
    g.tried = true;
    g.library = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!g.library) {
        g.error = "there is no Vulkan driver (vulkan-1.dll)";
        return nullptr;
    }
    g.getInstanceProc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        reinterpret_cast<void *>(GetProcAddress(g.library, "vkGetInstanceProcAddr")));
    auto create_instance = g.getInstanceProc
        ? reinterpret_cast<PFN_vkCreateInstance>(g.getInstanceProc(nullptr, "vkCreateInstance")) : nullptr;
    if (!create_instance) {
        g.error = "Vulkan's loader has no vkCreateInstance";
        return nullptr;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "VideoMetricsLab amf_frames";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    VkResult result = create_instance(&instance_info, nullptr, &g.instance);
    if (result != VK_SUCCESS) {
        g.error = "vkCreateInstance failed (" + std::to_string(result) + ")";
        return nullptr;
    }
#define X(name) g.name = reinterpret_cast<PFN_##name>(g.getInstanceProc(g.instance, #name));
    HANDOVER_INSTANCE_FUNCTIONS(X)
#undef X
    uint32_t count = 0;
    g.vkEnumeratePhysicalDevices(g.instance, &count, nullptr);
    std::vector<VkPhysicalDevice> physicals(count);
    if (count) g.vkEnumeratePhysicalDevices(g.instance, &count, physicals.data());
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
    VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    ids.pNext = &host;
    VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties2.pNext = &ids;
    for (VkPhysicalDevice physical : physicals) {
        g.vkGetPhysicalDeviceProperties2(physical, &properties2);
        if (properties2.properties.apiVersion >= VK_API_VERSION_1_3 && ids.deviceLUIDValid
            && !memcmp(ids.deviceLUID, luid, VK_LUID_SIZE)) {
            g.physical = physical;
            break;
        }
    }
    if (!g.physical) {
        g.error = "Vulkan 1.3 does not list the GPU AMD's decoder runs on";
        return nullptr;
    }
    g.vkGetPhysicalDeviceMemoryProperties(g.physical, &g.memory);
    if (host.minImportedHostPointerAlignment) g.host_alignment = host.minImportedHostPointerAlignment;
    memcpy(g.luid, luid, VK_LUID_SIZE);
    memcpy(g.device_uuid, ids.deviceUUID, VK_UUID_SIZE);
    memcpy(g.driver_uuid, ids.driverUUID, VK_UUID_SIZE);

    g.vkEnumerateDeviceExtensionProperties(g.physical, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> listed(count);
    if (count) g.vkEnumerateDeviceExtensionProperties(g.physical, nullptr, &count, listed.data());
    const char *extensions[3] = {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
                                 VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
    for (int i = 0; i < 2; ++i) {
        if (!has_extension(listed, extensions[i])) {
            g.error = std::string("the GPU's Vulkan driver has no ") + extensions[i];
            return nullptr;
        }
    }
    const bool share_semaphores = has_extension(listed, extensions[2]);
    // The shader's 8- and 16-bit buffers.
    VkPhysicalDeviceVulkan12Features have12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features have11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    have11.pNext = &have12;
    VkPhysicalDeviceFeatures2 have{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    have.pNext = &have11;
    g.vkGetPhysicalDeviceFeatures2(g.physical, &have);
    if (!have11.storageBuffer16BitAccess || !have11.uniformAndStorageBuffer16BitAccess || !have12.storageBuffer8BitAccess
        || !have12.uniformAndStorageBuffer8BitAccess || !have12.shaderInt8 || !have.features.shaderInt16) {
        g.error = "the GPU's Vulkan has no 8- and 16-bit buffers";
        return nullptr;
    }
    VkPhysicalDeviceVulkan12Features want12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    want12.storageBuffer8BitAccess = want12.uniformAndStorageBuffer8BitAccess = want12.shaderInt8 = VK_TRUE;
    VkPhysicalDeviceVulkan11Features want11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    want11.pNext = &want12;
    want11.storageBuffer16BitAccess = want11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    const bool timelines = share_semaphores && have12.timelineSemaphore;  // (else every copy is waited for)
    want12.timelineSemaphore = timelines ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 want{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    want.pNext = &want11;
    want.features.shaderInt16 = VK_TRUE;

    // One queue, of the first family that computes.
    uint32_t families_count = 0;
    g.vkGetPhysicalDeviceQueueFamilyProperties(g.physical, &families_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(families_count);
    g.vkGetPhysicalDeviceQueueFamilyProperties(g.physical, &families_count, families.data());
    int family = -1;
    for (uint32_t i = 0; i < families_count && family < 0; ++i)
        if (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) family = static_cast<int>(i);
    if (family < 0) {
        g.error = "the GPU's Vulkan has no compute queue";
        return nullptr;
    }
    g.family = static_cast<uint32_t>(family);
    g.copy_family = g.family;
    for (uint32_t i = 0; i < families_count; ++i) {
        const VkQueueFlags flags = families[i].queueFlags;
        if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
            g.copy_family = i;
            g.copy_compute = false;
            break;
        }
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queues[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO},
                                         {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
    queues[0].queueFamilyIndex = g.family;
    queues[0].queueCount = 1;
    queues[0].pQueuePriorities = &priority;
    queues[1].queueFamilyIndex = g.copy_family;
    queues[1].queueCount = 1;
    queues[1].pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.pNext = &want;
    device_info.queueCreateInfoCount = g.copy_family != g.family ? 2 : 1;
    device_info.pQueueCreateInfos = queues;
    device_info.enabledExtensionCount = timelines ? 3 : 2;
    device_info.ppEnabledExtensionNames = extensions;
    result = g.vkCreateDevice(g.physical, &device_info, nullptr, &g.device);
    if (result != VK_SUCCESS) {
        g.device = VK_NULL_HANDLE;
        g.error = "vkCreateDevice failed (" + std::to_string(result) + ")";
        return nullptr;
    }
#define X(name) g.name = reinterpret_cast<PFN_##name>(g.vkGetDeviceProcAddr(g.device, #name));
    HANDOVER_DEVICE_FUNCTIONS(X)
#undef X
    g.vkGetDeviceQueue(g.device, g.family, 0, &g.queue);
    g.vkGetDeviceQueue(g.device, g.copy_family, 0, &g.copy_queue);
    if (timelines) make_timeline(g);

    VkDescriptorSetLayoutBinding bindings[2] = {};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    set_info.bindingCount = 2;
    set_info.pBindings = bindings;
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 6 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &g.set_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push;
    if (g.vkCreateDescriptorSetLayout(g.device, &set_info, nullptr, &g.set_layout) != VK_SUCCESS
        || g.vkCreatePipelineLayout(g.device, &layout_info, nullptr, &g.pipeline_layout) != VK_SUCCESS) {
        g.error = "making the hand-over's shader layout failed";
        return nullptr;
    }
    const uint32_t *code[2] = {kHandoverSpirv8, kHandoverSpirv16};
    const size_t bytes[2] = {sizeof kHandoverSpirv8, sizeof kHandoverSpirv16};
    for (int i = 0; i < 2; ++i) {
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = bytes[i];
        module_info.pCode = code[i];
        VkShaderModule module = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.pName = "main";
        pipeline_info.layout = g.pipeline_layout;
        if (g.vkCreateShaderModule(g.device, &module_info, nullptr, &module) != VK_SUCCESS) {
            g.error = "the hand-over's shader did not load";
            return nullptr;
        }
        pipeline_info.stage.module = module;
        const VkResult compiled =
            g.vkCreateComputePipelines(g.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &g.pipelines[i]);
        g.vkDestroyShaderModule(g.device, module, nullptr);
        if (compiled != VK_SUCCESS) {
            g.error = "the hand-over's shader did not compile";
            return nullptr;
        }
    }
    make_direct(g);  // (without it, the pictures go through Direct3D 11's copies)
    g.ready = true;
    return &g;
}

}  // namespace handover

#pragma GCC diagnostic pop
