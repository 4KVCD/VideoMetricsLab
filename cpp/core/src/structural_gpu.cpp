#include "vml/structural_gpu.h"

#include <string_view>
#include "structural_tables.h"
#include "vml/gpu_frames.h"
#include "vml/platform/this_process.h"
#include <semaphore>
#include <future>
#include "vml/vmaf_vulkan.h"
#include <system_error>
#include <thread>
#include "vml/platform/library.h"
#include "vml/vulkan_loader.h"
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
#include "vml/platform/vulkan_export.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace vml {
namespace {
using U = std::uint32_t;
// Keep features read from Vulkan separate from presentation text and
// user-selected benchmark modes. Capacity is the largest local heap.
constexpr U apple_vendor = 0x106B;
struct Adapter {
    std::string_view model;
    U vendor;
    bool discrete;
    std::uint64_t capacity;
};

enum class SlotPlan { single, mandatory, opportunistic };

struct UploadPolicy {
    bool pipeline, concurrent, overlap, wide, staged;
};

// Device identity is immutable. The display name later includes memory and transport details.
constexpr UploadPolicy upload_policy(std::string_view adapter, bool discrete, U width, U height, U threads,
                                     StructuralUpload mode, bool yuv) {
    const bool automatic = mode == StructuralUpload::automatic;
    const bool rtx3070 = adapter == "NVIDIA GeForce RTX 3070";
    const bool extra = mode == StructuralUpload::overlap || mode == StructuralUpload::wide;
    const bool wide = mode == StructuralUpload::wide;
    const bool pipeline = mode == StructuralUpload::pipeline ||
                          (automatic && rtx3070 && width == 3840 && height == 2160);
    const bool staged = mode == StructuralUpload::staged || (pipeline && !yuv) || (extra && rtx3070);
    const bool parallel = mode == StructuralUpload::concurrent ||
                          (automatic && discrete && adapter == "NVIDIA GeForce RTX 5090" &&
                           std::uint64_t(width) * height >= 3840ull * 2160 && threads >= 8);
    return {pipeline || yuv || extra, extra ? wide || !staged : parallel && !yuv, yuv || extra, wide, staged};
}

constexpr SlotPlan slot_plan(const Adapter& adapter, const UploadPolicy& policy,
                             StructuralUpload mode, U width, U height) {
    // Shared YUV decoders cannot run without both bound addresses.
    if (policy.overlap) return SlotPlan::mandatory;
    if (mode != StructuralUpload::automatic || width != 3840 || height != 2160)
        return SlotPlan::single;
    const bool apple_room = adapter.vendor == apple_vendor && adapter.capacity > (8ull << 30);
    return policy.concurrent || apple_room ? SlotPlan::opportunistic : SlotPlan::single;
}

constexpr auto apple_small = Adapter{"Apple M1 Pro", apple_vendor, false, 8ull << 30};
constexpr auto apple_large = Adapter{"Apple M1 Pro", apple_vendor, false, 16ull << 30};
constexpr auto automatic_upload = StructuralUpload::automatic;
constexpr auto apple_mapped = upload_policy(apple_small.model, false, 3840, 2160, 8, automatic_upload, false);
constexpr auto apple_decoded = upload_policy(apple_large.model, false, 3840, 2160, 8, automatic_upload, true);
static_assert(slot_plan(apple_small, apple_mapped, automatic_upload, 3840, 2160) == SlotPlan::single);
static_assert(slot_plan(apple_large, apple_mapped, automatic_upload, 3840, 2160) == SlotPlan::opportunistic);
static_assert(slot_plan(apple_large, apple_decoded, automatic_upload, 3840, 2160) == SlotPlan::mandatory);
static_assert(slot_plan(apple_large, apple_mapped, StructuralUpload::direct, 3840, 2160) == SlotPlan::single);

static_assert(upload_policy("NVIDIA GeForce RTX 3070", true, 3840, 2160, 8, StructuralUpload::automatic, false).staged);
static_assert(upload_policy("NVIDIA GeForce RTX 5090", true, 3840, 2160, 8, StructuralUpload::automatic, false).concurrent);
static_assert(!upload_policy("Apple M1 Pro", false, 3840, 2160, 8, StructuralUpload::automatic, true).staged);
static_assert(upload_policy("unknown", false, 1920, 1080, 4, StructuralUpload::staged, false).staged);

constexpr U waveCode[] = {
#include "structural_wave.inc"
};
constexpr U code[] = {
#include "structural_spv.inc"
};
struct Params {
    U w, h, src, dst, start, flags, pitch, pairs;
    float r, b, r2, b2;
    std::array<int, 4> coeffA, coeffB;
    U formatA, formatB;
};
struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
    void* mapped{};
    VkDeviceSize size{}, allocation{};
    std::uint64_t address{};
    void* imported{};
    bool device_local = false;
};
void check(VkResult status) {
    if (status != VK_SUCCESS)
        throw std::runtime_error("Structural Vulkan failure " + std::to_string(status));
}
U blocks(U n) { return (n + 15) / 16; }
struct Slice {
    U at = 0, n = 0;
};
struct StructuralInstance {
    VulkanLibrary runtime = open_vulkan_library();
    platform::DynamicLibrary& library = runtime.library;
    PFN_vkCreateInstance CreateInstance = library.function<PFN_vkCreateInstance>("vkCreateInstance");
    PFN_vkDestroyInstance DestroyInstance = library.function<PFN_vkDestroyInstance>("vkDestroyInstance");
    VkInstance instance{};
    StructuralInstance() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ic{};
        ic.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ic.pApplicationInfo = &app;
        const char* portable = "VK_KHR_portability_enumeration";
        if (runtime.portability) {
            ic.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
            ic.enabledExtensionCount = 1;
            ic.ppEnabledExtensionNames = &portable;
        }
        check(CreateInstance(&ic, nullptr, &instance));
    }
    ~StructuralInstance() { DestroyInstance(instance, nullptr); }
};
StructuralInstance& structural_instance() {
    static StructuralInstance shared;
    return shared;
}
}  // namespace

void warm_structural_gpu() {
    try {
        (void)structural_instance();
    } catch (const std::exception&) {
    }  // Retry and report when scoring.
}

struct StructuralGpu::State {
    VulkanLibrary& runtime = structural_instance().runtime;
    platform::DynamicLibrary& library = runtime.library;
    VkInstance instance = structural_instance().instance;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices =
        library.function<PFN_vkEnumeratePhysicalDevices>("vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties =
        library.function<PFN_vkGetPhysicalDeviceProperties>("vkGetPhysicalDeviceProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties =
        library.function<PFN_vkGetPhysicalDeviceQueueFamilyProperties>("vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties =
        library.function<PFN_vkGetPhysicalDeviceMemoryProperties>("vkGetPhysicalDeviceMemoryProperties");
    PFN_vkCreateDevice CreateDevice = library.function<PFN_vkCreateDevice>("vkCreateDevice");
    PFN_vkDestroyDevice DestroyDevice = library.function<PFN_vkDestroyDevice>("vkDestroyDevice");
    PFN_vkGetDeviceQueue GetDeviceQueue = library.function<PFN_vkGetDeviceQueue>("vkGetDeviceQueue");
    PFN_vkCreateBuffer CreateBuffer = library.function<PFN_vkCreateBuffer>("vkCreateBuffer");
    PFN_vkDestroyBuffer DestroyBuffer = library.function<PFN_vkDestroyBuffer>("vkDestroyBuffer");
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements =
        library.function<PFN_vkGetBufferMemoryRequirements>("vkGetBufferMemoryRequirements");
    PFN_vkAllocateMemory AllocateMemory = library.function<PFN_vkAllocateMemory>("vkAllocateMemory");
    PFN_vkFreeMemory FreeMemory = library.function<PFN_vkFreeMemory>("vkFreeMemory");
    PFN_vkBindBufferMemory BindBufferMemory = library.function<PFN_vkBindBufferMemory>("vkBindBufferMemory");
    PFN_vkMapMemory MapMemory = library.function<PFN_vkMapMemory>("vkMapMemory");
    PFN_vkUnmapMemory UnmapMemory = library.function<PFN_vkUnmapMemory>("vkUnmapMemory");
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout =
        library.function<PFN_vkCreateDescriptorSetLayout>("vkCreateDescriptorSetLayout");
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout =
        library.function<PFN_vkDestroyDescriptorSetLayout>("vkDestroyDescriptorSetLayout");
    PFN_vkCreatePipelineLayout CreatePipelineLayout =
        library.function<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout");
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout =
        library.function<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout");
    PFN_vkCreateDescriptorPool CreateDescriptorPool =
        library.function<PFN_vkCreateDescriptorPool>("vkCreateDescriptorPool");
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool =
        library.function<PFN_vkDestroyDescriptorPool>("vkDestroyDescriptorPool");
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets =
        library.function<PFN_vkAllocateDescriptorSets>("vkAllocateDescriptorSets");
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets =
        library.function<PFN_vkUpdateDescriptorSets>("vkUpdateDescriptorSets");
    PFN_vkCreateShaderModule CreateShaderModule = library.function<PFN_vkCreateShaderModule>("vkCreateShaderModule");
    PFN_vkDestroyShaderModule DestroyShaderModule =
        library.function<PFN_vkDestroyShaderModule>("vkDestroyShaderModule");
    PFN_vkCreateComputePipelines CreateComputePipelines =
        library.function<PFN_vkCreateComputePipelines>("vkCreateComputePipelines");
    PFN_vkDestroyPipeline DestroyPipeline = library.function<PFN_vkDestroyPipeline>("vkDestroyPipeline");
    PFN_vkCreateCommandPool CreateCommandPool = library.function<PFN_vkCreateCommandPool>("vkCreateCommandPool");
    PFN_vkDestroyCommandPool DestroyCommandPool = library.function<PFN_vkDestroyCommandPool>("vkDestroyCommandPool");
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers =
        library.function<PFN_vkAllocateCommandBuffers>("vkAllocateCommandBuffers");
    PFN_vkBeginCommandBuffer BeginCommandBuffer = library.function<PFN_vkBeginCommandBuffer>("vkBeginCommandBuffer");
    PFN_vkEndCommandBuffer EndCommandBuffer = library.function<PFN_vkEndCommandBuffer>("vkEndCommandBuffer");
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = library.function<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
    PFN_vkCmdBindPipeline CmdBindPipeline = library.function<PFN_vkCmdBindPipeline>("vkCmdBindPipeline");
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets =
        library.function<PFN_vkCmdBindDescriptorSets>("vkCmdBindDescriptorSets");
    PFN_vkCmdPushConstants CmdPushConstants = library.function<PFN_vkCmdPushConstants>("vkCmdPushConstants");
    PFN_vkCmdDispatch CmdDispatch = library.function<PFN_vkCmdDispatch>("vkCmdDispatch");
    PFN_vkCmdFillBuffer CmdFillBuffer = library.function<PFN_vkCmdFillBuffer>("vkCmdFillBuffer");
    PFN_vkCmdCopyBuffer CmdCopyBuffer = library.function<PFN_vkCmdCopyBuffer>("vkCmdCopyBuffer");
    PFN_vkCreateFence CreateFence = library.function<PFN_vkCreateFence>("vkCreateFence");
    PFN_vkDestroyFence DestroyFence = library.function<PFN_vkDestroyFence>("vkDestroyFence");
    PFN_vkWaitForFences WaitForFences = library.function<PFN_vkWaitForFences>("vkWaitForFences");
    PFN_vkResetFences ResetFences = library.function<PFN_vkResetFences>("vkResetFences");
    PFN_vkQueueSubmit QueueSubmit = library.function<PFN_vkQueueSubmit>("vkQueueSubmit");
    PFN_vkDeviceWaitIdle DeviceWaitIdle = library.function<PFN_vkDeviceWaitIdle>("vkDeviceWaitIdle");
    VkPhysicalDevice physical{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkDescriptorPool descriptors{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pipeline_layout{};
    VkShaderModule shader{};
    VkFence fence{};
    std::array<VkPipeline, 6> pipelines{};
    StructuralInput first, second;
    GpuFrameStream *source_stream = nullptr, *test_stream = nullptr;
    bool external = false;
    bool shared_slots = false;
    std::future<void> recording;
    Buffer uploads, alternate, partial_alt, partial_dev;
    bool stage_partials = false;
    std::array<VkCommandBuffer, 2> transfers{};
    bool overlap = false, wide = false;
    std::array<VkCommandBuffer, 2> commands{};
    U slot = 0, pending_slot = 0;
    bool baseline = false;
    bool recycle = false;
    bool wave = false, fused = false, packed = false;
    // 3-SSIM's ops 3 and 5 read the lumas from the input themselves, without op 0 and its y[] copy.
    bool direct = false;
    bool pending = false, pipeline = false, concurrent = false;
    std::array<Buffer, 5> buffers{};
    std::string name;
    StructuralOptions options{};
    U w = 0, h = 0, pitch = 0, used = 0;
    Slice error, regions;
    std::array<Slice, 5> levels{};
    struct DownloadLane {
        std::binary_semaphore ready{0}, done{0};
        GpuFrameStream* stream = nullptr;
        int picture = -1;
        std::uint8_t* dst = nullptr;
        std::size_t bytes = 0;
        std::exception_ptr failure;
        std::thread worker;
        void start() {
            worker = std::thread([this] {
                while (true) {
                    ready.acquire();
                    if (!stream)
                        return;
                    failure = nullptr;
                    try {
                        stream->download(picture, {dst, bytes});
                    } catch (...) {
                        failure = std::current_exception();
                    }
                    done.release();
                }
            });
        }
        void run(GpuFrameStream* s, int pic, std::uint8_t* out, std::size_t n) {
            stream = s;
            picture = pic;
            dst = out;
            bytes = n;
            ready.release();
        }
        ~DownloadLane() {
            if (worker.joinable()) {
                stream = nullptr;
                ready.release();
                worker.join();
            }
        }
    } download_lane;
    struct Lane {
        std::binary_semaphore ready{0}, copied{0};
        const void* src = nullptr;
        void* dst = nullptr;
        size_t bytes = 0;
        std::thread worker;
        void start() {
            worker = std::thread([this] {
                while (true) {
                    ready.acquire();
                    if (!src)
                        return;
                    std::memcpy(dst, src, bytes);
                    copied.release();
                }
            });
        }
        void copy(void* output, const void* input, size_t n) {
            dst = output;
            src = input;
            bytes = n;
            ready.release();
        }
        ~Lane() {
            if (worker.joinable()) {
                src = nullptr;
                ready.release();
                worker.join();
            }
        }
    };
    std::array<Lane, 3> lanes{};
    void start_copy_thread() {
        for (U i = 0; i < (wide ? 3u : 1u); ++i)
            lanes[i].start();
    }
    ~State() {
        if (recording.valid())
            recording.wait();
        if (device) {
            DeviceWaitIdle(device);
            DestroyFence(device, fence, nullptr);
            DestroyCommandPool(device, pool, nullptr);
            for (auto p : pipelines)
                DestroyPipeline(device, p, nullptr);
            DestroyShaderModule(device, shader, nullptr);
            DestroyPipelineLayout(device, pipeline_layout, nullptr);
            DestroyDescriptorPool(device, descriptors, nullptr);
            DestroyDescriptorSetLayout(device, layout, nullptr);
            for (auto& b : buffers)
                release(b);
            release(uploads);
            release(alternate);
            release(partial_alt);
            release(partial_dev);
            DestroyDevice(device, nullptr);
        }
    }
    void release(Buffer& b) {
        if (b.imported)
            source_stream->unimport(b.imported);
        b.imported = nullptr;
        if (b.mapped)
            UnmapMemory(device, b.memory);
        DestroyBuffer(device, b.handle, nullptr);
        FreeMemory(device, b.memory, nullptr);
        b.handle = VK_NULL_HANDLE;
        b.memory = VK_NULL_HANDLE;
        b.mapped = nullptr;
        b.size = 0;
    }
    void allocate(Buffer& buf, VkDeviceSize size, bool host, bool preferLocal = false) {
        buf.size = size;
        VkBufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        info.size = size;
        info.usage =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        const bool share = external && (&buf == &buffers[0] || &buf == &alternate);
        VkExternalMemoryBufferCreateInfo ext{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                                             VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT};
        if (share)
            info.pNext = &ext;
        check(CreateBuffer(device, &info, nullptr, &buf.handle));
        VkMemoryRequirements req{};
        GetBufferMemoryRequirements(device, buf.handle, &req);
        const U needed = host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                              : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        U choice = memory.memoryTypeCount;
        for (U i = 0; i < memory.memoryTypeCount; ++i) {
            const U f = memory.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & needed) == needed) {
                choice = i;
                if (!host || (preferLocal ? (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                                          : (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)))
                    break;
            }
        }
        if (choice >= memory.memoryTypeCount)
            throw std::runtime_error("No compatible Vulkan memory");
        buf.device_local = (memory.memoryTypes[choice].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        if (&buf == &alternate && host && !buf.device_local)
            throw std::runtime_error("No local mapped memory for second input");
        if (&buf == &buffers[0] && host) {
            concurrent &= buf.device_local;
            name += buf.device_local ? " (mapped device memory)" : " (mapped system memory)";
        }
        if (&buf == &uploads)
            name += pipeline ? " (overlapped staging)" : " (staged)";
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, choice};
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr,
                                                VK_NULL_HANDLE, buf.handle};
        VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated,
                                              ext.handleTypes};
        if (share)
            alloc.pNext = &exportInfo;
        check(AllocateMemory(device, &alloc, nullptr, &buf.memory));
        check(BindBufferMemory(device, buf.handle, buf.memory, 0));
        buf.allocation = req.size;
        if (host)
            check(MapMemory(device, buf.memory, 0, size, 0, &buf.mapped));
    }
    void bind(Buffer& buf) {
        if (external) {
            auto proc = library.function<PFN_vkGetDeviceProcAddr>("vkGetDeviceProcAddr");
            void* handle = platform::export_vulkan_buffer(proc, device, buf.memory);
            if (!handle)
                throw std::runtime_error("Cannot export Vulkan decoder input");
            auto imported = source_stream->import_memory(handle, buf.allocation);
            platform::close_native_handle(handle);
            if (!imported)
                throw std::runtime_error("Decoder cannot import the selected Vulkan device's buffer");
            buf.address = imported->first;
            buf.imported = imported->second;
        }
    }
    void init(int index, StructuralUpload upload, bool separate) {
        U n = 0;
        check(EnumeratePhysicalDevices(instance, &n, nullptr));
        std::vector<VkPhysicalDevice> devices(n);
        check(EnumeratePhysicalDevices(instance, &n, devices.data()));
        if (index == -1) {
            // Use the same ordinals, suitability and user selection as vv_device,
            // without loading a second engine and creating another instance.
            const auto features = library.function<PFN_vkGetPhysicalDeviceFeatures>("vkGetPhysicalDeviceFeatures");
            std::vector<VulkanDevice> found;
            for (U i = 0; i < n; ++i) {
                VkPhysicalDeviceProperties p{};
                VkPhysicalDeviceFeatures f{};
                GetPhysicalDeviceProperties(devices[i], &p);
                features(devices[i], &f);
                found.push_back(
                    {static_cast<int>(i), p.deviceName, p.vendorID, static_cast<U>(p.deviceType), f.shaderInt64 != 0});
            }
            if (auto selected = chosen_vulkan_device(found))
                index = selected->index;
        }
        if (index < 0 || static_cast<U>(index) >= n)
            throw std::runtime_error("No selected Vulkan device");
        physical = devices[static_cast<U>(index)];
        VkPhysicalDeviceProperties props{};
        GetPhysicalDeviceProperties(physical, &props);
        GetPhysicalDeviceMemoryProperties(physical, &memory);
        VkDeviceSize capacity = 0;
        for (U i = 0; i < memory.memoryHeapCount; ++i)
            if (memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                capacity = std::max(capacity, memory.memoryHeaps[i].size);
        const Adapter adapter{props.deviceName, props.vendorID,
                              props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, capacity};
        name = adapter.model;
        // Enable subgroup shuffles on any Vulkan 1.1+ adapter with 32-wide
        // compute subgroups; fused pyramid and packed/local-Sobel paths have
        // no subgroup dependency and apply to all adapters.
        if (!baseline && props.apiVersion >= VK_API_VERSION_1_1) {
            VkPhysicalDeviceSubgroupProperties sg{};
            sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 info{};
            info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            info.pNext = &sg;
            library.function<PFN_vkGetPhysicalDeviceProperties2>("vkGetPhysicalDeviceProperties2")(physical, &info);
            wave = sg.subgroupSize == 32 && (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                   (sg.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) &&
                   (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
        }
        fused = !baseline;
        packed = !baseline;
        auto policy = upload_policy(adapter.model, adapter.discrete,
                                          w, h, std::thread::hardware_concurrency(), upload, first.depth != 0);
        pipeline = policy.pipeline;
        concurrent = policy.concurrent;
        overlap = policy.overlap;
        wide = policy.wide;
        const bool staged = policy.staged;
        if (first.depth) {
            external = first.resident && second.resident;
            name += external ? " (GPU-resident YUV420)" : " (mapped YUV420)";
        }
        if (!w || !h || static_cast<VkDeviceSize>(w) * h * 12 + 8 > props.limits.maxStorageBufferRange ||
            props.limits.maxComputeWorkGroupInvocations < 256 || props.limits.maxPerStageDescriptorStorageBuffers < 5 ||
            props.limits.maxComputeSharedMemorySize < 12064 || blocks(w) > props.limits.maxComputeWorkGroupCount[0] ||
            blocks(h) > props.limits.maxComputeWorkGroupCount[1])
            throw std::runtime_error("Picture or workgroup exceeds structural Vulkan limits");
        GetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
        std::vector<VkQueueFamilyProperties> fam(n);
        GetPhysicalDeviceQueueFamilyProperties(physical, &n, fam.data());
        U family = 0;
        while (family < n && !(fam[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
            ++family;
        if (family == n)
            throw std::runtime_error("No Vulkan compute queue");
        float priority = 1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
        VkDeviceCreateInfo dc{};
        dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dc.queueCreateInfoCount = 1;
        dc.pQueueCreateInfos = &qi;
        const char* subset = "VK_KHR_portability_subset";
        if (runtime.portability) {
            dc.enabledExtensionCount = 1;
            dc.ppEnabledExtensionNames = &subset;
        }
        const char* sharing = "VK_KHR_external_memory_win32";
        if (external) {
            dc.enabledExtensionCount = 1;
            dc.ppEnabledExtensionNames = &sharing;
        }
        check(CreateDevice(physical, &dc, nullptr, &device));
        GetDeviceQueue(device, family, 0, &queue);
        pitch = ((options.gray16 ? 1u : 3u) * w * h + 1) / 2;
        const auto planeBytes = [&](StructuralInput input) {
            const auto y = 1ull * w * h * (input.depth == 10 ? 2 : 1);
            return options.luma_only() ? y : y + y / 2;
        };
        if (first.depth)
            pitch = static_cast<U>(planeBytes(first) / 4);
        const auto inputBytes = first.depth ? 4ull * pitch + planeBytes(second) : 8ull * pitch;
        if (staged)
            allocate(uploads, (pipeline ? 16ull : 8ull) * pitch, true);
        allocate(buffers[0], inputBytes, !staged && !external, true);
        // The planar and gray16 lumas need no conversion beyond luma(), and the local Sobel (packed) reads no y[].
        // Only where the input is device-local: the tiles' halos read a pixel about 4 times.
        direct = options.three && packed && (first.depth != 0 || options.gray16) && buffers[0].device_local;
        // Reuse the current device-local input slot for odd MS-SSIM pyramid levels
        // once conversion finishes, saving (w/2)*(h/2)*8 bytes of VRAM.
        recycle = fused && options.multi && buffers[0].device_local &&
                  buffers[0].size >= 8ull * (w / 2) * (h / 2);
        const bool store = (options.three && !direct) || options.ssim || options.multi || separate;
        allocate(buffers[1], store ? 8ull * (w * h + (options.multi && !recycle ? (w / 2) * (h / 2) : 0)) : 8, false);
        // Binding 2 is retained as a minimal placeholder; PQ/PU21 are evaluated directly in the shader.
        allocate(buffers[2], 4, false);
        // One result per workgroup, plus three-region counts and pyramid levels.
        U partials = options.psnr ? blocks(w) * blocks(h) : 0;
        if (options.three)
            partials += (packed ? 1u : 2u) * blocks(w - 10) * blocks(h - 10);
        for (U level = 0; level < (options.multi ? 5u : options.ssim ? 1u : 0u); ++level)
            partials += blocks((w >> level) - 10) * blocks((h >> level) - 10);
        allocate(buffers[3], 16ull * std::max(1u, partials), true);
        // On discrete GPUs, scattered per-workgroup writes to host-visible
        // memory cross PCIe. Keep the shader's partial target in device-local
        // VRAM and DMA it once to the host-cached readback buffer at frame end.
        if (!buffers[3].device_local && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            allocate(partial_dev, buffers[3].size, false);
            stage_partials = true;
        }
        allocate(buffers[4], 4, false);

        // Reserve the optional slot last. Only use it for the measured
        // configurations, and return one RGB pair to the host reader pool.
        // Apple's GPUs (measured on the M1 Pro) share the Mac's memory, and the slot holds one more input pair
        // (95 MB as RGB): not on Macs with 8 GB. MoltenVK gives the whole memory of the Mac as the heap's size.
        // Allocation can disable concurrent host copies when BAR memory is unavailable.
        policy.concurrent = concurrent;
        const auto slots = slot_plan(adapter, policy, upload, w, h);
        if (slots != SlotPlan::single) {
            try {
                allocate(alternate, inputBytes, !staged && !external, true);
                if (slots == SlotPlan::opportunistic) {
                    wide = concurrent;
                    concurrent = true;
                    pipeline = overlap = true;
                }
                name += " (alternating GPU slots)";
            } catch (const std::runtime_error&) {
                if (slots == SlotPlan::mandatory)
                    throw;
                release(alternate);
            }
        }
        if (pipeline)
            allocate(partial_alt, buffers[3].size, true);

        std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
        for (U i = 0; i < 5; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 5,
                                           bindings.data()};
        check(CreateDescriptorSetLayout(device, &li, nullptr, &layout));
        const U sets = pipeline ? 2u : 1u;
        VkDescriptorPoolSize count{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * sets};
        VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, sets, 1, &count};
        check(CreateDescriptorPool(device, &pci, nullptr, &descriptors));
        std::array<VkDescriptorSet, 2> bindings_by_slot{};
        for (U j = 0; j < sets; ++j) {
            auto& set = bindings_by_slot[j];
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptors, 1,
                                           &layout};
            check(AllocateDescriptorSets(device, &ai, &set));
            std::array<VkDescriptorBufferInfo, 5> infos{};
            std::array<VkWriteDescriptorSet, 5> writes{};
            for (U i = 0; i < 5; ++i) {
                const VkBuffer handle =
                    (j && i == 0 && overlap) ? alternate.handle
                    : (i == 3 && stage_partials) ? partial_dev.handle
                    : (j && i == 3) ? partial_alt.handle
                                    : buffers[i].handle;
                infos[i] = {handle, 0, buffers[i].size};
                writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set,       i,      0, 1,
                             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &infos[i], nullptr};
            }
            UpdateDescriptorSets(device, 5, writes.data(), 0, nullptr);
        }
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &layout, 1, &range};
        check(CreatePipelineLayout(device, &pl, nullptr, &pipeline_layout));
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, sizeof(code), code};
        if (packed && options.three)
            name += " (packed regions)";
        if (fused && options.multi)
            name += " (fused pyramid)";
        if (recycle && options.multi)
            name += first.depth ? " (reused YUV)" : " (reused RGB)";
        if (wave) {
            sm.codeSize = sizeof(waveCode);
            sm.pCode = waveCode;
            name += " (subgroup)";
        }
        check(CreateShaderModule(device, &sm, nullptr, &shader));
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
        check(CreateCommandPool(device, &pc, nullptr, &pool));
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
                                       VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        ca.commandBufferCount = pipeline ? 2 : 1;
        check(AllocateCommandBuffers(device, &ca, commands.data()));
        if (staged && overlap)
            check(AllocateCommandBuffers(device, &ca, transfers.data()));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        check(CreateFence(device, &fi, nullptr, &fence));
        if (first.depth && !external)
            download_lane.start();
        // NVDEC needs the output addresses before it can start. Record
        // pipelines independently so the first picture can arrive meanwhile.
        auto compile = [this, bindings_by_slot, sets, staged, separate] {
            // Only the input slot changes. One fence protects the single
            // compute workspace and results shared between both command buffers.
            for (U i = 0; i < (pipeline ? 2u : 1u); ++i) {
                cmd = commands[i];
                used = 0;
                VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
                check(BeginCommandBuffer(cmd, &begin));
                CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1,
                                      &bindings_by_slot[i % sets], 0, nullptr);
                if (staged) {
                    VkBufferCopy copy{i * buffers[0].size, 0, buffers[0].size};
                    if (overlap)
                        check(BeginCommandBuffer(transfers[i], &begin));
                    CmdCopyBuffer(overlap ? transfers[i] : cmd, uploads.handle,
                                  overlap && i ? alternate.handle : buffers[0].handle, 1, &copy);
                    if (overlap)
                        check(EndCommandBuffer(transfers[i]));
                }
                if (options.three)
                    CmdFillBuffer(cmd, buffers[4].handle, 0, 4, 0);
                if (staged || options.three)
                    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                record(separate);
                if (stage_partials) {
                    VkMemoryBarrier toCopy{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT};
                    CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                       &toCopy, 0, nullptr, 0, nullptr);
                    VkBufferCopy copy{0, 0, 16ull * std::max(1u, used)};
                    CmdCopyBuffer(cmd, partial_dev.handle, (i && partial_alt.handle) ? partial_alt.handle : buffers[3].handle,
                                  1, &copy);
                    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, true);
                } else {
                    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, true);
                }
                check(EndCommandBuffer(cmd));
            }
        };
        if (external)
            recording = std::async(std::launch::async, compile);
        else
            compile();
    }
    void barrier(VkPipelineStageFlags stage, VkAccessFlags access, bool host = false) {
        VkMemoryBarrier m{
            VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, access,
            static_cast<U>(host ? VK_ACCESS_HOST_READ_BIT : VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)};
        CmdPipelineBarrier(cmd, stage, host ? VK_PIPELINE_STAGE_HOST_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                           &m, 0, nullptr, 0, nullptr);
    }
    Slice dispatch(U op, Params& p, U width, U height, U outputs = 0) {
        if (!pipelines[op]) {
            const U shape = 16u;
            const U args[] = {op, shape, 256 / shape, recycle, fused, packed, packed, first.depth != 0};
            VkSpecializationMapEntry entries[8]{};
            for (U j = 0; j < 8; ++j)
                entries[j] = {j, j * 4, sizeof(U)};
            VkSpecializationInfo spec{8, entries, sizeof(args), args};
            VkComputePipelineCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.layout = pipeline_layout;
            ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        nullptr,
                        0,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        shader,
                        "main",
                        &spec};
            check(CreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipelines[op]));
        }
        p.start = used;
        p.pairs = blocks(width) * blocks(height);
        used += p.pairs * outputs;
        if (16ull * used > buffers[3].size)
            throw std::runtime_error("Vulkan partial buffer overflow");
        CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[op]);
        CmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
        CmdDispatch(cmd, blocks(width), blocks(height), 1);
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        return {p.start, p.pairs};
    }
    void record(bool separate) {
        Params p{};
        if (first.depth) {
            p.coeffA = structural::coefficients(options.matrix, first.full);
            p.coeffB = structural::coefficients(options.test_matrix, second.full);
            p.formatA = (first.depth == 10 ? 1u : 0u) + (first.full ? 2u : 0u);
            p.formatB = (second.depth == 10 ? 1u : 0u) + (second.full ? 2u : 0u);
        }
        if (options.gray16)
            p.formatA = p.formatB = 7;  // Wide, full, 16-bit gray.
        p.pitch = pitch;
        p.w = w;
        p.h = h;
        auto weights = [](int color, float& r, float& b) {
            const structural::Weights coefficients(color);
            r = coefficients.red;
            b = coefficients.blue;
        };
        if (options.three) {
            p.flags = 8u | (direct ? 32u : 0u);
            weights(options.matrix, p.r, p.b);
            weights(options.test_matrix ? options.test_matrix : options.matrix, p.r2, p.b2);
            if (!direct)
                dispatch(0, p, w, h);
            dispatch(3, p, w, h);
            regions = dispatch(5, p, w - 10, h - 10, packed ? 1 : 2);
        }
        p.flags = (options.psnr ? 1u : 0u) | (options.ssim ? 2u : 0u) | (options.multi ? 4u : 0u);
        if (!p.flags)
            return;
        weights(options.primaries, p.r, p.b);
        p.r2 = p.r;
        p.b2 = p.b;
        error = dispatch(options.psnr && !separate ? 1 : 0, p, w, h, options.psnr && !separate ? 1 : 0);
        if (options.psnr && separate)
            error = dispatch(2, p, w, h, 1);
        for (U level = 0; level < (options.multi ? 5u : options.ssim ? 1u : 0u); ++level) {
            if (level) {
                p.dst = p.src ? 0 : w * h;
                if (!fused)
                    dispatch(4, p, p.w / 2, p.h / 2);
                p.src = p.dst;
                p.w /= 2;
                p.h /= 2;
            }
            if (fused && options.multi && level < 4) {
                p.dst = p.src ? 0 : w * h;
                p.flags |= 16;
            } else
                p.flags &= ~16u;
            levels[level] = dispatch(5, p, p.w - 10, p.h - 10, 1);
        }
    }
    std::optional<StructuralScores> push(const void* source, const void* test) {
        auto* dest = uploads.mapped ? static_cast<U*>(uploads.mapped) + slot * 2ull * pitch
                                    : static_cast<U*>(slot ? alternate.mapped : buffers[0].mapped);
        const size_t n = (options.gray16 ? 2ull : 6ull) * w * h;
        if (concurrent) {
            const size_t part = wide ? n / 2 : n;
            if (wide) {
                lanes[1].copy(reinterpret_cast<char*>(dest) + part, static_cast<const char*>(source) + part, n - part);
                lanes[2].copy(reinterpret_cast<char*>(dest + pitch) + part, static_cast<const char*>(test) + part,
                              n - part);
            }
            lanes[0].copy(dest + pitch, test, part);
            std::memcpy(dest, source, part);
            for (U i = 0; i < (wide ? 3u : 1u); ++i)
                lanes[i].copied.acquire();
        } else {
            std::memcpy(dest, source, n);
            std::memcpy(dest + pitch, test, n);
        }
        return submit_pair();
    }
    std::optional<StructuralScores> push_planes(int a, int b) {
        if (recording.valid())
            recording.get();
        if (shared_slots) {
            if (a != b || a < 0 || a > 1 || (pending && static_cast<U>(a) != slot))
                throw std::runtime_error("Unexpected shared decoder slot order");
            slot = static_cast<U>(a);
            return submit_pair();
        }
        // The previous submission reads the other input. Both synchronous
        // device copies finish before submit and before freeing decoder slots.
        auto& buffer = slot ? alternate : buffers[0];
        auto put = [&](GpuFrameStream* stream, StructuralInput input, int picture, std::uint64_t offset) {
            const std::int64_t stride = static_cast<std::int64_t>(w) * (input.depth == 10 ? 2 : 1);
            const auto plane = static_cast<std::uint64_t>(stride) * h;
            if (external) {
                const auto base = buffer.address + offset;
                if (options.luma_only())
                    stream->copy_luma(picture, base, stride);
                else
                    stream->copy_planes(picture, {base, base + plane, base + plane + plane / 4},
                                        {stride, stride / 2, stride / 2});
            } else {
                stream->download(picture, {static_cast<std::uint8_t*>(buffer.mapped) + offset,
                                           static_cast<std::size_t>(options.luma_only() ? plane : plane + plane / 2)});
            }
        };
        if (external) {
            put(source_stream, first, a, 0);
            put(test_stream, second, b, 4ull * pitch);
        } else {
            const auto bytesFor = [&](StructuralInput input) -> std::size_t {
                const auto plane = static_cast<std::size_t>(w) * h * (input.depth == 10 ? 2 : 1);
                return options.luma_only() ? plane : plane + plane / 2;
            };
            auto* dst = static_cast<std::uint8_t*>(buffer.mapped);
            download_lane.run(test_stream, b, dst + 4ull * pitch, bytesFor(second));
            std::exception_ptr firstErr;
            try {
                source_stream->download(a, {dst, bytesFor(first)});
            } catch (...) {
                firstErr = std::current_exception();
            }
            download_lane.done.acquire();
            if (firstErr)
                std::rethrow_exception(firstErr);
            if (download_lane.failure)
                std::rethrow_exception(download_lane.failure);
        }
        return submit_pair();
    }
    std::optional<StructuralScores> push_yuv(const StructuralYuv& a, const StructuralYuv& b) {
        if (recording.valid())
            recording.get();
        if (external)
            throw std::logic_error("External GPU workspace cannot accept host YUV planes");
        auto& buffer = slot ? alternate : buffers[0];
        const auto copy_side = [&](const StructuralYuv& src, std::uint8_t* dst, StructuralInput input) {
            const std::size_t elem = input.depth == 10 ? 2 : 1;
            const std::size_t y_row = static_cast<std::size_t>(w) * elem;
            for (U r = 0; r < h; ++r) {
                std::memcpy(dst + static_cast<std::size_t>(r) * y_row,
                            src.data[0] + static_cast<std::ptrdiff_t>(r) * src.pitch[0], y_row);
            }
            if (!options.luma_only()) {
                const U cw = w / 2, ch = h / 2;
                const std::size_t c_row = static_cast<std::size_t>(cw) * elem;
                std::uint8_t* u_dst = dst + y_row * h;
                std::uint8_t* v_dst = u_dst + c_row * ch;
                for (U r = 0; r < ch; ++r) {
                    std::memcpy(u_dst + static_cast<std::size_t>(r) * c_row,
                                src.data[1] + static_cast<std::ptrdiff_t>(r) * src.pitch[1], c_row);
                    std::memcpy(v_dst + static_cast<std::size_t>(r) * c_row,
                                src.data[2] + static_cast<std::ptrdiff_t>(r) * src.pitch[2], c_row);
                }
            }
        };
        auto* dst = static_cast<std::uint8_t*>(buffer.mapped);
        copy_side(a, dst, first);
        copy_side(b, dst + 4ull * pitch, second);
        return submit_pair();
    }
    std::optional<StructuralScores> submit_pair() {
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        // The other input slot may transfer while the previous compute is
        // still in flight. Double-buffered partials let the next submission
        // start immediately while the CPU reduces the previous slot's totals.
        if (transfers[slot]) {
            submit.pCommandBuffers = &transfers[slot];
            check(QueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        }
        const bool hadPending = pending;
        const U prevSlot = pending_slot;
        if (hadPending) {
            check(WaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
            pending = false;
        }
        submit.pCommandBuffers = &commands[slot];
        check(ResetFences(device, 1, &fence));
        check(QueueSubmit(queue, 1, &submit, fence));
        pending = true;
        pending_slot = slot;
        if (!pipeline)
            return drain();
        slot ^= 1;
        return hadPending ? std::optional<StructuralScores>(reduce_partials(prevSlot)) : std::nullopt;
    }
    StructuralScores reduce_partials(U resultSlot) {
        const float* base = static_cast<const float*>(resultSlot && partial_alt.mapped ? partial_alt.mapped
                                                                                        : buffers[3].mapped);
        const auto total = [&](Slice s, U component) {
            const float* values = base + 4 * s.at + component;
            double sum = 0;
            for (U i = 0; i < s.n; ++i)
                sum += values[4 * i];
            if (!std::isfinite(sum))
                throw std::runtime_error("Invalid structural Vulkan result");
            return sum;
        };
        StructuralScores result;
        if (options.three) {
            double weight = 0;
            double counts[3]{};
            double sums[3]{};
            const float* data = base + 4 * regions.at;
            if (packed) {
                // One tile contains at most 256 windows. Two nine-bit
                // counters add exactly, including on partially filled tiles.
                for (U j = 0; j < regions.n; ++j) {
                    const float* p = data + 4 * j;
                    sums[0] += p[0];
                    sums[1] += p[1];
                    sums[2] += p[2];
                    const float n = p[3];
                    if (!(n >= 0 && n <= 131072))
                        throw std::runtime_error("Invalid structural region counts");
                    counts[0] += static_cast<U>(n) & 511u;
                    counts[1] += static_cast<U>(n) >> 9;
                }
                counts[2] = double(w - 10) * (h - 10) - counts[0] - counts[1];
            } else {
                const float* cdata = data + 4 * regions.n;
                for (U j = 0; j < regions.n; ++j) {
                    const float* p = data + 4 * j;
                    const float* cp = cdata + 4 * j;
                    sums[0] += p[0];
                    sums[1] += p[1];
                    sums[2] += p[2];
                    counts[0] += cp[0];
                    counts[1] += cp[1];
                    counts[2] += cp[2];
                }
            }
            for (U c = 0; c < 3; ++c) {
                if (!std::isfinite(sums[c]) || !std::isfinite(counts[c]))
                    throw std::runtime_error("Invalid structural Vulkan result");
                if (counts[c] > 0) {
                    const double factor = c == 0 ? 2. : 1.;
                    result.three += factor * sums[c] / counts[c];
                    weight += factor;
                }
            }
            if (!weight)
                throw std::runtime_error("Empty structural Vulkan result");
            result.three /= weight;
        }
        if (options.psnr) {
            const double sum = total(error, 0);
            result.psnr = sum == 0 ? 120 : std::min(120., 10 * std::log10(65536. * w * h / sum));
        }
        double level0Cs = 0;
        if (options.ssim && options.multi) {
            const float* data = base + 4 * levels[0].at;
            double ssimSum = 0;
            for (U j = 0; j < levels[0].n; ++j) {
                ssimSum += data[4 * j];
                level0Cs += data[4 * j + 1];
            }
            if (!std::isfinite(ssimSum) || !std::isfinite(level0Cs))
                throw std::runtime_error("Invalid structural Vulkan result");
            result.ssim = ssimSum / ((w - 10) * (h - 10));
        } else if (options.ssim) {
            result.ssim = total(levels[0], 0) / ((w - 10) * (h - 10));
        }
        if (options.multi) {
            constexpr double exponents[] = {.0448, .2856, .3001, .2363, .1333};
            result.multi = 1;
            for (U i = 0; i < 5; ++i) {
                const double sum = (i == 0 && options.ssim) ? level0Cs : total(levels[i], i == 4 ? 0 : 1);
                const double mean = sum / (((w >> i) - 10) * ((h >> i) - 10));
                result.multi *= std::pow(std::max(0., mean), exponents[i]);
            }
        }
        return result;
    }
    std::optional<StructuralScores> drain() {
        if (!pending)
            return std::nullopt;
        check(WaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        pending = false;
        return reduce_partials(pending_slot);
    }
};
StructuralGpu::StructuralGpu(int device, unsigned width, unsigned height, StructuralOptions options,
                             StructuralUpload upload, bool separate, StructuralKernel kernel, StructuralInput a,
                             StructuralInput b)
    : state_(std::make_unique<State>()) {
    const U minimum = options.multi ? 176u : options.three || options.ssim ? 11u : 1u;
    if (width < minimum || height < minimum)
        throw std::invalid_argument("Picture too small for structural metric");
    if (options.gray16 && (!options.luma_only() || a.depth || b.depth))
        throw std::invalid_argument("Gray input requires standalone 3-SSIM");
    state_->baseline = kernel == StructuralKernel::reference;
    state_->w = width;
    state_->h = height;
    if (a.depth || b.depth) {
        if (!a.depth || !b.depth || width % 8 || height % 2 || height < 16 || upload != StructuralUpload::direct ||
            (a.depth != 8 && a.depth != 10) || (b.depth != 8 && b.depth != 10))
            throw std::invalid_argument("Invalid structural plane layout");
        state_->first = a;
        state_->second = b;
    }
    state_->options = options;
    state_->init(device, upload, separate);
    if (state_->concurrent) {
        try {
            state_->start_copy_thread();
            state_->name += state_->wide ? " (4 copies)" : " (concurrent uploads)";
        } catch (const std::system_error&) {
            state_->concurrent = false;
            if (upload != StructuralUpload::automatic)
                throw;
        }
    }
}
StructuralGpu::~StructuralGpu() {
    if (state_->shared_slots) {
        // Early EOF and cancellation can leave CUDA writing a later picture.
        // Join before unimporting. If a feeder was detached, keep its backing
        // allocations alive for the remainder of the isolated worker process.
        const bool a = state_->source_stream->stop_feeder();
        const bool b = state_->test_stream->stop_feeder();
        if (!a || !b)
            (void)state_.release();
    }
}
const std::string& StructuralGpu::name() const { return state_->name; }
std::optional<StructuralScores> StructuralGpu::push(const void* source, const void* test) {
    if (state_->first.depth)
        throw std::logic_error("Expected decoder slots");
    return state_->push(source, test);
}
void StructuralGpu::bind(GpuFrameStream& a, GpuFrameStream& b, bool share_slots) {
    if (!state_->first.depth || state_->source_stream)
        throw std::logic_error("Unexpected decoder binding");
    if (state_->external && (!a.copies_planes() || !b.copies_planes() || !a.shares_gpu_memory_with(b)))
        throw std::runtime_error("Decoders cannot share Vulkan input");
    state_->source_stream = &a;
    state_->bind(state_->buffers[0]);
    state_->bind(state_->alternate);
    state_->test_stream = &b;
    if (share_slots) {
        if (!state_->external)
            throw std::logic_error("No device pool to share");
        const auto offset = 4ull * state_->pitch;
        auto& front = state_->buffers[0];
        auto& back = state_->alternate;
        // If either bind fails neither feeder has started. Discard both
        // decoders instead of retrying with partially redirected outputs.
        state_->shared_slots = true;
        a.set_output_slots(front.address, back.address, offset);
        b.set_output_slots(front.address + offset, back.address + offset, front.size - offset);
        state_->name += " (decoder writes Vulkan slots)";
    }
}
std::optional<StructuralScores> StructuralGpu::push_planes(int a, int b) {
    if (!state_->test_stream)
        throw std::logic_error("No decoder input");
    return state_->push_planes(a, b);
}
std::optional<StructuralScores> StructuralGpu::push_yuv(const StructuralYuv& a, const StructuralYuv& b) {
    if (!state_->first.depth)
        throw std::logic_error("Expected YUV structural workspace");
    return state_->push_yuv(a, b);
}
std::optional<StructuralScores> StructuralGpu::drain() { return state_->drain(); }
StructuralScores StructuralGpu::score(const void* source, const void* test) {
    if (state_->pending)
        throw std::logic_error("Drain structural scoring before synchronous use");
    auto immediate = push(source, test);
    return immediate ? *immediate : drain().value();
}
}  // namespace vml
