// Internal state and Vulkan helpers shared between structural_gpu.cpp (setup,
// buffer allocation, pipeline/command recording) and structural_gpu_run.cpp
// (frame uploads, submissions, partial reductions). Private to vml_core.
#pragma once

#include "structural_policy.h"
#include "submission_fence.h"
#include "vml/gpu_frames.h"
#include "vml/platform/library.h"
#include "vml/structural_gpu.h"
#include "vulkan_instance.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <optional>
#include <semaphore>
#include <stdexcept>
#include <string>
#include <thread>

namespace vml {

namespace structural_gpu_parts {

using U = std::uint32_t;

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

struct Slice {
    U at = 0, n = 0;
};

inline void check(VkResult status) {
    if (status != VK_SUCCESS)
        throw std::runtime_error("Structural Vulkan failure " + std::to_string(status));
}

inline U blocks(U n) { return (n + 15) / 16; }

const VulkanInstance& structural_instance();

}  // namespace structural_gpu_parts

struct StructuralGpu::State {
    using U = structural_gpu_parts::U;
    using Params = structural_gpu_parts::Params;
    using Buffer = structural_gpu_parts::Buffer;
    using Slice = structural_gpu_parts::Slice;

    const VulkanInstance& instance = structural_gpu_parts::structural_instance();
    const platform::DynamicLibrary& library = instance.runtime().library;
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
    bool external = false;
    SubmissionFence<GpuFrameStream> flight;
    std::future<void> recording;
    Buffer uploads, alternate, partial_alt, partial_dev;
    bool stage_partials = false;
    std::array<VkCommandBuffer, 2> transfers{};
    structural_policy::UploadPolicy policy{};
    std::array<VkCommandBuffer, 2> commands{};
    U slot = 0;
    bool baseline = false;
    bool recycle = false;
    bool wave = false, fused = false, packed = false;
    // 3-SSIM's ops 3 and 5 read the lumas from the input themselves, without op 0 and its y[] copy.
    bool direct = false;
    std::array<Buffer, 5> buffers{};
    std::string name;
    ScoringAdapter selected_adapter;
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

    // Setup and command-buffer recording (structural_gpu.cpp)
    void start_copy_thread();
    ~State();
    void release(Buffer& b);
    void allocate(Buffer& buf, VkDeviceSize size, bool host, bool preferLocal = false);
    void bind(Buffer& buf);
    void init(int index, StructuralUpload upload, bool separate);
    void barrier(VkPipelineStageFlags stage, VkAccessFlags access, bool host = false);
    Slice dispatch(U op, Params& p, U width, U height, U outputs = 0);
    void record(bool separate);

    // Frame submission and partial reduction (structural_gpu_run.cpp)
    std::optional<StructuralScores> push(const void* source, const void* test);
    std::optional<StructuralScores> push_planes(int a, int b);
    std::optional<StructuralScores> push_yuv(const StructuralYuv& a, const StructuralYuv& b);
    std::optional<StructuralScores> submit_pair();
    StructuralScores reduce_partials(U resultSlot);
    std::optional<unsigned> complete_submission();
    std::optional<StructuralScores> drain();
};

}  // namespace vml
