// Vulkan VMAF/NEG/v1 feature engine wrapper (tools/vmaf_vulkan from libvmaf-fast).
// Shaders use integer arithmetic bit-exact with libvmaf's CUDA code;
// probe_vulkan() verifies driver shader compilation against known SHA-256 digests.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "vml/libvmaf.h"
#include "vml/memory_fit.h"
#include "vml/pair_scorer.h"
#include "vml/platform/gpus.h"
#include "vml/platform/library.h"
#include "vml/threads.h"

namespace vml {

// Thrown when Vulkan VMAF fails and should fall back to CPU.
class VmafVulkanError : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// Vulkan physical device summary returned by the engine.
struct VulkanDevice {
    int index = 0;  // Vulkan device ordinal accepted by engine create()
    std::string name;
    std::uint32_t vendor = 0;  // PCI vendor ID (0x10DE NVIDIA, 0x8086 Intel, 0x1002 AMD)
    std::uint32_t kind = 0;    // VkPhysicalDeviceType (1 = integrated, 2 = discrete)
    bool usable = false;       // supports required shader features (64-bit integers)

    bool is_radeon() const { return vendor == 0x1002; }
};

// Opaque handle to a Vulkan engine scoring context.
struct VulkanContext;

class GpuFrameStream;  // gpu_frames.h

// Dynamic wrapper around the bundled vmaf_vulkan library (mirrors fast/vulkan/vmaf_vulkan.cpp).
struct VulkanEngine {
    explicit VulkanEngine(const std::filesystem::path& path);

    platform::DynamicLibrary library;
    int (*device)(int index, char* name, int name_bytes, std::uint32_t* vendor, std::uint32_t* type,
                  std::uint32_t* flags);
    std::uint64_t (*device_luid)(int index);  // the Windows adapter, 0 where the driver names none
    int (*create)(VulkanContext** out, int device, int width, int height, int bit_depth, int flags);
    void (*destroy)(VulkanContext* context);
    const char* (*error)();
    int (*submit)(VulkanContext* context, const std::uint8_t* reference, std::ptrdiff_t reference_stride,
                  const std::uint8_t* distorted, std::ptrdiff_t distorted_stride, int score);
    int (*flush)(VulkanContext* context);
    int (*features)(VulkanContext* context, unsigned index, double* out);
    int (*sums)(VulkanContext* context, unsigned index, std::uint64_t* out, int count);
    // Zero-copy host staging pointers + commit (avoids submit()'s memcpy).
    int (*staging)(VulkanContext* context, std::uint8_t** reference, std::uint8_t** distorted, std::uint32_t* stride);
    int (*commit)(VulkanContext* context, int score);
    // Shared GPU memory export and slot acquisition for GPU-decoder handoff.
    int (*export_memory)(VulkanContext* context, int slot, void** handle, std::uint64_t* bytes);
    int (*shared_next)(VulkanContext* context, int* slot, std::uint32_t* stride, std::uint32_t* distorted_offset);
    // VMAF v1 context creation accepting `count` options (9 base options + optional HDR adm_skip_scale0).
    int (*create_v1_ex)(VulkanContext** out, int device, int width, int height, int bit_depth, int flags,
                        const double* options, int count);
    int (*features_v1)(VulkanContext* context, double* out, unsigned frames);
    int (*v1_cambi)(VulkanContext* context, const double* options);
    int (*v1_cambi_scores)(VulkanContext* context, double* out, unsigned frames);
    int (*v1_speed)(VulkanContext* context, const double* options);
    int (*v1_speed_scores)(VulkanContext* context, double* out, unsigned frames);
    // GPU CIEDE2000 (45 - 20 log10(dE00)) for host or shared even-sized 4:2:0 frames.
    int (*v1_ciede)(VulkanContext* context);
    int (*v1_ciede_scores)(VulkanContext* context, double* out, unsigned frames);
    // GPU MS-SSIM (`planes`: 1 = Y, 3 = YCbCr 4:2:0; scores plane 0=Y, 1=Cb, 2=Cr).
    int (*v1_ms_ssim)(VulkanContext* context, int planes);
    int (*v1_ms_ssim_scores)(VulkanContext* context, double* out, unsigned frames, int plane);
    // Per-plane VMAF features (`planes` bitmask: 1=Y, 2=Cb, 4=Cr).
    int (*v1_vmaf)(VulkanContext* context, unsigned planes);
    int (*v1_vmaf_features)(VulkanContext* context, int plane, unsigned index, double* out);
    // Unified YUV metric start/read API (psnr, ssim, xpsnr, psnr_hvs, etc.); optional on older DLLs.
    int (*v1_start)(VulkanContext* context, const char* name, unsigned planes, const double* options, int count);
    int (*scores)(VulkanContext* context, const char* name, int plane, double* out, unsigned frames);
    int (*submit_v1)(VulkanContext* context, const std::uint8_t* const* planes, const std::ptrdiff_t* strides,
                     int score);
    int (*chroma_staging)(VulkanContext* context, std::uint8_t** planes, std::uint32_t* stride);
    int (*shared_chroma)(VulkanContext* context, std::uint64_t* offset, std::uint32_t* spacing, std::uint32_t* stride);
    // External Vulkan/texture handoff entry points (AMD/vvdec-vulkan timeline sync & Windows textures).
    int (*shared_device)(VulkanContext* context, std::uint8_t* device_uuid, std::uint8_t* driver_uuid,
                         std::uint32_t* memory_type);
    int (*import_timeline)(VulkanContext* context, void* handle);
    int (*commit_after)(VulkanContext* context, std::uint64_t value);
    int (*pictures)(VulkanContext* context, void* reference, std::uint32_t reference_width,
                    std::uint32_t reference_height, int reference_x, int reference_y, void* distorted,
                    std::uint32_t distorted_width, std::uint32_t distorted_height, int distorted_x, int distorted_y);
    int (*pictures_mode)(VulkanContext* context);
    // Mixed GPU+CPU staging: host luma buffer for side `which` (0=ref, 1=dist), uploaded on commit.
    int (*shared_host_plane)(VulkanContext* context, int which, std::uint8_t** plane, std::uint32_t* stride);
    // Split shared-slot export (`part` 0=source, 1=test) for two independent GPU decoders.
    int (*export_part)(VulkanContext* context, int slot, int part, void** handle, std::uint64_t* bytes);
    // GPU HDR picture conversion (libvmaf vmaf_picture_convert_gpu_plan) + single-frame verification.
    int (*v1_convert)(VulkanContext* context, const std::uint32_t* const* plans, const std::size_t* words);
    int (*test_convert)(VulkanContext* context, int side, const std::uint16_t* const* planes,
                        const std::ptrdiff_t* strides, std::uint16_t* const* out, const std::ptrdiff_t* out_strides);
    // Destination offset/dimensions for copying raw 16-bit planes into shared GPU conversion slots.
    int (*convert_source)(VulkanContext* context, int side, int plane, std::uint64_t* offset, std::uint32_t* width,
                          std::uint32_t* height);
    // Queries VK_EXT_memory_budget usage/budget/spilled bytes for `device` (-1 if unavailable).
    int (*memory)(int device, std::uint64_t* used, std::uint64_t* budget, std::uint64_t* spilled);
};

// Frames in flight (encoded in bits 8..15 of context flags).
inline constexpr int vulkan_frames_in_flight = 3;
// Split-buffer contexts use 4 in-flight frames to hide vvdec-vulkan copy queue latency
// (~10% faster on 1080p VMAF+NEG+v1 on RTX 5090; 6 gave no further gain).
inline constexpr int vulkan_split_frames_in_flight = 4;
// Context flag: frames arrive via shared GPU memory (SharedSlots).
inline constexpr int vulkan_shared_flag = 1 << 19;
// Context flag (with vulkan_shared_flag): separate source/test buffers per slot
// (avoids importing the same allocation twice in one process, which NVIDIA Windows rejects).
inline constexpr int vulkan_split_flag = 1 << 3;
// Context flag: copy input frames out of slots before GPU HDR conversion.
inline constexpr int vulkan_convert_flag = 1 << 1;

// Packs in-flight count and shared/split flags for VulkanEngine::create().
inline int vulkan_context_flags(bool shared, bool split) {
    const int in_flight = split ? vulkan_split_frames_in_flight : vulkan_frames_in_flight;
    return (in_flight << 8) | (shared ? vulkan_shared_flag : 0) | (split ? vulkan_split_flag : 0);
}

// Bits 16..18: disable luma motion/VIF/ADM allocations (for GpuMetricsScorer-only contexts).
inline constexpr int vulkan_no_vmaf_features_flags = 7 << 16;
// Chroma-only flag (for VMAF YUV U/V without allocating or reading luma).
inline constexpr int vulkan_chroma_only_flag = 1 << 4;
// Motion and ADM as libvmaf's CPU code calculates them (the blur of two frames' difference, and rows rounded whole)
// rather than as its CUDA code (the difference of two rounded blurs, and parts of rows rounded): what 12-bit scores are
// made with.
inline constexpr int vulkan_cpu_scores_flag = 1 << 5;

// Throws VmafVulkanError with the engine's error message if `error < 0`.
void check_vulkan(const VulkanEngine& engine, int error, const std::string& what);

// Path to the bundled vmaf_vulkan shared library.
std::filesystem::path vulkan_engine_path();

// Process-wide singleton loader for the bundled VulkanEngine; throws VmafVulkanError on failure.
const VulkanEngine& vulkan_engine();

// Provenance string for Vulkan VMAF scores ("libvmaf-fast v1 (Vulkan)").
std::string vulkan_library_build();

// Enumerates Vulkan physical devices in driver order; throws VmafVulkanError on failure.
std::vector<VulkanDevice> vulkan_devices();

// Picks the first usable discrete GPU, else first usable integrated GPU, else nullopt.
std::optional<VulkanDevice> best_vulkan_device(const std::vector<VulkanDevice>& found);
// Picks the Vulkan scoring GPU: `VML_VMAF_VULKAN_DEVICE` override, else user's
// chosen GPU (gpu_choice.h; returns nullopt rather than falling back to another GPU
// if the chosen one is unusable), else best_vulkan_device().
std::optional<VulkanDevice> chosen_vulkan_device(const std::vector<VulkanDevice>& found);
// Query IDs from the instance that supplied the ordinals, only for numbered selections.
std::optional<VulkanDevice> chosen_vulkan_device(
    const std::vector<VulkanDevice>& found, const std::function<std::uint64_t(int)>& device_luid,
    const std::function<std::vector<platform::GpuAdapter>()>& adapters = platform::gpu_adapters);

// Queries VK_EXT_memory_budget for `device` (never throws; nullopt if unavailable).
std::optional<GpuMemory> vulkan_memory(int device);

// Manages exported Vulkan slot buffers imported by GPU decoder(s) (NVDEC, AMD,
// vvdec-vulkan) for zero-copy frame handoff.
class SharedSlots {
public:
    // Exports and imports all slot buffers for `decoder` (and `reference` when
    // using vulkan_split_flag). Throws VmafVulkanError if sharing is unsupported.
    SharedSlots(const VulkanEngine& engine, VulkanContext* context, GpuFrameStream& decoder,
                GpuFrameStream* reference = nullptr);
    // Releases imported handles back to the decoders (must be destroyed before decoders/context).
    ~SharedSlots();
    SharedSlots(const SharedSlots&) = delete;
    SharedSlots& operator=(const SharedSlots&) = delete;

    // Device addresses and row pitch for the next slot's luma planes.
    struct Next {
        std::uint64_t reference = 0;
        std::uint64_t distorted = 0;
        std::uint32_t pitch = 0;
        std::uint64_t base = 0;
        std::uint64_t distorted_base = 0;
    };
    Next next();

    std::size_t count() const { return imports_.size(); }
    // True if source and test use separate per-slot buffers (two decoders).
    bool parts() const { return reference_ != nullptr; }

private:
    using Imports = std::vector<std::pair<std::uint64_t, void*>>;
    static void give_back(GpuFrameStream& decoder, const Imports& imports);

    const VulkanEngine& engine_;
    VulkanContext* context_;
    GpuFrameStream& decoder_;
    GpuFrameStream* reference_;
    Imports imports_;
    Imports reference_imports_;
};

// Shared chroma-plane layout within a frame slot: source U/V followed by test U/V starting at
// `offset`, spaced by `spacing` bytes, with row pitch `stride`. Per-video buffers start with U/V directly.
struct SharedChroma {
    std::uint64_t offset = 0;
    std::uint32_t spacing = 0;
    std::uint32_t stride = 0;
};
// Returns nullopt if the engine does not support shared chroma planes (check error() for details).
std::optional<SharedChroma> shared_chroma_of(const VulkanEngine& engine, VulkanContext* context);

// Wires GPU-side synchronization so the engine waits on `decoder`'s timeline semaphore directly without CPU stalls.
// Returns false if the decoder has no semaphore or the engine does not support it (one decoder per context).
bool wait_on_copies_of(GpuFrameStream& decoder, const VulkanEngine& engine, VulkanContext* context);

// Submits all planes of a reference/distorted frame pair to the Vulkan engine (vv_submit_v1).
int submit_all_planes(const VulkanEngine& engine, VulkanContext* context, const FramePlanes& reference,
                      const FramePlanes& distorted, bool score);

// Number of VMAF/NEG features returned per frame by the Vulkan engine.
inline constexpr std::size_t vulkan_feature_count = 12;

// Extracted per-frame VMAF/NEG features in engine order
// (VIF scales 0..3, ADM2, motion2, NEG VIF/ADM2, motion).
struct VulkanFeatures {
    std::vector<unsigned> frames;
    std::array<std::vector<double>, vulkan_feature_count> columns;
};

// Runs libvmaf built-in model `version` (e.g. "vmaf_v0.6.1") on `measured` features (rounded to 6 decimals).
std::vector<double> vmaf_scores(const std::string& version, const VulkanFeatures& measured);

// Vulkan PairScorer for VMAF v0.6.1 and VMAF NEG (luma only). Supports packed/planar
// host frames, direct staging writes (`add_decoded`), shared GPU copies (`add_shared`),
// and mixed GPU+CPU pairs (`add_shared_mixed`).
class VulkanScorer : public PairScorer {
public:
    // Throws VmafVulkanError if Vulkan initialization or shared memory setup fails.
    VulkanScorer(int width, int height, int bit_depth, std::vector<std::pair<std::string, std::string>> models,
                 int n_subsample = 1, std::optional<int> device = std::nullopt, GpuFrameStream* shared = nullptr,
                 GpuFrameStream* shared_reference = nullptr);
    ~VulkanScorer() override;
    VulkanScorer(const VulkanScorer&) = delete;
    VulkanScorer& operator=(const VulkanScorer&) = delete;

    std::size_t frame_bytes() const override { return frame_bytes_; }

    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // True if the next pair is scored (every n_subsample-th; unscored pairs ignore distorted).
    bool scores_next() const { return count_ % step_ == 0; }

    // Submits a pair by letting callbacks write packed luma directly into engine staging memory.
    void add_decoded(const std::function<void(std::uint8_t*)>& reference,
                     const std::function<void(std::uint8_t*)>& distorted);

    // Submits a pair copied on-GPU via `reference`/`distorted` callbacks (returning
    // timeline semaphore value if awaited via waits_on(), else 0). `at_once` runs both in parallel.
    void add_shared(const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& reference,
                    const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& distorted,
                    bool at_once = false);

    // Mixed GPU+CPU submission: `write` fills `host` side's luma in host staging memory
    // while `copy` copies the other side on-GPU. Requires takes_host_planes().
    enum class HostSide { reference = 0, distorted = 1 };  // matches vv_shared_host_plane `which`
    bool takes_host_planes() const;
    // True if the engine awaits `decoder`'s imported timeline semaphore asynchronously.
    bool waits_on(const GpuFrameStream& decoder) const { return waits_on_ == &decoder; }
    void add_shared_mixed(HostSide host, const std::function<void(std::uint8_t*)>& write,
                          const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& copy);

    // Flushes and returns extracted features for all scored frames.
    VulkanFeatures features();

    // Returns raw integer sums (up to 128) for `frame` (<256), used by probe and tests.
    std::vector<std::uint64_t> sums(unsigned frame) const;

    // Flushes and predicts scores for all configured models in order.
    PairScores finish() override;

private:
    void check(int error, const std::string& what) const;
    // Releases shared slot imports before destroying the Vulkan context.
    void release();

    const VulkanEngine& engine_;
    std::vector<std::pair<std::string, std::string>> models_;
    unsigned step_ = 1;
    unsigned count_ = 0;
    VulkanContext* context_ = nullptr;
    std::ptrdiff_t luma_stride_ = 0;
    std::size_t luma_bytes_ = 0;
    std::size_t frame_bytes_ = 0;
    std::optional<SharedSlots> shared_;
    // Decoder whose timeline semaphore is imported by the engine (nullptr if none).
    const GpuFrameStream* waits_on_ = nullptr;
    // Scratch buffer for packed rows when engine row stride has padding.
    std::vector<std::uint8_t> packed_;
    std::unique_ptr<SideThread> side_;  // lazily created for add_shared(..., at_once=true)
};

// Builds an add_shared() luma-copy callback for `decoder`'s `slot` (non-blocking
// timeline return if `scorer.waits_on(decoder)`, else synchronous returning 0).
std::function<std::uint64_t(std::uint64_t, std::int64_t)> luma_copy(const VulkanScorer& scorer,
                                                                    GpuFrameStream& decoder, int slot);

// Copies packed luma rows (`rows` x `row_bytes`) into padded destination memory (`stride`).
void copy_packed_rows(const std::uint8_t* packed, std::size_t row_bytes, std::size_t rows, std::uint8_t* plane,
                      std::ptrdiff_t stride);

// Deterministic integer-arithmetic probe frame pairs exercising all shader
// branches, verified against hardcoded SHA-256 digests (`probe_digests`).
struct VulkanProbeFrames {
    std::vector<std::vector<std::uint8_t>> reference;
    std::vector<std::vector<std::uint8_t>> distorted;
};
VulkanProbeFrames vulkan_probe_frames(int bits, int count = 3, int width = 320, int height = 192);

// Returns the SHA-256 hex digest of raw engine sums for the probe frames on `device` at `bits`.
std::string vulkan_probe_sums(int device, int bits);
// Additional check for a 12-bit comparison on an already selected device.
bool vulkan_12_bit_matches(int device);

// Result of probing Vulkan VMAF support on the chosen GPU.
struct VulkanProbe {
    bool available = false;
    std::optional<int> device;
    std::string text;
    bool failed = false;  // true if self-test produced wrong sums (vs no usable GPU)
};

// Probes the selected Vulkan GPU at 8-bit and 10-bit and accepts it only if its
// integer sums match the known digests (catching miscompiled GPU shaders).
VulkanProbe probe_vulkan();

}  // namespace vml
