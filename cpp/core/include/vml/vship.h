// Vship 5.1 C API bindings, GPU probing/selection, and planar/colour-space
// formatting for GPU SSIMULACRA2, Butteraugli, and CVVDP (execution passes live
// in vship_run.h). Bundles Vship-fast (Vulkan) in tools/vship/vulkan.
#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/frame_sync.h"
#include "vml/direct_metrics.h"
#include "vml/platform/library.h"
#include "vml/video.h"
#include "vml/vulkan_loader.h"

namespace vml {

// Thrown when Vship cannot be loaded or fails on GPU, allowing CPU fallback.
class VshipUnavailableError : public DirectRunError {
public:
    using DirectRunError::DirectRunError;
};

// Thrown when FFmpeg fails to deliver input frames to a Vship pass; retried
// once via remade_vship_pass() before falling back to another Vship build.
class VshipInputError : public VshipUnavailableError {
public:
    using VshipUnavailableError::VshipUnavailableError;
};

// Thrown when every metric's GPU pass fails, preserving per-metric error reasons.
class VshipPassesFailedError : public VshipUnavailableError {
public:
    VshipPassesFailedError(const std::string& message, MetricFailures failures)
        : VshipUnavailableError(message), failures_(std::move(failures)) {}
    const MetricFailures& failures() const { return failures_; }

private:
    MetricFailures failures_;
};

// Vship 5.1 C ABI structs mirroring VshipAPI.h.
namespace vship_api {

struct Subsampling {
    int subw = 0;
    int subh = 0;
};

struct Crop {
    int top = 0;
    int bottom = 0;
    int left = 0;
    int right = 0;
};

// Mirrors Vship_ColorSpace_t (H.273 enum codes; target_width/height == -1 keeps input size).
struct Colorspace {
    std::int64_t width = 0;
    std::int64_t height = 0;
    std::int64_t target_width = -1;
    std::int64_t target_height = -1;
    int sample = 0;
    int range = 0;
    Subsampling subsampling;
    int chromaLocation = 0;
    int colorFamily = 0;
    int YUVMatrix = 0;
    int transferFunction = 0;
    int primaries = 0;
    Crop crop;
};

struct Version {
    int major = 0;
    int minor = 0;
    int minorMinor = 0;
    int backend = 0;
};

// Mirrors Vship_DeviceInfo_t (GetDeviceInfo always writes the trailing feature matrix).
struct DeviceInfo {
    char name[256] = {};
    std::uint64_t VRAMSize = 0;
    int integrated = 0;
    int MultiProcessorCount = 0;
    int WarpSize = 0;
    bool vulkanFeatureMatrix[26] = {};
};

// Vship_StructType tags identifying init and score structs.
inline constexpr int init_ssimulacra2 = 1, init_butteraugli = 2, init_cvvdp = 3;
inline constexpr int score_ssimulacra2 = 4, score_butteraugli = 5, score_cvvdp = 6;

struct InitSsimulacra2 {
    int structType = init_ssimulacra2;
    Colorspace src_colorspace;
    Colorspace dis_colorspace;
    int gpu_id = 0;
};

struct InitButteraugli {
    int structType = init_butteraugli;
    Colorspace src_colorspace;
    Colorspace dis_colorspace;
    int Qnorm = 2;
    float intensity_multiplier = 203.0f;
    int gpu_id = 0;
};

struct ScoreSsimulacra2 {
    int structType = score_ssimulacra2;
    double score = 0.0;
};

// CVVDP init params: display model JSON (`vship_display_json`) and fps for temporal integration.
struct InitCvvdp {
    int structType = init_cvvdp;
    Colorspace src_colorspace;
    Colorspace dis_colorspace;
    float fps = 0.0f;
    bool resizeToDisplay = false;
    const char* model_key_cstr = nullptr;
    const char* model_config_json_cstr = nullptr;
    int gpu_id = 0;
};

// Butteraugli output (`dstp == nullptr` skips writing a distortion map).
struct ScoreButteraugli {
    int structType = score_butteraugli;
    double normQ = 0.0;
    double norm3 = 0.0;
    double norminf = 0.0;
    void* dstp = nullptr;
    std::int64_t dststride = 0;
};

// Cumulative JOD score since last reset_score() (`dstp == nullptr` skips distortion map).
struct ScoreCvvdp {
    int structType = score_cvvdp;
    double score = 0.0;
    void* dstp = nullptr;
    std::int64_t dststride = 0;
};

}  // namespace vship_api

// Dynamically loaded Vship 5.1+ library (older 4.x builds are rejected).
struct VshipLibrary {
    // Loads `build` from vship_library_path(); throws VshipUnavailableError or platform::LibraryError.
    explicit VshipLibrary(VshipBuild build);

    platform::DynamicLibrary library;
    vship_api::Version (*get_version)();
    std::string version_text() const;  // e.g. "5.1.2"
    int (*get_device_count)(int* count);
    int (*get_device_info)(vship_api::DeviceInfo* info, int gpu_id);
    int (*gpu_full_check)(int gpu_id);
    int (*get_error_message)(int code, char* out, int bytes);
    int (*get_detailed_last_error)(char* out, int bytes);
    // Per-GPU page-locked host memory allocation.
    int (*pinned_malloc)(void** address, std::uint64_t bytes, int gpu_id);
    int (*pinned_free)(void* address, int gpu_id);
    // Handler lifecycle and scoring (init/score structs start with Vship_StructType).
    int (*init_handler)(void** handler, void* init);
    int (*free_handler)(void* handler);
    int (*compute_handler)(void* handler, void* score, const std::uint8_t* const* source_planes,
                           const std::uint8_t* const* distorted_planes, const std::int64_t* source_strides,
                           const std::int64_t* distorted_strides);
    int (*get_detailed_last_error_handler)(void* handler, char* out, int bytes);
    // Resets CVVDP score accumulation while preserving temporal filter history.
    int (*reset_score)(void* handler);
    // Optional Vship-fast Windows Vulkan zero-copy GPU input API (nullptr on other builds).
    // `on_device` bit 0 = source on GPU, bit 1 = distorted on GPU.
    int (*device_input_malloc)(std::uint64_t* address, void** handle, std::uint64_t* allocation_bytes,
                               std::uint32_t* memory_type, std::uint64_t bytes, int gpu_id) = nullptr;
    int (*device_input_free)(std::uint64_t address, int gpu_id) = nullptr;
    int (*shared_device_info)(std::uint8_t* device_uuid, std::uint8_t* driver_uuid, int gpu_id) = nullptr;
    int (*compute_handler_from_device)(void* handler, void* score, const std::uint8_t* const* source_planes,
                                       const std::uint8_t* const* distorted_planes,
                                       const std::int64_t* source_strides, const std::int64_t* distorted_strides,
                                       int on_device) = nullptr;

    // Returns Vship's message for `code` (or last detailed error if nullopt).
    std::string message(std::optional<int> code) const;

    // Returns per-handler last error (falling back to `code`), avoiding cross-thread races.
    std::string handler_error(void* handler, int code) const;
};

// Path to the library for `build` (HIP/CUDA are Windows-only; packages may bundle only Vship-fast).
std::filesystem::path vship_library_path(VshipBuild build = VshipBuild::fast);

// Checks which Vship builds are bundled in this installation.
bool vship_build_bundled(VshipBuild build);
std::vector<VshipBuild> bundled_vship_builds();

// True for Vulkan-based Vship builds (which can share GPU memory/ordinals with Vulkan decoders).
inline bool vship_build_on_vulkan(VshipBuild build) { return build == VshipBuild::fast || build == VshipBuild::stock; }

// The maker whose GPUs alone `build` can use, or GpuVendor::none for any that runs Vulkan.
GpuVendor vship_build_vendor(VshipBuild build);

// Display name of the compute API for `build` ("Vulkan", "HIP", or "CUDA").
std::string vship_build_api(VshipBuild build);

// `choices`, with the GPU's own Vship (Vship-fast) for each metric given one that is not bundled.
DeviceChoices with_bundled_vships(DeviceChoices choices);

// Selected GPU and Vship build metadata.
struct VshipDevice {
    std::string backend;  // "vulkan", "hip", or "cuda"
    std::string name;
    int gpu_id = 0;
    std::string version;  // e.g. "5.1.2"
    // GPU vendor from Vulkan loader (nullopt if unknown).
    std::optional<GpuVendor> vendor;
    // Build that succeeded (may be stock Vship 5.1.2 if Vship-fast failed).
    VshipBuild build = VshipBuild::fast;
    // Reason Vship-fast failed when falling back to stock 5.1.2 (process-local; not serialized).
    std::string fast_failure{};
    // All Vulkan GPUs observed during the probe.
    std::vector<VulkanGpu> gpus{};
};

// Formats provenance/display string (e.g. "Vship-fast 5.1.2", "Vship 5.1.2 CUDA").
std::string vship_build_name(VshipBuild build, const std::string& version);
std::string vship_build_name(const VshipDevice& device);

// Process-wide singleton loader for one Vship build (fallback builds run in child processes).
const VshipLibrary& vship_library(VshipBuild build = VshipBuild::fast);

// Returns an error if `device` refuses `key` at `size`/`computed` (e.g. Intel
// Vulkan CVVDP above 1080p, which hangs/resets the GPU), or nullopt if allowed.
std::optional<std::string> size_refusal(const VshipDevice& device, const std::string& key, std::pair<int, int> size,
                                        std::optional<std::pair<int, int>> computed = std::nullopt);

// In-process GPU probe for `build`: checks GPUs one by one (discrete first) and
// stops at the first passing GPU so later unstable drivers are not touched.
// `skipped` lists GPUs to bypass; `checking` logs each GPU before probing.
using SkippedGpu = std::pair<int, std::string>;
using SkippedGpus = std::vector<SkippedGpu>;
struct VshipProbe {
    std::optional<VshipDevice> device;
    std::string reason;  // failure explanation when `device` is nullopt
    // Set when stock Vship 5.1.2 failed to create a Vulkan device and left its
    // internal lock held, requiring a fresh child process to probe remaining GPUs.
    std::optional<SkippedGpu> others_unchecked_after = std::nullopt;
};
VshipProbe probe_vship_device(VshipBuild build = VshipBuild::fast, const SkippedGpus& skipped = {},
                              const std::function<void(int gpu_id, const std::string& name)>& checking = {});

// Serializes VshipProbe for the isolated "vship-probe" child task.
nlohmann::json vship_probe_result(const VshipProbe& probed);

// Serializes/deserializes VshipDevice for child-process IPC (null for none).
nlohmann::json vship_device_json(const VshipDevice& device);
std::optional<VshipDevice> vship_device_from(const nlohmann::json& text);

// Cached GPU probe for `build` (run in an isolated child process when configured,
// falling back from Vship-fast to stock 5.1.2 if needed). Respects `cancel`.
std::pair<std::optional<VshipDevice>, std::string> detect_vship_device(VshipBuild build, const CancelToken& cancel);
// True if detect_vship_device() returned no GPU due to a probe crash/error (triggers CPU fallback note).
bool vship_check_failed(VshipBuild build);

// Non-blocking snapshot of the latest completed probe for `build`, or nullopt if none finished yet.
std::optional<std::pair<std::optional<VshipDevice>, std::string>> known_vship_device(VshipBuild build);
// True if detect_vship_device() can return immediately from cache.
bool vship_probe_ready(VshipBuild build);
// Registers a quick callback invoked on the probe thread whenever a probe finishes.
void on_vship_probe_finished(std::function<void()> callback);

// Clears failed Vship probe results older than ~1 minute so transient driver
// issues can recover on subsequent runs.
void forget_failed_vship_probe();

// Returns the effective Vship build for `chosen` without blocking (switches
// Vship-fast to stock 5.1.2 once a finished probe fell back to 5.1.2).
VshipBuild vship_build_in_use(VshipBuild chosen);

// Planar pixel layout transferred from FFmpeg and its Vship format metadata.
struct VshipImageFormat {
    std::string pixel_format;
    int family = 0;  // 1 for RGB, 0 for YUV
    int sample = 0;  // Vship_Sample_t
    int subw = 0;
    int subh = 0;
    bool full_range = false;  // true for untagged yuvj* formats
    // Plane permutation: FFmpeg planar RGB is G, B, R while Vship expects R, G, B.
    std::array<int, 3> plane_order{0, 1, 2};

    struct Layout {
        std::size_t frame_bytes = 0;
        std::array<std::size_t, 3> plane_bytes{};
        std::array<std::int64_t, 3> strides{};
    };
    Layout frame_layout(int width, int height) const;

    // True for >8-bit formats (2 bytes per sample).
    bool wide() const;
};

// Maps `info.pix_fmt` to a little-endian planar VshipImageFormat (stripping
// alpha, adding neutral chroma for monochrome). Throws VshipUnavailableError if unsupported.
VshipImageFormat vship_image_format(const VideoInfo& info);

// Returns (Vship planar format, FFmpeg pipe format) when hardware-decoded 4:2:0
// can pass through without swscale (NV12 or limited-range P010 as 16-bit), or nullopt.
std::optional<std::pair<VshipImageFormat, std::string>> passthrough_format(const VideoInfo& info,
                                                                           const std::optional<std::string>& hwaccel);

// Builds Vship Colorspace from `info` and `image`; throws VshipUnavailableError on unsupported tags.
vship_api::Colorspace vship_colorspace(const VideoInfo& info, const VshipImageFormat& image, int width, int height);

// Resolves chroma siting for a pair: if one video is untagged, it inherits the
// other's siting to avoid half-pixel chroma shifts (e.g. y4m "center" vs untagged).
std::pair<std::string, std::string> shared_chroma_location(const std::string& source, const std::string& distorted);

// True if shared_chroma_location() changes Vship's reading (one side untagged, other non-left).
bool chroma_location_shared(const std::string& source, const std::string& distorted);

// Computes target (source, distorted) scaled sizes according to `direction` and crops.
std::pair<std::pair<int, int>, std::pair<int, int>> vship_scaled_sizes(const VideoInfo& source,
                                                                       const VideoInfo& distorted,
                                                                       ScaleDirection direction,
                                                                       const std::optional<CropBox>& source_crop,
                                                                       const std::optional<CropBox>& distorted_crop);

// Builds the FFmpeg filter graph preparing a video for Vship (frame pacing,
// subsampling, hwdownload, crop, scale, and pixel-format/range conversion).
std::string vship_filter_chain(const VideoInfo& info, const std::optional<CropBox>& crop,
                               std::pair<int, int> target_size, const std::string& pixel_format, int step,
                               const std::string& algorithm, const std::optional<std::string>& hwaccel,
                               Rational numbered_at, bool full_range);

// FFmpeg stdout muxer args for `pixel_format` (yuv4mpegpipe when supported, else rawvideo).
std::vector<std::string> vship_piped_as(const std::string& pixel_format);

}  // namespace vml
