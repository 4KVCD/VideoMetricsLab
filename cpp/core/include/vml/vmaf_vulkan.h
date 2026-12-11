// VMAF and VMAF NEG on any GPU with Vulkan. The features VMAF is predicted
// from (VIF, ADM and motion) are calculated by the bundled Vulkan engine
// (tools/vmaf_vulkan, built from libvmaf-fast's fast/vulkan folder, from
// the same release as the bundled libvmaf), and libvmaf predicts the scores
// from them (predict_scores). A port of vmaf_app/core/vmaf_vulkan.py.
//
// The engine's shaders use integer arithmetic only, so its features are
// those of libvmaf's CUDA code to the last bit, on any GPU whose driver
// compiles the shaders right; probe_vulkan() checks that a GPU's does.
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
#include "vml/platform/library.h"
#include "vml/threads.h"

namespace vml {

// VMAF could not be calculated with Vulkan; the CPU then calculates it.
class VmafVulkanError : public LibvmafError {
public:
    using LibvmafError::LibvmafError;
};

// A GPU as Vulkan lists it.
struct VulkanDevice {
    int index = 0;  // Vulkan's number for it, which the engine takes
    std::string name;
    std::uint32_t vendor = 0;  // its maker's PCI ID: 0x10DE NVIDIA, 0x8086 Intel, 0x1002 AMD
    std::uint32_t kind = 0;    // Vulkan's device type: 1 integrated, 2 discrete
    bool usable = false;       // whether it has what the shaders need (64-bit integers)
    bool has_double = false;   // whether it has 64-bit floating point
};

// The engine's state for one comparison; only the engine knows its layout.
struct VulkanContext;

class GpuFrameStream;  // gpu_frames.h

// The bundled engine and the functions of it the app calls. The engine has
// no header: these are its functions as fast/vulkan/vmaf_vulkan.cpp
// defines them.
struct VulkanEngine {
    explicit VulkanEngine(const std::filesystem::path& path);

    platform::DynamicLibrary library;
    int (*device)(int index, char* name, int name_bytes, std::uint32_t* vendor, std::uint32_t* type,
                  std::uint32_t* flags);
    int (*create)(VulkanContext** out, int device, int width, int height, int bit_depth, int flags);
    void (*destroy)(VulkanContext* context);
    const char* (*error)();
    int (*submit)(VulkanContext* context, const std::uint8_t* reference, std::ptrdiff_t reference_stride,
                  const std::uint8_t* distorted, std::ptrdiff_t distorted_stride, int score);
    int (*flush)(VulkanContext* context);
    int (*features)(VulkanContext* context, unsigned index, double* out);
    int (*sums)(VulkanContext* context, unsigned index, std::uint64_t* out, int count);
    // The memory to write the next pair's luma planes to, rows `stride`
    // bytes apart, and the call that scores them once they are written:
    // submit without its copy.
    int (*staging)(VulkanContext* context, std::uint8_t** reference, std::uint8_t** distorted, std::uint32_t* stride);
    int (*commit)(VulkanContext* context, int score);
    // For a context whose frames come from GPU memory: each slot's buffer,
    // exported for a decoder on the same GPU to import, and where the next
    // pair's planes go in it.
    int (*export_memory)(VulkanContext* context, int slot, void** handle, std::uint64_t* bytes);
    int (*shared_next)(VulkanContext* context, int* slot, std::uint32_t* stride, std::uint32_t* distorted_offset);
    // VMAF v1's (vmaf_v1_gpu.h), each nullptr in an engine without it: a
    // context for ADM3 and motion3 and their values; CAMBI and SpEED chroma
    // on the GPU, started with the model's options, and their scores; a pair
    // with its chroma; where a pair's chroma goes when a decoder writes it
    // in, in system memory or in the shared buffers.
    int (*create_v1)(VulkanContext** out, int device, int width, int height, int bit_depth, int flags,
                     const double* options);
    // create_v1 with `count` options: its nine, then adm_skip_scale0 (the
    // HDR VMAF models'); nullptr in an engine before libvmaf-fast c3f7a430.
    int (*create_v1_ex)(VulkanContext** out, int device, int width, int height, int bit_depth, int flags,
                        const double* options, int count);
    int (*features_v1)(VulkanContext* context, double* out, unsigned frames);
    int (*v1_cambi)(VulkanContext* context, const double* options);
    int (*v1_cambi_scores)(VulkanContext* context, double* out, unsigned frames);
    int (*v1_speed)(VulkanContext* context, const double* options);
    int (*v1_speed_scores)(VulkanContext* context, double* out, unsigned frames);
    // CIEDE2000 of host frames (submit_v1, 4:2:0) and its scores, as libvmaf's
    // 45 - 20 log10(dE00); nullptr in an engine before libvmaf-fast b0927d4b.
    // In a shared context of an even size, of the decoders' planes, the chroma
    // where shared_chroma says (an older engine refuses it there).
    int (*v1_ciede)(VulkanContext* context);
    int (*v1_ciede_scores)(VulkanContext* context, double* out, unsigned frames);
    // MS-SSIM of host frames (`planes` 1: the luma, from submit; 3: Y, Cb and
    // Cr, from submit_v1, 4:2:0) and each plane's scores (0 Y, 1 Cb, 2 Cr), as
    // libvmaf's float_ms_ssim; nullptr in an engine before libvmaf-fast 456b9065.
    // In a shared context, of the decoders' planes, as CIEDE2000.
    int (*v1_ms_ssim)(VulkanContext* context, int planes);
    int (*v1_ms_ssim_scores)(VulkanContext* context, double* out, unsigned frames, int plane);
    // VMAF's features of planes (`planes`: 1 Y, 2 Cb, 4 Cr), each scored as a
    // luma plane, from submit_v1 or a shared context's shared_chroma, every
    // pair given (its motion reads the frame before); and a pair's features of
    // one plane (0 Y, 1 Cb, 2 Cr), as `features` gives the luma's. nullptr in
    // an engine without them.
    int (*v1_vmaf)(VulkanContext* context, unsigned planes);
    int (*v1_vmaf_features)(VulkanContext* context, int plane, unsigned index, double* out);
    int (*submit_v1)(VulkanContext* context, const std::uint8_t* const* planes, const std::ptrdiff_t* strides,
                     int score);
    int (*chroma_staging)(VulkanContext* context, std::uint8_t** planes, std::uint32_t* stride);
    int (*shared_chroma)(VulkanContext* context, std::uint64_t* offset, std::uint32_t* spacing, std::uint32_t* stride);
    // For AMD's decoder handing over, each nullptr in an engine without it:
    // the GPU, driver and memory type a decoder's own Vulkan device must
    // match to import the shared buffers; the decoder's timeline semaphore,
    // which its copies signal, and the value after which the engine submits
    // the next commit's frame (a thread of its own waits for it, not the
    // caller); a frame's pictures where Windows' decoder left them
    // (textures), and whether a context takes them.
    int (*shared_device)(VulkanContext* context, std::uint8_t* device_uuid, std::uint8_t* driver_uuid,
                         std::uint32_t* memory_type);
    int (*import_timeline)(VulkanContext* context, void* handle);
    int (*commit_after)(VulkanContext* context, std::uint64_t value);
    int (*pictures)(VulkanContext* context, void* reference, std::uint32_t reference_width,
                    std::uint32_t reference_height, int reference_x, int reference_y, void* distorted,
                    std::uint32_t distorted_width, std::uint32_t distorted_height, int distorted_x, int distorted_y);
    int (*pictures_mode)(VulkanContext* context);
    // For a pair of which one video is decoded on the GPU and handed over:
    // host memory for the other's luma plane of the frame begun (`which` 0
    // the reference's, 1 the distorted's), copied into the slot on the GPU at
    // the commit (nullptr in an engine without it).
    int (*shared_host_plane)(VulkanContext* context, int which, std::uint8_t** plane, std::uint32_t* stride);
    // For a context made with vulkan_split_flag: a slot's buffer for the
    // source's planes (part 0) or the test video's (part 1), each for its
    // decoder to import (nullptr in an engine without it).
    int (*export_part)(VulkanContext* context, int slot, int part, void** handle, std::uint64_t* bytes);
    // HDR VMAF's picture conversion on the GPU, each nullptr in an engine
    // without it: a VMAF v1 context (16-bit, the model's size) given a plan
    // for each video (libvmaf's vmaf_picture_convert_gpu_plan, `plans[0]` the
    // source's) then takes the videos' own 4:2:0 pictures in submit_v1 and
    // converts them before scoring them; test_convert converts one picture of
    // side `side` (0 the source) into the three planes `out`, to check the
    // GPU's samples against libvmaf's.
    int (*v1_convert)(VulkanContext* context, const std::uint32_t* const* plans, const std::size_t* words);
    int (*test_convert)(VulkanContext* context, int side, const std::uint16_t* const* planes,
                        const std::ptrdiff_t* strides, std::uint16_t* const* out, const std::ptrdiff_t* out_strides);
    // In a context sharing the decoders' memory that converts: where in each
    // slot's shared buffer a decoder copies side `side`'s plane `plane` (rows
    // packed, 16-bit samples), and its size (nullptr in an engine without it).
    int (*convert_source)(VulkanContext* context, int side, int plane, std::uint64_t* offset, std::uint32_t* width,
                          std::uint32_t* height);
    // GPU `device`'s own memory as its driver reports it (VK_EXT_memory_budget):
    // what this process uses, what it may use, and what the engine meant for
    // it but had to put in the PC's memory; -1 where the driver does not say
    // (nullptr in an engine without it).
    int (*memory)(int device, std::uint64_t* used, std::uint64_t* budget, std::uint64_t* spilled);
};

// How many frames the engine works on at once, as the Python app asks for
// (bits 8 to 15 of a context's flags).
inline constexpr int vulkan_frames_in_flight = 3;
// One more for a context with vulkan_split_flag: a frame's work on the GPU
// waits for vvdec-vulkan's copy, which its decoding queue runs behind about
// three later pictures, so with three the engine waited for a free frame
// about 3.6 ms a pair; with four VMAF, NEG and VMAF v1 of a 1080p pair were
// 10 % faster on an RTX 5090 (12.5 -> 11.4 s), with 52-59 MB more GPU
// memory (222-238 MB at 4K). Six gained nothing more.
inline constexpr int vulkan_split_frames_in_flight = 4;
// The flag of a context whose frames come from GPU memory (SharedSlots).
inline constexpr int vulkan_shared_flag = 1 << 19;
// With vulkan_shared_flag, for two decoders that share no GPU memory: each
// slot's planes in two buffers, the source's and the test video's, each
// imported by its own decoder (export_part). A driver may import an
// allocation only once a process: NVIDIA's on Windows refused a second
// import of a slot's buffer, by CUDA or by another Vulkan device alike.
inline constexpr int vulkan_split_flag = 1 << 3;
// For VMAF v1 whose pictures the engine converts (HDR VMAF, vv_v1_convert):
// the pictures, a decoder's or from system memory, are copied out of the
// slots for the conversion, not read where they are.
inline constexpr int vulkan_convert_flag = 1 << 1;

// A context's flags: its frames in flight, and whether its frames come from
// GPU memory (`shared`), two decoders' (`split`, with `shared` only).
inline int vulkan_context_flags(bool shared, bool split) {
    const int in_flight = split ? vulkan_split_frames_in_flight : vulkan_frames_in_flight;
    return (in_flight << 8) | (shared ? vulkan_shared_flag : 0) | (split ? vulkan_split_flag : 0);
}

// Flag bits 16 to 18: a VMAF v1 context without the luma's motion, VIF and ADM,
// for the metrics GpuMetricsScorer starts in it (none of those images are kept).
inline constexpr int vulkan_no_vmaf_features_flags = 7 << 16;
// With them, for metrics of the chroma planes alone (VMAF YUV's U and V): the
// luma planes get no memory and are not read. An engine without it keeps both.
inline constexpr int vulkan_chroma_only_flag = 1 << 4;

// Throws VmafVulkanError saying that `what` failed, with the engine's
// message, when `error` is one of the engine's errors (negative).
void check_vulkan(const VulkanEngine& engine, int error, const std::string& what);

// Where the bundled engine is.
std::filesystem::path vulkan_engine_path();

// The bundled engine, loaded the first time it is asked for. Throws
// VmafVulkanError when it cannot be loaded.
const VulkanEngine& vulkan_engine();

// What a score calculated this way records as having calculated it (its
// provenance): "libvmaf-fast v1 (Vulkan)".
std::string vulkan_library_build();

// The GPUs Vulkan lists, in its order. Throws VmafVulkanError.
std::vector<VulkanDevice> vulkan_devices();

// The GPU to score on: a discrete one before an integrated one, each the
// first Vulkan lists; nothing when no GPU can.
std::optional<VulkanDevice> best_vulkan_device(const std::vector<VulkanDevice>& found);
// The GPU VMAF and VMAF v1 run on: Vulkan's GPU numbered
// VML_VMAF_VULKAN_DEVICE (for testing), else the chosen GPU (gpu_choice.h)
// where Vulkan lists it, else best_vulkan_device's. Nothing when no GPU can
// score, and when Vulkan cannot score on the chosen GPU (it does not list it,
// or not as one it can use), which the log says: VMAF is then calculated on
// the CPU, never on another GPU, which the choice may keep free.
std::optional<VulkanDevice> chosen_vulkan_device(const std::vector<VulkanDevice>& found);

// GPU `device`'s memory as the engine's `memory` reads it, or nothing where
// the engine or the driver cannot say. Never throws.
std::optional<GpuMemory> vulkan_memory(int device);

// The buffers that a context made with vulkan_shared_flag reads each pair's
// planes from: GPU memory that a decoder on the same GPU imports and copies
// the planes into, so that they never leave the GPU (the Python app's
// SharedLumas). NVIDIA's decoder imports it, and AMD's handing over, into a
// Vulkan device of its own that must be the engine's GPU and driver
// (vv_shared_device). vvdec-vulkan imports it into its own Vulkan device too.
class SharedSlots {
public:
    // The memory imported by `decoder`, the test video's, which the source's
    // copies into too where it shares the test decoder's GPU memory
    // (GpuFrameStream::shares_gpu_memory_with). A source decoder that does
    // not, given as `reference` (vvdec-vulkan's, or NVIDIA's beside it), for
    // a context made with vulkan_split_flag: each slot's source part is then
    // imported by it and the test part by `decoder`. Throws VmafVulkanError
    // when a decoder and Vulkan cannot share memory (another GPU, an old
    // driver, an engine without export_part); the caller then scores from
    // system memory.
    SharedSlots(const VulkanEngine& engine, VulkanContext* context, GpuFrameStream& decoder,
                GpuFrameStream* reference = nullptr);
    // Gives the memory back to the decoders: before the decoders and the
    // context are closed.
    ~SharedSlots();
    SharedSlots(const SharedSlots&) = delete;
    SharedSlots& operator=(const SharedSlots&) = delete;

    // Where the next pair's planes go: the source's and the test video's
    // luma, rows `pitch` bytes apart, in the slot's memory, which starts at
    // `base` as the source's decoder imported it and at `distorted_base` as
    // the test video's did (the same memory and address with one decoder;
    // with two, each its own part). vv_commit
    // scores them once they are written.
    struct Next {
        std::uint64_t reference = 0;
        std::uint64_t distorted = 0;
        std::uint32_t pitch = 0;
        std::uint64_t base = 0;
        std::uint64_t distorted_base = 0;
    };
    Next next();

    // How many slots there are: starting a pair waits until the pair this
    // many before it is done.
    std::size_t count() const { return imports_.size(); }
    // Whether each decoder has a part of each slot of its own (two decoders).
    bool parts() const { return reference_ != nullptr; }

private:
    // A decoder's imports, given back by the destructor.
    using Imports = std::vector<std::pair<std::uint64_t, void*>>;
    static void give_back(GpuFrameStream& decoder, const Imports& imports);

    const VulkanEngine& engine_;
    VulkanContext* context_;
    GpuFrameStream& decoder_;
    GpuFrameStream* reference_;
    // Per slot: its address as the decoder imported it, and what it takes
    // to give it back; the same for the source's own decoder (empty where
    // there is none).
    Imports imports_;
    Imports reference_imports_;
};

// How many features the engine gives for each frame.
inline constexpr std::size_t vulkan_feature_count = 12;

// The features of the frames scored: their numbers, and each feature's
// value for every one of them, a column per feature in the engine's order
// (VIF's 4 scales, ADM2, motion2, NEG's VIF and ADM2, motion).
struct VulkanFeatures {
    std::vector<unsigned> frames;
    std::array<std::vector<double>, vulkan_feature_count> columns;
};

// VMAF's scores of the frames `measured`, to 6 decimals, by the model libvmaf
// has built in as `version` ("vmaf_v0.6.1", or a NEG one).
std::vector<double> vmaf_scores(const std::string& version, const VulkanFeatures& measured);

// Calculates VMAF's features with Vulkan for frame pairs given in order:
// 4:2:0 frames with luma and chroma planes, packed as FFmpeg's rawvideo
// writes them, at `bit_depth` bits (16-bit little-endian samples above 8
// bits), or as planes wherever they are (add_planes). Only the luma is used,
// as in VMAF. Frames a decoder in this process writes itself go straight
// into the engine's memory instead (add_decoded), or, from NVIDIA's decoder,
// stay on the GPU (add_shared).
class VulkanScorer : public PairScorer {
public:
    // `models` are libvmaf models to score, each a name and the version of
    // a model libvmaf has built in ({"vmaf", "vmaf_v0.6.1"}). Every
    // `n_subsample`th frame is scored. `device` is Vulkan's number for the
    // GPU; nothing picks best_vulkan_device(). With `shared`, the frames
    // come from GPU memory that decoder imports and writes (add_shared), and
    // `shared_reference` too where the source's decoder does not share the
    // test decoder's memory (SharedSlots). Throws VmafVulkanError, also when
    // a decoder and Vulkan cannot share memory (another GPU, an old driver).
    VulkanScorer(int width, int height, int bit_depth, std::vector<std::pair<std::string, std::string>> models,
                 int n_subsample = 1, std::optional<int> device = std::nullopt, GpuFrameStream* shared = nullptr,
                 GpuFrameStream* shared_reference = nullptr);
    ~VulkanScorer() override;
    VulkanScorer(const VulkanScorer&) = delete;
    VulkanScorer& operator=(const VulkanScorer&) = delete;

    std::size_t frame_bytes() const override { return frame_bytes_; }

    void add(std::span<const std::uint8_t> reference, std::span<const std::uint8_t> distorted) override;
    void add_planes(const FramePlanes& reference, const FramePlanes& distorted) override;

    // Whether the next pair given is scored (every n_subsample-th): the
    // distorted frame of one that is not is not read, and may be given as no
    // planes.
    bool scores_next() const { return count_ % step_ == 0; }

    // Scores one more pair that a decoder writes in itself: `reference` and
    // `distorted` are each called with the address to write a luma plane to,
    // its rows packed, and return once it is written. A frame that is not
    // scored (n_subsample) needs only the source's plane, for motion.
    void add_decoded(const std::function<void(std::uint8_t*)>& reference,
                     const std::function<void(std::uint8_t*)>& distorted);

    // Scores one more pair that the decoders given as `shared` (and
    // `shared_reference`) copy on the GPU: `reference` and `distorted` are
    // each called with the GPU address to copy a luma plane to and the bytes
    // from one row to the next, and return the value the decoder's timeline
    // reaches once the copy is done, where the frame waits for it on the GPU
    // (waits_on), else 0 once the plane is there. `at_once`: the two may be
    // called at the same time, from two threads.
    void add_shared(const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& reference,
                    const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& distorted,
                    bool at_once = false);

    // As add_shared, for a pair of which one video alone is copied on the GPU, by the decoder given as `shared`; the
    // other's pictures (the `host` side's) come from the CPU. `write` writes that side's luma plane, packed, into
    // the host memory it is given (the engine copies it into the slot on the GPU); `copy` copies the GPU side's
    // plane and returns the decoder's timeline value the copy signals (0: it was waited for); with
    // waits_on(decoder), the engine waits for it on a thread of its own. The test video's plane is only needed,
    // and only given, on the frames scored. Only where takes_host_planes().
    enum class HostSide { reference = 0, distorted = 1 };  // the engine's `which` of vv_shared_host_plane
    bool takes_host_planes() const;
    // Whether the engine waits for `decoder`'s copies (on its own thread), whose
    // timeline semaphore it imported (vvdec-vulkan's: the test video's where
    // it decodes it, else the source's; the other decoder's copies are waited
    // for by the CPU), rather than this thread.
    bool waits_on(const GpuFrameStream& decoder) const { return waits_on_ == &decoder; }
    void add_shared_mixed(HostSide host, const std::function<void(std::uint8_t*)>& write,
                          const std::function<std::uint64_t(std::uint64_t, std::int64_t)>& copy);

    // The frames scored and their features. Call it once every frame has
    // been given.
    VulkanFeatures features();

    // A frame's raw sums (at most 128), for the probe and tests. The engine
    // keeps them for the first 256 frames only; a later frame's throws
    // VmafVulkanError.
    std::vector<std::uint64_t> sums(unsigned frame) const;

    // The numbers of the frames scored, and each model's scores for them,
    // in the order the models were given (by their names).
    PairScores finish() override;

private:
    void check(int error, const std::string& what) const;
    // Gives the decoder's imports back and the engine's context.
    void release();

    const VulkanEngine& engine_;
    std::vector<std::pair<std::string, std::string>> models_;
    unsigned step_ = 1;
    unsigned count_ = 0;
    VulkanContext* context_ = nullptr;
    std::ptrdiff_t luma_stride_ = 0;
    std::size_t luma_bytes_ = 0;
    std::size_t frame_bytes_ = 0;
    // With frames from GPU memory: the memory the decoder imported.
    std::optional<SharedSlots> shared_;
    // The shared decoder whose timeline semaphore is imported: the engine waits for its copies (add_shared's
    // and add_shared_mixed's values), not the CPU; nullptr for none
    const GpuFrameStream* waits_on_ = nullptr;
    // add_decoded's plane, written packed for a width whose rows the engine
    // pads.
    std::vector<std::uint8_t> packed_;
    std::unique_ptr<SideThread> side_;  // add_shared's `at_once`, made at its first
};

// add_shared's copy of `decoder`'s picture in `slot`: without waiting where
// `scorer` waits on that decoder's copies on the GPU (giving the value its
// timeline reaches), else waited for (giving 0).
std::function<std::uint64_t(std::uint64_t, std::int64_t)> luma_copy(const VulkanScorer& scorer,
                                                                    GpuFrameStream& decoder, int slot);

// Copies a luma plane written packed (`rows` rows of `row_bytes`) to the engine's memory at `plane`, whose rows are
// `stride` bytes apart: for a width whose rows the engine pads to four bytes, where a decoder cannot write there itself.
void copy_packed_rows(const std::uint8_t* packed, std::size_t row_bytes, std::size_t rows, std::uint8_t* plane,
                      std::ptrdiff_t stride);

// The probe's frame pairs (reference frames, distorted frames): flat,
// smooth and textured areas, blurred, noisy and sharpened in turn, so that
// every branch of the shaders is taken. Made with integer arithmetic only,
// they are the same bytes on every PC, and the Python app's own.
struct VulkanProbeFrames {
    std::vector<std::vector<std::uint8_t>> reference;
    std::vector<std::vector<std::uint8_t>> distorted;
};
VulkanProbeFrames vulkan_probe_frames(int bits, int count = 3, int width = 320, int height = 192);

// The SHA-256 of the sums a GPU gives for the probe's frames.
std::string vulkan_probe_sums(int device, int bits);

// Whether Vulkan scores VMAF on this PC, on which GPU, and what the GPU is
// (or why not).
struct VulkanProbe {
    bool available = false;
    std::optional<int> device;
    std::string text;
    bool failed = false;  // the GPU's self-test gave wrong sums, rather than no GPU being found
};

// Scores the probe's frames at 8 and 10 bits on the GPU to score on (the
// one VML_VMAF_VULKAN_DEVICE names, or the best), and accepts it only if
// its sums are exactly the known ones: a driver that compiles a shader
// wrongly gives wrong scores, not an error (Intel's and AMD's did).
VulkanProbe probe_vulkan();

}  // namespace vml
