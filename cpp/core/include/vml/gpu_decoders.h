#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "vml/video.h"

namespace vml {

// The decoders' names, as GpuFrameStream::backend and GpuDecodeUnavailableError
// give them.
inline constexpr std::string_view nvidia_decoder = "nvidia";
inline constexpr std::string_view intel_decoder = "intel";
inline constexpr std::string_view amd_decoder = "amd";
inline constexpr std::string_view apple_decoder = "apple";
// The decoder for the videos FFmpeg would decode in software.
inline constexpr std::string_view software_decoder = "software";
// VVC decoded on the GPU by vvdec-vulkan (native/vvdecvk_frames.cpp), where it is wanted (vvdec_wanted), its
// pictures handed over on the GPU: to Vulkan VMAF (the test video of a pair, beside a reference the CPU writes into
// the slot: VulkanScorer::add_shared_mixed), or copied by the GPU into host memory the decoder imported: Vship's
// frame buffers (pinned, NativeFrameStream), and GpuFrameStream::importable_buffer for the CPU's metrics, the engines
// reading host planes (HostFrames) and the pictures fed to FFmpeg (grain_feed.h).
inline constexpr std::string_view vvdec_decoder = "vvdec";
// ProRes 422 decoded on a graphics card by FFmpeg's Vulkan decoder (compute shaders, so on any maker's), in the software
// decoder's library (native/software/vulkan_pictures.h), where the PC's can (DecodingCapabilities::vulkan_prores). Its
// luma is copied on the GPU into Vulkan VMAF's memory; what else is read of it goes through system memory. Where it
// fails, the software decoder takes its videos (turn_off_vulkan_prores).
inline constexpr std::string_view vulkan_decoder = "vulkan";

// Whether `decoder` decodes on a Vulkan device of its own, vvdec-vulkan's or FFmpeg's: it copies on the GPU into memory
// Vulkan exports, and its copies signal a timeline semaphore.
constexpr bool decodes_with_vulkan(std::string_view decoder) {
    return decoder == vvdec_decoder || decoder == vulkan_decoder;
}

// When a decoder's pictures can stay on the GPU for the GPU's metrics
// (can_hand_over): AMD's and the Vulkan decoders' only as they were decoded.
enum class HandOver { never, when_unscaled, always };

// What every maker's decoder should be able to do: the abilities of the table
// below that a maker's decoder has (has_capability) or says why it lacks (its
// gaps), so that a maker left behind is a failing test (gpu_frames_test),
// whatever the OS. A new ability every maker should have: a value here, its
// case in has_capability, and a gap in each row that lacks it.
enum class Capability {
    decodes_in_app,       // library: its pictures come to this process, not through FFmpeg's pipes
    hands_over,           // hand_over: pictures kept on the GPU for its metrics (AMD's unscaled ones only)
    downloads_at_once,    // streams_share_no_memory
    scales_in_two_steps,  // scales_in_two_steps
    feeds_two_libraries,  // feeds_two_libraries
    takes_other_chroma,   // takes_other_chroma
};
inline constexpr std::array all_capabilities{Capability::decodes_in_app, Capability::hands_over,
                                             Capability::downloads_at_once, Capability::scales_in_two_steps,
                                             Capability::feeds_two_libraries, Capability::takes_other_chroma};

// Why a maker's decoder lacks an ability: its hardware cannot, a decision not
// to, or not built yet.
enum class GapKind { hardware, decided, todo };
struct Gap {
    Capability capability;
    GapKind kind;
    std::string_view why;
};

// What one decoder can do. Features ask this table rather than compare a
// decoder's name, so that a maker's new ability is one value here. A rule that
// takes more than one fact stays a function beside its feature (can_hand_over,
// pass_feeds_cpu_metrics); a quirk of one driver stays with the code it changes,
// with its reason.
struct GpuDecoder {
    std::string_view name;

    // How FFmpeg decodes with this maker's GPU. Empty for the app's own decoders
    // (software, vvdec), which are only reached by name. The vulkan row's is the name a plan has for it alone:
    // FFmpeg is never started with it (ffmpeg_hwaccel).
    GpuVendor vendor = GpuVendor::none;  // none for Apple's too: a Mac's route is chosen by its hwaccel (pick_hwaccel)
    std::string_view hwaccel = {};
    std::string_view output_format = {};                    // -hwaccel_output_format
    std::span<const std::string_view> hwaccel_codecs = {};  // those it reliably decodes; Apple's are asked of the Mac
    bool ffmpeg_downloads = false;                          // FFmpeg's decoder hands frames over in system memory

    // The video decoded in this process.
    std::string_view library = {};  // empty: none, so FFmpeg decodes for it, through its pipes
    HandOver hand_over = HandOver::never;
    bool cuda_copies = false;              // CUDA reads its pictures on the GPU: page-locks memory, copies luma there
    bool streams_share_no_memory = false;  // two of its streams may download at the same time (downloads_at_once)
    bool scales_in_two_steps = false;      // a resolution test's scaling down and back up
    // VMAF's engine and Vship score its pictures in one process on this maker's GPU, each as alone, to the last bit:
    // the two-library test (branch test/two-libraries) and a run of the app showed it. Where not yet, Vship's
    // metrics keep passes of their own beside VMAF's (GpuAnswers::vship_beside).
    bool feeds_two_libraries = false;
    // 8- and 10-bit 4:2:2 and 4:4:4 video, ProRes 422 too, as far as its library says it takes it
    // (nvf_supports_stream); and the isolated task that asks a PC's GPU which (other_chroma_decoded).
    bool takes_other_chroma = false;
    std::string_view probe = {};

    // A maker's decoder: why it lacks each Capability it lacks. (cuda_copies is
    // not one: it is how NVIDIA's pictures reach libvmaf's CUDA code, which
    // only NVIDIA's GPUs run; the others' is hand_over.)
    std::span<const Gap> gaps = {};
};

// Whether a decoder has an ability (a field of its row).
bool has_capability(const GpuDecoder& decoder, Capability capability);

// Every row: the four makers' and FFmpeg's Vulkan decoder's (those with a
// -hwaccel), the software decoder's and vvdec's.
std::span<const GpuDecoder> gpu_decoders();

// The row of the decoder with this name: every answer no for a name not known.
const GpuDecoder& gpu_decoder(std::string_view name);

// The row of a maker with a GpuVendor (not Apple's), or of a -hwaccel; nullptr if none.
const GpuDecoder* decoder_of_vendor(GpuVendor vendor);
const GpuDecoder* decoder_of_hwaccel(std::string_view hwaccel);

// The maker a word of --gpu-decode names, and those words, in the table's order.
std::optional<GpuVendor> gpu_vendor_named(std::string_view word);
std::vector<std::string> gpu_maker_words();

// Whether libvmaf's CUDA code takes this decoder's pictures: on the GPU
// (cuda_copies), or uploads the software decoder's and FFmpeg's Vulkan one's.
bool libvmaf_cuda_takes(std::string_view decoder);

// Whether this decoder's GPU writes a download into system memory itself once it knows the memory
// (GpuFrameStream::pin), instead of through memory of its own.
bool copies_into_known_memory(std::string_view decoder);

}  // namespace vml
