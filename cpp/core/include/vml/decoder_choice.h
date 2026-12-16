// The app's own decoders: which are there, what each takes and hands over, and
// which decodes a video.
#pragma once

#include <filesystem>
#include <future>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/decode_plan.h"
#include "vml/hardware_decoding.h"
#include "vml/video.h"

namespace vml {

// Whether a pass decoding `source` and `distorted` opens a GPU's decoder: one `decoding` names, or vvdec-vulkan for a
// VVC video where `want_vvdec` (vvdec_wanted). A Cancel then asks its process to stop rather than ending it
// (isolated.h's ChildGpu).
bool decodes_on_gpu(const HardwareDecoding& decoding, const VideoInfo& source, const VideoInfo& distorted,
                    bool want_vvdec);

// The environment variable that, set to "ffmpeg", sends the videos FFmpeg
// decodes in software through FFmpeg's pipes instead of the software
// decoder, to compare the two.
inline constexpr std::string_view software_decode_variable = "VML_SOFTWARE_DECODE";

// Whether `backend`'s decoder ("nvidia", "intel", "amd", "software") is used
// for `codec` (FFmpeg's name): the GPUs' for H.264, HEVC and AV1, the
// software decoder for those and VVC, VP9, MPEG-2, FFV1 and ProRes.
bool decodes_codec(std::string_view codec, std::string_view backend);

// Whether the software decoder can be used, judged from its files alone:
// its library and FFmpeg's libraries are there, and VML_SOFTWARE_DECODE is
// not set to ffmpeg. decoder_supports finds out for sure.
bool software_decoder_bundled();

// Whether `backend`'s decoder library is bundled and loads (the GPU is not
// asked).
bool decoder_available(std::string_view backend);
// Why it is not: not bundled, not loading (with the system's reason) or out of
// date; nothing where it loads.
std::optional<std::string> decoder_unavailable_reason(std::string_view backend);

// Windows' own decoders (Media Foundation's) on AMD's GPUs, which can only
// hand their pictures over on the GPU: opened first where AMD's decoder
// would hand over, and AMD's own (AMF) where they cannot be (GpuFrameStream).
inline constexpr std::string_view media_foundation_decoder = "amd-mf";

// Whether `backend`'s decoder hands the plan's pictures over on the GPU
// (GpuFrameStream's handover): NVIDIA's always, and AMD's when they are
// neither scaled nor widened (native/amd/slots.h).
bool can_hand_over(const DecodePlan& plan, std::string_view backend);

// Whether vvdec-vulkan can decode the plan's video and hand it over: VVC, neither scaled nor widened, no film grain
// added but H.274's (the hand-over's copies add it as VVdeC does; AFGS1's it cannot). vvdec_chosen: and it is `wanted`
// (vvdec_wanted) and bundled (decoder_available), asked in that order.
bool vvdec_takes(const DecodePlan& plan);
bool vvdec_chosen(const DecodePlan& plan, bool wanted);

// Which videos of a pair vvdec-vulkan decodes in a pass that scores them in the app, from whether it is chosen for
// each (vvdec_chosen), and how its pictures reach the scorers: `mixed`, the test video's handed over on the GPU to
// Vulkan VMAF beside a reference the CPU writes, where nothing else reads them (no CPU metrics beside, the reference
// another decoder's); otherwise copied by the GPU into host memory the decoder imported
// (GpuFrameStream::importable_buffer), which every scorer reads (HostPairs).
struct VvdecUse {
    bool test = false;
    bool reference = false;
    bool mixed = false;
    bool any() const { return test || reference; }
};
VvdecUse vvdec_use(bool test_chosen, bool reference_chosen, bool cpu_metrics_beside);

// Whether `backend`'s decoder may let the plan's pictures be read where it
// holds them in system memory (GpuFrameStream::slot_planes): the software
// decoder's, when a download would only copy them (neither scaled nor
// widened, 10-bit samples kept in the low bits, as they are decoded).
bool can_lend_planes(const DecodePlan& plan, std::string_view backend);

// Whether `backend`'s decoder may give its pictures in place, as textures
// (GpuFrameStream::slot_texture): AMD's, through Windows' own decoder, where
// that is bundled. Whether a given stream's pictures come that way depends
// on its codec (GpuFrameStream::gives_textures).
bool hands_over_textures(std::string_view backend);

// The codecs (FFmpeg's names) the software decoder can decode on this PC,
// after loading its libraries, and why when it can decode none. For the
// self-test: AV1 is among them only where dav1d is beside FFmpeg's libraries.
std::pair<std::vector<std::string>, std::string> software_codecs();
// The same for any decoder of the app's (gpu_decoders.h's names), of the
// codecs the app asks it for.
std::pair<std::vector<std::string>, std::string> decoder_codecs(std::string_view backend);

// dav1d.dll, which decodes AV1 in software, for the software decoder and for Video Compare's playback: beside FFmpeg's
// libraries (scripts/build_dav1d.ps1).
std::filesystem::path dav1d_library_path();

// splot's library, which decodes AV2 (scripts/build_splot.ps1,
// build_splot_macos.sh), beside dav1d. On Windows, splot.dll is built for
// x86-64-v3 (AVX2, FMA, BMI2; splot's own choice, about 15 % faster); a CPU
// without them gets splot-x86-64-v2.dll, the same source built for x86-64-v2.
std::filesystem::path splot_library_path();

// Whether GPU `device`'s decoder takes the plan's codec, bit depth and size,
// and why not; for the software decoder, whether its libraries decode the
// codec.
std::pair<bool, std::string> decoder_supports(int device, const DecodePlan& plan, std::string_view backend);

// The GPU `backend`'s library is given, for `device`: for FFmpeg's Vulkan
// decoder, the one VMAF runs on (chosen_vulkan_device); for AMD's decoders (AMF
// and Windows' own), DirectX's number of the adapter FFmpeg's D3D11VA decodes
// on (d3d11va_adapter_used: the GPU chosen where it is an AMD or Intel one,
// else the first AMD GPU), -1 for the first AMD GPU where none is named; `device` for
// the others. So the app's AMD decoder decodes on the GPU that scores, hands
// its pictures over to it, and checks its codecs there.
int decoder_device(std::string_view backend, int device);

// Whether NVIDIA's decoder (CUDA device 0, the one FFmpeg's cuda and the
// app's own NVIDIA decoder use) decodes H.264 at 10 bits: the RTX 50 series'
// H.264 decoder does, earlier ones decode 8 bits only. Throws
// GpuDecodeUnavailableError where it could not be asked: no is the decoder's
// own answer. The isolated task "nvdec-probe" (hardware_decoding.h's
// DecodingCapabilities).
bool nvidia_decodes_10bit_h264();

// The 4:2:2 and 4:4:4 videos a GPU maker's decoder takes (`backend`: nvidia_decoder, on the GPU CUDA decodes on, or
// intel_decoder), as DecodingCapabilities::other_chroma names them; none where its library cannot say. Throws
// GpuDecodeUnavailableError where it cannot be asked. The isolated tasks "nvdec-probe" and "vpl-probe".
std::vector<std::string> other_chroma_decoded(std::string_view backend);

// Whether FFmpeg's Vulkan decoder decodes ProRes 422 on the GPU VMAF runs on:
// a graphics card whose Vulkan has what it needs. Not processor graphics,
// where it was not measured to be faster than the CPU's decoder (a Core Ultra
// 9 285K's fails at the first picture): VML_VULKAN_PRORES=1 takes those too,
// 0 takes none. Throws GpuDecodeUnavailableError where the library cannot be
// loaded. The isolated task "vulkan-prores-probe" (hardware_decoding.h's
// DecodingCapabilities).
bool vulkan_decodes_prores();

// The decoders the app would decode the source and the test video with
// itself, or nothing when FFmpeg must decode them: each video by the decoder
// of the GPU FFmpeg would use (cuda: NVIDIA's, qsv: Intel's, d3d11va:
// AMD's), by FFmpeg's Vulkan decoder (vulkan: ProRes), or by the software
// decoder where FFmpeg would decode in software. Two GPU makers' decoders are
// never used together.
std::optional<std::pair<std::string, std::string>> decoders_here(const HardwareDecoding& decoding);

// decoders_here for this pair: nothing either where a video's size changes, as FFmpeg scales each of its frames
// (size_changes.h: the app's decoders read one size), or where the app's decoders were found not to take the pair
// (app_decoding_refused). Asks no program: whether the packets repeat timestamps (packets_repeat_timestamps) is asked
// by the pass itself as it starts, not by the plans made before it.
std::optional<std::pair<std::string, std::string>> app_decoders(const VideoInfo& source, const VideoInfo& distorted,
                                                                const HardwareDecoding& decoding);

// The app's decoder for a video FFmpeg would decode with `hwaccel`: the GPU's,
// or the software decoder for one FFmpeg would decode in software, or whose
// Vulkan decoder was turned off in this run (turn_off_vulkan_prores); nothing
// where FFmpeg decodes it.
std::optional<std::string> decoder_here(const std::optional<std::string>& hwaccel);

// warm_video_toolbox on a thread of its own where `decoder` is the apple
// decoder, or where it decodes either video of `decoding` (decoder_here); the
// future (none otherwise) waits for it as it goes, so it is kept until the
// pass ends. A process that decodes starts it first thing, so that the
// set-up runs while it plans and opens its videos.
[[nodiscard]] std::future<void> warm_apple_decoder(std::string_view decoder);
[[nodiscard]] std::future<void> warm_apple_decoder(const HardwareDecoding& decoding);

// Whether pictures of two streams of these decoders may be downloaded at the
// same time, from two threads: the software decoder's, NVIDIA's and
// vvdec-vulkan's keep each stream's state apart (native/software_frames.cpp,
// nvdec_frames.cpp, vvdecvk_frames.cpp); the other libraries are not known to
// (AMD's shares memory between its streams).
bool downloads_at_once(const std::string& source_decoder, const std::string& test_decoder);

// How many decoders this process gave up closing because their library
// never returned. Such a process cannot be trusted to end by itself (the
// stuck call holds the driver's locks), so a process of its own that ran a
// GPU run ends itself at once.
int stuck_decoders();

}  // namespace vml
