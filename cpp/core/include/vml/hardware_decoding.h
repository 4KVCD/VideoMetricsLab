// How FFmpeg decodes each video on this PC's GPUs (its -hwaccel), and the pixel formats and bit depths decoding gives.
//
// The choice is cautious: a -hwaccel likely to work for the video's codec,
// with the run falling back to software decoding if it fails to start. The
// two videos of a comparison are decided separately.
#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "vml/video.h"

namespace vml {

// The bit depth written in an FFmpeg pixel format's name (yuv420p10le: 10,
// p010le: 10, nv12: 8); 8 for a name without one, or not recognised.
int bit_depth(const std::string& pix_fmt);

// The common format videos of these pixel formats are converted to before
// they are compared: the deepest of them, 4:2:0 (yuv420p, yuv420p10le or
// yuv420p12le).
std::string analysis_pix_fmt(const std::vector<std::string>& pix_fmts);

// The system-memory format a GPU decoder's surface downloads to: p010le for
// video deeper than 8 bits, nv12 otherwise.
std::string hw_native_format(const std::string& pix_fmt);

// The FFmpeg -hwaccel to use for each video of a run; nothing for software
// decoding.
struct HardwareDecoding {
    std::optional<std::string> source;
    std::optional<std::string> distorted;

    bool uses_gpu() const { return source.has_value() || distorted.has_value(); }
    // The plan as a status line says it ("source NVIDIA GPU, test CPU", or
    // "off").
    std::string describe() const;
    bool operator==(const HardwareDecoding&) const = default;
};

// What decides the choice on this PC: the -hwaccel methods its FFmpeg was
// built with, the GPU makers DirectX lists (NVIDIA first, then Intel, then
// AMD, the order "auto" tries them in), on a Mac the codecs its GPU decodes
// through VideoToolbox, as FFmpeg names them (h264, hevc, ...), and on
// Windows the codecs D3D11VA can decode on its GPU.
struct DecodingCapabilities {
    std::set<std::string> hwaccels;
    // False where FFmpeg took too long to say them: hwaccels is then not an
    // answer to remember (a busy PC).
    bool hwaccels_said = true;
    std::vector<GpuVendor> vendors;
    std::set<std::string> videotoolbox_codecs;
    // The codecs for which the GPU FFmpeg's D3D11VA decoding uses offers a
    // decoder profile (platform::d3d11va_codecs; a Radeon 8060S has none for
    // VC-1 or MPEG-2). Without one, FFmpeg's D3D11VA decoding fails to start,
    // and the run goes on only after its software retries. Nothing where it is
    // not known: D3D11VA is then tried for every codec it decodes.
    std::optional<std::set<std::string>> d3d11va_codecs;
    // Whether NVIDIA's decoder decodes H.264 at 10 bits (gpu_frames.h's
    // nvidia_decodes_10bit_h264): the RTX 50 series' does. Taken too for
    // decoding H.264's lossless 4:4:4 profiles exactly, as the RTX 5090 was
    // measured to (550f10e) and an RTX 3070, which decodes 8 bits only, does
    // not (other pictures, without an error); NVIDIA documents those profiles
    // for none of its GPUs. Nothing where it is not known (no NVIDIA GPU, no
    // program to ask it in): such H.264 is then decoded in software.
    std::optional<bool> nvidia_decodes_10bit_h264;
    // The 4:2:2 and 4:4:4 videos a GPU's decoder takes in the app, by its -hwaccel: their codecs and pixel formats
    // ("hevc yuv422p10le"; full-range 8-bit ones under the plain name). Which, a GPU says itself: an RTX 5090
    // H.264's 4:2:2 and H.265's both, a Core Ultra 9 285K H.265's both. No entry: none, or not known; the CPU then
    // decodes them in the app.
    std::map<std::string, std::set<std::string>> other_chroma;
    // Whether FFmpeg's Vulkan decoder takes ProRes 422 here (decoder_choice.h's vulkan_decodes_prores).
    bool vulkan_prores = false;

    // Asks `ffmpeg` (-hwaccels) and the system.
    static DecodingCapabilities detect(const std::string& ffmpeg);
    // The same, asked once per FFmpeg in this process (another FFmpeg chosen
    // in Settings is asked again) until forget_remembered: playback plans
    // each video it starts, and asking at each seek would start a process
    // each time. Any thread.
    static DecodingCapabilities remembered(const std::string& ffmpeg);
    // Forgets what remembered keeps: the tools were found again, maybe a new
    // FFmpeg at the same path (Session::use_tools). It never waits for an
    // asking in progress, whose answer goes to its caller but is not kept.
    static void forget_remembered();
};

// The makers of the GPUs DirectX lists (none on other systems so far): NVIDIA first, then Intel, then AMD; the chosen
// GPU's maker (gpu_choice.h) before them, so that automatic decoding tries its decoder first.
std::vector<GpuVendor> detected_gpu_vendors();
// DirectX's number for the GPU FFmpeg's D3D11VA decoding (the app's decoding
// on AMD's GPUs, and Intel's reads from a seek: seek_safe_decoder) is to use:
// the chosen GPU (gpu_choice.h) where it is an AMD or Intel one, else the
// first AMD GPU DirectX lists. Nothing where there is none, or on other
// systems (FFmpeg then takes D3D11's default adapter). With an Intel GPU
// chosen on a PC that also has an AMD one, AMD's decoders (its own,
// decoder_device, and FFmpeg's D3D11VA) are asked for on the Intel GPU too:
// a codec only the AMD GPU decodes is not decoded there. The chosen maker's
// decoders are tried first, so only such a codec gets there.
std::optional<unsigned> d3d11va_adapter();

// Whether FFmpeg's hardware decoding, as the app runs it, gives a video of
// this pixel format and size the same pictures its software decoding does:
// 4:2:0 at 8 or 10 bits, and an even width and height.
bool downloads_from_gpu(const std::string& pix_fmt, int width, int height);

// Whether the GPUs' decoders decode `codec` (FFmpeg's name) to the pictures
// FFmpeg's software decoder gives. Not MPEG-2 or MPEG-4 Part 2: their inverse
// DCT is specified only to within an error (IEEE 1180), so each GPU maker's
// decoder rounds it its own way, and the difference grows from one predicted
// picture to the next until the next keyframe. Their scores would depend on
// the GPU, so they are decoded in software. ProRes's inverse DCT is no exact
// one either, but each of its pictures stands alone and nothing grows: a
// sample of Apple's hardware (M1 Pro) is at most 4 of 1023 from FFmpeg's.
bool gpu_decodes_exactly(const std::string& codec);

// VideoToolbox's set-up for this process, ahead of its first decoder: the
// first decoder session a process made, of any codec, took 70 ms longer than
// later ones (M1 Pro: a 4K HEVC video's first packet 90 ms, then 20-30), and
// each pass is a process of its own. Makes and ends one session of a 64x64
// H.264 video in the Mac's hardware decoder, once a process; nothing where
// that fails, and nothing elsewhere than on a Mac.
void warm_video_toolbox();

// Which videos a caller decodes on a Mac's GPU (FFmpeg's -hwaccel
// videotoolbox), where VideoToolbox decodes the video; scores and crops were
// checked identical to software decoding. Through FFmpeg, VideoToolbox
// decodes one picture after another: on an M1 Pro an 8-bit video comes at
// 160-250 pictures a second at 1080p whatever the codec, where the CPU's
// cores decode H.264 at about 1000, while 10-bit HEVC comes faster than the
// CPU decodes it (about 460 against 280). H.265's 4:2:2 and 4:4:4 come at
// about 200 at either depth, where the cores decode 240-300 at 10 bits and
// over 1000 at 8.
// - on: every video the GPU decodes, but 4:2:2 and 4:4:4 only above 1440p
//   (macs_gpu_keeps_up). The Vship pass, whose metrics are slower than that
//   anyway, and which so saves the CPU.
// - deep: only 4:2:0 video and ProRes deeper than 8 bits. The libvmaf routes
//   (VMAF, VMAF NEG, VMAF v1, PSNR, SSIM, XPSNR), the resolution test and
//   black-bar detection, whose pace the decoding sets.
// - off: none. Playback's FFmpeg fallback: on a Mac FFmpeg has no Vulkan
//   device for its libplacebo modes, so only its CPU mode runs, which decodes
//   in software, and VideoToolbox would only add an attempt that fails.
//   Video Compare's own player decodes on the GPU.
enum class MacGpuDecoding { off, deep, on };

// The -hwaccel to start a video with, or nothing for software decoding
// (always for a codec gpu_decodes_exactly refuses).
std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const std::string& codec, const std::string& pix_fmt, int width, int height,
                                       MacGpuDecoding mac = MacGpuDecoding::deep);

// Whether `video` is H.264 in a 4:4:4 profile ("High 4:4:4 Predictive",
// "High 4:4:4", "High 4:4:4 Intra", "CAVLC 4:4:4"), which may hold lossless
// pictures (x264's -qp 0 writes them so, in 4:2:0 too).
bool h264_444_profile(const VideoInfo& video);

// Whether `video` is H.264 whose profile is not known: a video not probed
// (one of a run saved before 2.3), which may be in a 4:4:4 profile.
bool h264_profile_unknown(const VideoInfo& video);

// Gives `saved`, a saved run's details of a video, from `read`, the same file's
// details read again, what a run file does not keep or may not have: where its
// pictures start and its container (without them Video Compare seeks to other
// frames), its profile where it has none, and monochrome_h264 and vvc_palette
// where the reading found them (a run file has not). True when it changed
// anything.
// Only those: the rest stays as the run measured it. Saved scores, which are
// always for the file as it is, take the whole reading instead
// (VideoInfo::take_current_reading).
bool take_read_details(VideoInfo& saved, const VideoInfo& read);

// The -hwaccel for `video`, as pick_decode gives it for its codec, format and
// size, but only a GPU's decoder that decodes its profile exactly: H.264 in
// a 4:4:4 profile only Apple's (videotoolbox) and NVIDIA's of the RTX 50
// series (cuda, where DecodingCapabilities::nvidia_decodes_10bit_h264), each
// checked bit-exact against software. Intel's (qsv) and an RTX 3070's turn
// lossless 4:2:0 H.264 into other pictures with no error (a 285K's: VMAF
// 10.90 for 94.34; the 3070's: PSNR 26.23 for 36.49); FFmpeg's D3D11VA
// refuses that profile. H.264 of no known profile (a video not probed) is
// taken as 4:4:4. A video that is not 4:2:0 where the maker's decoder takes it
// (DecodingCapabilities::other_chroma) and the caller has the app decode it (not
// MacGpuDecoding::off: FFmpeg is never given a -hwaccel for it). Monochrome
// H.264 (VideoInfo::monochrome_h264) on none: an RTX 5090's decoder leaves its chroma unset (PSNR 13.68 against its
// software decoding's grey). ProRes's 10-bit 4:2:2, of a known profile, on
// Apple's, or on a graphics card by FFmpeg's Vulkan decoder ("vulkan"), for
// the app's own decoders (ffmpeg_hwaccel).
std::optional<std::string> pick_decode(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                       const VideoInfo& video, MacGpuDecoding mac = MacGpuDecoding::deep);

// Whether `video`'s film grain, as it is scored (film_grain_scoring.h), needs
// software decoding rather than FFmpeg's `hwaccel` decoding ("d3d11va" for
// Video Compare's player on Windows, "videotoolbox" on macOS): H.274's and
// AFGS1 added, which GPU decoders do not add; AV1's on VideoToolbox, which
// FFmpeg cannot tell to leave it out and which is not known to add it, and
// AV1 whose grain is not known there alike.
// (FFmpeg's D3D11VA does both as asked: NVIDIA's, Intel's and AMD's pictures
// equal dav1d's with and without. pick_decode refuses it for AV1 without its
// grain all the same: a run decodes with AMD's decoders in the app too.)
bool grain_needs_software_decoding(const VideoInfo& video, const std::string& hwaccel);

// Why `info` is decoded in software, for the log: GPU decoding is off (not
// `gpu_decode`), or what pick_decode refuses in it, given the caller's `mac`
// (a Mac's 8-bit video under deep).
std::string software_decoding_reason(const VideoInfo& info, bool gpu_decode,
                                     MacGpuDecoding mac = MacGpuDecoding::on);

// The same, where one of those rules is why; nothing where they let a GPU
// decode it (and only this PC's decoders, or a failure, can say why not).
std::optional<std::string> software_decoding_rule(const VideoInfo& info, bool gpu_decode,
                                                  MacGpuDecoding mac = MacGpuDecoding::on);

// Why each video of a pass was decoded on the CPU, for the results JSON;
// empty for a video decoded on the GPU.
struct SoftwareDecodingWhy {
    std::string source;
    std::string distorted;
    bool operator==(const SoftwareDecodingWhy&) const = default;
};

// The reasons for a pass's decode plan as it was shown (nothing without a
// plan): VVC is VVdeC's, then software_decoding_rule, then the GPU's video
// decoding having failed in this run (`gpu_decoding_failure`,
// gpu_decoding_distrusted), else no decoder here for its codec.
SoftwareDecodingWhy software_decoding_why(const std::optional<HardwareDecoding>& plan, const VideoInfo& source,
                                          const VideoInfo& distorted, bool gpu_decode,
                                          const std::optional<std::string>& gpu_decoding_failure,
                                          MacGpuDecoding mac = MacGpuDecoding::on);

// The plan for a comparison of two videos (pick_decode for each): software
// decoding for a video whose size changes (VideoInfo::scaled_to).
HardwareDecoding plan_hardware_decoding(const DecodingCapabilities& capabilities, GpuVendor vendor,
                                        const VideoInfo& source, const VideoInfo& distorted,
                                        MacGpuDecoding mac = MacGpuDecoding::deep);

// The -hwaccel FFmpeg itself is started with for `video`, given the one picked
// for it (`hwaccel`: pick_decode): none for ProRes, whose 4:2:2 only the app's
// own decoders take from VideoToolbox and Vulkan (FFmpeg's commands download a
// GPU's pictures as hw_native_format: downloads_from_gpu).
std::optional<std::string> ffmpeg_hwaccel(const std::optional<std::string>& hwaccel, const VideoInfo& video);

// The -hwaccel for reads of `video` that start from a seek (FFmpeg's -ss),
// given `gpu_decoder`, the one picked for it (pick_decode): Intel's QSV is
// replaced by D3D11VA, the rest kept as ffmpeg_hwaccel keeps them. After -ss,
// FFmpeg's QSV decoders give pictures from before it (285K, driver
// 32.0.101.8860, FFmpeg 9.0.1: usually 3 to 5 frames early, though a whole
// decode is exact); D3D11VA gives the right ones (the same bytes as software,
// also from a seek into an open-GOP HEVC film) and starts sooner (one 1080p
// frame: 0.22 s against QSV's 0.69 s). A codec D3D11VA does not decode (VP8)
// goes to software. Used by black-bar previews and alignment reads.
std::optional<std::string> seek_safe_decoder(const std::optional<std::string>& gpu_decoder, const VideoInfo& video);

// The -hwaccel options for one video (FFmpeg reads them as options of the
// next -i): NVIDIA's decoding on one thread, frames kept on the GPU (in
// VideoToolbox's own surfaces on a Mac, videotoolbox_vld), and D3D11VA's on
// its GPU (hwaccel_device_args).
std::vector<std::string> hwaccel_args(const std::optional<std::string>& hwaccel);
// The GPU `hwaccel` decodes on: for D3D11VA, the adapter use_d3d11va_adapter
// named, as -hwaccel_device; FFmpeg would otherwise take D3D11's default
// adapter, which can be another maker's GPU. For CUDA, the NVIDIA GPU
// chosen where it is not CUDA's first (chosen_cuda_device). None for the
// others, which pick their maker's GPU themselves.
std::vector<std::string> hwaccel_device_args(const std::string& hwaccel);
// Names the adapter D3D11VA decodes on in this process (d3d11va_adapter, the
// AMD or chosen Intel GPU's): set as the app, the command line and the
// processes they start begin, before any FFmpeg command is made, and again by
// the command line once it knows its --gpu. Not set (tests), FFmpeg's default
// adapter is used.
void use_d3d11va_adapter(std::optional<unsigned> adapter);
// The adapter use_d3d11va_adapter named, if any: AMD's own decoders decode on
// it too (gpu_frames.h's decoder_device).
std::optional<unsigned> d3d11va_adapter_used();

}  // namespace vml
