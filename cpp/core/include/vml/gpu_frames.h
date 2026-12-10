// Decoding videos in the app, without FFmpeg decoding them, for the metrics
// that take the decoded pictures: VMAF on the GPU (Vulkan, CUDA and VMAF
// v1), Vship's, and PSNR, SSIM and XPSNR in the app (the Python app's
// vmaf_app/core/gpu_frames.py).
//
// On NVIDIA's GPUs the pictures are decoded into GPU memory
// (resources/native/nvdec_frames.dll); Intel's and AMD's decoders hand them
// over in system memory (vpl_frames.dll, amf_frames.dll), but for VMAF v1
// on the GPU AMD's pictures stay on the GPU too: decoded by Windows' own
// decoder (Media Foundation's, through Direct3D 11: mf_frames.dll) where it
// opens, else by AMF's, and handed over to Vulkan there. A video FFmpeg
// would decode in software is decoded on the CPU by FFmpeg's own decoders,
// built for the app (software_frames.dll). The libraries share one C API
// (native/gpu_frames.h) and are built by scripts/build_gpu_frames.ps1.
//
// Why: when FFmpeg decodes for VMAF on the GPU, it decodes each picture,
// copies it to system memory, converts it and writes it to a pipe, which
// the app reads and copies again: most of the CPU a GPU metric uses, and at
// 4K more than a pipe carries. Here FFmpeg only copies the compressed stream
// out of its container (-c:v copy, a few MB a second), and the decoder
// decodes it in this process.
//
// The pictures are the same, sample for sample, as FFmpeg's decoding gives,
// and a picture scaled here as FFmpeg's scale filter gives it
// (native/scale/scale_filter.h: swscale's arithmetic, as FFmpeg 9's x86 and
// arm64 builds run it). The pictures that
// come out, and their timestamps, are checked against the packets that went
// in (PictureChecks): a picture the decoder dropped or added fails the run,
// and FFmpeg then decodes the videos. Whatever is not decoded here (a codec
// or format a decoder does not take, another GPU's decoder) is decoded by
// FFmpeg: GpuDecodeUnavailableError comes before the first picture, and
// GpuDecodeFailedError after it.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/frame_range.h"
#include "vml/frame_sync.h"
#include "vml/hardware_decoding.h"
#include "vml/option_values.h"
#include "vml/pair_scorer.h"
#include "vml/range_seek.h"
#include "vml/video.h"

namespace vml {

// This video cannot be decoded here, so FFmpeg decodes it. backend() names the decoder that refused where the caller
// has another of its own to try (vvdec-vulkan's refusal: the app's VVdeC on the CPU).
class GpuDecodeUnavailableError : public std::runtime_error {
public:
    explicit GpuDecodeUnavailableError(const std::string& message, std::string backend = "")
        : std::runtime_error(message), backend_(std::move(backend)) {}
    const std::string& backend() const { return backend_; }

private:
    std::string backend_;
};

// Decoding failed after it had started; the caller decodes the video again
// through FFmpeg. backend() names the decoder, where it is known.
// gpu_decoder(): a GPU's decoder failed, or its pictures failed the checks
// (out of order, too many or too few), rather than the reading of the file:
// the GPU's video decoding is not to be trusted again in this run
// (distrust_gpu_decoding).
class GpuDecodeFailedError : public std::runtime_error {
public:
    explicit GpuDecodeFailedError(const std::string& message, std::string backend = "", bool gpu_decoder = false)
        : std::runtime_error(message), backend_(std::move(backend)), gpu_decoder_(gpu_decoder) {}
    const std::string& backend() const { return backend_; }
    bool gpu_decoder() const { return gpu_decoder_; }

private:
    std::string backend_;
    bool gpu_decoder_;
};

// The GPU's video decoding found wrong in this run: another program loading
// the GPU heavily can make its decoder give wrong pictures, which FFmpeg's
// -hwaccel decoding does not notice at all (an RTX 5090: NVDEC's pictures
// wrong under a long compute dispatch of another process, FFmpeg's and
// D3D11VA's too). Once the app's decoder has seen it fail, nothing more of
// the run decodes on the GPU (ffmpeg_run.cpp's and perceptual_routing.cpp's re-runs).
// Process-wide, as the GPU is; `reason`: what the decoder said, the first one
// kept. Reset when a run starts (trust_gpu_decoding, which also turns vvdec-vulkan on again: vvdec_wanted).
void distrust_gpu_decoding(const std::string& reason);
std::optional<std::string> gpu_decoding_distrusted();
void trust_gpu_decoding();

// The status shown when decoding in the app failed after it had started,
// naming the GPU's decoder or the app's own, and what decodes the video
// instead (`instead`: the caller's fallback, e.g. "through FFmpeg").
std::string decoding_failed_status(const GpuDecodeFailedError& error, std::string_view instead);

// Whether a run wants vvdec-vulkan for its VVC videos: GPU decoding on (`gpu_decode`), the VVC decoder on the GPU
// (`vvc_on_gpu`, Settings' VVC decoder), and not turned off in this run. Once it has refused, failed or crashed
// (turn_off_vvdec_vulkan), the passes after decode VVC with the app's VVdeC on the CPU; the other GPU decoders stay
// trusted. Process-wide, as the GPU is (each child process keeps its own); trust_gpu_decoding clears it as a run
// starts.
bool vvdec_wanted(bool gpu_decode, bool vvc_on_gpu);
// Whether a pass decoding `source` and `distorted` opens a GPU's decoder: one `decoding` names, or vvdec-vulkan for a
// VVC video where `want_vvdec` (vvdec_wanted). A Cancel then asks its process to stop rather than ending it
// (isolated.h's ChildGpu).
bool decodes_on_gpu(const HardwareDecoding& decoding, const VideoInfo& source, const VideoInfo& distorted,
                    bool want_vvdec);
void turn_off_vvdec_vulkan(const std::string& reason);
bool vvdec_turned_off();
// Whether vvdec-vulkan's library is in the app (a file check: the library is not loaded), as the window's choice of
// the VVC decoder is shown only then.
bool vvdec_vulkan_bundled();

// The environment variable that, set to "ffmpeg", sends the videos FFmpeg
// decodes in software through FFmpeg's pipes instead of the software
// decoder, to compare the two.
inline constexpr std::string_view software_decode_variable = "VML_SOFTWARE_DECODE";

// How an 8-bit video is widened to the 10 bits it is compared at, as FFmpeg
// converts it: shifted left by 2, or, for full-range luma, also with its top
// bits repeated in the bottom ones.
inline constexpr int widen_shift = 1;
inline constexpr int widen_repeat = 2;

// How one video is decoded here: its codec and bit depth, the rectangle
// handed on (FFmpeg's crop, rounded as FFmpeg rounds it), the size it is
// scaled to and with which filter, and the sample layout.
struct DecodePlan {
    std::string codec;  // FFmpeg's name, lower case
    int bit_depth = 8;
    int width = 0;  // the video's own size
    int height = 0;
    int crop_x = 0;
    int crop_y = 0;
    int crop_w = 0;
    int crop_h = 0;
    // The right shift of 16-bit samples: 6 for yuv420p10le, 0 to keep P016's
    // layout (Vship reads it as 16-bit).
    int shift = 0;
    bool luma_only = false;  // only the luma plane, which VMAF reads
    // Where a ranged run starts reading (plan_range_seek); none: the video's start.
    std::optional<RangeSeek> seek;
    int out_w = 0;           // the size the crop is scaled to (0: not scaled)
    int out_h = 0;
    std::string scaler = std::string(default_scaler);  // the app's scaling algorithm
    // A resolution test's test video: the crop scaled to this size first,
    // then that to the output size, as its two scale filters do (0: one
    // step). NVIDIA's decoder alone does it.
    int via_w = 0;
    int via_h = 0;
    int widen = 0;  // widen_shift or widen_repeat: 8-bit pictures handed back as 10-bit (0: no)
    // The stream's film grain as the video is scored (film_grain_scoring.h):
    // 1 added, 0 left out, -1 as the decoder adds it by itself (none, or not
    // known); and the kinds the stream describes (FilmGrainKind bits).
    int film_grain = -1;
    unsigned film_grain_kinds = 0;
    // Whether only the software decoder may make the pictures, as it alone
    // adds the H.274 film grain the video is scored with (only_the_app_adds).
    // FFmpeg could not decode the video instead, so the software decoder then
    // also scales, and decodes a raw stream.
    bool software_only = false;
    // A raw stream: its packets have no timestamps, so each is given the sum
    // of the frame durations before it, and each picture, in display order,
    // the earliest of those still waiting (frames are paired by number).
    bool untimed = false;

    // The bytes per sample of the pictures handed back.
    int bytes_per_sample() const { return bit_depth > 8 || widen ? 2 : 1; }
    // The size of the pictures handed back.
    std::pair<int, int> output_size() const { return {out_w ? out_w : crop_w, out_h ? out_h : crop_h}; }
    bool scaled() const { return via_w > 0 || output_size() != std::pair(crop_w, crop_h); }
    // The bytes of one picture handed back, its planes packed.
    std::size_t frame_bytes() const;
};

// Plans a seek into `plan` where a range starting at picture `decode_start` is
// late enough and the file proves its pictures can be numbered from their
// timestamps (range_seek.h): HEVC, VVC or H.264 opening at a picture that needs
// none before it, or AV1 at a shown key frame (VP9's container keyframes may be
// hidden ones). Where the grain scored is H.274's or AFGS1's, the picture the
// seek lands on must bring a message of its own, which starts the grain anew
// as a decode from the start has it there (AV1's own grain always does). A file
// that states no count of pictures is read from its start to the range for
// that (PicturesBeforeRange), not through. The file's checks are done once a
// process. Throws Cancelled. VML_RANGE_SEEK=0 turns seeking off.
void plan_range_seek(DecodePlan& plan, const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                     const std::string& ffprobe, const CancelToken& cancel);

// Whether a range starting at picture `decode_start` may be read from a seek at all:
// seeking is on, and the range is late enough.
bool range_may_seek(long long decode_start, Rational frame_rate);

// The seek for FFmpeg's decoding of `info`, under plan_range_seek's conditions, and
// not for a video whose pictures the app feeds FFmpeg from its start (grain_feed.h).
// FFmpeg's graph cannot check each picture as a seeked
// stream does (SeekRefused), so the file's proof and a run's count of pictures are
// the guards: a run that comes up short calls turn_off_range_seek and starts again.
std::optional<RangeSeek> ffmpeg_range_seek(const VideoInfo& info, long long decode_start, const std::string& ffmpeg,
                                           const std::string& ffprobe, const CancelToken& cancel);

// plan_range_seek for a pass's two `plans`: the test video's, then the
// source's, each where its own frames of `range` start (moved by the leads:
// frame_range.h's video_frames).
void plan_pair_seek(std::vector<DecodePlan>& plans, const VideoInfo& test, const VideoInfo& source,
                    const FrameRange& range, const std::string& ffmpeg, const std::string& ffprobe,
                    const CancelToken& cancel);

// A file as its range-seek proofs read it: as it was (its size and last write time, in the file system's ticks),
// by the codec and frame rate they number its pictures with.
struct RangeProofFile {
    std::filesystem::path path;
    std::uintmax_t bytes = 0;
    long long time = 0;
    std::string codec;
    Rational frame_rate;
};
// Whether a file's pictures were proved to have the numbers their timestamps give (find_range_seek): read through
// (whole_file) or up to picture `proof_of` (whole_file: whether counting its packets paid, which the proof depends
// on); the first shown picture's timestamp and the time base where they were.
struct GridProof {
    RangeProofFile file;
    bool whole_file = false;
    long long proof_of = 0;
    std::optional<std::pair<long long, Rational>> grid;
};
// Whether a seek for a range from picture `decode_start` lands where it may: none where it does, else why not, as
// the log says it; and where it does, the film grain messages its access unit carries (film_grain_detect.h's
// kinds), which each pass checks against the grain it scores with.
struct LandingProof {
    RangeProofFile file;
    long long decode_start = 0;
    std::optional<std::string> refusal;
    unsigned grain = 0;
    double seconds = 0;    // the aim that landed
    long long landed = 0;  // the picture it landed on
};
// A process's range-seek proofs of some files, as they go from one of a run's processes to another, so that each
// file is proved once a run and not again in every pass.
struct RangeProofs {
    std::vector<GridProof> grids;
    std::vector<LandingProof> landings;
};
// This process's proofs of `files`: made here, or handed to it.
RangeProofs range_proofs_of(const std::vector<std::filesystem::path>& files);
// Proofs another process of the run made, kept as this process's own.
void note_range_proofs(const RangeProofs& proofs);

// Starts proving a ranged job's seeks in this process as the job starts, beside its black-bar detection, so that
// its passes' processes need not: each video up to the first frame its `ranges` compare (which answers every
// pass's decode start before it), and the landing for each range's decode start. Nothing for a video that would
// not seek (find_range_seek's codecs and its shortest seek, a raw stream, film grain that carries over). A pass
// waits for them (wait_range_proofs_ahead) and hands them to its process (run_isolated).
void prove_range_seeks_ahead(const VideoInfo& source, const VideoInfo& distorted, const std::vector<FrameRange>& ranges,
                             const std::string& ffmpeg, const std::string& ffprobe, const CancelToken& cancel);
// Waits until the proofs started ahead for `files`, if any, are done. Throws Cancelled.
void wait_range_proofs_ahead(const std::vector<std::filesystem::path>& files, const CancelToken& cancel);

// No more seeks in this run: one was refused (SeekRefused). trust_gpu_decoding
// clears it as a run starts. The processes the run then starts keep it
// (run_isolated).
void turn_off_range_seek(const std::string& reason);
bool range_seek_turned_off();

// The plan for decoding the video here, cropped to `crop` and scaled to
// `size` with `algorithm`. Throws GpuDecodeUnavailableError, with the
// reason, when FFmpeg must decode it instead.
DecodePlan plan_decode(const VideoInfo& info, const std::optional<CropBox>& crop, int shift = 0,
                       bool luma_only = false, const std::optional<std::pair<int, int>>& size = std::nullopt,
                       const std::string& algorithm = std::string(default_scaler));

// Whether `backend`'s decoder ("nvidia", "intel", "amd", "software") is used
// for `codec` (FFmpeg's name): the GPUs' for H.264, HEVC and AV1, the
// software decoder for those and VVC, VP9, MPEG-2 and FFV1.
bool decodes_codec(std::string_view codec, std::string_view backend);

// Whether the software decoder can be used, judged from its files alone:
// its library and FFmpeg's libraries are there, and VML_SOFTWARE_DECODE is
// not set to ffmpeg. decoder_supports finds out for sure.
bool software_decoder_bundled();

// How software_keyframe_luma went: the luma written; the file ended with no
// keyframe; left to ffmpeg.exe (why says why); stopped by `stop`.
enum class KeyframeLuma { picture, none, refused, stopped };

// The luma of the picture a black-bar keyframe preview's ffmpeg.exe gives
// (crop_detect.cpp's keyframe_preview_command with `-vf extractplanes=y`:
// the keyframe a seek to `start_us` microseconds lands on), at 8 bits,
// decoded in this process by the software decoder's FFmpeg instead: no
// program started, no filter, no pipe. `stop` is asked between steps and
// while libavformat waits (true: stop; it may wait while the run is
// paused); `target` gives where the luma goes for a picture's size and
// pixel format (null: leave it to ffmpeg.exe). Refused where the software
// decoder or libavformat is not bundled or VML_SOFTWARE_DECODE is ffmpeg,
// and for what is not decoded here (nvf_keyframe_luma in
// native/software_frames.cpp).
KeyframeLuma software_keyframe_luma(const std::filesystem::path& path, long long start_us,
                                    const std::function<bool()>& stop,
                                    const std::function<unsigned char*(int, int, std::string_view)>& target,
                                    std::string& why);

// The same for a black-bar preview's own frames: the lumas of the `count`
// pictures its ffmpeg.exe gives (crop_detect.cpp's preview_command in
// software: the pictures from `start_us` on, decoded from the keyframe
// before), `target` asked for each in turn, decoded here on `threads`
// threads. picture: all `count` written; none: the file ended after fewer
// (those written). Refused, besides, for codecs other than H.264, HEVC, VP9
// and MPEG-2 (nvf_frames_luma).
KeyframeLuma software_frames_luma(const std::filesystem::path& path, long long start_us, int count, int threads,
                                  const std::function<bool()>& stop,
                                  const std::function<unsigned char*(int, int, std::string_view)>& target,
                                  std::string& why);

// The same for an AV2 video, which no ffmpeg.exe reads: the luma of its last
// closed-loop keyframe at or before `start` seconds, that keyframe's unit
// alone read by the app's AV2 reader and decoded by the software decoder's
// splot, without film grain (as the scorer decodes it, without the grain);
// `target` is given "yuv420p" or "yuv420p10le". Refused (why says why) where
// the software decoder cannot decode the video.
KeyframeLuma av2_keyframe_luma(const VideoInfo& info, double start, const std::function<bool()>& stop,
                               const std::function<unsigned char*(int, int, std::string_view)>& target,
                               std::string& why);

// One packet as software_list_packets gives it, as `ffprobe -show_packets`
// lists it: its times in its stream's time base (no_timestamp where it has
// none), its place in the file (-1 where unknown), its size, its flags
// (packet_flag_*: ffprobe's K, D and C), its stream and that stream's time
// base, and how many pieces of side data it carries (ffprobe lists them)
// (native/software_frames.cpp's PacketFacts).
struct PacketFacts {
    long long pts = 0, dts = 0, duration = 0, pos = -1;
    int size = 0, flags = 0, stream_index = 0, time_base_num = 0, time_base_den = 1, side_data = 0;
};
static_assert(sizeof(PacketFacts) == 56, "PacketFacts as the software decoder lays it out");
inline constexpr long long no_timestamp = INT64_MIN;  // FFmpeg's AV_NOPTS_VALUE
// FFmpeg's AV_PKT_FLAG_KEY, _CORRUPT and _DISCARD
inline constexpr int packet_flag_key = 0x1, packet_flag_corrupt = 0x2, packet_flag_discard = 0x4;

// The streams an ffprobe packet listing lists: every stream (no
// -select_streams), `v:0` (the first video stream) or `V:0` (the first that
// is not an attached picture such as cover art).
enum class PacketStreams { all = 0, first_video = 1, first_video_not_picture = 2 };

// An ffprobe packet listing's options as the software decoder takes them
// (packet_query in packet_listing.h; native/software_frames.cpp's
// PacketQuery): its streams, -probesize 32 -analyzeduration 0 where not
// `analysed`, -export_side_data film_grain, and its -read_intervals
// interval as ffprobe keeps it: a start in microseconds, an end in
// microseconds or (end_is_packets) packets, counted from the first packet
// read where end_is_offset.
struct PacketQuery {
    int size = sizeof(PacketQuery);
    int streams = 0, analysed = 1, export_film_grain = 1;
    int has_start = 0, has_end = 0, end_is_offset = 0, end_is_packets = 0;
    long long start = 0, end = 0;
};
static_assert(sizeof(PacketQuery) == 48, "PacketQuery as the software decoder lays it out");

// How software_list_packets went: every packet given; left to ffprobe (why
// says why); stopped by `stop` or by `sink`.
enum class PacketsRead { read, refused, stopped };

// The packets an ffprobe packet listing with `query`'s options lists for
// `path`, read in this process by the software decoder's libavformat as
// fftools/ffprobe.c reads them: no program started, no text. `sink` gets
// them in batches, in the file's order; false stops. `stop` is asked
// between packets. Refused where ffprobe would fail (it is asked then, for
// its own error) or where FFmpeg here might read the file otherwise:
// `format_name` (ffprobe's name of its format; empty: not known, then
// Matroska, MP4 and MPEG-TS only) not the demuxer here, a stream FFmpeg
// here has no parser for, every stream or a seek asked of a file other
// than Matroska or MP4, libavformat not bundled, or VML_SOFTWARE_DECODE
// set to ffmpeg (nvf_list_packets in native/software_frames.cpp).
PacketsRead software_list_packets(const std::filesystem::path& path, const std::string& format_name,
                                  const PacketQuery& query, const std::function<bool()>& stop,
                                  const std::function<bool(const PacketFacts*, int)>& sink, std::string& why);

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
// neither scaled nor widened (native/amf_handover.h).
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

// The alignment of host memory a GPU decoder imports (vvdec-vulkan: memory imported in multiples of the device's
// alignment, 4 KiB on the GPUs tried, at most 64 KiB), for its address and its size.
inline constexpr std::size_t host_import_alignment = 64 * 1024;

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

// What a Vulkan device importing memory that another exported must match,
// and the memory type to allocate it as: the Vulkan VMAF engine's
// (vv_shared_device), for AMD's decoder, whose own Vulkan device imports it
// (GpuFrameStream::import_memory).
struct SharedDevice {
    std::array<std::uint8_t, 16> device_uuid{};
    std::array<std::uint8_t, 16> driver_uuid{};
    std::uint32_t memory_type = 0;
};

// The codecs (FFmpeg's names) the software decoder can decode on this PC,
// after loading its libraries, and why when it can decode none. For the
// self-test: AV1 is among them only where dav1d is beside FFmpeg's libraries.
std::pair<std::vector<std::string>, std::string> software_codecs();
// The same for any decoder of the app's (gpu_decoders.h's names), of the
// codecs the app asks it for.
std::pair<std::vector<std::string>, std::string> decoder_codecs(std::string_view backend);

// dav1d.dll, which decodes AV1 in software, for the software decoder and
// for Video Compare's playback: beside FFmpeg's libraries, where a packaged
// build has the Python app's and a development build has none.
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

// The GPU `backend`'s library is given, for `device`: for AMD's decoders (AMF
// and Windows' own), DirectX's number of the adapter FFmpeg's D3D11VA decodes
// on (d3d11va_adapter_used: the GPU chosen where it is an AMD or Intel one,
// else the first AMD GPU), -1 for the first AMD GPU where none is named; `device` for
// the others. So the app's AMD decoder decodes on the GPU that scores, hands
// its pictures over to it, and checks its codecs there.
int decoder_device(std::string_view backend, int device);

// Whether NVIDIA's decoder (CUDA device 0, the one FFmpeg's cuda and the
// app's own NVIDIA decoder use) decodes H.264 at 10 bits: the RTX 50 series'
// H.264 decoder does, earlier ones decode 8 bits only. The isolated task
// "nvdec-probe" (hardware_decoding.h's DecodingCapabilities).
bool nvidia_decodes_10bit_h264();

// Why a GPU's decoder cannot scale the plan's pictures exactly as this
// FFmpeg's scale filter does, or nothing (nothing too for a plan that is not
// scaled): so large a downscale that swscale makes it in two steps, or an
// FFmpeg whose scale filter gives other pictures (checked once for each FFmpeg
// and algorithm, at 8 and 10 bits). FFmpeg then scales the video.
std::optional<std::string> scaling_refusal(const DecodePlan& plan, const std::string& ffmpeg);

// The decoders the app would decode the source and the test video with
// itself, or nothing when FFmpeg must decode them: each video by the decoder
// of the GPU FFmpeg would use (cuda: NVIDIA's, qsv: Intel's, d3d11va:
// AMD's), or by the software decoder where FFmpeg would decode in software.
// Two GPU makers' decoders are never used together.
std::optional<std::pair<std::string, std::string>> decoders_here(const HardwareDecoding& decoding);

// A pair whose packets repeat timestamps (a file cut by a stream copy that left them broken): the app's own
// decoders can't match their pictures to them and fail where they meet one, after whatever came before
// (a whole film's start, where the other video can't be sought). Once one has, the pair's later passes in
// this process decode through FFmpeg at once; a pass in a process of its own is told (Vship's request).
// Not the GPU's fault: its decoding stays trusted. These answers, and the ones below, hold for the files as
// they were (file_identity): a file replaced under the same name since is asked again.
bool says_timestamps_repeat(std::string_view message);
void note_app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted);
bool app_decoding_refused(const std::filesystem::path& source, const std::filesystem::path& distorted);
// Whether a video's first packets repeat a timestamp (ffprobe, once per file in this process): the usual
// mark of such a cut, seen before a decoder of the app's is opened on it (and before the other video is
// decoded up to the range). Nothing where ffprobe can't say.
// `ffprobe` may be FFmpeg instead (its framecrc of a stream copy), where only it is at hand. `stop`: where
// given, asked as it reads; true ends the read, with no answer (asked again next time).
bool timestamps_repeat_early(const std::string& ffprobe, const std::filesystem::path& file,
                             const std::function<bool()>& stop = nullptr);
// Its answer where it was given already, without asking ffprobe (the window's thread; it reads the file's
// size and time): nothing where it wasn't.
std::optional<bool> timestamps_repeat_known(const std::filesystem::path& file);
// Notes the answer for `file`, given by the process that started this one (a pass's request), so that
// timestamps_repeat_early does not ask ffprobe again here.
void note_timestamps_repeat(const std::filesystem::path& file, bool repeats);

// The app's decoder for a video FFmpeg would decode with `hwaccel`: the GPU's,
// or the software decoder for one FFmpeg would decode in software; nothing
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

// FFmpeg's command that copies the video's first video stream out of its
// container: the packets to its standard output, and each packet's
// timestamp and size to a framecrc listing on the pipe at `listing_pipe`.
// `input_options` go before the video (a raw stream's frame rate).
std::vector<std::string> packet_reader_command(const std::string& ffmpeg, const std::filesystem::path& video,
                                               std::string_view codec, const std::string& listing_pipe,
                                               const std::vector<std::string>& input_options = {});

// An H.264 packet (Annex B) whose SEI, before its first slice, holds a recovery point that says the pictures at
// and after it in output order decode exactly: recovery_frame_cnt 0, exact_match_flag 1, broken_link_flag 0
// (H.264 D.2.8). A Blu-ray's keyframes are such I pictures, not IDR ones.
bool h264_exact_recovery_point(const std::vector<std::uint8_t>& packet);
// Whether an H.264 packet's picture opens the video cleanly from it on, in display order: an IDR picture, or
// an I picture with such a recovery point.
bool h264_opens_cleanly(const std::vector<std::uint8_t>& packet);

// What kind of keyframe a keyframe's packet is (Annex B for H.264, HEVC and VVC), as vml-cli inspect lists
// it, by the codec's own NAL types: "idr" (H.264's, HEVC's or VVC's IDR picture: nothing before it is
// needed, and no picture after it is shown before it); "recovery_point" (H.264: an I picture with an exact
// recovery point, h264_exact_recovery_point, as a Blu-ray's keyframes are); "cra" (HEVC's or VVC's clean
// random access picture, whose leading pictures may need ones before it); "bla" (HEVC: a broken link);
// "gdr" (VVC: gradual decoding refresh); "other" for a packet of those codecs that is none of them (a
// container flags it a keyframe, its NAL units do not), and "keyframe" for any other codec, which only
// the container flags.
std::string keyframe_kind(std::string_view codec, const std::vector<std::uint8_t>& packet);

// An H.264 stream's SPS and PPS from its configuration (FFmpeg's extradata),
// each after a 00 00 00 01 start code: an avcC record's converted, Annex B
// ones as they are. Empty when there are none or the record is cut short.
std::vector<unsigned char> h264_parameter_sets(const std::vector<unsigned char>& extradata);

// FFmpeg's hevc_mp4toannexb and vvc_mp4toannexb put the stream's whole
// configuration before every packet with a random access picture, where it
// replaces newer in-band parameter sets that the packet does not repeat
// (issue #23). Where that copy (`size` bytes with this Adler-32, as the
// packet listing's "#extradata" line says) is in `packet`, [start, end): the
// first run of whole units that matches before the picture's first slice.
// Nothing for a packet whose first slice is not a random access picture's,
// or without the copy.
std::optional<std::pair<std::size_t, std::size_t>> find_inserted_configuration(const std::vector<std::uint8_t>& packet,
                                                                               std::string_view codec,
                                                                               std::size_t size, std::uint32_t adler);

// How many decoders this process gave up closing because their library
// never returned. Such a process cannot be trusted to end by itself (the
// stuck call holds the driver's locks), so a process of its own that ran a
// GPU run ends itself at once.
int stuck_decoders();

// The pictures at a video's start that FFmpeg's decoding drops, so that the
// packet reader does not give them to the decoders either (which may decode
// them, and could not be checked: their packets have no timestamps). An HEVC
// stream that starts at a CRA or BLA picture (a stream copy cut at an
// open-GOP random access point) can have RASL pictures after it, which refer
// to pictures before the cut; FFmpeg's decoder drops them, and reads only the
// parameter sets in their packets (H.265's NoRaslOutputFlag). They come
// before the first picture that is neither RASL nor RADL, in decode order.
// Only RASL pictures refer to them. A VVC stream that starts at a CRA picture
// (VVenC's encodes are open-GOP: every seek starts at one) has them too, and
// they may carry adaptation parameter sets later pictures use, so they are
// given to VVdeC, which drops them as FFmpeg's decoding does (H.266's
// NoOutputBeforeRecoveryFlag), marked to give no picture (hide); a VVC
// stream that starts at a GDR picture is refused. Other codecs' packets are
// all fed.
class LeadingPictures {
public:
    enum class Verdict { feed, skip, hide, refuse };

    explicit LeadingPictures(std::string_view codec)
        : vvc_(codec == "vvc"), open_(codec == "hevc" || codec == "vvc") {}

    // Decides the next packet (Annex B, in decode order): skip one of an HEVC
    // stream's first picture's RASL pictures, hide one of a VVC stream's;
    // refuse an HEVC one that carries parameter sets too, which FFmpeg's
    // decoder would read, and a VVC stream's first GDR picture (FFmpeg then
    // decodes the video).
    Verdict take(const std::vector<std::uint8_t>& packet);

    // How many packets take() has said to skip or hide.
    int skipped() const { return skipped_; }

private:
    bool vvc_;
    bool open_;  // still deciding: the video's first picture, or its leading pictures
    bool first_ = true;
    int skipped_ = 0;
};

// Whether a line of FFmpeg's error output while it copies a video's packets
// warns that the timestamps it copied may not be the ones its decoding would
// give a picture (it rewrites ones that do not go up as it muxes). Not the
// note that a packet has none: the reader refuses such a packet itself,
// unless it is one LeadingPictures skips.
bool warns_of_changed_timestamps(std::string_view line);

// The check of a decoder's pictures against the packets it was fed: they
// must come out in timestamp order, each the next packet's (every packet
// stamped earlier has had its picture), and at the end every packet must
// have had one. Checked as each picture comes out, a picture the decoder
// dropped or made up fails at once, not a whole pass later.
class PictureChecks {
public:
    // `decoder` names it in messages ("the GPU's decoder").
    explicit PictureChecks(std::string decoder) : decoder_(std::move(decoder)) {}

    // A packet fed to the decoder; `discard`: one the demuxer marked so (the
    // frames an MP4 edit list cuts off), decoded but never handed out, as
    // FFmpeg's decoding drops them. Called by the thread that feeds it.
    // `optional`: one whose picture the decoder may never give (an H.264 stream sought to an I picture with a
    // recovery point: the leading pictures fed after it but shown before it, which FFmpeg's decoder and the GPU's
    // drop); its picture is checked where it comes, and its absence is no failure.
    void fed(long long pts, bool discard, bool optional = false);

    // Checks the picture stamped `pts` as it comes out. Returns whether it
    // is one to drop. Throws GpuDecodeFailedError.
    bool take(long long pts);

    // The smallest timestamp of the packets fed whose pictures have not come
    // out; nothing when there is none. An untimed stream's picture is
    // stamped with it (DecodePlan::untimed).
    std::optional<long long> earliest_waiting();

    // Throws GpuDecodeFailedError unless every packet fed has had its
    // picture. Call it at the stream's end.
    void check_end();

private:
    std::string decoder_;
    std::mutex mutex_;  // fed() comes from another thread than take()
    // The timestamps of the packets fed whose pictures have not come out
    // yet, smallest first.
    std::multiset<long long> waiting_;
    // The timestamps fed while a packet with the same one was waiting: a
    // damaged file's. Its pictures cannot be matched to its packets, so such
    // a stream always fails, and the message then says why.
    std::set<long long> repeated_;
    long long fed_count_ = 0;
    std::set<long long> discard_;
    std::multiset<long long> optional_;  // waiting, but needn't come (fed's `optional`)
    long long dropped_count_ = 0;        // optional ones passed over, their pictures not given
    long long shown_count_ = 0;
    std::optional<long long> last_shown_;
};

// One video decoded by `backend`'s decoder on GPU `device`, its pictures held
// in a pool of `pool` slots, in display order. A thread feeds FFmpeg's
// packets to the decoder; next() hands out the pictures, and each slot is
// given back with release() once its picture has been copied.
//
// NVIDIA's decoder keeps its pictures on the GPU, for import_memory, pin,
// copy_luma and the rest. With `handover`, AMD's does too where it can
// (can_hand_over): through Windows' own decoder where that opens, and
// otherwise through AMF (but AV1 not: AMF hands its pictures over wrongly).
// Where it cannot, it decodes without handing over, and handover() says so.
class GpuFrameStream {
public:
    // With `start` (seconds), the packets are read from there, as FFmpeg's
    // -ss reads them: from the keyframe at or before it, timestamped from it
    // (0 at `start`, the keyframe's below). FFmpeg, which reads the packets,
    // is started here, so that it reads while the decoder opens. Throws
    // GpuDecodeUnavailableError when the decoder cannot start, and
    // platform::ProcessError when FFmpeg cannot.
    GpuFrameStream(const VideoInfo& info, const DecodePlan& plan, int device, int pool, std::string_view backend,
                   const std::string& ffmpeg, const std::string& ffprobe, bool handover = false,
                   std::optional<double> start = std::nullopt);
    ~GpuFrameStream();
    GpuFrameStream(const GpuFrameStream&) = delete;
    GpuFrameStream& operator=(const GpuFrameStream&) = delete;

    // The decoder: "nvidia", "intel", "amd" or "software".
    const std::string& backend() const;

    // Whether the pictures are handed over on the GPU (import_memory and pin
    // work): NVIDIA's always, AMD's when opened with handover where it can.
    bool handover() const;

    // Whether this stream and `other` both hand over through the same
    // decoder library, so that memory one imports or pins is the other's to
    // copy into, and one timeline signals both streams' copies. NVIDIA's
    // always are; two AMD streams need not be: each falls back from Windows'
    // own decoder (mf_frames.dll) to AMF's (amf_frames.dll) on its own, and
    // each library has a Vulkan device, and imports, of its own. Two
    // vvdec-vulkan streams never are: each decoder keeps its own imports.
    bool shares_gpu_memory_with(const GpuFrameStream& other) const;

    // Starts the thread that feeds the packets to the decoder (and an AV2
    // video's reader, which runs in this process).
    void start();

    // A picture handed out: its slot, and its timestamp.
    struct Picture {
        int slot = 0;
        long long pts = 0;
    };

    // The next picture, or nothing at the video's end (which is then
    // checked, see PictureChecks). Checks `cancel` every 100 ms while it
    // waits. Throws GpuDecodeFailedError when decoding failed or the
    // pictures do not match the packets (FilmGrainRefusal for a plan only the
    // software decoder makes the pictures of: DecodePlan::software_only), and
    // Cancelled.
    std::optional<Picture> next(const CancelToken& cancel);

    // Gives a slot back to the decoder once its picture has been copied.
    void release(int slot);

    // Passes over the next `count` pictures, their slots given back without
    // a copy: the frames before those a ranged run decodes (frame_range.h),
    // counted as next() hands them out. `on_skipped` is told how many have
    // gone every quarter of a second. False when the video ends first.
    // Throws as next(). A seeked stream (DecodePlan::seek) passes over only
    // those from its seek to picture `count`, and throws SeekRefused should its
    // pictures not be those, or its decoding fail, before it gets there.
    bool skip(long long count, const CancelToken& cancel,
              const std::function<void(long long)>& on_skipped = {});

    // How many pictures its seek saved skip() from passing over; 0 without one.
    long long seeked_over() const;

    // The time base of the pictures' timestamps, once FFmpeg has reported it
    // (before the first packet), for cutting a window of them by time
    // (grain_feed.h's WindowCut). Waits up to a minute. Throws
    // GpuDecodeFailedError when FFmpeg gave none, and Cancelled.
    Rational time_base(const CancelToken& cancel);

    // Copies the slot's picture, planes packed, to `host` (frame_bytes()
    // of the plan long). vvdec-vulkan's decoder copies only into its
    // importable_buffer() or memory it pinned.
    void download(int slot, void* host);

    // vvdec-vulkan's decoder: a buffer of the plan's frame_bytes() that it
    // has imported, so that download() has its GPU copy each picture there,
    // made at the first call (before start(), so that a refusal comes before
    // the pass). It lives until the decoder has closed (close()), and is left
    // with a decoder that does not close. Throws GpuDecodeUnavailableError
    // (backend vvdec) where the decoder cannot import it.
    std::uint8_t* importable_buffer();

    // Whether slot_planes gives this stream's pictures (can_lend_planes).
    bool gives_planes() const;

    // The slot's picture where the decoder holds it, cropped, to be read in
    // place of a download: each plane's first sample and the bytes from one
    // row to the next. Valid until the slot is given back.
    FramePlanes slot_planes(int slot);

    // Copies the slot's luma plane to GPU memory at `address` that
    // import_memory imported, with rows `pitch` bytes apart (a decoder that
    // hands over).
    void copy_luma(int slot, std::uint64_t address, std::int64_t pitch);

    // Whether copy_planes can copy this decoder's pictures (one that hands
    // over).
    bool copies_planes() const;

    // As copy_luma, for the slot's Y, U and V planes, each to its own
    // address in imported memory with rows `pitches` bytes apart; an address
    // of 0 skips that plane.
    void copy_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                     const std::array<std::int64_t, 3>& pitches);

    // The timeline semaphore that copy_luma_async's and copy_planes_async's
    // copies signal (AMD's hand-over), as a Win32 handle for another Vulkan
    // device on the GPU to import; the caller closes it. nullptr where there
    // is none: the copies are then waited for instead.
    void* timeline();

    // As copy_luma and copy_planes, without waiting for the copy: the value
    // the timeline semaphore reaches once it is done, for the GPU to wait
    // for (0 when the copy was waited for after all).
    std::uint64_t copy_luma_async(int slot, std::uint64_t address, std::int64_t pitch);
    std::uint64_t copy_planes_async(int slot, const std::array<std::uint64_t, 3>& addresses,
                                    const std::array<std::int64_t, 3>& pitches);

    // Whether slot_texture gives this stream's pictures: those of Windows'
    // own decoder, handing over.
    bool gives_textures() const;

    // A slot's picture where the decoder left it: its texture's KMT handle (a
    // Direct3D 11 texture shared without a mutex), the texture's size, and
    // the place (x, y) of the picture's first sample in it. Valid until the
    // slot is given back.
    struct Texture {
        void* handle = nullptr;
        unsigned width = 0;
        unsigned height = 0;
        int x = 0;
        int y = 0;
    };
    Texture slot_texture(int slot);

    // Imports GPU memory that Vulkan allocated on this GPU and exported (a
    // Win32 handle to one buffer's allocation of `size` bytes), so that
    // copy_luma can write into it: its address here, and what unimport
    // takes. Nothing where the pictures are not handed over, or the driver
    // cannot share it. AMD's decoder imports into a Vulkan device of its own,
    // which must be `exporter`'s GPU and driver: without it, nothing is
    // imported. With AMD's decoder, memory one stream imports is copied into
    // by every stream of the process that hands over through the same
    // library (shares_gpu_memory_with).
    std::optional<std::pair<std::uint64_t, void*>> import_memory(void* handle, std::uint64_t size,
                                                                 const SharedDevice* exporter = nullptr);

    // Undoes import_memory.
    void unimport(void* memory);

    // Page-locks `size` bytes of this process's memory at `host`, so that a
    // decoder that hands over copies pictures into it directly (otherwise the
    // driver copies them through memory of its own). False where it cannot;
    // downloads then work as before. With AMD's decoder, memory pinned by one
    // stream is written into by every stream of the process that hands over
    // through the same library (shares_gpu_memory_with).
    bool pin(void* host, std::uint64_t size);

    // Undoes pin.
    void unpin(void* host);

    // Copies the slot's Y, U and V planes each to its own address, with rows
    // `pitches` bytes apart (a libvmaf picture's planes); a null address
    // skips that plane. A decoder that hands over only.
    void download_planes(int slot, const std::array<void*, 3>& planes, const std::array<std::int64_t, 3>& pitches);

    // Stops decoding and frees everything; safe to call twice.
    void close();

private:
    std::optional<Picture> next_picture(const CancelToken& cancel);
    bool skip_after_seek(long long count, const CancelToken& cancel, const std::function<void(long long)>& on_skipped);
    // A failed decoding of a plan only this decoder makes the pictures of
    // (DecodePlan::software_only) as FilmGrainRefusal, which the routes'
    // fallbacks pass on: no other route would decode them.
    void throw_final_if_software_only(const GpuDecodeFailedError& error) const;

    struct State;
    std::shared_ptr<State> state_;  // shared with the feeding thread, which may outlive a close that gives up on it
};

// A pass's stream of `info`'s pictures, `pool` slots: vvdec-vulkan's where `vvdec`, on Vulkan device `vvdec_device`
// (-1: the one it picks), its refusal thrown as GpuDecodeUnavailableError with backend vvdec_decoder, which the passes'
// fallbacks turn it off for (gpu_pass.cpp's score_plan); otherwise `backend`'s, on device 0.
GpuFrameStream open_pass_stream(const VideoInfo& info, const DecodePlan& plan, int pool, const std::string& backend,
                                bool vvdec, int vvdec_device, const std::string& ffmpeg, const std::string& ffprobe,
                                bool handover = false);

// Throws GpuDecodeUnavailableError when one video is full range and the
// other limited (VideoInfo::full_range): the app's decoders give samples as
// they are, and FFmpeg brings the test video's to the source's range
// (ffmpeg_run.cpp's video_chains).
void require_same_range(const VideoInfo& source, const VideoInfo& distorted);

// Readies `plan` for frames compared at `bit_depth` bits: an 8-bit video is
// widened as FFmpeg converts it, full-range luma with its top bits repeated
// in the bottom ones. Throws GpuDecodeUnavailableError for a video deeper
// than the comparison.
void widen_to(DecodePlan& plan, const VideoInfo& info, int bit_depth);

// Both videos' plans, the test video's first: at `size` and `bit_depth`, the
// size and depth compared at, 10-bit samples in the low bits as FFmpeg's
// yuv420p10le has them, the luma alone or whole frames. `decoders` are the
// source's and the test video's. Throws GpuDecodeUnavailableError with the
// reason where a decoder cannot do its plan.
std::vector<DecodePlan> plan_pair(const VideoInfo& source, const VideoInfo& distorted,
                                  const std::optional<CropBox>& source_crop,
                                  const std::optional<CropBox>& distorted_crop, std::pair<int, int> size,
                                  int bit_depth, bool luma_only, const std::string& scale_algorithm,
                                  const std::pair<std::string, std::string>& decoders);

// Throws GpuDecodeUnavailableError unless each plan's frames are of `size` and
// `bit_depth` (its luma planes, or its whole 4:2:0 frames, as it decodes),
// which the memory they are written into is made for.
void require_frames_of_size(const std::vector<DecodePlan>& plans, std::pair<int, int> size, int bit_depth);

// How the slots of the pairs scored are given back: each to its decoder, by
// default, as soon as no later pair uses it; or, for VMAF v1 reading the
// pictures where they are, once the GPU has read them
// (MultiScorer::release_later).
struct SlotReleases {
    std::function<void(int)> test;       // nothing: the test video's decoder's release()
    std::function<void(int)> reference;  // nothing: the source's decoder's release()
};

// Scores two videos decoded in the app pair by pair, as the Python app's
// frame_sync.decoded_frame_pairs pairs them: frame N of the test video with
// frame N of the source, until either video ends, those `range` decodes
// (the frames before them, and each video's lead, passed over in both videos
// at once; `score`
// counts its pairs from 0 at range.decode_start). `score` is called with each
// pair's slots (the test video's, then the source's), which are given back
// (`releases`) once it returns. Progress, of `total_frames` pairs and the
// frames passed over before them, goes to `on_progress` every quarter of a
// second.
void score_frame_pairs(GpuFrameStream& test, GpuFrameStream& reference, const FrameRange& range,
                       long long total_frames, const std::function<void(int, int)>& score,
                       const std::function<void(long long, long long, double)>& on_progress,
                       const CancelToken& cancel, const SlotReleases& releases = {});

}  // namespace vml
