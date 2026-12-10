#include "vml/gpu_frames.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <map>
#include <mutex>
#include <new>
#include <regex>
#include <set>
#include <system_error>
#include <thread>
#include <tuple>

#include "gpu_frames_parts.h"
#include "packet_reader.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/av2_stream.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_decoders.h"
#include "vml/frame_sync.h"
#include "vml/number_format.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/size_changes.h"
#include "vml/vmaf_cuda.h"
#include "scale_filter.h"

namespace vml {

using namespace frames_parts;

namespace {

// For each codec FFmpeg names: the decoders' number for it (NVIDIA's
// cudaVideoCodec; for VVC and FFV1, which NVIDIA's decoder does not have,
// the app's own), the bitstream filters that turn the container's packets
// into what the decoder's parser reads, and whether the GPUs' decoders are
// used for it (NVIDIA's would take VP9, but it is untried; MPEG-2 is decoded
// in software, gpu_decodes_exactly). Apple's decoder takes VP9 as well
// (decodes_codec).
//
// H.264, HEVC and VVC get Annex B start codes (mp4toannexb), and the
// decoder the parameter sets FFmpeg's own decoding uses: the stream's
// configuration first, then the newest in-band ones. The configuration put
// before every keyframe (dump_extra, and HEVC's and VVC's mp4toannexb)
// replaced a newer in-band PPS where a keyframe does not repeat it (a
// Blu-ray stream's changing PPS, issue #23), and the pictures up to the next
// parameter sets were decoded wrongly. PacketReader takes those copies out
// again, and gives a first packet without parameter sets the
// configuration's (decode_with_stream_parameter_sets). AV1's packets are
// already in its low-overhead OBU format, and its sequence header goes to
// the parser separately. MPEG-2's sequence header, which a container may
// keep only in its configuration, is put before every keyframe too. VP9's
// packets need nothing, and FFV1's configuration goes to its decoder
// separately (configuration()).
//
// H.264's, HEVC's and VVC's packets are given decode times that count up from far
// below any presentation time (setts). Matroska stores presentation times
// only, and FFmpeg's demuxer gives most of a VVC stream's packets decode
// times equal to their presentation times, out of order, and the rest none;
// an HEVC stream copy cut at an open-GOP random access point starts with
// leading pictures that have no times at all. FFmpeg's stream copy then
// "repairs" the times by overwriting the presentation times of the pictures
// after them, but the packet listing needs those as they are. The decoders
// are given presentation times only; the listing's check that decode times
// go up (take_listing_line) always passes these made-up ones.
struct Codec {
    std::string_view name;
    int number;
    std::string_view filters;
    bool gpu;
};
constexpr Codec codecs[] = {
    {"h264", 4, "h264_mp4toannexb,setts=pts=PTS:dts=N-1000000000", true},
    {"hevc", 8, "hevc_mp4toannexb,setts=pts=PTS:dts=N-1000000000", true},
    {"av1", 11, "", true},
    {"vvc", 100, "vvc_mp4toannexb,setts=pts=PTS:dts=N-1000000000", false},
    {"vp9", 10, "", false},
    {"mpeg2video", 1, "dump_extra=freq=keyframe", false},
    {"ffv1", 101, "", false},
    {"av2", 102, "", false},  // read by the app's own AV2 reader (av2_stream.h), FFmpeg having no AV2
};

const Codec* find_codec(std::string_view name) {
    const auto found =
        std::find_if(std::begin(codecs), std::end(codecs), [&](const Codec& codec) { return codec.name == name; });
    return found == std::end(codecs) ? nullptr : found;
}

// The bit depths of the pixel formats FFmpeg decodes these codecs to: 4:2:0
// only, as 4:2:2 and 4:4:4 are not decoded here. 0 for any other.
int depth_of(std::string_view pix_fmt) {
    if (pix_fmt == "yuv420p" || pix_fmt == "yuvj420p") {
        return 8;
    }
    if (pix_fmt == "yuv420p10le" || pix_fmt == "yuv420p10be") {
        return 10;
    }
    return 0;
}

// The app's scaling algorithms, as the decoders' filters number them
// (native/scale/scale_filter.h).
int scaler_number(std::string_view algorithm) {
    if (algorithm == "bilinear") {
        return 0;
    }
    if (algorithm == "lanczos") {
        return 2;
    }
    if (algorithm == "spline") {
        return 3;
    }
    return 1;  // bicubic
}

// How long closing a stream waits for its feeding thread to stop.
constexpr std::chrono::seconds feeder_timeout(30);

// ------------------------------------------------------------------ scaling

// The scale check's picture, and the sizes it is scaled to: up (the widest)
// and down. Each makes bicubic row filters of another tap count (4, 8, 12),
// the counts FFmpeg's arm64 builds pick their row code by. All even, so
// their chroma planes stack whole.
constexpr int check_width = 96, check_height = 64;
constexpr std::array<std::pair<int, int>, 3> check_sizes{{{150, 100}, {52, 34}, {40, 26}}};
constexpr int stack_width = check_sizes[0].first;
constexpr int stack_height = check_height + check_sizes[0].second + check_sizes[1].second + check_sizes[2].second;

// FFmpeg's own made-up 4:2:0 picture at `depth` bits and the check sizes'
// scales of it, as `ffmpeg`'s scale filter makes them, in one frame, one
// above the other, each padded to the widest; nothing if FFmpeg did not
// make it (`why` says why). The picture is left-sited, as H.264's and
// HEVC's are by default: FFmpeg 9's scale filter scales chroma centred
// whatever the siting (it sets each picture's to its in_chroma_loc option,
// unspecified), as the decoders do, while an FFmpeg that kept the siting
// would scale it otherwise and fail the check.
std::optional<std::string> check_picture(const std::string& ffmpeg, const std::string& algorithm, int depth,
                                         std::string& why) {
    const std::string format = depth > 8 ? "yuv420p10le" : "yuv420p";
    const std::string top = std::to_string(1 << depth);  // every value, with hard steps between them
    const auto size = [](int width, int height) { return std::to_string(width) + ":" + std::to_string(height); };
    const std::string flags = ":flags=" + algorithm;
    std::string graph =
        "color=c=black:s=" + std::to_string(check_width) + "x" + std::to_string(check_height) + ":r=1:d=1,format=" +
        format + ",geq=lum='mod(X*X*7+Y*13+X*Y*3," + top + ")':cb='mod(X*29+Y*Y*5," + top + ")':cr='mod((X+Y)*(X+3)," +
        top + ")',setparams=chroma_location=left,split=" + std::to_string(check_sizes.size() + 1) + "[in]";
    std::string stack = "[in]pad=" + size(stack_width, check_height) + "[in2];";
    std::string stacked = "[in2]";
    for (std::size_t i = 0; i < check_sizes.size(); ++i) {
        const auto [width, height] = check_sizes[i];
        const std::string name = "s" + std::to_string(i);
        graph += "[" + name + "]";
        stack += "[" + name + "]scale=" + size(width, height) + flags + ",pad=" + size(stack_width, height) + "[" +
                 name + "p];";
        stacked += "[" + name + "p]";
    }
    graph += ";" + stack + stacked + "vstack=" + std::to_string(check_sizes.size() + 1) + "[out]";
    // The picture as the bytes FFmpeg writes (run_program reads lines), read
    // on a thread of its own, as run_program reads.
    platform::ChildProcess child = platform::ChildProcess::start(
        {ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-filter_complex", graph, "-map", "[out]", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", format, "pipe:1"});
    std::string made;
    std::thread reader([&child, &made] { made = platform::read_to_end(child); });
    if (!child.wait_for(std::chrono::seconds(30))) {
        child.terminate();
    }
    const int exit_code = child.wait();
    reader.join();
    const std::size_t luma = static_cast<std::size_t>(stack_width) * stack_height * bytes_per_sample(depth);
    if (exit_code != 0 || made.size() != luma * 3 / 2) {
        why = "FFmpeg did not make the check's picture (" + std::to_string(made.size()) + " bytes, exit code " +
              platform::exit_code_text(exit_code) + "): " + repeatable_ffmpeg_text(child.standard_error());
        return std::nullopt;
    }
    return made;
}

// Whether `made`, check_picture's frame at `depth` bits, holds the pictures
// the decoders' scaler makes with `algorithm`, rounded as `rounding` says
// (scale_filter.h). `why` says where they first differ.
bool scaled_as_decoders(const std::string& made, const std::string& algorithm, int depth, Rounding rounding,
                        std::string& why) {
    const std::size_t sample = bytes_per_sample(depth);
    const std::size_t luma = static_cast<std::size_t>(stack_width) * stack_height * sample;
    const auto* frame = reinterpret_cast<const std::uint8_t*>(made.data());
    const int scaler = scaler_number(algorithm);
    for (int plane = 0; plane < 3; ++plane) {
        const bool chroma = plane > 0;
        const int sub = chroma ? 1 : 0;
        const std::size_t pitch = static_cast<std::size_t>(stack_width >> sub) * sample;
        const std::uint8_t* start = frame + (plane == 0 ? 0 : luma + (plane - 1) * luma / 4);
        const int width = check_width >> sub, height = check_height >> sub;
        int row = height;
        for (const auto& [out_w, out_h] : check_sizes) {
            const int ow = (out_w + sub) >> sub, oh = (out_h + sub) >> sub;
            const Filter along = plane_filter(width, ow, scaler, false), down = plane_filter(height, oh, scaler, true);
            std::vector<std::uint8_t> ours(static_cast<std::size_t>(ow) * oh * sample);
            ScaleScratch scratch;
            scale_plane(start, pitch, sample, depth > 8, 0, WIDEN_NONE, width, height, along, down,
                        plane_rounding(rounding, out_h, chroma), ours.data(), ow, oh, 0, scratch);
            for (int y = 0; y < oh; ++y) {
                const std::uint8_t* theirs = start + static_cast<std::size_t>(row + y) * pitch;
                if (std::memcmp(theirs, ours.data() + static_cast<std::size_t>(y) * ow * sample, ow * sample) != 0) {
                    why = std::to_string(depth) + "-bit " + "YUV"[plane] + " plane scaled to " +
                          std::to_string(out_w) + "x" + std::to_string(out_h) + ", from row " + std::to_string(y);
                    return false;
                }
            }
            row += oh;
        }
    }
    return true;
}

// How `ffmpeg`'s scale filter rounds the pictures the decoders give when
// they scale with `algorithm` (native/scale/scale_filter.h: swscale's own
// arithmetic, as FFmpeg 9's x86 and arm64 builds and its C code run it); nothing where
// it scales otherwise, say a later version whose scaler changed: FFmpeg then
// scales. Found once for each FFmpeg and algorithm, at 8 and 10 bits.
std::optional<Rounding> ffmpeg_column_rounding(const std::string& ffmpeg, const std::string& algorithm) {
    static std::mutex mutex;
    static std::map<std::pair<std::string, std::string>, std::optional<Rounding>> found;
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::pair(ffmpeg, algorithm);
    if (const auto known = found.find(key); known != found.end()) {
        return known->second;
    }
    std::string why;
    std::optional<Rounding> rounding;
    try {
        if (const std::optional<std::string> eight = check_picture(ffmpeg, algorithm, 8, why)) {
            std::string why_not_c;
            if (scaled_as_decoders(*eight, algorithm, 8, ROUNDING_X86, why)) {
                rounding = ROUNDING_X86;
            } else if (scaled_as_decoders(*eight, algorithm, 8, ROUNDING_C, why_not_c)) {
                rounding = ROUNDING_C;  // or arm64's, the same at 8 bits
            }
        }
        if (rounding) {
            const std::optional<std::string> ten = check_picture(ffmpeg, algorithm, 10, why);
            std::string why_not_arm64;
            if (!ten) {
                rounding.reset();
            } else if (!scaled_as_decoders(*ten, algorithm, 10, *rounding, why)) {
                if (rounding == ROUNDING_C && scaled_as_decoders(*ten, algorithm, 10, ROUNDING_ARM64, why_not_arm64)) {
                    rounding = ROUNDING_ARM64;
                } else {
                    rounding.reset();
                }
            }
        }
    } catch (const platform::ProcessError& error) {
        rounding.reset();
        why = error.what();
    }
    if (rounding == ROUNDING_X86) {
        logger.info("The decoders scale as this FFmpeg's scale filter does (" + algorithm + ")");
    } else if (rounding == ROUNDING_C) {
        logger.info("The decoders scale as this FFmpeg's scale filter does (" + algorithm +
                    ", 8-bit pictures rounded as swscale's C code rounds them)");
    } else if (rounding == ROUNDING_ARM64) {
        logger.info("The decoders scale as this FFmpeg's scale filter does (" + algorithm +
                    ", pictures rounded as swscale's arm64 code rounds them)");
    } else {
        logger.warning("This FFmpeg's scale filter scales differently from the decoders (" + algorithm + ": " + why +
                       "), so it scales the videos the decoders would");
    }
    found.emplace(key, rounding);
    return rounding;
}

// ------------------------------------------------------------------ binding

// The plan as the decoder libraries take it, `rounding` how the FFmpeg the
// app runs rounds a scaled picture; `handover` asks AMD's decoder to keep
// its pictures on the GPU (NVIDIA's always does).
NativeParams native_params(const DecodePlan& plan, Rounding rounding, int device, int pool,
                           const std::vector<unsigned char>& extradata, bool handover = false) {
    const auto [out_w, out_h] = plan.output_size();
    return NativeParams{device,
                        find_codec(plan.codec)->number,
                        plan.bit_depth,
                        plan.width,
                        plan.height,
                        plan.crop_x,
                        plan.crop_y,
                        plan.crop_w,
                        plan.crop_h,
                        plan.shift,
                        plan.luma_only ? 1 : 0,
                        pool,
                        extradata.empty() ? nullptr : extradata.data(),
                        static_cast<int>(extradata.size()),
                        out_w,
                        out_h,
                        scaler_number(plan.scaler),
                        plan.widen,
                        0,  // cpu_scaling: Intel's and AMD's tests only
                        handover ? 1 : 0,
                        plan.film_grain,
                        static_cast<int>(plan.film_grain_kinds),
                        plan.via_w,
                        plan.via_h,
                        rounding};
}

}  // namespace

std::string decoding_failed_status(const GpuDecodeFailedError& error, std::string_view instead) {
    const std::string what = error.backend() == software_decoder ? "Decoding in VideoMetricsLab" : "GPU decoding";
    return what + " failed (" + std::string(without_full_stop(error.what())) + "); decoding " + std::string(instead) +
           " instead…";
}

namespace {

// distrust_gpu_decoding's state: the first reason, once tripped; and whether vvdec-vulkan was turned off
// (turn_off_vvdec_vulkan)
std::mutex distrust_mutex;
std::optional<std::string> distrust_reason;
bool vvdec_off = false;
bool range_seek_off = false;

}  // namespace

bool vvdec_wanted(bool gpu_decode, bool vvc_on_gpu) {
    return gpu_decode && vvc_on_gpu && !vvdec_turned_off();
}

bool decodes_on_gpu(const HardwareDecoding& decoding, const VideoInfo& source, const VideoInfo& distorted,
                    bool want_vvdec) {
    return decoding.uses_gpu() || (want_vvdec && (source.codec_name == "vvc" || distorted.codec_name == "vvc"));
}

void turn_off_vvdec_vulkan(const std::string& reason) {
    const std::lock_guard lock(distrust_mutex);
    if (!vvdec_off) {
        vvdec_off = true;
        logger.warning("vvdec-vulkan, the GPU's VVC decoder, refused or failed (" + reason +
                       "): the rest of this run decodes VVC with VVdeC on the CPU");
    }
}

bool vvdec_turned_off() {
    const std::lock_guard lock(distrust_mutex);
    return vvdec_off;
}

bool vvdec_vulkan_bundled() {
    std::error_code missing;
    return std::filesystem::is_regular_file(library_path(vvdec_decoder), missing);
}

void distrust_gpu_decoding(const std::string& reason) {
    const std::lock_guard lock(distrust_mutex);
    if (!distrust_reason) {
        distrust_reason = reason;
        logger.warning("The GPU's video decoding failed (" + reason + "): nothing more of this run decodes on the GPU");
    }
}

std::optional<std::string> gpu_decoding_distrusted() {
    const std::lock_guard lock(distrust_mutex);
    return distrust_reason;
}

void trust_gpu_decoding() {
    const std::lock_guard lock(distrust_mutex);
    distrust_reason.reset();
    vvdec_off = false;
    range_seek_off = false;
}

bool range_seek_turned_off() {
    if (platform::environment_variable("VML_RANGE_SEEK").value_or("") == "0") {
        return true;
    }
    const std::lock_guard lock(distrust_mutex);
    return range_seek_off;
}

void turn_off_range_seek(const std::string& reason) {
    logger.info("Ranges are decoded from the video's start for the rest of this run: " + reason);
    const std::lock_guard lock(distrust_mutex);
    range_seek_off = true;
}

std::size_t DecodePlan::frame_bytes() const {
    const auto [columns, rows] = output_size();
    const auto sample = static_cast<std::size_t>(bytes_per_sample());
    const auto w = static_cast<std::size_t>(columns), h = static_cast<std::size_t>(rows);
    const std::size_t luma = w * h * sample;
    if (luma_only) {
        return luma;
    }
    return luma + 2 * ((w + 1) / 2) * ((h + 1) / 2) * sample;
}

DecodePlan plan_decode(const VideoInfo& info, const std::optional<CropBox>& crop, int shift, bool luma_only,
                       const std::optional<std::pair<int, int>>& size, const std::string& algorithm) {
    const std::string codec = ascii_lower(info.codec_name);
    if (find_codec(codec) == nullptr) {
        throw GpuDecodeUnavailableError((info.codec_name.empty() ? "this codec" : info.codec_name) +
                                        " is decoded by FFmpeg");
    }
    const FilmGrainScoring grain = effective_film_grain(info);
    const bool software_only = only_the_app_adds(grain);
    if (info.is_raw_stream() && !decoded_by_the_app(info)) {
        // A raw stream's packets have no timestamps to check the pictures
        // by, only their count (DecodePlan::untimed); FFmpeg decodes it,
        // but VVC, which VVdeC decodes.
        throw GpuDecodeUnavailableError("a raw stream is decoded by FFmpeg");
    }
    const int depth = depth_of(ascii_lower(info.pix_fmt));
    if (depth == 0) {
        throw GpuDecodeUnavailableError((info.pix_fmt.empty() ? "this pixel format" : info.pix_fmt) +
                                        " is decoded by FFmpeg");
    }
    if (info.width <= 0 || info.height <= 0) {
        throw GpuDecodeUnavailableError("the video's size is unknown");
    }
    if (info.width % 2 != 0 || info.height % 2 != 0) {
        // The decoders refuse it only once started (NVIDIA's decodes to an
        // even size), so the pass would start, fail and be made again.
        throw GpuDecodeUnavailableError("an odd-sized video is decoded by FFmpeg");
    }
    DecodePlan plan;
    plan.codec = codec;
    plan.bit_depth = depth;
    plan.width = info.width;
    plan.height = info.height;
    if (!crop || crop->is_noop(info.width, info.height)) {
        plan.crop_w = info.width;
        plan.crop_h = info.height;
    } else {
        // FFmpeg's crop filter keeps a 4:2:0 crop on whole chroma samples:
        // its left and top edges move to the even sample at or before them,
        // and an odd width or height loses its last column or row.
        plan.crop_x = crop->x & ~1;
        plan.crop_y = crop->y & ~1;
        plan.crop_w = crop->w & ~1;
        plan.crop_h = crop->h & ~1;
    }
    if (plan.crop_w <= 0 || plan.crop_h <= 0 || plan.crop_x + plan.crop_w > info.width ||
        plan.crop_y + plan.crop_h > info.height) {
        throw GpuDecodeUnavailableError("the crop is outside the picture");
    }
    std::tie(plan.out_w, plan.out_h) = size.value_or(std::pair(plan.crop_w, plan.crop_h));
    if (plan.out_w <= 0 || plan.out_h <= 0) {
        throw GpuDecodeUnavailableError("the size it is scaled to is empty");
    }
    if (info.resample_via) {
        std::tie(plan.via_w, plan.via_h) = *info.resample_via;
        if (plan.via_w <= 0 || plan.via_h <= 0) {
            throw GpuDecodeUnavailableError("the size it is scaled to first is empty");
        }
        // The decoders keep a crop on even samples; FFmpeg scales back to the crop's own size.
        if (crop && !crop->is_noop(info.width, info.height) && ((crop->x | crop->y | crop->w | crop->h) & 1) != 0) {
            throw GpuDecodeUnavailableError("a resolution test with an odd crop is scaled by FFmpeg");
        }
    }
    plan.shift = depth > 8 ? shift : 0;
    plan.luma_only = luma_only;
    plan.scaler = is_scaler(algorithm) ? algorithm : std::string(default_scaler);
    plan.film_grain = decoder_film_grain(grain);
    plan.film_grain_kinds = grain.kinds;
    plan.software_only = software_only;
    plan.untimed = info.is_raw_stream();
    return plan;
}

// VP9 is Apple's too: VideoToolbox decodes it where the Mac's hardware does
// (the library asks it), through libavcodec's vp9 decoder with its
// videotoolbox hwaccel, as `-hwaccel videotoolbox` does.
bool decodes_codec(std::string_view codec, std::string_view backend) {
    const Codec* found = find_codec(codec);
    return found != nullptr &&
           (backend == software_decoder || found->gpu || (backend == vvdec_decoder && codec == "vvc") ||
            (backend == apple_decoder && codec == "vp9"));
}

bool software_decoder_bundled() {
    std::error_code ignored;
    if (software_decode_off() || !std::filesystem::is_regular_file(library_path(software_decoder), ignored)) {
        return false;
    }
    return std::all_of(ffmpeg_libraries.begin(), ffmpeg_libraries.end(), [&](const char* name) {
        return std::filesystem::is_regular_file(software_folder() / name, ignored);
    });
}

namespace {

// The last closed-loop keyframe of AV2 video `video` at or before picture
// `picture` (a unit's number, av2_stream.h): where a decoding that must give
// that picture starts. No form indexes its keyframes: av2::closed_keyframes
// scans for them. The units come in decoding order, but a closed-loop
// keyframe's picture is shown before any later unit's, so its number is its
// picture's. Nothing where none is; throws GpuDecodeFailedError where the
// video cannot be read.
std::optional<av2::TemporalUnit> av2_keyframe_at_or_before(const std::filesystem::path& video, long long picture) {
    std::shared_ptr<const std::vector<av2::TemporalUnit>> keyframes;
    try {
        keyframes = av2::closed_keyframes(video);
    } catch (const av2::Av2StreamError& error) {
        throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
    }
    const auto after =
        std::upper_bound(keyframes->begin(), keyframes->end(), picture,
                         [](long long number, const av2::TemporalUnit& unit) { return number < unit.number; });
    if (after == keyframes->begin()) {
        return std::nullopt;
    }
    return *std::prev(after);
}

// A software decoder closed (close_decoder) when it goes, the picture it
// lent given back first.
class OpenDecoder {
public:
    OpenDecoder(const DecoderLibrary& library, void* handle) : library_(library), handle_(handle) {}
    ~OpenDecoder() {
        if (slot_) {
            library_.release(handle_, *slot_);
        }
        close_decoder(library_, handle_);
    }
    OpenDecoder(const OpenDecoder&) = delete;
    OpenDecoder& operator=(const OpenDecoder&) = delete;

    void* handle() const { return handle_; }
    void lent(int slot) { slot_ = slot; }
    std::string error() const {
        std::array<char, 512> said{};
        library_.error(handle_, said.data(), static_cast<int>(said.size()));
        const std::string text = buffer_text(said.data(), said.size());
        return text.empty() ? "the software decoder failed" : text;
    }

private:
    const DecoderLibrary& library_;
    void* handle_;
    std::optional<int> slot_;
};

// Writes the luma plane `plane` (rows `pitch` bytes apart) of a picture of
// `depth` bits into `luma` at 8 bits, as the software decoder's FFmpeg writes
// a keyframe's (write_plane_luma in native/software_frames.cpp): deeper
// samples (16-bit words, the value in the low bits) shifted down.
void write_luma_bytes(const std::uint8_t* plane, std::ptrdiff_t pitch, int width, int height, int depth,
                      unsigned char* luma) {
    const auto row_samples = static_cast<std::size_t>(width);
    for (int row = 0; row < height; ++row) {
        const std::uint8_t* const source = plane + static_cast<std::ptrdiff_t>(row) * pitch;
        unsigned char* const out = luma + static_cast<std::size_t>(row) * row_samples;
        if (depth == 8) {
            std::memcpy(out, source, row_samples);
            continue;
        }
        for (std::size_t at = 0; at < row_samples; ++at) {
            const unsigned value = source[2 * at] | (unsigned{source[2 * at + 1]} << 8);
            out[at] = static_cast<unsigned char>(value >> (depth - 8));
        }
    }
}

// av2_keyframe_luma's work, which may throw what plan_decode, the AV2
// reader and the decoder throw.
KeyframeLuma decode_av2_keyframe(const VideoInfo& info, double start, const std::function<bool()>& stop,
                                 const std::function<unsigned char*(int, int, std::string_view)>& target,
                                 std::string& why) {
    const Rational rate = frame_rate(info);
    const long long picture =
        std::llround(start * static_cast<double>(rate.numerator) / static_cast<double>(rate.denominator));
    const std::optional<av2::TemporalUnit> keyframe = av2_keyframe_at_or_before(info.path, picture);
    if (!keyframe) {
        return KeyframeLuma::none;
    }
    // The coded picture, without its grain, at the video's own size: as the
    // previews fed to the decoder were (run_fed_previews), and in the layout
    // the scorer's planes are lent in (shift 6: 10 bits in the low bits)
    VideoInfo coded = info;
    coded.with_film_grain = false;
    coded.resample_via.reset();
    const DecodePlan plan = plan_decode(coded, std::nullopt, 6, true, std::nullopt, "");
    const DecoderLibrary& library = load_decoder(software_decoder);
    av2::Reader reader(info.path);
    reader.seek(*keyframe);  // the settings it carries put in after its sequence header
    const std::optional<av2::TemporalUnit> unit = reader.next();
    if (!unit) {
        why = "its keyframe could not be read";
        return KeyframeLuma::refused;
    }
    if (stop()) {
        return KeyframeLuma::stopped;
    }
    // Two slots: the picture is queued by finish, on this thread, before any is taken
    const NativeParams params = native_params(plan, ROUNDING_X86, 0, 2, {});
    std::array<char, 1024> said{};
    void* const handle = library.open(&params, said.data(), static_cast<int>(said.size()));
    if (handle == nullptr) {
        why = buffer_text(said.data(), said.size());
        return KeyframeLuma::refused;
    }
    OpenDecoder decoder(library, handle);
    if (library.push(handle, unit->data.data(), static_cast<int>(unit->data.size()), 0) != 0 ||
        library.finish(handle) != 0) {
        why = decoder.error();
        return KeyframeLuma::refused;
    }
    int slot = 0;
    long long pts = 0;
    int code = 0;
    while ((code = library.pop(handle, 100, &slot, &pts)) == nvf_timeout) {
        if (stop()) {
            return KeyframeLuma::stopped;
        }
    }
    if (code != nvf_frame) {
        why = code == nvf_end ? "its keyframe gave no picture to show" : decoder.error();
        return KeyframeLuma::refused;
    }
    decoder.lent(slot);
    std::array<const void*, 3> planes{};
    std::array<long long, 3> pitches{};
    if (library.slot_planes(handle, slot, planes.data(), pitches.data()) != 0) {
        why = decoder.error();
        return KeyframeLuma::refused;
    }
    const auto [width, height] = plan.output_size();
    unsigned char* const luma = target(width, height, plan.bit_depth > 8 ? "yuv420p10le" : "yuv420p");
    if (luma == nullptr) {
        why = "its luma is not taken as it is";
        return KeyframeLuma::refused;
    }
    write_luma_bytes(static_cast<const std::uint8_t*>(planes[0]), static_cast<std::ptrdiff_t>(pitches[0]), width,
                     height, plan.bit_depth, luma);
    return KeyframeLuma::picture;
}

}  // namespace

KeyframeLuma av2_keyframe_luma(const VideoInfo& info, double start, const std::function<bool()>& stop,
                               const std::function<unsigned char*(int, int, std::string_view)>& target,
                               std::string& why) {
    try {
        return decode_av2_keyframe(info, start, stop, target, why);
    } catch (const GpuDecodeUnavailableError& error) {  // a layout, depth or size the decoder does not take
        why = error.what();
    } catch (const GpuDecodeFailedError& error) {
        why = error.what();
    } catch (const av2::Av2StreamError& error) {
        why = std::string("the AV2 video could not be read: ") + error.what();
    }
    return KeyframeLuma::refused;
}

bool decoder_available(std::string_view backend) { return !decoder_unavailable_reason(backend); }

std::optional<std::string> decoder_unavailable_reason(std::string_view backend) {
    try {
        load_decoder(backend);
        return std::nullopt;
    } catch (const GpuDecodeUnavailableError& error) {
        return error.what();
    }
}

bool can_hand_over(const DecodePlan& plan, std::string_view backend) {
    const HandOver hand_over = gpu_decoder(backend).hand_over;
    return hand_over == HandOver::always || (hand_over == HandOver::when_unscaled && !plan.scaled() && plan.widen == 0);
}

bool vvdec_takes(const DecodePlan& plan) {
    const unsigned grain_not_h274 = plan.film_grain_kinds & ~unsigned(film_grain_h274 | film_grain_h274_model_1);
    return plan.codec == "vvc" && can_hand_over(plan, vvdec_decoder) && !(plan.film_grain != 0 && grain_not_h274);
}

bool vvdec_chosen(const DecodePlan& plan, bool wanted) {
    return wanted && vvdec_takes(plan) && decoder_available(vvdec_decoder);
}

VvdecUse vvdec_use(bool test_chosen, bool reference_chosen, bool cpu_metrics_beside) {
    return {test_chosen, reference_chosen, test_chosen && !reference_chosen && !cpu_metrics_beside};
}

bool can_lend_planes(const DecodePlan& plan, std::string_view backend) {
    // native/software_frames.cpp's nvf_slot_planes: the pictures nvf_download copies as they are.
    return backend == software_decoder && !plan.scaled() && plan.widen == 0 && (plan.bit_depth <= 8 || plan.shift != 0);
}

bool hands_over_textures(std::string_view backend) {
    if (backend != amd_decoder) {
        return false;
    }
    try {
        return load_decoder(media_foundation_decoder).slot_texture != nullptr;
    } catch (const GpuDecodeUnavailableError&) {
        return false;
    }
}

std::pair<std::vector<std::string>, std::string> software_codecs() { return decoder_codecs(software_decoder); }

std::pair<std::vector<std::string>, std::string> decoder_codecs(std::string_view backend) {
    const DecoderLibrary* library = nullptr;
    try {
        library = &load_decoder(backend);
    } catch (const GpuDecodeUnavailableError& error) {
        return {{}, error.what()};
    }
    std::vector<std::string> decodes;
    std::string why;
    for (const Codec& codec : codecs) {
        if (!decodes_codec(codec.name, backend)) {
            continue;
        }
        std::array<char, 512> error{};
        if (library->supports(0, codec.number, 8, 64, 64, error.data(), static_cast<int>(error.size())) != 0) {
            decodes.emplace_back(codec.name);
        } else if (why.empty()) {
            why = buffer_text(error.data(), error.size());
        }
    }
    return {decodes, decodes.empty() ? why : std::string()};
}

std::filesystem::path dav1d_library_path() {
#ifdef __APPLE__
    return software_folder() / "libdav1d.dylib";  // scripts/build_dav1d_macos.sh
#else
    return software_folder() / "dav1d.dll";
#endif
}

std::filesystem::path splot_library_path() {
#ifdef __APPLE__
    return software_folder() / "libsplot.dylib";  // scripts/build_splot_macos.sh
#else
    static const bool v3 = platform::cpu_runs_x86_64_v3();
    return software_folder() / (v3 ? "splot.dll" : "splot-x86-64-v2.dll");
#endif
}

std::pair<bool, std::string> decoder_supports(int device, const DecodePlan& plan, std::string_view backend) {
    if (!decodes_codec(plan.codec, backend)) {
        return {false, plan.codec + " is not decoded by the " + std::string(backend) + " decoder"};
    }
    if (plan.software_only && backend != software_decoder && backend != vvdec_decoder) {
        return {false, "only VideoMetricsLab's VVC decoders add the H.274 film grain the video is scored with"};
    }
    if (plan.via_w > 0 && !gpu_decoder(backend).scales_in_two_steps) {
        return {false, "this decoder does not scale in two steps; FFmpeg scales it"};
    }
    const DecoderLibrary* library = nullptr;
    try {
        library = &load_decoder(backend);
    } catch (const GpuDecodeUnavailableError& error) {
        return {false, error.what()};
    }
    if (backend == nvidia_decoder && !chosen_cuda_device()) {
        return {false, "the GPU chosen is not one CUDA lists"};
    }
    // A decoder's yes holds while the process runs, and asking costs: AMD's opens a decoder session and Windows' own
    // an MFT each time, NVIDIA's builds its CUDA context the first time (70-90 ms on an RTX 5090). Each video's pass
    // asks for both of its videos. A no is asked again, as a driver's passing failure may give one.
    using Question = std::tuple<std::string, int, std::string, int, int, int>;
    static std::mutex asked_mutex;
    static std::set<Question> answered_yes;
    const int library_device = decoder_device(backend, device);
    const Question question{std::string(backend), library_device, plan.codec, plan.bit_depth, plan.width, plan.height};
    {
        const std::lock_guard lock(asked_mutex);
        if (answered_yes.contains(question)) {
            return {true, {}};
        }
    }
    std::array<char, 512> error{};
    const int ok = library->supports(library_device, find_codec(plan.codec)->number, plan.bit_depth, plan.width,
                                     plan.height, error.data(), static_cast<int>(error.size()));
    if (ok != 0) {
        const std::lock_guard lock(asked_mutex);
        answered_yes.insert(question);
    }
    return {ok != 0, buffer_text(error.data(), error.size())};
}

int decoder_device(std::string_view backend, int device) {
    if (backend == amd_decoder || backend == media_foundation_decoder) {
        const std::optional<unsigned> adapter = d3d11va_adapter_used();
        return adapter ? static_cast<int>(*adapter) : -1;
    }
    if (backend == nvidia_decoder) {
        return chosen_cuda_device().value_or(-1);  // the GPU chosen, as for libvmaf's CUDA code
    }
    return device;
}

bool nvidia_decodes_10bit_h264() {
    DecodePlan plan;
    plan.codec = "h264";
    plan.bit_depth = 10;
    plan.width = 1920;
    plan.height = 1080;
    return decoder_supports(0, plan, nvidia_decoder).first;
}

std::optional<std::string> scaling_refusal(const DecodePlan& plan, const std::string& ffmpeg) {
    if (!plan.scaled()) {
        return std::nullopt;
    }
    // The filters the decoders would make for each step (luma along and
    // down, then chroma); none where swscale would cascade.
    const int scaler = scaler_number(plan.scaler);
    std::vector<std::pair<int, int>> sizes{{plan.crop_w, plan.crop_h}};
    if (plan.via_w > 0) {
        sizes.emplace_back(plan.via_w, plan.via_h);
    }
    sizes.push_back(plan.output_size());
    for (std::size_t step = 0; step + 1 < sizes.size(); ++step) {
        const auto [w, h] = sizes[step];
        const auto [out_w, out_h] = sizes[step + 1];
        const std::array<std::array<int, 3>, 4> filters{{{w, out_w, 0},
                                                         {h, out_h, 1},
                                                         {(w + 1) / 2, (out_w + 1) / 2, 0},
                                                         {(h + 1) / 2, (out_h + 1) / 2, 1}}};
        for (const auto& [from, to, vertical] : filters) {
            if (plane_filter(from, to, scaler, vertical != 0).taps == 0) {
                return "so large a downscale is left to FFmpeg, which makes it in two steps";
            }
        }
    }
    if (!ffmpeg_column_rounding(ffmpeg, plan.scaler)) {
        return "this FFmpeg's scale filter scales differently from the decoders";
    }
    return std::nullopt;
}

std::optional<std::string> decoder_here(const std::optional<std::string>& hwaccel) {
    if (!hwaccel) {
        return software_decoder_bundled() ? std::optional(std::string(software_decoder)) : std::nullopt;
    }
    const GpuDecoder* decoder = decoder_of_hwaccel(*hwaccel);
    return decoder && !decoder->library.empty() ? std::optional(std::string(decoder->name)) : std::nullopt;
}

std::future<void> warm_apple_decoder(std::string_view decoder) {
    if (decoder != apple_decoder) {
        return {};
    }
    return std::async(std::launch::async, [] { warm_video_toolbox(); });
}

std::future<void> warm_apple_decoder(const HardwareDecoding& decoding) {
    const bool apple =
        decoder_here(decoding.source) == apple_decoder || decoder_here(decoding.distorted) == apple_decoder;
    return warm_apple_decoder(apple ? apple_decoder : std::string_view());
}

std::optional<std::pair<std::string, std::string>> decoders_here(const HardwareDecoding& decoding) {
    std::vector<std::string> decoders;
    for (const std::optional<std::string>& accel : {decoding.source, decoding.distorted}) {
        const std::optional<std::string> decoder = decoder_here(accel);
        if (!decoder) {
            return std::nullopt;
        }
        decoders.push_back(*decoder);
    }
    if (decoders[0] != decoders[1] && decoders[0] != software_decoder && decoders[1] != software_decoder) {
        return std::nullopt;  // two GPU makers' decoders
    }
    return std::pair(decoders[0], decoders[1]);
}

bool downloads_at_once(const std::string& source_decoder, const std::string& test_decoder) {
    return gpu_decoder(source_decoder).streams_share_no_memory && gpu_decoder(test_decoder).streams_share_no_memory;
}

std::vector<unsigned char> h264_parameter_sets(const std::vector<unsigned char>& extradata) {
    if (is_annex_b(extradata)) {
        return extradata;  // a raw or MPEG-TS stream's
    }
    // avcC (ISO 14496-15): version 1, profile, compatibility, level, length
    // size; then a count of SPS (low 5 bits), each a 2-byte length and its
    // bytes; then a count of PPS, each the same.
    if (extradata.size() < 6 || extradata[0] != 1) {
        return {};
    }
    std::vector<unsigned char> sets;
    std::size_t at = 5;
    for (const int count_mask : {0x1F, 0xFF}) {  // the SPS, then the PPS
        if (at >= extradata.size()) {
            return {};
        }
        const int count = extradata[at++] & count_mask;
        for (int i = 0; i < count; ++i) {
            if (at + 2 > extradata.size()) {
                return {};
            }
            const std::size_t size = std::size_t{extradata[at]} << 8 | extradata[at + 1];
            at += 2;
            if (size == 0 || at + size > extradata.size()) {
                return {};
            }
            sets.insert(sets.end(), {0, 0, 0, 1});
            sets.insert(sets.end(), extradata.begin() + static_cast<std::ptrdiff_t>(at),
                        extradata.begin() + static_cast<std::ptrdiff_t>(at + size));
            at += size;
        }
    }
    return sets;
}

std::vector<std::string> packet_reader_command(const std::string& ffmpeg, const std::filesystem::path& video,
                                               std::string_view codec, const std::string& listing_pipe,
                                               const std::vector<std::string>& input_options) {
    const Codec* found = find_codec(codec);
    if (found == nullptr) {
        throw std::invalid_argument(std::string(codec) + " is not decoded here");
    }
    std::vector<std::string> filters;
    if (!found->filters.empty()) {
        filters = {"-bsf:v", std::string(found->filters)};
    }
    const std::string stream = "0:" + std::string(video_stream);
    // -y: the listing's pipe already exists (this process serves it).
    // -copyinkf copies every packet, as a decoder would be given them (the
    // reader checks that the first is a keyframe).
    std::vector<std::string> command{ffmpeg, "-hide_banner", "-nostdin", "-y", "-loglevel", "warning"};
    append(command, input_options);
    command.insert(command.end(), {"-i", input_path(video), "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-f", "data", "pipe:1", "-map", stream, "-c:v", "copy", "-copyinkf"});
    append(command, filters);
    command.insert(command.end(), {"-flush_packets", "1", "-f", "framecrc", listing_pipe});
    return command;
}

// ----------------------------------------------------------------- streams

// An AV2 video's temporal units, read by the app (av2_stream.h): FFmpeg 9
// names no AV2 codec and marks none of its pictures as a keyframe. Each unit
// decodes one picture and is stamped with its number; the decoder gives the
// k-th picture it shows the k-th smallest stamp (av2/display_order.h), so a
// picture's stamp is its place, timed at the video's frame rate (`frame_time`
// a frame's time, as the time base): avmenc's IVF frames and WebM blocks hold
// several units and time only their first. As FFmpeg's -ss with a stream
// copy gives a window: from the last closed-loop keyframe at or before
// `start`, the units stamped from `start` (those before it below 0).
class Av2PacketSource : public PacketSource {
public:
    Av2PacketSource(const std::filesystem::path& video, Rational frame_time, std::optional<double> start)
        : video_(video), time_base_(frame_time), start_(start) {}

    void start() override {
        try {
            reader_.emplace(video_);
        } catch (const av2::Av2StreamError& error) {
            throw GpuDecodeFailedError(std::string("the AV2 video could not be read: ") + error.what());
        }
        if (start_ && *start_ > 0) {
            seek(*start_);
        }
    }

    bool next(std::vector<std::uint8_t>& data, long long& pts, int& flags) override {
        if (closed_ || !reader_) {
            return false;
        }
        std::optional<av2::TemporalUnit> unit = reader_->next();
        if (!unit) {
            return false;
        }
        if (first_ && !unit->kind.closed_key) {
            throw GpuDecodeFailedError("the video does not start with a keyframe");
        }
        first_ = false;
        data = std::move(unit->data);
        pts = unit->number - start_ticks_;
        flags = unit->kind.closed_key ? key_flag : 0;
        return true;
    }

    void close() override { closed_ = true; }

    std::optional<Rational> wait_time_base(const CancelToken&) override { return time_base_; }

private:
    // To the last closed-loop keyframe at or before the start.
    void seek(double seconds) {
        start_ticks_ = std::llround(seconds * static_cast<double>(time_base_.denominator) /
                                    static_cast<double>(time_base_.numerator));
        if (const std::optional<av2::TemporalUnit> keyframe = av2_keyframe_at_or_before(video_, start_ticks_)) {
            reader_->seek(*keyframe);
        }
    }

    std::filesystem::path video_;
    Rational time_base_;  // a frame's time: a picture's stamp is its time
    std::optional<double> start_;
    std::optional<av2::Reader> reader_;
    long long start_ticks_ = 0;
    bool first_ = true;
    std::atomic<bool> closed_{false};
};

// What the decoders' failures say of the video itself (the fail() texts of
// nvdec_frames, vpl_frames, amf_frames and mf_frames). One file such as this
// says nothing against the GPU's decoding of the other videos of the batch.
bool says_the_size_changes(std::string_view said) {
    return said.starts_with("the video's picture size changes") ||
           (said.starts_with("a picture is ") && !said.starts_with("a picture is not ")) ||
           said.starts_with("the decoder's picture (");
}

// "Format" may be no more than the colour tags. FFmpeg, which decodes the video
// then, rebuilds its filters and says at which size if it is the size.
bool says_the_file_is_unsuited(std::string_view said) {
    return said.starts_with("the video is ") || said.starts_with("the video decodes at ") ||
           said.starts_with("the video's format changes") || said.starts_with("this GPU's decoder cannot");
}

struct GpuFrameStream::State {
    std::optional<RangeSeek> seek;
    std::string codec;  // the plan's
    std::optional<Picture> first_in_range;  // skip_after_seek's, for next() to give

    explicit State(std::string_view backend_name)
        : backend(backend_name),
          decoder(backend_name == software_decoder ? "the software decoder" : "the GPU's decoder"),
          checks(decoder) {}

    // The decoder's last error message.
    std::string error_text() const {
        std::array<char, 1024> text{};
        library->error(handle, text.data(), static_cast<int>(text.size()));
        return buffer_text(text.data(), text.size());
    }

    std::string backend;
    std::string decoder;    // for messages
    std::string file_name;  // the video's, for the log
    std::filesystem::path video;
    PictureChecks checks;
    const DecoderLibrary* library = nullptr;
    // AV1's sequence header or FFV1's configuration, which the decoder may
    // read for as long as it runs.
    std::vector<unsigned char> configuration;
    void* handle = nullptr;
    // Whether the pictures are handed over on the GPU (handover()).
    bool handover = false;
    bool lends_planes = false;   // gives_planes()
    bool untimed = false;        // DecodePlan::untimed
    bool software_only = false;  // DecodePlan::software_only
    std::size_t frame_bytes = 0;  // the plan's
    // importable_buffer's, of importable_bytes: freed by close() once the decoder that imported it has closed, and
    // never by this state's destructor, which a feeding thread left running may reach while the decoder still holds it.
    std::uint8_t* importable = nullptr;
    std::unique_ptr<PacketSource> reader;
    bool reader_started = false;  // FFmpeg's, as the stream is made; AV2's own as it starts
    std::atomic<bool> closing{false};

    // Opens the decoder as `params` say with `opening`'s library, or returns
    // nullptr and puts what the library said into `said`.
    void* open(const DecoderLibrary& opening, const NativeParams& params, std::string& said) {
        std::array<char, 1024> error{};
        void* const opened = opening.open(&params, error.data(), static_cast<int>(error.size()));
        said = opened == nullptr ? buffer_text(error.data(), error.size()) : std::string();
        return opened;
    }

    // What ended the feeding thread, when it failed.
    std::mutex feed_mutex;
    std::optional<std::string> feed_error;

    std::thread feeder;
    std::mutex feeder_mutex;
    std::condition_variable feeder_ended_signal;
    bool feeder_ended = false;

    // The feeding thread: gives FFmpeg's packets to the decoder, noting each
    // packet's timestamp for the checks of the pictures. It keeps its own
    // copy of the decoder's handle, which a close that gives up on this
    // thread clears.
    void feed() {
        void* const decoder_handle = handle;
        try {
            std::vector<std::uint8_t> data;
            long long pts = 0;
            int flags = 0;
            // An H.264 stream sought to an I picture with a recovery point (h264_opens_cleanly): the packets
            // after it in decode order stamped before it are its leading pictures, which may refer to pictures
            // before the seek and which the decoders may drop; they come out, if at all, before the range.
            const bool leading_may_drop = seek.has_value() && codec == "h264";
            std::optional<long long> first_pts;
            while (reader->next(data, pts, flags)) {
                if (!(flags & no_picture_flag)) {
                    if (!first_pts) {
                        first_pts = pts;
                    }
                    checks.fed(pts, (flags & discard_flag) != 0, leading_may_drop && pts < *first_pts);
                }
                if (library->push(decoder_handle, data.data(), static_cast<int>(data.size()), pts) != 0) {
                    return;  // a decoder error, or a close: next() reports it
                }
            }
            library->finish(decoder_handle);
        } catch (const std::exception& error) {
            stop_feeding(decoder_handle, error.what());
        } catch (...) {
            stop_feeding(decoder_handle, "feeding the decoder failed");
        }
    }

    // The feeding failed: next() says why, unless the stream is closing.
    void stop_feeding(void* decoder_handle, const std::string& why) {
        if (!closing) {
            const std::lock_guard lock(feed_mutex);
            feed_error = why;
        }
        library->abort(decoder_handle);
    }
};

GpuFrameStream::GpuFrameStream(const VideoInfo& info, const DecodePlan& plan, int device, int pool,
                               std::string_view backend, const std::string& ffmpeg, const std::string& ffprobe,
                               bool handover, std::optional<double> start)
    : state_(std::make_shared<State>(backend)) {
    State& state = *state_;
    state.file_name = platform::path_text(info.path.filename());
    state.video = info.path;
    if (!decodes_codec(plan.codec, backend)) {
        throw GpuDecodeUnavailableError(plan.codec + " is not decoded by the " + std::string(backend) + " decoder");
    }
    if (const std::optional<std::string> refusal = scaling_refusal(plan, ffmpeg)) {
        throw GpuDecodeUnavailableError(*refusal);
    }
    // Known by now for a scaled plan (scaling_refusal); unused for the rest.
    const Rounding rounding =
        plan.scaled() ? ffmpeg_column_rounding(ffmpeg, plan.scaler).value_or(ROUNDING_X86) : ROUNDING_X86;
    // The GPUs' scalers (NVIDIA's, the D3D11 shader) round as FFmpeg's x86
    // builds and its C code do, not as its arm64 ones: only the CPU's does.
    if (rounding == ROUNDING_ARM64 && backend != software_decoder && backend != apple_decoder) {
        throw GpuDecodeUnavailableError("the " + std::string(backend) +
                                        " decoder's scaler does not round as this FFmpeg (an arm64 build) does");
    }
    state.library = &load_decoder(backend);
    // Windows' decoder below is tried for the AMD backend: both take the same adapter.
    device = decoder_device(backend, device);
    if (backend == nvidia_decoder && device < 0) {
        throw GpuDecodeUnavailableError("the GPU chosen is not one CUDA lists");
    }
    state.lends_planes = can_lend_planes(plan, backend);
    state.frame_bytes = plan.frame_bytes();
    state.untimed = plan.untimed;
    state.software_only = plan.software_only;
    std::vector<std::string> reader_options = plan.untimed ? info.input_options() : std::vector<std::string>();
    state.seek = plan.seek;
    state.codec = plan.codec;
    if (plan.seek) {
        reader_options.insert(reader_options.end(), {"-copyts", "-ss", format_fixed(plan.seek->start, 9)});
    }
    if (start) {
        // As the stills' -ss (frame_extract.cpp): FFmpeg reads it to the microsecond.
        reader_options.insert(reader_options.end(), {"-ss", format_fixed(*start, 9)});
    }
    if (plan.codec == "av2") {
        const Rational rate = frame_rate(info);
        state.reader = std::make_unique<Av2PacketSource>(info.path, Rational{rate.denominator, rate.numerator}, start);
    } else {
        auto reader = std::make_unique<PacketReader>(ffmpeg, info.path, plan.codec, reader_options, plan.untimed);
        reader->decode_with_stream_parameter_sets(ffprobe);
        // FFmpeg started now, its first packets (~50-100 ms) read while the decoder opens and the caller sets up
        // its scorer; nothing it reads depends on either. A stream that then fails to open ends it (~PacketReader).
        reader->start();
        state.reader = std::move(reader);
        state.reader_started = true;
    }
    state.configuration = configuration(ffprobe, info.path, plan.codec);
    // vvdec-vulkan's decoder only hands over: on the GPU, or into host memory it imported
    state.handover = backend == nvidia_decoder || backend == vvdec_decoder || (handover && can_hand_over(plan, backend));
    std::string said;
    if (state.handover && backend == amd_decoder) {
        // Windows' own decoder first (native/mf_frames.cpp): the same decoder
        // hardware as AMF's, faster and with less CPU. Where it cannot be used
        // (not bundled, or no decoder for the codec on the GPU; HEVC's and
        // AV1's come with Windows' video extensions), AMF's is.
        try {
            const DecoderLibrary& windows = load_decoder(media_foundation_decoder);
            state.handle = state.open(windows, native_params(plan, rounding, device, pool, state.configuration, true), said);
            if (state.handle != nullptr) {
                state.library = &windows;
            } else {
                logger.info(state.file_name + ": decoded by AMF, not Windows' decoder (" + said + ")");
            }
        } catch (const GpuDecodeUnavailableError& error) {
            logger.info(state.file_name + ": decoded by AMF (" + error.what() + ")");
        }
    }
    if (state.handover && backend == amd_decoder && state.handle == nullptr && plan.codec == "av1") {
        // AMF's AV1 decoder, handing over, answers some packets (temporal
        // units with hidden frames) with AMF_REPEAT, having taken part of
        // them: neither going on nor submitting them again gives the right
        // pictures (a Radeon 8060S: pictures missing, or VMAF 8-30 where it
        // is 98). Into system memory it decodes them right.
        logger.info(state.file_name + ": AMF decodes AV1 into system memory, not handing its pictures over");
        state.handover = false;
    }
    if (state.handover && backend != nvidia_decoder && state.handle == nullptr) {
        state.handle = state.open(*state.library, native_params(plan, rounding, device, pool, state.configuration, true), said);
        if (state.handle == nullptr && backend == vvdec_decoder) {
            // It has no system-memory route: its own reason, not a second open's refusal
            throw GpuDecodeUnavailableError(said.empty() ? state.decoder + " could not start" : said);
        }
        if (state.handle == nullptr) {
            logger.info(state.file_name + ": the GPU's pictures go through system memory (" + said + ")");
            state.handover = false;
        }
    }
    if (state.handle == nullptr) {
        state.handle = state.open(*state.library, native_params(plan, rounding, device, pool, state.configuration), said);
    }
    if (state.handle == nullptr) {
        throw GpuDecodeUnavailableError(said.empty() ? state.decoder + " could not start" : said);
    }
}

GpuFrameStream::~GpuFrameStream() {
    try {
        close();
    } catch (...) {
        // Closing gives up on what does not stop; nothing is left to report.
    }
}

void GpuFrameStream::start() {
    if (!state_->reader_started) {
        state_->reader->start();  // AV2's, read in this process: nothing to hide by starting it early
        state_->reader_started = true;
    }
    state_->feeder = std::thread([state = state_] {
        state->feed();
        const std::lock_guard lock(state->feeder_mutex);
        state->feeder_ended = true;
        state->feeder_ended_signal.notify_all();
    });
}

void GpuFrameStream::throw_final_if_software_only(const GpuDecodeFailedError& error) const {
    if (state_->software_only && state_->backend != vvdec_decoder) {
        // The only decoder for its pictures: decoding them again by another
        // route would fail the same way. (VVdeC on the CPU is another for
        // vvdec-vulkan's.)
        throw FilmGrainRefusal(std::string("VideoMetricsLab could not decode its pictures: ") + error.what(), true);
    }
}

std::optional<GpuFrameStream::Picture> GpuFrameStream::next(const CancelToken& cancel) {
    try {
        return next_picture(cancel);
    } catch (const GpuDecodeFailedError& error) {
        throw_final_if_software_only(error);
        throw;
    }
}

std::optional<GpuFrameStream::Picture> GpuFrameStream::next_picture(const CancelToken& cancel) {
    State& state = *state_;
    if (state.first_in_range) {
        // skip_after_seek had to take it to know it was there
        return std::exchange(state.first_in_range, std::nullopt);
    }
    while (true) {
        cancel.throw_if_cancelled();
        int slot = 0;
        long long pts = 0;
        int code = 0;
        while ((code = state.library->pop(state.handle, 100, &slot, &pts)) == nvf_frame) {
            if (state.untimed) {
                // Each picture comes back with its own packet's time, given
                // in decode order; shown in display order, it is the next due.
                pts = state.checks.earliest_waiting().value_or(pts);
            }
            bool discarded = false;
            try {
                discarded = state.checks.take(pts);
            } catch (const GpuDecodeFailedError& error) {
                release(slot);
                // Repeated timestamps are the file's: the GPU's decoding stays trusted.
                throw GpuDecodeFailedError(error.what(), state.backend,
                                           state.backend != software_decoder && !says_timestamps_repeat(error.what()));
            }
            if (!discarded) {
                return Picture{slot, pts};
            }
            release(slot);
        }
        if (code == nvf_timeout) {
            continue;
        }
        if (code == nvf_end) {
            try {
                state.checks.check_end();
            } catch (const GpuDecodeFailedError& error) {
                throw GpuDecodeFailedError(error.what(), state.backend,
                                           state.backend != software_decoder && !says_timestamps_repeat(error.what()));
            }
            return std::nullopt;
        }
        {
            const std::lock_guard lock(state.feed_mutex);
            if (state.feed_error) {
                throw GpuDecodeFailedError(*state.feed_error, state.backend);
            }
        }
        if (code == nvf_aborted) {
            throw GpuDecodeFailedError("decoding was stopped", state.backend);
        }
        const std::string said = state.error_text();
        if (state.backend != vvdec_decoder && says_the_size_changes(said)) {
            throw VideoSizeChanged(said, state.video);  // software decoding scales it (size_changes.h)
        }
        throw GpuDecodeFailedError(said.empty() ? state.decoder + " failed" : said, state.backend,
                                   state.backend != software_decoder && !says_the_file_is_unsuited(said));
    }
}

void GpuFrameStream::release(int slot) {
    if (state_->handle != nullptr) {
        state_->library->release(state_->handle, slot);
    }
}

long long GpuFrameStream::seeked_over() const {
    return state_->seek ? state_->seek->landed : 0;
}

bool GpuFrameStream::skip_after_seek(long long count, const CancelToken& cancel,
                                     const std::function<void(long long)>& on_skipped) {
    const RangeSeek& seek = *state_->seek;
    const long long saved = seeked_over();
    auto reported = std::chrono::steady_clock::now();
    long long previous = -1;
    while (true) {
        std::optional<Picture> picture;
        try {
            picture = next_picture(cancel);  // not next(): a failure here is the seek's (SeekRefused), not final
        } catch (const GpuDecodeFailedError& error) {
            // A decoder that refuses the file itself (an interlaced video, its chroma or bit depth) would refuse
            // it from its start too: that is no fault of the seek, which stays on for the run, and the pass goes
            // to FFmpeg as it would have unsought. Taken for the seek's, it turned seeking off for the run, the
            // pass was made again from the start by the same decoders, which refused again, and FFmpeg then
            // decoded the video from its start to the range (an interlaced H.264 Blu-ray: 408 s for 240 frames at
            // frame 60,000).
            if (says_the_file_is_unsuited(error.what())) {
                throw_final_if_software_only(error);
                throw;
            }
            throw SeekRefused(error.what());
        }
        if (!picture) {
            return false;
        }
        const long long number = picture_number_at(picture->pts, seek.first_pts, seek.time_base, seek.frame_rate);
        if (number < 0 || number > count || (previous >= 0 && number != previous + 1)) {
            release(picture->slot);
            throw SeekRefused("a picture with timestamp " + std::to_string(picture->pts) +
                              " is not the one its number should be after picture " + std::to_string(previous));
        }
        if (number == count) {
            state_->first_in_range = picture;
            return true;
        }
        release(picture->slot);
        previous = number;
        const auto now = std::chrono::steady_clock::now();
        if (on_skipped && now - reported >= std::chrono::milliseconds(250)) {
            reported = now;
            on_skipped(number + 1 - saved);  // numbered from the picture the seek landed on
        }
    }
}

bool GpuFrameStream::skip(long long count, const CancelToken& cancel,
                          const std::function<void(long long)>& on_skipped) {
    if (state_->seek) {
        return skip_after_seek(count, cancel, on_skipped);
    }
    auto reported = std::chrono::steady_clock::now();
    for (long long done = 0; done < count; ++done) {
        const std::optional<Picture> picture = next(cancel);
        if (!picture) {
            return false;
        }
        release(picture->slot);
        const auto now = std::chrono::steady_clock::now();
        if (on_skipped && now - reported >= std::chrono::milliseconds(250)) {
            reported = now;
            on_skipped(done + 1);
        }
    }
    return true;
}

Rational GpuFrameStream::time_base(const CancelToken& cancel) {
    const std::optional<Rational> found = state_->reader->wait_time_base(cancel);
    if (!found) {
        throw GpuDecodeFailedError("FFmpeg did not report the stream's time base");
    }
    return *found;
}

void GpuFrameStream::download(int slot, void* host) {
    State& state = *state_;
    if (state.library->download(state.handle, slot, host) != 0) {
        const std::string said = state.error_text();
        const GpuDecodeFailedError error(said.empty() ? state.decoder + " failed" : said, state.backend,
                                         state.backend != software_decoder);
        throw_final_if_software_only(error);
        throw error;
    }
}

std::uint8_t* GpuFrameStream::importable_buffer() {
    State& state = *state_;
    if (state.backend != vvdec_decoder) {
        throw std::logic_error("only vvdec-vulkan's decoder imports a buffer of its own");
    }
    if (state.importable == nullptr) {
        const std::size_t bytes =
            (state.frame_bytes + host_import_alignment - 1) / host_import_alignment * host_import_alignment;
        auto* const buffer =
            static_cast<std::uint8_t*>(::operator new(bytes, std::align_val_t{host_import_alignment}));
        if (!pin(buffer, bytes)) {
            ::operator delete(buffer, std::align_val_t{host_import_alignment});  // nothing was imported
            throw GpuDecodeUnavailableError("vvdec-vulkan's GPU cannot import host memory to copy its pictures into",
                                            std::string(vvdec_decoder));
        }
        state.importable = buffer;
    }
    return state.importable;
}

bool GpuFrameStream::gives_planes() const { return state_->lends_planes; }

FramePlanes GpuFrameStream::slot_planes(int slot) {
    State& state = *state_;
    if (!state.lends_planes) {
        throw std::logic_error("the planes of a picture that is downloaded");
    }
    std::array<const void*, 3> planes{};
    std::array<long long, 3> pitches{};
    if (state.library->slot_planes(state.handle, slot, planes.data(), pitches.data()) != 0) {
        const std::string said = state.error_text();
        const GpuDecodeFailedError error(said.empty() ? state.decoder + " failed" : said, state.backend,
                                         state.backend != software_decoder);
        throw_final_if_software_only(error);
        throw error;
    }
    FramePlanes frame;
    for (std::size_t plane = 0; plane < frame.size(); ++plane) {
        frame[plane] =
            Plane{static_cast<const std::uint8_t*>(planes[plane]), static_cast<std::ptrdiff_t>(pitches[plane])};
    }
    return frame;
}

void GpuFrameStream::copy_luma(int slot, std::uint64_t address, std::int64_t pitch) {
    State& state = *state_;
    if (state.library->copy_luma(state.handle, slot, address, pitch) != 0) {
        const std::string said = state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.backend != software_decoder);
    }
}

bool GpuFrameStream::copies_planes() const { return state_->handover && state_->library->copy_planes != nullptr; }

void GpuFrameStream::copy_planes(int slot, const std::array<std::uint64_t, 3>& addresses,
                                 const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<unsigned long long, 3> places{addresses[0], addresses[1], addresses[2]};
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    if (state.library->copy_planes == nullptr ||
        state.library->copy_planes(state.handle, slot, places.data(), rows.data()) != 0) {
        const std::string said = state.library->copy_planes == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_planes != nullptr && state.backend != software_decoder);
    }
}

void* GpuFrameStream::timeline() {
    State& state = *state_;
    if (!state.handover || state.library->timeline == nullptr || state.handle == nullptr) {
        return nullptr;
    }
    void* handle = nullptr;
    if (state.library->timeline(state.handle, &handle) != 0) {
        return nullptr;
    }
    return handle;
}

std::uint64_t GpuFrameStream::copy_luma_async(int slot, std::uint64_t address, std::int64_t pitch) {
    State& state = *state_;
    unsigned long long value = 0;
    if (state.library->copy_luma_async == nullptr ||
        state.library->copy_luma_async(state.handle, slot, address, pitch, &value) != 0) {
        const std::string said = state.library->copy_luma_async == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_luma_async != nullptr && state.backend != software_decoder);
    }
    return value;
}

std::uint64_t GpuFrameStream::copy_planes_async(int slot, const std::array<std::uint64_t, 3>& addresses,
                                                const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<unsigned long long, 3> places{addresses[0], addresses[1], addresses[2]};
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    unsigned long long value = 0;
    if (state.library->copy_planes_async == nullptr ||
        state.library->copy_planes_async(state.handle, slot, places.data(), rows.data(), &value) != 0) {
        const std::string said = state.library->copy_planes_async == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->copy_planes_async != nullptr && state.backend != software_decoder);
    }
    return value;
}

bool GpuFrameStream::gives_textures() const { return state_->handover && state_->library->slot_texture != nullptr; }

GpuFrameStream::Texture GpuFrameStream::slot_texture(int slot) {
    State& state = *state_;
    Texture texture;
    if (state.library->slot_texture == nullptr ||
        state.library->slot_texture(state.handle, slot, &texture.handle, &texture.width, &texture.height, &texture.x,
                                    &texture.y) != 0) {
        const std::string said = state.library->slot_texture == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the decoder's picture is not a texture" : said, state.backend,
                                   state.library->slot_texture != nullptr && state.backend != software_decoder);
    }
    return texture;
}

std::optional<std::pair<std::uint64_t, void*>> GpuFrameStream::import_memory(void* handle, std::uint64_t size,
                                                                             const SharedDevice* exporter) {
    State& state = *state_;
    if (!state.handover || state.handle == nullptr) {
        return std::nullopt;
    }
    unsigned long long address = 0;
    void* memory = nullptr;
    int result = -1;
    if (state.library->import_memory != nullptr) {  // NVIDIA's
        result = state.library->import_memory(state.handle, handle, size, 1, &address, &memory);
    } else if (state.library->import_vulkan != nullptr && exporter != nullptr) {  // AMD's
        result = state.library->import_vulkan(state.handle, handle, size, exporter->memory_type,
                                              exporter->device_uuid.data(), exporter->driver_uuid.data(), &address,
                                              &memory);
    }
    if (result != 0) {
        return std::nullopt;
    }
    return std::pair(static_cast<std::uint64_t>(address), memory);
}

void GpuFrameStream::unimport(void* memory) {
    if (state_->handle != nullptr && state_->library->unimport != nullptr) {
        state_->library->unimport(state_->handle, memory);
    }
}

const std::string& GpuFrameStream::backend() const { return state_->backend; }

bool GpuFrameStream::handover() const { return state_->handover; }

bool GpuFrameStream::shares_gpu_memory_with(const GpuFrameStream& other) const {
    return handover() && other.handover() && state_->library == other.state_->library &&
           state_->backend != vvdec_decoder;
}

bool GpuFrameStream::pin(void* host, std::uint64_t size) {
    State& state = *state_;
    return state.handover && state.library->pin != nullptr && state.handle != nullptr &&
           state.library->pin(state.handle, host, size) == 0;
}

void GpuFrameStream::unpin(void* host) {
    if (state_->handle != nullptr && state_->library->unpin != nullptr) {
        state_->library->unpin(state_->handle, host);
    }
}

void GpuFrameStream::download_planes(int slot, const std::array<void*, 3>& planes,
                                     const std::array<std::int64_t, 3>& pitches) {
    State& state = *state_;
    const std::array<long long, 3> rows{pitches[0], pitches[1], pitches[2]};
    if (state.library->download_planes == nullptr ||
        state.library->download_planes(state.handle, slot, planes.data(), rows.data()) != 0) {
        const std::string said = state.library->download_planes == nullptr ? std::string() : state.error_text();
        throw GpuDecodeFailedError(said.empty() ? "the GPU's decoder failed" : said, state.backend,
                                   state.library->download_planes != nullptr && state.backend != software_decoder);
    }
}

void GpuFrameStream::close() {
    State& state = *state_;
    if (state.handle == nullptr) {
        return;
    }
    state.closing = true;
    if (state.library->scale_note != nullptr) {
        std::array<char, 1024> note{};
        state.library->scale_note(state.handle, note.data(), static_cast<int>(note.size()));
        if (const std::string text = buffer_text(note.data(), note.size()); !text.empty()) {
            logger.warning(state.file_name + ": scaled on the CPU, not the GPU: " + text);
        }
    }
    state.library->abort(state.handle);
    state.reader->close();
    bool feeder_stopped = true;
    if (state.feeder.joinable()) {
        std::unique_lock lock(state.feeder_mutex);
        feeder_stopped = state.feeder_ended_signal.wait_for(lock, feeder_timeout, [&] { return state.feeder_ended; });
        lock.unlock();
        if (feeder_stopped) {
            state.feeder.join();
        } else {
            // It holds the state, which lives on with it, and the library it
            // feeds stays loaded for it, even as the program ends.
            keep_decoder_loaded(*state.library);
            state.feeder.detach();
        }
    }
    if (!feeder_stopped) {
        // Never seen: leaking the decoder is safer than freeing it under the
        // running thread.
        logger.error("The " + state.backend + " decoder's feeding thread did not stop; its decoder is left open");
    } else if (!close_decoder(*state.library, state.handle)) {
        logger.error(state.file_name + ": the " + state.backend + " decoder did not close in " +
                     std::to_string(close_timeout.count()) + " s; it is left open");
    } else if (state.importable != nullptr) {
        // The decoder released its import as it closed (a decoder left open keeps the buffer)
        ::operator delete(state.importable, std::align_val_t{host_import_alignment});
        state.importable = nullptr;
    }
    state.handle = nullptr;
}

GpuFrameStream open_pass_stream(const VideoInfo& info, const DecodePlan& plan, int pool, const std::string& backend,
                                bool vvdec, int vvdec_device, const std::string& ffmpeg, const std::string& ffprobe,
                                bool handover) {
    if (!vvdec) {
        return GpuFrameStream(info, plan, 0, pool, backend, ffmpeg, ffprobe, handover);
    }
    try {
        return GpuFrameStream(info, plan, vvdec_device, pool, vvdec_decoder, ffmpeg, ffprobe, handover);
    } catch (const GpuDecodeUnavailableError& error) {
        throw GpuDecodeUnavailableError(error.what(), std::string(vvdec_decoder));
    }
}

}  // namespace vml
