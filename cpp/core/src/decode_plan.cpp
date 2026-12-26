// In-app decode planning (decode_plan.h), native parameter packing, and
// swscale bit-exactness verification against the built-in scaler.

#include "vml/decode_plan.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "decode_plan_parts.h"
#include "vml/decode_errors.h"
#include "vml/ffmpeg_log.h"
#include "vml/film_grain_scoring.h"
#include "vml/pair_scorer.h"
#include "vml/platform/process.h"
#include "vml/python_text.h"

namespace vml {

using namespace frames_parts;

std::optional<std::pair<int, ChromaLayout>> decoded_format(std::string_view pix_fmt) {
    static const std::map<std::string_view, std::pair<int, ChromaLayout>> formats{
        {"yuv420p", {8, ChromaLayout::yuv420}},      {"yuvj420p", {8, ChromaLayout::yuv420}},
        {"yuv420p10le", {10, ChromaLayout::yuv420}}, {"yuv420p10be", {10, ChromaLayout::yuv420}},
        {"yuv422p", {8, ChromaLayout::yuv422}},      {"yuvj422p", {8, ChromaLayout::yuv422}},
        {"yuv422p10le", {10, ChromaLayout::yuv422}}, {"yuv444p", {8, ChromaLayout::yuv444}},
        {"yuvj444p", {8, ChromaLayout::yuv444}},     {"yuv444p10le", {10, ChromaLayout::yuv444}}};
    const auto found = formats.find(pix_fmt);
    return found == formats.end() ? std::nullopt : std::optional(found->second);
}

// The chroma layout of 12-bit video that is decoded here, or std::nullopt.
static std::optional<std::pair<int, ChromaLayout>> decoded_12_bit_format(const VideoInfo& info, std::string_view codec,
                                                                         std::string_view pix_fmt) {
    if (codec == "prores") {
        const bool layout = pix_fmt == "yuv444p12le" || pix_fmt == "yuva444p12le";
        const bool profile = info.profile == "4444" || info.profile == "XQ";
        return layout && profile && !info.marked_interlaced() ? std::optional(std::pair{12, ChromaLayout::yuv444})
                                                              : std::nullopt;
    }
    if (codec != "dnxhd" && codec != "hevc") {
        return std::nullopt;
    }
    static const std::map<std::string_view, ChromaLayout> layouts{{"yuv420p12le", ChromaLayout::yuv420},
                                                                  {"yuv422p12le", ChromaLayout::yuv422},
                                                                  {"yuv444p12le", ChromaLayout::yuv444}};
    const auto found = layouts.find(pix_fmt);
    return found == layouts.end() ? std::nullopt : std::optional(std::pair{12, found->second});
}

namespace {

// Chroma plane dimensions for a given luma width/height and chroma layout.
int chroma_rows_of(int rows, ChromaLayout chroma) { return chroma == ChromaLayout::yuv420 ? (rows + 1) / 2 : rows; }
int chroma_columns_of(int columns, ChromaLayout chroma) {
    return chroma == ChromaLayout::yuv444 ? columns : (columns + 1) / 2;
}

// Scaler used when converting chroma layout (e.g. 4:2:2/4:4:4 -> 4:2:0).
constexpr std::string_view format_scaler = "bicubic";

// Maps scaler algorithm name to native/scale/scale_filter.h's SCALER_* enum.
int scaler_number(std::string_view algorithm) {
    if (algorithm == "bilinear") {
        return SCALER_BILINEAR;
    }
    if (algorithm == "lanczos") {
        return SCALER_LANCZOS;
    }
    if (algorithm == "spline") {
        return SCALER_SPLINE;
    }
    return SCALER_BICUBIC;
}

// Synthetic 4:2:0 test image and target sizes (even dimensions) exercising
// 4-, 8-, and 12-tap bicubic row filters (matching FFmpeg arm64 filter dispatch).
constexpr int check_width = 96, check_height = 64;
constexpr std::array<std::pair<int, int>, 3> check_sizes{{{150, 100}, {52, 34}, {40, 26}}};
constexpr int stack_width = check_sizes[0].first;
constexpr int stack_height = check_height + check_sizes[0].second + check_sizes[1].second + check_sizes[2].second;

// Generates a synthetic left-sited 4:2:0 frame and vertically stacks FFmpeg's
// scaled outputs for `check_sizes`. Tagged left-sited to verify that FFmpeg
// scales chroma centered (ignoring siting) just like our built-in scaler.
std::optional<std::string> check_picture(const std::string& ffmpeg, const std::string& algorithm, int depth,
                                         std::string& why, const CancelToken& cancel) {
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
    // Read raw stdout bytes on a separate thread to avoid pipe deadlock.
    platform::ChildProcess child = platform::ChildProcess::start(
        {ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-filter_complex", graph, "-map", "[out]", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", format, "pipe:1"});
    const CancelToken::Attached attached = cancel.attach(child);
    std::string made;
    std::thread reader([&child, &made] { made = platform::read_to_end(child); });
    if (!child.wait_for(std::chrono::seconds(30))) {
        child.terminate();
    }
    const int exit_code = child.wait();
    reader.join();
    cancel.throw_if_cancelled();
    const std::size_t luma = static_cast<std::size_t>(stack_width) * stack_height * bytes_per_sample(depth);
    if (exit_code != 0 || made.size() != luma * 3 / 2) {
        why = "FFmpeg did not make the check's picture (" + std::to_string(made.size()) + " bytes, exit code " +
              platform::exit_code_text(exit_code) + "): " + repeatable_ffmpeg_text(child.standard_error());
        return std::nullopt;
    }
    return made;
}

// Compares our built-in scaler (with `rounding`) byte-for-byte against FFmpeg's
// stacked output in `made`. Sets `why` on the first mismatch.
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

// Cache of detected swscale rounding modes keyed by (ffmpeg path, algorithm).
struct KnownRoundings {
    std::mutex mutex;
    std::map<std::pair<std::string, std::string>, std::optional<Rounding>> found;
};
KnownRoundings& known_roundings() {
    static KnownRoundings known;
    return known;
}

}  // namespace

namespace frames_parts {

const Codec* find_codec(std::string_view name) {
    const auto found =
        std::find_if(std::begin(codecs), std::end(codecs), [&](const Codec& codec) { return codec.name == name; });
    return found == std::end(codecs) ? nullptr : found;
}

// Detects which swscale rounding mode (x86, C, or arm64) matches `ffmpeg`'s
// scale filter at 8 and 10 bits for `algorithm`, cached per (ffmpeg, algorithm).
// Returns nullopt if FFmpeg scales differently (forcing fallback to FFmpeg scaling).
std::optional<Rounding> ffmpeg_column_rounding(const std::string& ffmpeg, const std::string& algorithm,
                                               const CancelToken& cancel) {
    auto& [mutex, found] = known_roundings();
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::pair(ffmpeg, algorithm);
    if (const auto known = found.find(key); known != found.end()) {
        return known->second;
    }
    std::string why;
    std::optional<Rounding> rounding;
    try {
        if (const std::optional<std::string> eight = check_picture(ffmpeg, algorithm, 8, why, cancel)) {
            std::string why_not_c;
            if (scaled_as_decoders(*eight, algorithm, 8, ROUNDING_X86, why)) {
                rounding = ROUNDING_X86;
            } else if (scaled_as_decoders(*eight, algorithm, 8, ROUNDING_C, why_not_c)) {
                rounding = ROUNDING_C;  // or arm64 (identical at 8-bit; disambiguated at 10-bit)
            }
        }
        if (rounding) {
            const std::optional<std::string> ten = check_picture(ffmpeg, algorithm, 10, why, cancel);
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

void note_column_rounding(const std::string& ffmpeg, const std::string& algorithm, Rounding rounding) {
    auto& [mutex, found] = known_roundings();
    const std::lock_guard<std::mutex> lock(mutex);
    found.emplace(std::pair(ffmpeg, algorithm), rounding);
}

// Packs a DecodePlan into NativeParams for the decoder DLLs (`handover` asks
// AMD's decoder to keep frames on GPU; NVIDIA always does).
NativeParams native_params(const DecodePlan& plan, Rounding rounding, int device, int pool,
                           const std::vector<unsigned char>& extradata, bool handover) {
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
                        0,  // cpu_scaling: used only by Intel/AMD unit tests
                        handover ? 1 : 0,
                        plan.film_grain,
                        static_cast<int>(plan.film_grain_kinds),
                        plan.via_w,
                        plan.via_h,
                        rounding};
}

Rounding plan_rounding(const DecodePlan& plan, const std::string& ffmpeg) {
    if (!plan.scaled() && !plan.makes_chroma()) {
        return ROUNDING_X86;  // No custom filter runs on these paths.
    }
    const std::string scaler = plan.scaled() ? plan.scaler : std::string(format_scaler);
    return ffmpeg_column_rounding(ffmpeg, scaler).value_or(ROUNDING_X86);
}

unsigned prores_tag(std::string_view profile) {
    constexpr std::array<std::pair<std::string_view, std::string_view>, 4> tags{
        {{"Proxy", "apco"}, {"LT", "apcs"}, {"Standard", "apcn"}, {"HQ", "apch"}}};
    const auto found = std::find_if(tags.begin(), tags.end(), [&](const auto& tag) { return tag.first == profile; });
    unsigned value = 0;
    if (found != tags.end()) {
        for (int letter = 3; letter >= 0; --letter) {
            value = value << 8 | static_cast<unsigned char>(found->second[static_cast<std::size_t>(letter)]);
        }
    }
    return value;
}

int native_chroma(ChromaLayout chroma) {
    return static_cast<int>(chroma == ChromaLayout::yuv444   ? CHROMA_444
                            : chroma == ChromaLayout::yuv422 ? CHROMA_422
                                                             : CHROMA_420);
}

std::optional<StreamFormat> stream_format(const DecodePlan& plan) {
    if (plan.chroma == ChromaLayout::yuv420) {
        return std::nullopt;
    }
    unsigned tag = prores_tag(plan.profile);
    if (plan.codec == "prores" && plan.bit_depth == 12) {
        // Little-endian MOV FourCC (ap4h or ap4x) for libavcodec.
        tag = plan.profile == "XQ" ? 0x78347061U : 0x68347061U;
    }
    return StreamFormat{native_chroma(plan.chroma), native_chroma(plan.out_chroma), tag};
}

}  // namespace frames_parts

std::size_t DecodePlan::frame_bytes() const {
    const auto [columns, rows] = output_size();
    const auto sample = static_cast<std::size_t>(bytes_per_sample());
    const auto w = static_cast<std::size_t>(columns), h = static_cast<std::size_t>(rows);
    const std::size_t luma = w * h * sample;
    if (luma_only) {
        return luma;
    }
    return luma + 2 * static_cast<std::size_t>(chroma_columns_of(columns, out_chroma)) *
                      static_cast<std::size_t>(chroma_rows_of(rows, out_chroma)) * sample;
}

DecodePlan plan_decode(const VideoInfo& info, const std::optional<CropBox>& crop, int shift, bool luma_only,
                       const std::optional<std::pair<int, int>>& size, const std::string& algorithm,
                       bool keep_chroma) {
    const std::string codec = ascii_lower(info.codec_name);
    if (find_codec(codec) == nullptr) {
        throw GpuDecodeUnavailableError((info.codec_name.empty() ? "this codec" : info.codec_name) +
                                        " is decoded by FFmpeg");
    }
    if (codec == "dnxhd" && info.marked_interlaced()) {
        throw GpuDecodeUnavailableError("interlaced DNxHD is decoded by FFmpeg");
    }
    if (info.vvc_palette) {
        throw GpuDecodeUnavailableError("VVC with the palette mode is decoded by FFmpeg");
    }
    const FilmGrainScoring grain = effective_film_grain(info);
    const bool software_only = only_the_app_adds(grain);
    if (info.is_raw_stream() && !decoded_by_the_app(info)) {
        // H.264 and MPEG-2 parsers combine complementary fields into
        // picture packets. Other field-coded streams still need FFmpeg.
        const bool fields = info.marked_interlaced() && codec != "h264" && codec != "mpeg2video";
        if (!info.timed_raw || !(info.fps > 0) || fields ||
            (codec != "h264" && codec != "hevc" && codec != "av1" && codec != "mpeg2video")) {
            throw GpuDecodeUnavailableError("a raw stream is decoded by FFmpeg");
        }
    }
    const std::string pixel = ascii_lower(info.pix_fmt);
    auto format = decoded_format(pixel);
    // Only a 12-bit comparison requests shift 4. Other callers (previews and alignment) stay on FFmpeg.
    if (shift == 4 && !format) {
        format = decoded_12_bit_format(info, codec, pixel);
    }
    if (!format) {
        throw GpuDecodeUnavailableError((info.pix_fmt.empty() ? "this pixel format" : info.pix_fmt) +
                                        " is decoded by FFmpeg");
    }
    if (ascii_lower(info.color_space) == "gbr") {
        // RGB stored in 4:4:4 planes (AV2 probe reports yuv444p; FFmpeg reports gbrp).
        throw GpuDecodeUnavailableError("RGB video is decoded by FFmpeg");
    }
    if (info.width <= 0 || info.height <= 0) {
        throw GpuDecodeUnavailableError("the video's size is unknown");
    }
    if (info.width % 2 != 0 || info.height % 2 != 0) {
        // Odd dimensions are rejected up front so GPU decoders don't fail mid-pass.
        throw GpuDecodeUnavailableError("an odd-sized video is decoded by FFmpeg");
    }
    DecodePlan plan;
    plan.codec = codec;
    plan.profile = info.profile;
    std::tie(plan.bit_depth, plan.chroma) = *format;
    if (keep_chroma) {
        plan.out_chroma = plan.chroma;
    }
    plan.width = info.width;
    plan.height = info.height;
    if (!crop || crop->is_noop(info.width, info.height)) {
        plan.crop_w = info.width;
        plan.crop_h = info.height;
    } else {
        // FFmpeg's crop filter snaps 4:2:0 edges to even samples; 4:2:2/4:4:4
        // honor odd coordinates, which the built-in decoders don't support.
        const int cut_as_asked = (plan.chroma != ChromaLayout::yuv420 ? crop->y | crop->h : 0) |
                                 (plan.chroma == ChromaLayout::yuv444 ? crop->x | crop->w : 0);
        if ((cut_as_asked & 1) != 0) {
            throw GpuDecodeUnavailableError("an odd crop of 4:2:2 or 4:4:4 video is cut by FFmpeg");
        }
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
        // Built-in decoders snap crops to even pixels; FFmpeg scales back to the exact odd crop.
        if (crop && !crop->is_noop(info.width, info.height) && ((crop->x | crop->y | crop->w | crop->h) & 1) != 0) {
            throw GpuDecodeUnavailableError("a resolution test with an odd crop is scaled by FFmpeg");
        }
    }
    // Luma has full resolution in every YUV layout. A 4:2:2 or 4:4:4
    // partner therefore needs no chroma resampling in a luma-only pass.
    if (shift == 4 && (plan.via_w || (plan.scaled() && (plan.bit_depth != 12 || keep_chroma)) ||
                       info.full_range() ||
                       (!luma_only && plan.bit_depth != 12 && plan.chroma != ChromaLayout::yuv420))) {
        throw GpuDecodeUnavailableError("FFmpeg converts this 12-bit comparison");
    }
    plan.shift = plan.bit_depth > 8 || shift == 4 ? shift : 0;
    plan.luma_only = luma_only;
    plan.scaler = is_scaler(algorithm) ? algorithm : std::string(default_scaler);
    plan.film_grain = decoder_film_grain(grain);
    plan.film_grain_kinds = grain.kinds;
    plan.software_only = software_only;
    plan.untimed = info.is_raw_stream();
    return plan;
}

std::optional<std::string> scaling_refusal(const DecodePlan& plan, const std::string& ffmpeg,
                                           const CancelToken& cancel) {
    constexpr const char* scales_otherwise = "this FFmpeg's scale filter scales differently from the decoders";
    if (plan.makes_chroma() && !ffmpeg_column_rounding(ffmpeg, std::string(format_scaler), cancel)) {
        return scales_otherwise;
    }
    if (!plan.scaled()) {
        return std::nullopt;
    }
    // Verify each scaling step builds non-empty luma/chroma filters (taps == 0 means swscale cascades).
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
                                                         {chroma_columns_of(w, plan.out_chroma),
                                                          chroma_columns_of(out_w, plan.out_chroma), 0},
                                                         {chroma_rows_of(h, plan.out_chroma),
                                                          chroma_rows_of(out_h, plan.out_chroma), 1}}};
        for (const auto& [from, to, vertical] : filters) {
            if (plane_filter(from, to, scaler, vertical != 0).taps == 0) {
                return LEFT_TO_FFMPEG_DOWNSCALE;
            }
        }
    }
    if (!ffmpeg_column_rounding(ffmpeg, plan.scaler, cancel)) {
        return scales_otherwise;
    }
    return std::nullopt;
}

}  // namespace vml
