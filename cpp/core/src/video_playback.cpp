#include "vml/video_playback.h"

#include <algorithm>
#include <stdexcept>

#include "vml/append.h"
#include "vml/colour.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

// Resolves `path` to a canonical string for FFmpeg (falling back to the original path on error).
std::string resolved_text(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(path, error);
    return platform::path_text(error ? path : resolved);
}

// Formats `value` with 12 significant digits (matching Python's f"{value:.12g}").
std::string twelve_digits(double value) { return format_general(value, 12); }

}  // namespace

FrameComparison source_playback_comparison(const FrameComparison& comparison, bool native) {
    const VideoInfo& source = comparison.source_info;
    const std::optional<CropBox>& crop = comparison.source_crop;
    int width = crop ? crop->w : source.width;
    int height = crop ? crop->h : source.height;
    if (!native) {
        const VideoInfo& encoded = comparison.distorted_info;
        const std::optional<CropBox>& encoded_crop = comparison.distorted_crop;
        const int encoded_width = encoded_crop ? encoded_crop->w : encoded.width;
        const int encoded_height = encoded_crop ? encoded_crop->h : encoded.height;
        const double factor = std::min({1.0, static_cast<double>(encoded_width) / width,
                                        static_cast<double>(encoded_height) / height});
        if (factor < 1) {
            width = std::max(2, static_cast<int>(width * factor) / 2 * 2);
            height = std::max(2, static_cast<int>(height * factor) / 2 * 2);
        }
    }
    FrameComparison played = comparison;
    played.distorted_info = source;
    played.distorted_info.width = width;
    played.distorted_info.height = height;
    played.distorted_crop = std::nullopt;
    played.scale_direction = ScaleDirection::source_to_distorted;
    played.resample_target = std::nullopt;
    return played;
}

std::optional<Size> source_scaled_size(const FrameComparison& recipe) {
    const Size size = comparison_dimensions(recipe);
    const std::optional<CropBox>& crop = recipe.source_crop;
    const int width = crop ? crop->w : recipe.source_info.width;
    const int height = crop ? crop->h : recipe.source_info.height;
    if (size.first > 0 && size.second > 0 && (size.first < width || size.second < height)) {
        return size;
    }
    return std::nullopt;
}

std::vector<int> neighbour_indices(int count, int selected, int width) {
    if (count <= 0 || selected < 0 || selected >= count) {
        return {};
    }
    // Walking alternately forward and backward gives count unique indices before wrapping onto a neighbor.
    const int limit = std::clamp(width, 1, count);
    std::vector<int> order;
    order.reserve(static_cast<std::size_t>(limit));
    order.push_back(selected);
    int next = selected, previous = selected;
    while (static_cast<int>(order.size()) < limit) {
        next = next + 1 == count ? 0 : next + 1;
        order.push_back(next);
        if (static_cast<int>(order.size()) == limit) break;
        previous = previous == 0 ? count - 1 : previous - 1;
        order.push_back(previous);
    }
    return order;
}

Size playback_dimensions(const FrameComparison& comparison, std::optional<Size> maximum) {
    const auto [width, height] = comparison_dimensions(comparison);
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("comparison has no usable display dimensions");
    }
    if (!maximum) {
        return {std::max(2, width / 2 * 2), std::max(2, height / 2 * 2)};
    }
    const auto [max_width, max_height] = *maximum;
    const double scale = std::min({1.0, static_cast<double>(max_width) / width,
                                   static_cast<double>(max_height) / height});
    return {std::max(2, static_cast<int>(width * scale) / 2 * 2), std::max(2, static_cast<int>(height * scale) / 2 * 2)};
}

std::vector<PlaybackProcessing> playback_modes(const std::optional<std::string>& hwaccel) {
    // Prefer native GPU decode first. Avoid FFmpeg's Vulkan decoder: on an RTX 5090
    // (FFmpeg 9.0.1, driver 616.92) it corrupts 2-3% of HEVC frames.
    if (!hwaccel) {
        return {PlaybackProcessing::software, PlaybackProcessing::cpu};
    }
    if (*hwaccel == "cuda") {
        return {PlaybackProcessing::interop, PlaybackProcessing::transfer, PlaybackProcessing::software,
                PlaybackProcessing::cpu};
    }
    return {PlaybackProcessing::transfer, PlaybackProcessing::software, PlaybackProcessing::cpu};
}

std::vector<std::string> build_playback_command(const std::string& ffmpeg, const FrameComparison& comparison,
                                                FrameSide side, long long start_frame,
                                                const PreviewColorSettings& colors, const HardwareDecoding& plan,
                                                std::optional<Size> maximum, PlaybackProcessing processing,
                                                const SeekTiming& timing) {
    const double fps = comparison.fps;
    if (fps <= 0 || start_frame < 0) {
        throw std::invalid_argument("invalid playback frame rate or start frame");
    }
    // Map reference frame index to this side's frame index (clamped to 0 if it starts later).
    start_frame = std::max(0LL, video_frame(comparison, side, start_frame));
    const Size size = playback_dimensions(comparison, maximum);
    const bool gpu = processing != PlaybackProcessing::cpu;
    const bool interop = processing == PlaybackProcessing::interop;
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-loglevel", "error"});
    if (interop) {
        // Pass NVDEC CUDA surfaces directly to a Vulkan device derived from the CUDA context.
        command.insert(command.end(), {"-init_hw_device", "cuda=decode", "-init_hw_device", "vulkan=preview@decode",
                                       "-filter_hw_device", "preview"});
    } else if (gpu) {
        command.insert(command.end(), {"-init_hw_device", "vulkan=preview", "-filter_hw_device", "preview"});
    }
    std::optional<std::string> accel = side == FrameSide::source ? plan.source : plan.distorted;
    if (processing == PlaybackProcessing::software || processing == PlaybackProcessing::cpu) {
        accel.reset();
    }
    const VideoInfo& info = frame_video_info(comparison, side);
    const SeekPoint start = seek_point(seek_seconds(info, start_frame, fps, timing.first_picture), timing.lead,
                                       timing.reach, read_origin(info));
    // Raw streams and files with duplicate packet timestamps must be decoded from frame 0
    // and counted rather than timestamp-seeked (counted_from_start).
    const bool counted = counted_from_start(ffmpeg, info);
    if (info.is_raw_stream()) {
        const std::vector<std::string> reading = info.input_options();
        append(command, reading);
    } else if (!counted) {
        command.insert(command.end(), {"-ss", format_fixed(start.seek, 9)});
    }
    const std::vector<std::string> accel_args = hwaccel_args(accel);
    append(command, accel_args);
    if (interop && accel == "cuda") {
        command.insert(command.end(), {"-hwaccel_device", "decode"});  // Match the CUDA device Vulkan was derived from.
    }
    const std::vector<std::string> grain = picture_grain_options(info);
    append(command, grain);
    command.insert(command.end(), {as_stored, "-i", resolved_text(frame_input_path(comparison, side))});

    const std::optional<CropBox>& crop = side == FrameSide::source ? comparison.source_crop : comparison.distorted_crop;
    std::vector<std::string> ops;
    if (counted) {
        ops.push_back(raw_stream_start_filter(start_frame));  // Count frames from start.
        if (!info.is_raw_stream()) {
            // Re-stamp PTS monotonically by frame index so libplacebo doesn't drop duplicate-PTS frames.
            const std::string counted_rate = twelve_digits(fps);
            ops.push_back("setpts=N/(" + counted_rate + "*TB)");
        }
    } else if (const std::optional<std::string> trim = trim_filter(start)) {
        ops.push_back(*trim);  // Must precede fps/setpts, which renumber timestamps.
    }
    if (gpu) {
        // Fill in only missing HDR tags; never overwrite an explicit SDR transfer tag.
        const bool assumed_hdr = colors.mode == PreviewColorMode::hdr_to_sdr && info.color_transfer.empty();
        if (hdr_kind(info) || assumed_hdr) {
            struct Param {
                const char* name;
                const std::string& value;
                const char* fallback;
            };
            const Param described[] = {{"color_primaries", info.color_primaries, "bt2020"},
                                       {"color_trc", info.color_transfer, "smpte2084"},
                                       {"colorspace", info.color_space, "bt2020nc"},
                                       {"range", info.color_range, "limited"}};
            std::vector<std::string> params;
            for (const Param& param : described) {
                if (is_untagged_tag(param.value)) {
                    params.push_back(std::string(param.name) + "=" + param.fallback);
                }
            }
            if (!params.empty()) {
                ops.push_back("setparams=" + join(params, ":"));
            }
        }
        if (accel && !(interop && accel == "cuda")) {
            ops.push_back("hwdownload");
            ops.push_back("format=" + hw_native_format(info.pix_fmt));
        }
        ops.push_back("hwupload");  // In interop mode, maps NVDEC CUDA frames onto Vulkan on GPU.
        std::vector<std::string> options{"w=" + std::to_string(size.first), "h=" + std::to_string(size.second),
                                         "format=rgba", "colorspace=gbr", "range=pc"};
        if (crop) {
            options.insert(options.end(), {"crop_x=" + std::to_string(crop->x), "crop_y=" + std::to_string(crop->y),
                                           "crop_w=" + std::to_string(crop->w), "crop_h=" + std::to_string(crop->h)});
        }
        if (comparison.auto_crop_pending) {
            options.insert(options.end(), {"normalize_sar=1", "fit_mode=contain"});
        }
        if (colors.mode != PreviewColorMode::unmanaged) {
            // Disable per-scene peak detection so source and encode tone-map identically.
            options.insert(options.end(), {"color_primaries=bt709", "color_trc=iec61966-2-1", "tonemapping=bt.2390",
                                           "peak_detect=0"});
        }
        ops.insert(ops.end(), {"libplacebo=" + join(options, ":"), "hwdownload", "format=rgba"});
    } else {
        ops.insert(ops.end(), {frame_filter(comparison, side, colors, size), "format=rgba"});
    }
    const std::string rate = twelve_digits(fps);
    if (counted && !info.is_raw_stream()) {
        // Skip the fps filter here: it would drop duplicate-PTS frames and duplicate others.
        ops.insert(ops.end(), {"setpts=N/(" + rate + "*TB)", "setsar=1"});
    } else {
        ops.insert(ops.end(), {"fps=" + rate, "setpts=N/(" + rate + "*TB)", "setsar=1"});
    }
    const std::string graph =
        "[0:" + std::string(video_stream) + "]split=1[in0];[in0]" + join(ops, ",") + "[tile0];[tile0]null[out]";
    command.insert(command.end(), {"-filter_complex", graph, "-map", "[out]", "-an", "-sn", "-dn", "-pix_fmt", "rgba",
                                   "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"});
    return command;
}

std::optional<std::filesystem::path> ffplay_beside(const std::string& ffmpeg) {
    const std::filesystem::path program = platform::path_from_text(ffmpeg);
    const bool exe = ascii_lower(platform::path_text(program.extension())) == ".exe";
    const std::filesystem::path candidate = program.parent_path() / (exe ? "ffplay.exe" : "ffplay");
    std::error_code error;
    return std::filesystem::is_regular_file(candidate, error) ? std::optional(candidate) : std::nullopt;
}

std::optional<std::vector<std::string>> build_audio_command(const std::filesystem::path& ffplay,
                                                            const FrameComparison& comparison, long long start_frame,
                                                            std::optional<double> first_picture) {
    if (comparison.fps <= 0) {
        return std::nullopt;
    }
    // Align audio seek with video frame 0 (matching seek_seconds). MPEG-TS/PS frames start at
    // the first decoded keyframe (`first_picture`); other containers use `start_offset`.
    const double start = seeks_to_any_packet(comparison.source_info) && first_picture
                             ? *first_picture
                             : comparison.source_info.start_offset;
    const double timestamp = start + static_cast<double>(start_frame) / comparison.fps;
    return std::vector<std::string>{platform::path_text(ffplay), "-nodisp", "-autoexit", "-loglevel", "error", "-ss",
                                    format_fixed(timestamp, 9), "-i",
                                    resolved_text(frame_input_path(comparison, FrameSide::source)), "-vn", "-sn"};
}

}  // namespace vml
