// Raw bitstream frame-rate/frame-count probing and raw YUV probing (ffprobe.h).

#include "vml/ffprobe.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include "ffprobe_parts.h"
#include "vml/append.h"
#include "vml/ffmpeg_tools.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

using namespace ffprobe_parts;

namespace {

// Codecs whose raw bitstreams carry a stored frame rate reported by FFmpeg, with the
// divisor to convert FFmpeg's reported rate to FPS (H.264 and MPEG-1 report field rate,
// i.e. 2x progressive FPS). Unlisted codecs store no rate (EVC/APV/MJPEG), report only
// a fixed container clock (H.261/H.263), or could not be verified (VC-1/CAVS/AVS3).
struct StoredRate {
    std::string_view codec;
    int reports_per_frame;
};
constexpr std::array<StoredRate, 10> stored_rates{{{"h264", 2},
                                                  {"mpeg1video", 2},
                                                  {"hevc", 1},
                                                  {"vvc", 1},
                                                  {"av1", 1},
                                                  {"mpeg2video", 1},
                                                  {"vc1", 1},
                                                  {"mpeg4", 1},
                                                  {"dirac", 1},
                                                  {"avs2", 1}}};

const StoredRate* stored_rate_of(std::string_view codec_name) {
    const auto found = std::find_if(stored_rates.begin(), stored_rates.end(),
                                    [codec_name](const StoredRate& rate) { return rate.codec == codec_name; });
    return found == stored_rates.end() ? nullptr : &*found;
}

// Probe sentinel: passing -framerate 1999 makes FFmpeg echo 1999 (or 1200000) when
// no rate is stored in the bitstream, while preserving any real stored rate (<= 1000 fps).
constexpr double highest_reported_frame_rate = 1000;
constexpr const char* rate_no_stream_stores = "1999";

// Counts frames in a raw bitstream or raw YUV file by parsing packets without decoding
// (~3.4 s for 151,919 4K VVC frames; 1-hour timeout for slow disks).
long long counted_frames(const VideoInfo& info, const std::string& ffprobe, const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    const std::vector<std::string> input = info.probe_options();
    append(command, input);
    command.insert(command.end(),
                   {"-select_streams", std::string(video_stream), "-count_packets", "-show_entries",
                    "stream=nb_read_packets", "-of", "default=noprint_wrappers=1:nokey=1", text(info.path)});
    const std::optional<long long> frames =
        python_int(python_strip(run_ffprobe(command, info.path, std::chrono::hours(1), cancel)));
    if (!frames || *frames <= 0) {
        throw ProbeError("ffprobe found no frames in " + text(info.path));
    }
    return *frames;
}

}  // namespace

std::optional<double> stored_frame_rate(std::string_view codec_name, double reported) {
    const StoredRate* rate = stored_rate_of(codec_name);
    if (rate == nullptr || !std::isfinite(reported) || reported <= 0 || reported > highest_reported_frame_rate) {
        return std::nullopt;
    }
    return reported / rate->reports_per_frame;
}

std::optional<double> frame_rate_in_stream(const VideoInfo& info, const std::string& ffprobe,
                                           const CancelToken& cancel) {
    if (stored_rate_of(info.codec_name) == nullptr) {
        return std::nullopt;
    }
    if (const auto facts = raw_facts(info, rate_no_stream_stores, false, cancel)) {
        return stored_frame_rate(info.codec_name, facts->reported_rate);
    }
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(),
                   {"-framerate", rate_no_stream_stores, "-select_streams", std::string(video_stream), "-show_entries",
                    "stream=r_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1", text(info.path)});
    try {
        const std::string reported(python_strip(run_ffprobe(command, info.path, std::chrono::seconds(60), cancel)));
        return stored_frame_rate(info.codec_name, parse_frame_rate(reported));
    } catch (const ProbeError&) {
        return std::nullopt;  // file was just probed successfully; treat rate as unknown
    }
}

VideoInfo raw_stream_as_found(VideoInfo info, const std::string& ffprobe, const CancelToken& cancel,
                              std::string* prefix) {
    std::optional<double> rate;
    if (prefix) {
        prefix->clear();
    }
    if (auto facts = raw_facts(info, rate_no_stream_stores, true, cancel, prefix != nullptr)) {
        if (prefix) {
            *prefix = std::move(facts->prefix);
        }
        rate = stored_frame_rate(info.codec_name, facts->reported_rate);
        info.nb_frames = facts->packets;
    } else {
        rate = frame_rate_in_stream(info, ffprobe, cancel);
        if (info.codec_name != "av2") {  // AV2 temporal units were already counted in av2_probe.h
            info.nb_frames = counted_frames(info, ffprobe, cancel);
        }
    }
    if (rate) {
        info.set_frame_rate(*rate);
    } else {
        info.forget_frame_rate();
    }
    return info;
}

VideoInfo timed_raw_stream(VideoInfo info, double fps, const std::string& ffprobe, const CancelToken& cancel,
                           std::string* prefix) {
    info.timed_raw = true;  // used by probe_options() when reading raw YUV files
    info.fps = fps;
    if (prefix) {
        prefix->clear();
    }
    if (auto facts = raw_facts(info, python_repr(fps), true, cancel, prefix != nullptr)) {
        if (prefix) {
            *prefix = std::move(facts->prefix);
        }
        info.nb_frames = facts->packets;
    } else if (info.codec_name != "av2") {  // AV2 temporal units were already counted in av2_probe.h
        info.nb_frames = counted_frames(info, ffprobe, cancel);
    }
    info.set_frame_rate(fps);
    return info;
}

std::optional<double> typed_frame_rate(const std::string& text) {
    static const std::regex fraction("([0-9]+)/([0-9]+)");
    const std::string stripped(python_strip(text));
    std::smatch parts;
    if (!std::regex_match(stripped, parts, fraction)) {
        return python_float(text);
    }
    constexpr long long exact = 1LL << 53;
    const std::optional<long long> numerator = python_int(parts[1].str());
    const std::optional<long long> denominator = python_int(parts[2].str());
    if (!numerator || !denominator || *denominator == 0 || *numerator >= exact || *denominator >= exact) {
        return std::nullopt;
    }
    return static_cast<double>(*numerator) / static_cast<double>(*denominator);
}

bool is_raw_yuv(const std::filesystem::path& path) { return ascii_lower(platform::path_text(path.extension())) == ".yuv"; }

VideoInfo probe_raw_yuv(const std::filesystem::path& path, const std::string& size, const std::string& pix_fmt,
                        double fps, const std::string& ffprobe, const CancelToken& cancel) {
    std::vector<std::string> command = ffprobe_command_start(ffprobe);
    command.insert(command.end(), {"-f", "rawvideo", "-video_size", size, "-pixel_format", pix_fmt, "-framerate",
                                   python_repr(fps), "-print_format", "json", "-show_format", "-show_streams",
                                   text(path)});
    return timed_raw_stream(video_info_from_probe(path, run_ffprobe(command, path, std::chrono::seconds(60), cancel)),
                            fps, ffprobe, cancel);
}

}  // namespace vml
