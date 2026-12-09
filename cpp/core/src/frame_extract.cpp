#include "vml/frame_extract.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <tuple>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/colour.h"
#include "vml/ffmpeg_log.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/number_format.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.frame_extract");

// The filters that convert a frame to 8-bit RGB for the window, mapping HDR
// to SDR where the mode says.
std::vector<std::string> tone_map_filters(const VideoInfo& info, const PreviewColorSettings& colors) {
    const std::optional<std::string> kind = hdr_kind(info);
    if (colors.mode == PreviewColorMode::unmanaged ||
        (colors.mode == PreviewColorMode::display_aware && !kind)) {
        return {"format=rgb24"};
    }
    // HDR → SDR doubles as the way to show an HDR file whose container lost
    // its colour tags: it assumes PQ (its label says so). Display-aware
    // never guesses from the bit depth, as 10-bit SDR is common.
    std::string primaries = "bt2020";
    std::string transfer = "smpte2084";
    std::string matrix = "bt2020nc";
    std::string range = "tv";
    if (kind) {
        // A remux can keep the PQ or HLG tag and lose the primaries, the
        // matrix or the range, and zscale refuses an unspecified conversion:
        // BT.2020's HDR defaults stand in for only what is missing.
        primaries = is_untagged_tag(info.color_primaries) ? "bt2020" : info.color_primaries;
        transfer = info.color_transfer;
        matrix = is_untagged_tag(info.color_space) ? "bt2020nc" : info.color_space;
        static const std::set<std::string, std::less<>> ranges{"tv", "pc", "limited", "full"};
        range = ranges.contains(info.color_range) ? info.color_range : "tv";
    }
    // Only the transfer changes (to linear): the output's primaries and
    // matrix are named too, as zscale otherwise takes them from the frame,
    // which for a file without those tags has none, and finds "no path
    // between colorspaces".
    std::vector<std::string> options{"pin=" + primaries, "tin=" + transfer, "min=" + matrix, "rin=" + range,
                                     "p=" + primaries,   "m=" + matrix,     "t=linear"};
    options.push_back("npl=" + format_general(colors.target_nits()));
    std::string linear;
    for (const std::string& option : options) {
        linear += (linear.empty() ? "" : ":") + option;
    }
    return {"zscale=" + linear, "format=gbrpf32le", "tonemap=mobius:desat=2",
            "zscale=p=bt709:t=bt709:m=bt709:r=tv:dither=error_diffusion", "format=rgb24"};
}

}  // namespace

std::string_view preview_color_mode_value(PreviewColorMode mode) {
    switch (mode) {
        case PreviewColorMode::hdr_to_sdr: return "hdr_to_sdr";
        case PreviewColorMode::unmanaged: return "unmanaged";
        case PreviewColorMode::display_aware: break;
    }
    return "display_aware";
}

PreviewColorMode preview_color_mode_from(std::string_view value) {
    if (value == "hdr_to_sdr") {
        return PreviewColorMode::hdr_to_sdr;
    }
    if (value == "unmanaged") {
        return PreviewColorMode::unmanaged;
    }
    return PreviewColorMode::display_aware;
}

double PreviewColorSettings::target_nits() const {
    // Implausible values from the driver are ignored rather than given to
    // FFmpeg.
    if (mode == PreviewColorMode::display_aware && display_hdr_enabled == true && display_sdr_white_nits &&
        *display_sdr_white_nits >= 40 && *display_sdr_white_nits <= 1000) {
        return *display_sdr_white_nits;
    }
    return 100.0;
}

std::string PreviewColorSettings::cache_token() const {
    const std::string hdr = !display_hdr_enabled ? "unknown" : *display_hdr_enabled ? "on" : "off";
    return std::string(preview_color_mode_value(mode)) + "|" + hdr + "|" + format_fixed(target_nits(), 3);
}

FrameComparison FrameComparison::from_result(const ComparisonResult& result) {
    FrameComparison comparison;
    // A video scored scaled to one size (size_changes.h) is shown as decoded.
    std::tie(comparison.source_info, comparison.source_crop) = at_own_size(result.source_info, result.source_crop);
    std::tie(comparison.distorted_info, comparison.distorted_crop) =
        at_own_size(result.distorted_info, result.distorted_crop);
    comparison.scale_direction = result.scale_direction;
    comparison.scale_algorithm = result.scale_algorithm;
    comparison.resample_target = result.resample_target;
    comparison.fps = result.fps;
    // Frames are the reference's (frame_range.h): with its lead, the pairs start there, and the last is that
    // many past their count.
    comparison.frame_count =
        result.compared_frame_count + (result.resample_target ? 0 : std::max(0LL, result.source_lead_frames));
    comparison.source_lead = result.source_lead_frames;
    comparison.distorted_lead = result.test_lead_frames;
    read_with_shared_colours(comparison);
    return comparison;
}

void read_with_shared_colours(FrameComparison& comparison) {
    std::tie(comparison.source_info, comparison.distorted_info) =
        with_shared_colours(std::move(comparison.source_info), std::move(comparison.distorted_info));
}

Size comparison_dimensions(const FrameComparison& comparison) {
    const Size source = content_size(comparison.source_info, comparison.source_crop);
    if (comparison.resample_target) {
        return source;
    }
    const Size distorted = content_size(comparison.distorted_info, comparison.distorted_crop);
    if (source == distorted || comparison.scale_direction == ScaleDirection::distorted_to_source) {
        return source;
    }
    return distorted;
}

const std::filesystem::path& frame_input_path(const FrameComparison& comparison, FrameSide side) {
    return frame_video_info(comparison, side).path;
}

const VideoInfo& frame_video_info(const FrameComparison& comparison, FrameSide side) {
    return side == FrameSide::source || comparison.resample_target ? comparison.source_info
                                                                   : comparison.distorted_info;
}

long long side_lead(const FrameComparison& comparison, FrameSide side) {
    if (comparison.resample_target || side == FrameSide::source) {
        return 0;
    }
    return std::max(0LL, comparison.distorted_lead) - std::max(0LL, comparison.source_lead);
}

double seek_seconds(const VideoInfo& info, long long frame, double fps, std::optional<double> first_picture) {
    return std::max(0.0, first_picture.value_or(info.start_offset) + (static_cast<double>(frame) - 0.125) / fps);
}

namespace {

// What framecrc writes for a time a packet or picture has not got.
constexpr long long no_time = std::numeric_limits<long long>::min();

// A framecrc listing's lines for the first stream ("0, dts, pts, ..."), each as
// its dts and pts (either nothing where the text is no number), and its "#tb 0:
// N/D" time base in seconds (0 where it has none).
struct ListedTimes {
    double time_base = 0.0;
    std::vector<std::pair<std::optional<long long>, std::optional<long long>>> packets;
    // Each packet's: whether it is a keyframe (framecrc writes "F=0x.." only
    // for flags other than the keyframe's alone).
    std::vector<bool> keyframes;
};

ListedTimes listed_times(std::string_view listing) {
    ListedTimes listed;
    std::istringstream lines{std::string(listing)};
    for (std::string line; std::getline(lines, line);) {
        const std::string_view text(line);
        if (text.starts_with("#tb 0:")) {
            const std::string_view rate = text.substr(6);
            const std::size_t slash = rate.find('/');
            const std::optional<long long> numerator = python_int(rate.substr(0, slash));
            const std::optional<long long> denominator =
                slash == std::string_view::npos ? std::nullopt : python_int(rate.substr(slash + 1));
            if (numerator && denominator && *numerator > 0 && *denominator > 0) {
                listed.time_base = static_cast<double>(*numerator) / static_cast<double>(*denominator);
            }
        } else if (text.starts_with("0,")) {
            const std::size_t dts_end = text.find(',', 2);
            const std::size_t pts_end = dts_end == std::string_view::npos ? dts_end : text.find(',', dts_end + 1);
            if (pts_end == std::string_view::npos) {
                continue;
            }
            listed.packets.emplace_back(python_int(text.substr(2, dts_end - 2)),
                                        python_int(text.substr(dts_end + 1, pts_end - dts_end - 1)));
            const std::size_t flags = text.find(", F=0x");
            bool keyframe = flags == std::string_view::npos;
            if (!keyframe) {
                const std::string_view digits = text.substr(flags + 6, text.find(',', flags + 6) - flags - 6);
                keyframe = !digits.empty() &&
                           std::string_view("13579BDFbdf").find(digits.back()) != std::string_view::npos;
            }
            listed.keyframes.push_back(keyframe);
        }
    }
    return listed;
}

}  // namespace

double keyframe_lead_from_listing(std::string_view listing) {
    // At most 10 s. A real lead is an open GOP's leading pictures: about
    // 0.1 s for B-frames, 1.2 s for VVenC's random access (32 frames). A
    // longer one is timestamps gone wrong, and believed it would start the
    // seek that much earlier (min(seconds, lead) in seek_point: from the
    // video's start) and decode everything up to the frame, minutes deep into
    // a film. 10 s leaves room for a long GOP's leading pictures while
    // costing a wrong listing only seconds of decoding.
    constexpr double most = 10.0;
    const ListedTimes listed = listed_times(listing);
    double lead = 0.0;
    for (const auto& [dts, pts] : listed.packets) {
        // framecrc writes a time a packet has not got as the smallest
        // 64-bit number (a VC-1 stream in Matroska: every pts), which
        // subtracted as a number overflowed into a lead of millions of
        // years. Such a packet says nothing; nor does one shown before it
        // is decoded. Subtracted as doubles: no pair overflows.
        if (!dts || !pts || *dts == no_time || *pts == no_time || *pts <= *dts) {
            continue;
        }
        lead = std::max(lead, (static_cast<double>(*pts) - static_cast<double>(*dts)) * listed.time_base);
    }
    return std::min(lead, most);
}

bool packets_lack_pts(std::string_view listing) {
    const ListedTimes listed = listed_times(listing);
    return std::ranges::any_of(listed.packets, [](const auto& packet) {
        const auto& [dts, pts] = packet;
        return dts && *dts != no_time && pts && *pts == no_time;
    });
}

std::optional<double> first_picture_from_listing(std::string_view listing) {
    const ListedTimes listed = listed_times(listing);
    if (listed.time_base <= 0 || listed.packets.empty()) {
        return std::nullopt;
    }
    const std::optional<long long> pts = listed.packets.front().second;
    if (!pts || *pts == no_time) {
        return std::nullopt;
    }
    return static_cast<double>(*pts) * listed.time_base;
}

std::optional<double> keyframe_interval_from_listing(std::string_view listing) {
    const ListedTimes listed = listed_times(listing);
    // A packet's decoding time, the one an MPEG-TS or MPEG-PS seek finds it
    // by; its presentation time where it has none.
    const auto time_of = [](const auto& packet) -> std::optional<long long> {
        for (const std::optional<long long>& time : {packet.first, packet.second}) {
            if (time && *time != no_time) {
                return time;
            }
        }
        return std::nullopt;
    };
    std::optional<long long> previous;
    std::optional<long long> last;
    long long longest = 0;
    int keyframes = 0;
    for (std::size_t index = 0; index < listed.packets.size(); ++index) {
        const std::optional<long long> time = time_of(listed.packets[index]);
        if (!time) {
            continue;
        }
        last = last ? std::max(*last, *time) : *time;
        if (!listed.keyframes[index]) {
            continue;
        }
        if (previous) {
            longest = std::max(longest, *time - *previous);
        }
        previous = time;
        ++keyframes;
    }
    if (keyframes < 2 || listed.time_base <= 0) {
        return std::nullopt;
    }
    // The interval the listing ends in is at least as long as its part listed.
    longest = std::max(longest, *last - *previous);
    return static_cast<double>(longest) * listed.time_base;
}

namespace {

// FFmpeg's framecrc listing of `path`'s video run with `options` (after its
// input) and `input_options` (before it), read whole; "" where FFmpeg cannot
// read it. Throws Cancelled once `cancel` ends it.
std::string framecrc_listing(const std::string& ffmpeg, const std::filesystem::path& path,
                             std::vector<std::string> options, const CancelToken& cancel,
                             std::vector<std::string> input_options = {}) {
    std::vector<std::string> command{ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error"};
    append(command, input_options);
    command.insert(command.end(), {"-i", input_path(path), "-map", "0:" + std::string(video_stream)});
    append(command, options);
    command.insert(command.end(), {"-f", "framecrc", "-"});
    platform::ChildProcess process = platform::ChildProcess::start(command);
    std::string listing;
    {
        const CancelToken::Attached attached = cancel.attach(process);
        listing = platform::read_to_end(process);
        process.wait();
    }
    cancel.throw_if_cancelled();
    return listing;
}

}  // namespace

bool seeks_to_any_packet(const VideoInfo& info) { return info.format_name == "mpegts" || info.format_name == "mpeg"; }

namespace {

// seek_timing's, kept for each file.
std::mutex timings_mutex;
std::map<std::string, SeekTiming> timings;

// Kept by the file's path, size and time: a file written again is read
// again. And by how its container seeks, read again with the file's details
// (a saved run's are read after its first stills may be asked for).
std::string timing_key(const VideoInfo& info) {
    std::error_code error;
    return platform::path_text(info.path) + '|' + std::to_string(std::filesystem::file_size(info.path, error)) + '|' +
           std::to_string(platform::modified_ns(info.path).value_or(0)) + '|' +
           (seeks_to_any_packet(info) ? "any" : "key");
}

}  // namespace

std::optional<SeekTiming> known_seek_timing(const VideoInfo& info) {
    const std::string key = timing_key(info);
    const std::lock_guard lock(timings_mutex);
    if (const auto found = timings.find(key); found != timings.end()) {
        return found->second;
    }
    return std::nullopt;
}

SeekTiming seek_timing(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel) {
    const std::filesystem::path& path = info.path;
    const std::string key = timing_key(info);
    {
        const std::lock_guard lock(timings_mutex);
        if (const auto found = timings.find(key); found != timings.end()) {
            return found->second;
        }
    }
    // FFmpeg's framecrc lists each packet copied as "stream, dts, pts, ...",
    // in the time base its "#tb 0: N/D" line gives.
    const std::string packets = framecrc_listing(ffmpeg, path, {"-c", "copy", "-frames:v", "200"}, cancel);
    SeekTiming timing;
    timing.lead = keyframe_lead_from_listing(packets);
    const bool any_packet = seeks_to_any_packet(info);
    if (packets_lack_pts(packets) || any_packet) {
        // The first picture as FFmpeg decodes it, on the times -ss seeks by
        // (the file's start taken off, as without -copyts), in the file's own
        // time base, not rounded to the frame rate. An MPEG-TS's or MPEG-PS's
        // pictures read from its start are timed from its video's start
        // (read_origin): a capture cut mid-GOP decodes its first picture at
        // its first keyframe, frames after its first packet, which the
        // metrics count as frame 0.
        const std::optional<double> first = first_picture_from_listing(framecrc_listing(
            ffmpeg, path, {"-frames:v", "1", "-fps_mode", "passthrough", "-enc_time_base:v", "demux"}, cancel));
        timing.first_picture = first && any_packet ? std::optional<double>(read_origin(info) + *first) : first;
        logger.info(platform::path_text(path.filename()) + ": its first picture is decoded at " +
                    (timing.first_picture ? format_fixed(*timing.first_picture, 6) + " s" : std::string("no time")) +
                    (any_packet ? " (an MPEG-TS or MPEG-PS)" : " (its packets have no presentation times)"));
    }
    if (any_packet) {
        std::optional<double> interval = keyframe_interval_from_listing(packets);
        if (!interval) {
            // A keyframe interval longer than the packets listed (x264's
            // default is 250 frames): its first three keyframes alone, the
            // other packets dropped by a bitstream filter, none decoded.
            interval = keyframe_interval_from_listing(framecrc_listing(
                ffmpeg, path, {"-c", "copy", "-bsf:v", "noise=drop=not(key)", "-frames:v", "3"}, cancel));
        }
        // The frame is shown before the next keyframe is, at most its lead
        // after that keyframe is decoded; a tenth of a second more for the
        // times' rounding. Without two keyframes, from the start.
        timing.reach = interval ? *interval + timing.lead + 0.1 : std::numeric_limits<double>::infinity();
        logger.info(platform::path_text(path.filename()) + ": its container seeks to any packet; frames are sought " +
                    (interval ? format_fixed(timing.reach, 3) + " s early" : std::string("from its start")));
    }
    // A file FFmpeg cannot read this way (nothing found) is not read again either.
    const std::lock_guard lock(timings_mutex);
    timings.emplace(key, timing);
    return timing;
}

SeekPoint seek_point(double seconds, double lead, double reach, double origin) {
    // FFmpeg's command line already seeks a video with B-frames 3/23 s
    // (0.13 s) earlier, enough for a lead up to 0.1 s. A longer one (VVenC's
    // random access, an open GOP of 32 frames: 1.2 s) lands -ss on the
    // keyframe after the frame, whose leading frames, the frame among them,
    // cannot be decoded from it: this seeks that much earlier, and the trim
    // filter drops the frames before the frame. An MPEG-TS's or MPEG-PS's
    // seek lands on any packet, and decoding starts at the next keyframe:
    // `reach` (SeekTiming's) earlier lands it before the frame's.
    constexpr double allowance = 0.1;
    const double early = std::min(seconds, std::max(lead > allowance ? lead : 0.0, reach));
    // A seek before the video's first picture (an MPEG-TS whose sound starts
    // first) times the pictures from that picture, not from the file's start:
    // there, from the start, timed from `origin`. A tenth of a second to
    // spare, as the change of clocks comes at about the first picture's time.
    constexpr double spare = 0.1;
    if (origin > 0.0 && seconds - early < origin + spare) {
        return {0.0, std::max(0.0, seconds - origin)};
    }
    return {seconds - early, early};
}

double read_origin(const VideoInfo& info) {
    // Seen with FFmpeg 9.1: an MPEG-TS's or MPEG-PS's pictures read from
    // before its video's first are timed from that first one (0), with -ss 0
    // or none; a Matroska's or MP4's from the file's start.
    return seeks_to_any_packet(info) ? info.start_offset : 0.0;
}

SeekTiming seek_timing_at(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side,
                          long long frame, const CancelToken& cancel) {
    const VideoInfo& info = frame_video_info(comparison, side);
    SeekTiming timing = seek_timing(ffmpeg, info, cancel);
    if (!seeks_to_any_packet(info) || !std::isfinite(timing.reach) || comparison.fps <= 0 || frame < 0) {
        return timing;
    }
    // The reach is the longest keyframe interval among the video's first
    // packets; a later one can be longer (x264's scene cuts: 25 to 250
    // frames). Where decoding will start is asked of FFmpeg: the first packet
    // it copies from the seek, the keyframe after it. Past the frame, the
    // reach is doubled, three times at most, then the video is read from its
    // start.
    const double seconds = seek_seconds(info, frame, comparison.fps, timing.first_picture);
    for (int tries = 0; tries < 4; ++tries) {
        const SeekPoint start = seek_point(seconds, timing.lead, timing.reach, read_origin(info));
        if (start.seek <= 0.0) {
            return timing;
        }
        const std::string copied = framecrc_listing(ffmpeg, info.path, {"-c", "copy", "-frames:v", "1"}, cancel,
                                                    {"-ss", format_fixed(start.seek, 9)});
        if (copied.empty()) {
            return timing;  // FFmpeg could not read it: as without the check
        }
        // In seconds after the seek; nothing where no keyframe follows it.
        const std::optional<double> keyframe = first_picture_from_listing(copied);
        if (keyframe && *keyframe <= start.skip + 0.5 / comparison.fps) {
            return timing;
        }
        timing.reach *= 2.0;
    }
    timing.reach = std::numeric_limits<double>::infinity();
    return timing;
}

std::optional<std::string> trim_filter(const SeekPoint& start) {
    if (start.skip <= 0.0) {
        return std::nullopt;
    }
    return "trim=start=" + format_fixed(start.skip, 9);
}

std::optional<std::string> hdr_kind(const VideoInfo& info) {
    const std::string transfer = ascii_lower(python_strip(info.color_transfer));
    if (transfer == "smpte2084" || transfer == "smpte-st-2084") {
        return "HDR10 / PQ";
    }
    if (transfer == "arib-std-b67" || transfer == "hlg") {
        return "HLG";
    }
    return std::nullopt;
}

bool would_distort(const FrameComparison& comparison, const VideoInfo& info, const std::optional<CropBox>& crop,
                   int output_width, int output_height) {
    // Only for black bars still to be detected: once a run has measured
    // them, the two sides agree by construction.
    if (!comparison.auto_crop_pending || output_height <= 0) {
        return false;
    }
    const double shape = display_aspect_ratio(info, crop);
    const double target = static_cast<double>(output_width) / output_height;
    if (shape <= 0 || target <= 0) {
        return false;
    }
    return std::abs(shape - target) > 0.01 * std::max(shape, target);
}

std::string frame_filter(const FrameComparison& comparison, FrameSide side, const PreviewColorSettings& colors,
                         std::optional<Size> output_size) {
    const VideoInfo& info = side == FrameSide::source ? comparison.source_info : comparison.distorted_info;
    const std::optional<CropBox>& crop =
        side == FrameSide::source ? comparison.source_crop : comparison.distorted_crop;
    const auto [output_width, output_height] = output_size.value_or(comparison_dimensions(comparison));
    std::vector<std::string> filters;
    // The scorer's order: each side cropped before the common pixel format.
    if (crop && !crop->is_noop(info.width, info.height)) {
        filters.push_back(crop->as_filter());
    }
    std::vector<std::string> formats{comparison.source_info.pix_fmt};
    if (!comparison.resample_target) {
        formats.push_back(comparison.distorted_info.pix_fmt);
    }
    filters.push_back("format=" + analysis_pix_fmt(formats));

    const Size content = content_size(info, crop);
    const std::string algorithm = ":flags=" + comparison.scale_algorithm;
    const std::string output = std::to_string(output_width) + ":" + std::to_string(output_height);
    if (comparison.resample_target && side == FrameSide::distorted) {
        // Made with the test's own scaling algorithm, as its run made it.
        const int width = comparison.resample_target->width;
        const std::string test_algorithm = ":flags=" + comparison.resample_target->scaler;
        filters.push_back("scale=" + std::to_string(width) + ":" +
                          std::to_string(resample_down_height(width, content)) + test_algorithm);
        filters.push_back("scale=" + output + test_algorithm);
    } else if (content != Size{output_width, output_height}) {
        if (would_distort(comparison, info, crop, output_width, output_height)) {
            // Fitted, not stretched, while the black bars are still being
            // detected: a letterboxed source is 16:9 until its bars come off,
            // and scaled to the shape of a cropped 2.35:1 encode it would be
            // squashed. Padded, both stay on one canvas to flip between.
            filters.push_back("scale=" + output + algorithm + ":force_original_aspect_ratio=decrease");
            filters.push_back("pad=" + output + ":(ow-iw)/2:(oh-ih)/2");
        } else {
            filters.push_back("scale=" + output + algorithm);
        }
    }
    // A PNG has square pixels: reset after the geometry, so that both sides
    // fill the same canvas when a file is stored anamorphic.
    filters.push_back("setsar=1");
    for (std::string& filter : tone_map_filters(frame_video_info(comparison, side), colors)) {
        filters.push_back(std::move(filter));
    }
    std::string chain;
    for (const std::string& filter : filters) {
        chain += (chain.empty() ? "" : ",") + filter;
    }
    return chain;
}

namespace {

// Where `frame` of `side` is decoded from (seek_point): by FFmpeg, or by the
// app's decoder (`by_ffmpeg` false: placed as before, by the lead alone).
// Throws as build_frame_command does.
SeekPoint frame_start(const FrameComparison& comparison, FrameSide side, long long frame, const SeekTiming& timing,
                      bool by_ffmpeg = true) {
    if (frame < 0) {
        throw std::invalid_argument("frame number must be non-negative");
    }
    if (comparison.fps <= 0) {
        throw FrameExtractError("This video has no usable frame rate.");
    }
    const VideoInfo& info = frame_video_info(comparison, side);
    return seek_point(seek_seconds(info, frame, comparison.fps, timing.first_picture), timing.lead, timing.reach,
                      by_ffmpeg ? read_origin(info) : 0.0);
}

// A still's command after its input: the first frame through `filters`, as a
// PNG on standard output.
void add_png_output(std::vector<std::string>& command, const std::string& filters, PngEncoding png) {
    command.insert(command.end(), {"-map", "0:" + std::string(video_stream), "-an", "-sn", "-dn", "-vf", filters,
                                   "-frames:v", "1", "-f", "image2pipe", "-c:v", "png"});
    if (png == PngEncoding::stored) {
        // Stored, not compressed: the same pixels, 25 MB for 4K rather than
        // 2-8, but written 85-340 ms sooner and read in 27 ms rather than
        // 64-104.
        command.insert(command.end(), {"-compression_level", "0", "-pred", "none"});
    } else {
        // A 4K frame in 8.7 MB rather than 23.8, 77 ms more to write; higher
        // levels save little more (8.3 MB at 3) for much more time.
        command.insert(command.end(), {"-compression_level", "2", "-pred", "paeth"});
    }
    command.emplace_back("pipe:1");
}

// What a still's FFmpeg wrote: its standard output, exit code and error text.
struct StillOutput {
    std::string png;
    int exit_code = 0;
    std::string error;
};

StillOutput run_still(const std::vector<std::string>& command, const CancelToken& cancel) {
    platform::ChildProcess process = platform::ChildProcess::start(command);
    StillOutput output;
    const CancelToken::Attached attached = cancel.attach(process);
    output.png = platform::read_to_end(process);
    output.exit_code = process.wait();
    if (output.exit_code != 0) {
        // As vml-cli stills prints it too: two runs give it alike (ffmpeg_log.h).
        output.error =
            std::string(python_strip(repeatable_ffmpeg_text(replace_invalid_utf8(process.standard_error()))));
    }
    return output;
}

// The PNG; FrameExtractError with FFmpeg's error, or for no frame there.
std::string still_png(StillOutput output, long long frame, const CancelToken& cancel) {
    if (output.exit_code != 0) {
        cancel.throw_if_cancelled();
        throw FrameExtractError(output.error.empty()
                                    ? "FFmpeg exited with code " + platform::exit_code_text(output.exit_code) + "."
                                    : explain_ffmpeg_error(last_characters(output.error, 2000)));
    }
    if (output.png.empty()) {
        throw FrameExtractError("No frame was returned at frame " + std::to_string(frame) +
                                "; it may be beyond the end of the video.");
    }
    return std::move(output.png);
}

// The still made from the app's decoder's pictures, with the video's grain
// as it is scored: the pictures from the seek point fed to FFmpeg, those
// before the frame left out as the trim filter leaves them out, and the
// first one after shown. Throws FilmGrainRefusal where the app could not
// feed them.
std::string fed_still(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side, long long frame,
                      const CancelToken& cancel, const PreviewColorSettings& colors, const SeekPoint& start,
                      PngEncoding png, StillSize size) {
    // VVC's decoder asks ffprobe nothing (packet_reader.cpp's configuration).
    PictureFeed feed(frame_video_info(comparison, side), ffmpeg, "", cancel, {FeedWindow{start.seek, 0, start.skip}});
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-loglevel", "error"});
    append(command, feed.input_arguments());
    add_png_output(command, frame_filter(comparison, side, colors, still_output_size(comparison, side, size)), png);
    StillOutput output = run_still(command, cancel);
    feed.finish();  // a feeding that failed gives no still
    return still_png(std::move(output), frame, cancel);
}

}  // namespace

bool still_from_the_app(const VideoInfo& info) { return windows_from_the_app(info) && !feed_refusal(info); }

std::string still_grain(const VideoInfo& info) {
    if (still_from_the_app(info)) {
        return "VideoMetricsLab's decoder, grain " + std::to_string(decoder_film_grain(effective_film_grain(info)));
    }
    return picture_grain_options(info).empty() ? "FFmpeg, grain added" : "FFmpeg, grain left out";
}

std::string raw_stream_start_filter(long long frame) { return "select=gte(n\\," + std::to_string(frame) + ")"; }

bool counted_from_start(const std::string& ffmpeg, const VideoInfo& info) {
    return info.is_raw_stream() || timestamps_repeat_early(ffmpeg, info.path);
}

std::optional<Size> still_output_size(const FrameComparison& comparison, FrameSide side, StillSize size) {
    if (size == StillSize::compared) {
        return std::nullopt;
    }
    return side == FrameSide::source ? content_size(comparison.source_info, comparison.source_crop)
                                     : content_size(comparison.distorted_info, comparison.distorted_crop);
}

std::vector<std::string> build_frame_command(const std::string& ffmpeg, const FrameComparison& comparison,
                                             FrameSide side, long long frame, const PreviewColorSettings& colors,
                                             const SeekTiming& timing, PngEncoding png, StillSize size) {
    const SeekPoint start = frame_start(comparison, side, frame, timing);
    const VideoInfo& info = frame_video_info(comparison, side);
    std::string filters = frame_filter(comparison, side, colors, still_output_size(comparison, side, size));
    // A raw stream, or a file whose packets repeat timestamps: its frame by count from its start, not by a
    // seek and a time (two pictures on one time would put the wrong one there).
    const bool counted = counted_from_start(ffmpeg, info);
    if (counted) {
        filters = raw_stream_start_filter(frame) + "," + filters;
    } else if (const std::optional<std::string> trim = trim_filter(start)) {
        filters = *trim + "," + filters;
    }
    std::error_code error;
    const std::filesystem::path input = std::filesystem::weakly_canonical(frame_input_path(comparison, side), error);
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-loglevel", "error"});
    const std::vector<std::string> grain = picture_grain_options(info);
    append(command, grain);
    if (info.is_raw_stream()) {
        const std::vector<std::string> reading = info.input_options();
        append(command, reading);
    } else if (!counted) {
        command.insert(command.end(), {"-ss", format_fixed(start.seek, 9)});
    }
    command.insert(command.end(), {as_stored, "-i", platform::path_text(error ? frame_input_path(comparison, side) : input)});
    add_png_output(command, filters, png);
    return command;
}

std::string extract_frame_png(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side,
                              long long pair_frame, const CancelToken& cancel, const PreviewColorSettings& colors,
                              PngEncoding png, StillSize size) {
    // The test video's own frame; its first where the reference's is before it (a test that starts later).
    const long long frame = pair_frame < 0 ? pair_frame : std::max(0LL, video_frame(comparison, side, pair_frame));
    const std::filesystem::path& path = frame_input_path(comparison, side);
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        throw FrameExtractError("Video file is missing: " + platform::path_text(path));
    }
    cancel.throw_if_cancelled();
    const VideoInfo& info = frame_video_info(comparison, side);
    // A raw stream, or one whose timestamps repeat, is not sought (counted_from_start), nor decoded by the
    // app's decoder, which can't match its pictures to repeated times.
    const bool counted = counted_from_start(ffmpeg, info);
    const bool repeats = counted && !info.is_raw_stream();  // FFmpeg's, as its scores' passes are
    const SeekTiming timing = counted ? SeekTiming{} : seek_timing_at(ffmpeg, comparison, side, frame, cancel);
    if (still_from_the_app(info) && !repeats) {
        // By the lead alone, as before: the app's decoder's times for pictures whose packets have no
        // presentation times are its own, not FFmpeg's (SeekTiming::first_picture).
        SeekTiming lead_only;  // (set by name: GCC's -Wextra stops at a designated initializer that leaves some out)
        lead_only.lead = timing.lead;
        const SeekPoint start = frame_start(comparison, side, frame, lead_only, false);
        try {
            return fed_still(ffmpeg, comparison, side, frame, cancel, colors, start, png, size);
        } catch (const FilmGrainRefusal& refusal) {
            // Not FFmpeg's picture instead: the still is labelled and kept as
            // the app's decoder's, and scoring the video would fail too.
            throw FrameExtractError(std::string("VideoMetricsLab's decoder could not decode this frame: ") +
                                    refusal.what());
        }
    }
    if (windows_from_the_app(info) && !repeats) {  // refused before any feeding: feed_refusal
        const FilmGrainRefusal refusal(feed_refusal(info).value_or("VideoMetricsLab's decoder cannot decode it here"));
        if (const std::optional<std::string> failure = unfed_failure(info, refusal)) {
            throw FrameExtractError(*failure);
        }
        logger.info("A still of " + platform::path_text(path.filename()) +
                    " decoded by FFmpeg, as the app's decoder could not feed it (" + refusal.what() + ")");
    }
    return still_png(run_still(build_frame_command(ffmpeg, comparison, side, frame, colors, timing, png, size), cancel),
                     frame, cancel);
}

}  // namespace vml
