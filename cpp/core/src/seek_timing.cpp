#include "vml/seek_timing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/decode_facts.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_extract.h"
#include "vml/number_format.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.frame_extract");

}  // namespace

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

std::string raw_stream_start_filter(long long frame) { return "select=gte(n\\," + std::to_string(frame) + ")"; }

bool counted_from_start(const std::string& ffmpeg, const VideoInfo& info) {
    return info.is_raw_stream() || timestamps_repeat_early(ffmpeg, info.path);
}

}  // namespace vml
