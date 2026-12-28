#include "vml/seek_timing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "framecrc_listing.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/decode_facts.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_extract.h"
#include "vml/number_format.h"
#include "vml/packet_listing.h"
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

// Parsed packet timestamps and time base (seconds/tick) from a framecrc listing.
// Missing timestamps (e.g. VC-1 PTS in Matroska) are represented as nullopt.
struct ListedTimes {
    struct Packet {
        std::optional<long long> dts, pts;
        bool keyframe = false;
    };
    double time_base = 0.0;
    std::vector<Packet> packets;
};

ListedTimes listed_times(std::string_view listing) {
    ListedTimes listed;
    std::istringstream lines{std::string(listing)};
    for (std::string line; framecrc::next_line(lines, line);) {
        if (const auto time_base = framecrc::time_base_of(line)) {
            const std::optional<long long> numerator = python_int(time_base->first);
            const std::optional<long long> denominator = python_int(time_base->second);
            if (numerator && denominator && *numerator > 0 && *denominator > 0) {
                listed.time_base = static_cast<double>(*numerator) / static_cast<double>(*denominator);
            }
        } else if (const std::optional<framecrc::Packet> packet = framecrc::packet_of(line)) {
            const long long flags = packet->flags ? framecrc::hex_int(*packet->flags).value_or(0) : packet_flag_key;
            listed.packets.push_back({framecrc::time_in(packet->dts), framecrc::time_in(packet->pts),
                                      (flags & packet_flag_key) != 0});
        }
    }
    return listed;
}

}  // namespace

double keyframe_lead_from_listing(std::string_view listing) {
    // Cap keyframe lead at 10 s: real open-GOP leads are ~0.1 s (B-frames) to ~1.2 s
    // (32-frame VVenC RA); bogus timestamps must not pull seeks all the way back to 0.
    constexpr double most = 10.0;
    const ListedTimes listed = listed_times(listing);
    double lead = 0.0;
    for (const auto& [dts, pts, keyframe] : listed.packets) {
        // Skip packets missing either timestamp or with pts <= dts; subtract in double to avoid overflow.
        if (!dts || !pts || *pts <= *dts) {
            continue;
        }
        lead = std::max(lead, (static_cast<double>(*pts) - static_cast<double>(*dts)) * listed.time_base);
    }
    return std::min(lead, most);
}

bool packets_lack_pts(std::string_view listing) {
    const ListedTimes listed = listed_times(listing);
    return std::ranges::any_of(listed.packets, [](const auto& packet) { return packet.dts && !packet.pts; });
}

std::optional<double> first_picture_from_listing(std::string_view listing) {
    const ListedTimes listed = listed_times(listing);
    if (listed.time_base <= 0 || listed.packets.empty()) {
        return std::nullopt;
    }
    const std::optional<long long> pts = listed.packets.front().pts;
    return pts ? std::optional(static_cast<double>(*pts) * listed.time_base) : std::nullopt;
}

std::optional<double> keyframe_interval_from_listing(std::string_view listing) {
    const ListedTimes listed = listed_times(listing);
    std::optional<long long> previous;
    std::optional<long long> last;
    std::uint64_t longest = 0;
    const auto include_interval = [&](long long start, long long end) {
        // Timestamps may cross zero and the distance may exceed INT64_MAX.
        if (end > start) {
            const auto ticks = static_cast<std::uint64_t>(end) - static_cast<std::uint64_t>(start);
            longest = std::max(longest, ticks);
        }
    };
    int keyframes = 0;
    for (const auto& [dts, pts, keyframe] : listed.packets) {
        // Prefer DTS (what MPEG-TS/PS seeks index by), falling back to PTS.
        const std::optional<long long> time = dts ? dts : pts;
        if (!time) {
            continue;
        }
        last = last ? std::max(*last, *time) : *time;
        if (!keyframe) {
            continue;
        }
        if (previous) {
            include_interval(*previous, *time);
        }
        previous = time;
        ++keyframes;
    }
    if (keyframes < 2 || listed.time_base <= 0) {
        return std::nullopt;
    }
    // Include the trailing partial interval after the last keyframe in the listing.
    include_interval(*previous, *last);
    return static_cast<double>(longest) * listed.time_base;
}

namespace {

// Runs FFmpeg `-f framecrc -` with optional input/output flags and returns stdout
// (or empty string on failure). Throws Cancelled if cancelled.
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

// Process-wide cache for seek_timing() keyed by file stamp and container seek mode.
std::mutex timings_mutex;
std::map<std::string, SeekTiming> timings;

std::string timing_key(const VideoInfo& info) {
    return platform::file_key(info.path) + (seeks_to_any_packet(info) ? "|any" : "|key");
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
    // Inspect the first 200 packets via framecrc to measure DTS/PTS lead and keyframe spacing.
    const std::string packets = framecrc_listing(ffmpeg, path, {"-c", "copy", "-frames:v", "200"}, cancel);
    SeekTiming timing;
    timing.lead = keyframe_lead_from_listing(packets);
    const bool any_packet = seeks_to_any_packet(info);
    if (packets_lack_pts(packets) || any_packet) {
        // Decode 1 frame in demux time base to find the exact PTS of frame 0 (needed when
        // packets lack PTS or for MPEG-TS/PS captures cut mid-GOP).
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
            // Keyframe interval > 200 packets (e.g. x264 default 250): scan first 3 keyframes
            // without decoding using the noise bitstream filter.
            interval = keyframe_interval_from_listing(framecrc_listing(
                ffmpeg, path, {"-c", "copy", "-bsf:v", "noise=drop=not(key)", "-frames:v", "3"}, cancel));
        }
        // Seek early by max keyframe interval + open-GOP lead + 0.1 s rounding margin
        // (or from start if fewer than 2 keyframes exist).
        timing.reach = interval ? *interval + timing.lead + 0.1 : std::numeric_limits<double>::infinity();
        logger.info(platform::path_text(path.filename()) + ": its container seeks to any packet; frames are sought " +
                    (interval ? format_fixed(timing.reach, 3) + " s early" : std::string("from its start")));
    }
    // Cache empty results too so unreadable files are not re-probed repeatedly.
    const std::lock_guard lock(timings_mutex);
    timings.emplace(key, timing);
    return timing;
}

SeekPoint seek_point(double seconds, double lead, double reach, double origin) {
    // FFmpeg's -ss already backs up ~0.13 s for B-frames (covering leads <= 0.1 s).
    // For larger open-GOP leads (e.g. VVenC 1.2 s) or packet-seeking containers (MPEG-TS/PS),
    // seek early by max(lead, reach) and trim the extra leading frames.
    constexpr double allowance = 0.1;
    const double early = std::min(seconds, std::max(lead > allowance ? lead : 0.0, reach));
    // In MPEG-TS/PS where audio precedes video, seeking before the first video frame shifts
    // FFmpeg's output timestamps to start at `origin`; fall back to seeking from 0.
    constexpr double spare = 0.1;
    if (origin > 0.0 && seconds - early < origin + spare) {
        return {0.0, std::max(0.0, seconds - origin)};
    }
    return {seconds - early, early};
}

double read_origin(const VideoInfo& info) {
    // FFmpeg 9.1 times MPEG-TS/PS frames from video start_offset when reading from 0,
    // whereas MKV/MP4 time them from container start (0).
    return seeks_to_any_packet(info) ? info.start_offset : 0.0;
}

SeekTiming seek_timing_at(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side,
                          long long frame, const CancelToken& cancel) {
    const VideoInfo& info = frame_video_info(comparison, side);
    SeekTiming timing = seek_timing(ffmpeg, info, cancel);
    if (!seeks_to_any_packet(info) || !std::isfinite(timing.reach) || comparison.fps <= 0 || frame < 0) {
        return timing;
    }
    // Verify that the keyframe landed on in MPEG-TS/PS is at or before `frame` (later GOPs
    // can be longer than the first 200 packets); double `reach` up to 3 times, else decode from 0.
    const double seconds = seek_seconds(info, frame, comparison.fps, timing.first_picture);
    for (int tries = 0; tries < 4; ++tries) {
        const SeekPoint start = seek_point(seconds, timing.lead, timing.reach, read_origin(info));
        if (start.seek <= 0.0) {
            return timing;
        }
        const std::string copied = framecrc_listing(ffmpeg, info.path, {"-c", "copy", "-frames:v", "1"}, cancel,
                                                    {"-ss", format_fixed(start.seek, 9)});
        if (copied.empty()) {
            return timing;  // probe failed: keep initial reach estimate
        }
        // Seconds after the seek point; nullopt if no keyframe follows.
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
