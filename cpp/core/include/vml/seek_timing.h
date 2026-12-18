// Frame timestamp and seek-offset calculations for accurate FFmpeg seeking in
// still extraction (frame_extract.h) and playback (video_playback.h).
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

struct FrameComparison;  // frame_extract.h
enum class FrameSide;

// Computes FFmpeg input `-ss` (seconds) for 0-based `frame`, backing up by 1/8
// frame to avoid landing on the next frame. Uses `first_picture` (from
// SeekTiming) if provided, otherwise `info.start_offset`.
double seek_seconds(const VideoInfo& info, long long frame, double fps,
                    std::optional<double> first_picture = std::nullopt);

// Packet-level timing properties needed to seek accurately into a video.
struct SeekTiming {
    // Maximum (PTS - DTS) in seconds across the first 200 packets. MP4/MOV seek
    // indexes by DTS, so `-ss` can overshoot by up to this amount (seek_point()).
    double lead = 0.0;
    // Actual timestamp (in `-ss` seconds) of the first decoded frame when it
    // differs from VideoInfo::start_offset (e.g. MKV VC-1 streams lacking PTS
    // or mid-GOP MPEG-TS/PS captures). Nullopt when start_offset is accurate.
    std::optional<double> first_picture;
    // Extra seek-back margin (seconds) for containers without keyframe indexes
    // (seeks_to_any_packet()): longest keyframe interval + lead, or +inf if
    // fewer than two keyframes appear in the probe window. 0 for indexed containers.
    double reach = 0.0;

    bool operator==(const SeekTiming&) const = default;
};

// True for containers lacking a keyframe index (MPEG-TS/M2TS, MPEG-PS), where
// FFmpeg's `-ss` lands on any packet and decoding starts at the next keyframe.
bool seeks_to_any_packet(const VideoInfo& info);

// Probes and caches SeekTiming for `info` using `ffmpeg` (inspecting the first
// 200 packets, plus the first decoded frame for no-PTS/MPEG-TS/PS streams and
// up to three keyframes if needed for unindexed containers). Returns default
// SeekTiming if probing fails. Throws Cancelled on cancellation.
SeekTiming seek_timing(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel = CancelToken());

// Returns cached SeekTiming for `info` without running FFmpeg, or nullopt if not yet probed.
std::optional<SeekTiming> known_seek_timing(const VideoInfo& info);

// Returns SeekTiming tuned for seeking to `frame` on `side`: starts from
// seek_timing(), and for unindexed containers doubles `reach` (up to 3 times,
// then falls back to start of file) until FFmpeg lands at or before `frame`.
SeekTiming seek_timing_at(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side,
                          long long frame, const CancelToken& cancel = CancelToken());

// Parses FFmpeg `framecrc` packet output ("#tb 0: N/D", "0, dts, pts, ...") and
// returns the maximum (PTS - DTS) in seconds, capped at 10 s (0 if none).
double keyframe_lead_from_listing(std::string_view listing);

// True if `listing` contains any packet with a valid DTS but missing PTS (AV_NOPTS_VALUE).
bool packets_lack_pts(std::string_view listing);

// Returns the timestamp (seconds) of the first decoded picture in a `framecrc`
// listing, or nullopt if none has a valid timestamp.
std::optional<double> first_picture_from_listing(std::string_view listing);

// Returns the longest keyframe interval (seconds, by DTS or PTS) in a `framecrc`
// packet listing (including trailing distance to the last packet), or nullopt if
// fewer than two keyframes are present.
std::optional<double> keyframe_interval_from_listing(std::string_view listing);

// Split seek position: `-ss` input seek time plus post-seek `skip` duration for
// a leading trim filter when `-ss` had to back up by `lead`/`reach`. Seeks that
// would land before the first picture start from 0 using `origin` (read_origin()).
struct SeekPoint {
    double seek = 0.0;
    double skip = 0.0;
};
SeekPoint seek_point(double seconds, double lead, double reach = 0.0, double origin = 0.0);

// Timestamp origin on the `-ss` clock when reading from the start of `info`:
// `start_offset` for MPEG-TS/PS (video frames start at their own offset rather
// than earlier audio), 0 for all other containers.
double read_origin(const VideoInfo& info);

// Builds a `trim` filter string dropping frames before `start.skip`, or nullopt if 0.
std::optional<std::string> trim_filter(const SeekPoint& start);

// Builds a filter selecting frames from `frame` onward for raw bitstreams that
// lack timestamps (where `-ss` is ignored).
std::string raw_stream_start_filter(long long frame);

// True if frames must be located by counting from the start rather than seeking
// by timestamp (raw bitstreams or files with repeated early packet timestamps).
bool counted_from_start(const std::string& ffmpeg, const VideoInfo& info);

}  // namespace vml
