// When a video's pictures are shown and where a command must seek to start at
// one: for the stills (frame_extract.h) and FFmpeg's playback (video_playback.h).
#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

struct FrameComparison;  // frame_extract.h
enum class FrameSide;

// FFmpeg's input -ss for `frame`, counted from the video's first frame as
// the metrics count it (the file's start can come before it), an eighth of
// a frame early so that seeking lands on the frame and not the next. The
// first frame is at the video's start_offset, or at `first_picture`
// (SeekTiming's) where that is given.
double seek_seconds(const VideoInfo& info, long long frame, double fps,
                    std::optional<double> first_picture = std::nullopt);

// What seeking to a frame of a video needs to know of its packets (seek_timing).
struct SeekTiming {
    // How much earlier than they are shown the video's keyframes are decoded,
    // at most (s): the largest gap between a packet's presentation and
    // decoding times among its first 200 packets. An MP4's or MOV's seek
    // finds keyframes by their decoding time, so -ss can land this much late
    // (seek_point).
    double lead = 0.0;
    // Where FFmpeg puts the video's first decoded picture, in seconds from
    // the file's start as -ss counts them, for a video whose packets have no
    // presentation times (a VC-1 Blu-ray remux in Matroska): FFmpeg stamps
    // each picture with a later packet's decoding time, as the decoder holds
    // one back, so the first is a frame after the start the container states
    // (VideoInfo::start_offset), and a frame sought from that start would
    // come out as the one before. Likewise for an MPEG-TS or MPEG-PS (a
    // capture cut mid-GOP decodes its first picture at its first keyframe,
    // frames after its start). Nothing for another video whose packets have
    // them: its start_offset.
    std::optional<double> first_picture;
    // How much earlier -ss must go to land at or before the keyframe a frame
    // is decoded from, for a container whose seek lands on any packet, not a
    // keyframe (seeks_to_any_packet): decoding then starts at the next
    // keyframe after the landing, so the frame asked for came out as that
    // keyframe, or none in the last keyframe interval. The video's longest
    // keyframe interval among its first packets (keyframe_interval_from_listing)
    // plus the lead; infinity (from the video's start) where they show fewer
    // than two keyframes. 0 for other containers, which seek to keyframes.
    double reach = 0.0;

    bool operator==(const SeekTiming&) const = default;
};

// Whether FFmpeg's seek in `info`'s container lands on the packet at the
// time asked, keyframe or not: MPEG-TS and M2TS ("mpegts") and MPEG-PS
// ("mpeg": .mpg, .vob) have no keyframe index.
bool seeks_to_any_packet(const VideoInfo& info);

// The video's SeekTiming, read by `ffmpeg`: its first 200 packets (not
// decoded); for packets without presentation times, or an MPEG-TS or
// MPEG-PS, its first picture, decoded; and where its container seeks to any
// packet and those packets hold fewer than two keyframes, its first three
// keyframes (not decoded). Kept for each file (and how its container seeks)
// once found; nothing found (a lead of 0) where FFmpeg cannot read them.
// Throws Cancelled once `cancel` ends it.
SeekTiming seek_timing(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel = CancelToken());

// The video's SeekTiming if seek_timing has found it already, without
// reading the file (for the window's thread); nothing if not yet.
std::optional<SeekTiming> known_seek_timing(const VideoInfo& info);

// The SeekTiming to seek to `frame` (the video's own number) of `side` with:
// seek_timing's, and for a container that seeks to any packet, the reach made
// long enough for that frame: asked of FFmpeg (the first packet it copies
// from the seek is where decoding starts), doubled while past the frame,
// three times at most, then from the start. Throws as seek_timing does.
SeekTiming seek_timing_at(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side,
                          long long frame, const CancelToken& cancel = CancelToken());

// seek_timing's reading of FFmpeg's framecrc `listing` of the packets
// ("#tb 0: N/D", then "0, dts, pts, ..." a packet): the largest pts - dts
// in seconds, from packets that have both, at most 10 s; 0 for none.
double keyframe_lead_from_listing(std::string_view listing);

// Whether that listing has a packet without a presentation time (FFmpeg's
// smallest 64-bit number) but with a decoding time.
bool packets_lack_pts(std::string_view listing);

// The time of the first picture in FFmpeg's framecrc `listing` of decoded
// pictures ("#tb 0: N/D", then "0, dts, pts, ..."), in seconds; nothing
// where it has none with a time.
std::optional<double> first_picture_from_listing(std::string_view listing);

// The longest keyframe interval in FFmpeg's framecrc `listing` of packets (a
// keyframe: no "F=" flags, or odd ones), in seconds by the keyframes'
// decoding times (their presentation times where they have none): between
// two listed keyframes, or from the last one to the last packet listed, as
// that interval is at least so long. Nothing for fewer than two keyframes.
std::optional<double> keyframe_interval_from_listing(std::string_view listing);

// Where a command starts, to give the frames from `seconds` (seek_seconds)
// on of a video whose keyframes are decoded up to `lead` seconds before they
// are shown, and whose seek must go `reach` seconds earlier to land before
// the frame's keyframe (SeekTiming's): the time for -ss, and how long after
// it the frames to give start (a trim filter's start, first in the filters,
// by the frames' times: before a filter that numbers them anew) where -ss
// must seek earlier. A seek that would land before the video's first picture
// is made from the file's start, the frames timed from `origin` on (FFmpeg's
// commands: read_origin).
struct SeekPoint {
    double seek = 0.0;
    double skip = 0.0;
};
SeekPoint seek_point(double seconds, double lead, double reach = 0.0, double origin = 0.0);

// Where, on the clock -ss counts by, FFmpeg times the first frame of `info`'s
// video read from before it (-ss 0 or none): an MPEG-TS's or MPEG-PS's
// video's start_offset (its frames are timed from its own first one, not from
// an earlier sound's start), else 0 (their own times).
double read_origin(const VideoInfo& info);

// The trim filter that drops the frames before `start` (SeekPoint::skip), or
// nothing for none.
std::optional<std::string> trim_filter(const SeekPoint& start);

// The filter that gives a raw stream's frames from number `frame` on. It has no
// timestamps for -ss to seek by: FFmpeg would ignore -ss and start at its first
// frame. So it is decoded from its start, and its frames are counted.
std::string raw_stream_start_filter(long long frame);

// Whether a video's frames are found by counting from its start rather than by a seek and a time: a raw
// stream, or a file whose packets repeat timestamps (decode_facts.h's timestamps_repeat_early, asked of
// `ffmpeg`), where two pictures on one time would put the wrong one at a frame.
bool counted_from_start(const std::string& ffmpeg, const VideoInfo& info);

}  // namespace vml
