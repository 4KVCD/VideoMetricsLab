// Video metadata probing, packet inspection, and frame counting via ffprobe.
#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include <string_view>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

// Thrown when ffprobe fails to inspect a file; what() explains why.
class ProbeError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Builds the standard ffprobe command prefix. Passes `-export_side_data film_grain`
// to prevent FFmpeg 9.0's VVC decoder from crashing when synthesizing chroma grain
// onto a 4:0:0 frame during initial stream probing.
std::vector<std::string> ffprobe_command_start(const std::string& ffprobe);

// Input options that disable initial stream analysis for packet-listing/copying
// commands (~0.25-0.35 s faster on 1080p H.264 MKV). Never use for probe_video()
// because Matroska files lose start_time without stream analysis.
std::vector<std::string> no_stream_analysis();

// Returns true if ffprobe's CSV frame listing (`frame=width,height`) contains
// any frame differing from `width` x `height`.
bool listed_sizes_differ(std::string_view listed, int width, int height);

// Returns true if `info` is a candidate for soft 3:2 pulldown (timed MPEG-2,
// VC-1, or H.264 with a field-order tag at 30/60 or NTSC 29.97/59.94 fps) so
// we avoid decoding initial frames of ordinary progressive H.264.
bool may_have_soft_pulldown(const VideoInfo& info, std::string_view field_order);

// Returns true if ffprobe's `frame=repeat_pict` CSV listing shows a soft 3:2
// pulldown cadence (>= 6 frames, values 0 or 1, with 1/3 to 2/3 repeating).
bool lists_soft_pulldown(std::string_view listed);

// Parses ffprobe CSV timestamps (one per line) in order; returns std::nullopt
// if any line is "N/A" or non-numeric.
std::optional<std::vector<long long>> listed_timestamps(std::string_view listed);

// Returns the minimum numeric timestamp from ffprobe's `packet=pts_time` CSV
// (skipping "N/A"), or std::nullopt if none.
std::optional<double> earliest_listed_time(std::string_view listed);

// Returns true if stored packet timestamps are strictly monotonic (indicating
// decoding-order timestamps on a reordered stream rather than presentation times).
bool stamps_rise_as_stored(const std::vector<long long>& packet_stamps);

// Returns true if decoded picture timestamps go backwards in display order
// (indicating broken presentation timestamps).
bool stamps_go_back_as_shown(const std::vector<long long>& picture_stamps);

// Probes `path` via `ffprobe`. Throws ProbeError on failure or if packet
// timestamps are in decoding order (unusable for frame ordering).
VideoInfo probe_video(const std::filesystem::path& path, const std::string& ffprobe);

// Controls whether missing video bitrates are estimated immediately by reading
// an initial packet sample (`now`) or deferred to sampled_video_rate() (`later`,
// leaving an estimate from container/audio rates in the meantime).
enum class RateSample { now, later };

// Cached probe outputs from a RateSample::later call so sampled_video_rate()
// only needs to read packets rather than re-probing container streams.
struct ProbeForRateSample {
    std::string probe;
    std::optional<std::string> writer;
};

// Optional callback invoked concurrently alongside packet inspection once
// stream metadata is known.
using AlongsideProbe = std::function<void(const VideoInfo& probed, const CancelToken& cancel)>;

// Cancellable overload of probe_video(). Populates `for_sample` when using
// RateSample::later and needs_rate_sample() is true. Runs `alongside` callbacks
// in parallel with initial packet reads (skipped for raw streams and AV2) and
// waits for them to finish before returning or throwing. Throws ProbeError or Cancelled.
VideoInfo probe_video(const std::filesystem::path& path, const std::string& ffprobe, const CancelToken& cancel,
                      RateSample sample = RateSample::now, ProbeForRateSample* for_sample = nullptr,
                      const std::vector<AlongsideProbe>& alongside = {});

// Returns true if a video probed with RateSample::later can refine its bitrate
// via sampled_video_rate() (no stated video bitrate and not a raw stream).
bool needs_rate_sample(const VideoInfo& info);

// Refines a video's bitrate by sampling initial packets using saved `read`
// metadata from probe_video(). Returns std::nullopt if packets cannot be read.
// Throws Cancelled.
std::optional<VideoInfo> sampled_video_rate(const std::filesystem::path& path, const ProbeForRateSample& read,
                                            const std::string& ffprobe, const CancelToken& cancel);

// Extracts a raw stream's header-stored frame rate from ffprobe's reported
// r_frame_rate when probed with a sentinel override rate, or std::nullopt.
std::optional<double> stored_frame_rate(std::string_view codec_name, double reported);

// Reads the frame rate stored in a raw stream's headers, returning std::nullopt
// if absent or unverified (never FFmpeg's 25 fps fallback). Throws Cancelled.
std::optional<double> frame_rate_in_stream(const VideoInfo& info, const std::string& ffprobe,
                                           const CancelToken& cancel);

// Completes a raw stream's VideoInfo by counting its frames and applying its
// header frame rate (or marking frame_rate_unknown). Throws ProbeError or Cancelled.
VideoInfo raw_stream_as_found(VideoInfo info, const std::string& ffprobe, const CancelToken& cancel,
                              long long end = 0, std::string* prefix = nullptr);

// Completes a raw stream's VideoInfo using an explicit `fps`, counting frames
// without decoding and deriving duration and bitrate. Throws ProbeError or Cancelled.
VideoInfo timed_raw_stream(VideoInfo info, double fps, const std::string& ffprobe,
                           const CancelToken& cancel = CancelToken(), long long end = 0,
                           std::string* prefix = nullptr);

// Parses a user-entered frame rate as an exact integer fraction ("24000/1001",
// numerator/denominator < 2^53) or decimal ("23.976"), or std::nullopt.
std::optional<double> typed_frame_rate(const std::string& text);
// Bounds for user-entered frame rates to reject typos before passing to FFmpeg.
inline constexpr double lowest_typed_frame_rate = 0.001;
inline constexpr double highest_typed_frame_rate = 10000;

// Returns the container-stated frame count (stream metadata or Matroska
// NUMBER_OF_FRAMES, which may be stale after stream copies), or std::nullopt.
std::optional<long long> stated_frame_count(const std::filesystem::path& path, const std::string& ffprobe,
                                            const CancelToken& cancel);

// Counts all packets in the primary video stream without decoding.
long long count_video_packets(const std::filesystem::path& path, const std::string& ffprobe,
                              const CancelToken& cancel);

// Returns the end timestamp (pts + duration) of the last video frame by seeking
// to `stated_end - 10s`, or std::nullopt if no packet timestamps are available.
std::optional<double> last_frame_end(const std::filesystem::path& path, double stated_end, const std::string& ffprobe,
                                     const CancelToken& cancel);

// Returns the timeline start_time of the first video frame (e.g., MPEG-TS PTS
// offset or MP4 edit list), or std::nullopt.
std::optional<double> video_start_time(const std::filesystem::path& path, const std::string& ffprobe,
                                       const CancelToken& cancel);

// Returns the timeline origin from which `video`'s length_seconds is measured
// (0/lead_in for Matroska, `start_time` for other containers), or std::nullopt.
std::optional<double> length_counts_from(const VideoInfo& video, std::optional<double> start_time);

// Returns the maximum `pts_time + duration_time` from ffprobe's packet CSV,
// or std::nullopt if no packet has a timestamp.
std::optional<double> latest_packet_end(std::string_view listed);

// Extracts a trustworthy container-stated frame count from ffprobe JSON:
// MP4/MOV sample counts (excluding AVI's dummy-frame counts) or Matroska
// NUMBER_OF_FRAMES when not written by FFmpeg (Lavf). Returns std::nullopt otherwise.
std::optional<long long> trusted_frame_count_in(std::string_view probe_json);

// Returns the number of decoded frames implied by trusted_frame_count_in(),
// minus any unshown leading packets among the first 64 (returns std::nullopt
// if untrusted or if all 64 leading packets are unshown).
std::optional<long long> trusted_frame_count(const std::filesystem::path& path, const std::string& ffprobe,
                                             const CancelToken& cancel);

// Adjusts a `stated` packet count by subtracting unshown leading packets in
// `first_listed` (the first 64 packets from shown_video_packets_in's format).
std::optional<long long> stated_count_shown(long long stated, std::string_view first_listed);

// Counts deliverable (shown) video packets from ffprobe's
// `packet=pts,dts,flags:format=format_name` CSV: excludes discarded packets and
// untimed Matroska open-GOP leading packets, while preserving DTS-only Matroska
// VFW tracks and untimed AVI/elementary stream packets.
long long shown_video_packets_in(std::string_view listed);

// Counts all deliverable video packets in `path` without decoding.
long long count_shown_video_packets(const std::filesystem::path& path, const std::string& ffprobe,
                                    const CancelToken& cancel);

// Returns true if `path` is a raw `.yuv` file requiring explicit size, pix_fmt, and fps.
bool is_raw_yuv(const std::filesystem::path& path);

// Probes a raw `.yuv` file (FFmpeg rawvideo) using explicit `size` ("1920x1080"),
// `pix_fmt`, and `fps`, deriving frame count, duration, and bitrate. Throws
// ProbeError or Cancelled.
VideoInfo probe_raw_yuv(const std::filesystem::path& path, const std::string& size, const std::string& pix_fmt,
                        double fps, const std::string& ffprobe, const CancelToken& cancel = CancelToken());

// Per-stream byte counts and container overhead fraction (0..0.5) measured
// over the first `seconds` of a file.
struct PacketSample {
    std::map<int, long long> bytes;
    double overhead = 0.0;
    double seconds = 0.0;  // sampled duration (clamped to file duration)
};

// Chooses how many seconds to read for a PacketSample (~16 MB, clamped to 5..120 s).
int packet_sample_seconds(long long bits_per_second);

// Parses ffprobe `-print_format json -show_format -show_streams` into VideoInfo.
// Estimates missing video bitrate from file size minus container/other streams
// (using `sample` when provided, else stated audio rates). `writing_app` gates
// Matroska statistic validation (only needed for FFmpeg-written files). Throws
// ProbeError if unparseable or no video stream is present.
VideoInfo video_info_from_probe(const std::filesystem::path& path, std::string_view probe_json,
                                const std::optional<PacketSample>& sample = std::nullopt,
                                const std::optional<std::string>& writing_app = std::nullopt);

// Parses ffprobe `packet=stream_index,size,pos` CSV into a PacketSample.
PacketSample packet_sample_from_csv(std::string_view packets, double seconds);

}  // namespace vml
