// Content-based video fingerprinting for saved-score lookup (metric_cache.h),
// allowing renamed, moved, copied, or remuxed files to retain cached scores.
//
// Three tiers, ordered by cost:
// - sampled_file_hash: file size plus evenly sampled byte windows (a few MB
//   total). Matches identical files across moves/renames; confirmed by stream
//   fingerprint (or size+mtime within 2 s when no stream fingerprint exists)
//   so mid-file corruption cannot slip through.
// - video_fingerprint: stream properties (codec, resolution, pix_fmt, fps,
//   resolved colors, integer duration) plus a digest of 5 decoded frames.
//   Survives container remuxes; used as a ~1-2 s pre-check before confirming
//   with stream_fingerprint.
// - stream_fingerprint: byte-exact hash of shown coded picture units (VCL NALUs
//   for H.264/HEVC/VVC, frame/header/tile OBUs for AV1, raw packets for other
//   codecs) combined with resolved color, size, and SAR. Invariant to container
//   remuxing, parameter-set rewriting, and SEI changes, while distinguishing
//   edit-list trims and any re-encode. Prefix-only mode (first N packets) gives
//   a fast pre-filter.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/video.h"

namespace vml {

// Returns the sampled file hash, or std::nullopt if unreadable.
std::optional<std::string> sampled_file_hash(const std::filesystem::path& file);

// Computes 5 sample timestamps (at 1/6..5/6 of integer duration, centered on
// frame midpoints so container timestamp rounding hits the same frame).
std::vector<double> fingerprint_times(double duration, double fps);

// Computes the video fingerprint for `file` using `info` and `ffmpeg`, or
// std::nullopt on decode failure or cancellation.
std::optional<std::string> video_fingerprint(const std::filesystem::path& file, const VideoInfo& info,
                                             const std::string& ffmpeg, const CancelToken& cancel = {});

// Computes the stream fingerprint for the first `packets` packets (0 = entire
// stream). Returns "" for raw uncompressed video (.yuv/.y4m), or std::nullopt
// on read failure or cancellation.
std::optional<std::string> stream_fingerprint(const std::filesystem::path& file, const VideoInfo& info,
                                              const std::string& ffmpeg, int packets = 0,
                                              const CancelToken& cancel = {});

// Stream fingerprint schema version (mismatched saved entries are recomputed):
// 2: excludes edit-list-trimmed packets; 3: includes resolved color; 4: includes
// picture dimensions and pixel aspect ratio.
constexpr int stream_fingerprint_format = 4;

// SHA-256 of an empty byte stream (returned when filters emit no picture bytes,
// e.g., cover art misread as AV1; treated as invalid).
inline constexpr std::string_view digest_of_nothing =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

// Formats a stream fingerprint from its raw picture SHA-256 `digest` and `info`.
std::string stream_fingerprint_of(const std::string& digest, const VideoInfo& info, int packets);

// Builds the FFmpeg command executed by stream_fingerprint().
std::vector<std::string> stream_fingerprint_command(const std::filesystem::path& file, const std::string& codec,
                                                    const std::string& ffmpeg, int packets);

// Factory returning a stream-fingerprinter callback for metric_cache.h.
std::function<std::optional<std::string>(const std::filesystem::path&, int, const CancelToken&)>
stream_fingerprinter_using(std::string ffmpeg, std::string ffprobe);

// Factory returning a video-fingerprinter callback for metric_cache.h.
std::function<std::optional<std::string>(const std::filesystem::path&, const CancelToken&)>
fingerprinter_using(std::string ffmpeg, std::string ffprobe);

}  // namespace vml
