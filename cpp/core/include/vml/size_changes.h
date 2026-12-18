// Handling mid-stream resolution or format changes (e.g. adaptive-resolution
// encodes or mid-stream colour-tag flips).
//
// When FFmpeg logs "Reconfiguring filter graph" or a built-in GPU decoder
// reports a mid-stream change, the pass aborts with VideoSizeChanged, marks
// the affected video with a fixed scale target (SizeChangeMarks), and restarts
// in software decode (since GPU decoders do not always report format/bit-depth
// changes). Marked videos are cached for the process lifetime (while unmodified).
// Videos that reconfigure at their original size keep their original size target.
#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "vml/video.h"

namespace vml {

// Sentinel `new_size` value indicating a mid-stream format change at the same dimensions.
inline constexpr std::pair<int, int> same_size{0, 0};

// Thrown when FFmpeg reconfigures its filter graph mid-stream or a built-in
// decoder detects a mid-stream size/format change. `video` identifies the
// stream when known (nullopt when one FFmpeg decoded both); `new_size` holds
// the new dimensions if reported (or `same_size`).
class VideoSizeChanged : public std::runtime_error {
public:
    explicit VideoSizeChanged(std::optional<std::filesystem::path> video = std::nullopt,
                              std::optional<std::pair<int, int>> new_size = std::nullopt)
        : VideoSizeChanged("FFmpeg rebuilt its filters partway through the video", std::move(video), new_size) {}
    VideoSizeChanged(const std::string& message, std::optional<std::filesystem::path> video,
                     std::optional<std::pair<int, int>> new_size = std::nullopt)
        : std::runtime_error(message), video_(std::move(video)), new_size_(new_size) {}

    const std::optional<std::filesystem::path>& video() const { return video_; }
    const std::optional<std::pair<int, int>>& new_size() const { return new_size_; }

private:
    std::optional<std::filesystem::path> video_;
    std::optional<std::pair<int, int>> new_size_;
};

// True if an FFmpeg stderr line reports filter graph reconfiguration.
bool filters_rebuilt(std::string_view ffmpeg_line);

// Extracts the dimensions from the first filter-rebuild line in `ffmpeg_output`,
// or returns `same_size` if FFmpeg reported an hwaccel/bit-depth change only.
std::optional<std::pair<int, int>> rebuilt_size(std::string_view ffmpeg_output);

// Thread-safe flag tracking whether a watched FFmpeg process reconfigured its filters.
class FilterRebuild {
public:
    void note(std::string_view ffmpeg_line);
    explicit operator bool() const { return rebuilt_; }
    // Dimensions from the first rebuild line, if reported.
    std::optional<std::pair<int, int>> size() const;

private:
    std::atomic<int> width_{0};
    std::atomic<int> height_{0};
    std::atomic<bool> size_known_{false};
    std::atomic<bool> rebuilt_{false};
};

// Creates a ProcessOptions::on_error_line callback forwarding lines to `rebuild`.
std::function<void(std::string_view)> rebuild_watcher(std::shared_ptr<FilterRebuild> rebuild);

// FFmpeg `-loglevel` needed to observe info-level filter reconfigurations while
// tagging each line's severity so error_lines_of() can filter to errors only.
inline constexpr const char* watched_log_level = "level+info";

// Extracts error-and-worse lines from `watched_log_level` FFmpeg stderr,
// stripping severity prefixes and non-deterministic details (repeatable_ffmpeg_text).
std::string error_lines_of(std::string_view error_output);

// Target dimensions for scaling a size-changing test video: source width with
// even height preserving `test`'s aspect ratio (so cropped encodes aren't stretched).
std::pair<int, int> size_change_target(const VideoInfo& test, const VideoInfo& source);

// Applies cached mid-stream size-change marks (or `coded_at_another_size`) to
// `source` and `test` before starting a pass.
void mark_size_changes(VideoInfo& source, VideoInfo& test);

// Human-readable reason `scaled` requires software decode (size change,
// same-size format change, or header/coded size mismatch).
std::string what_changes(const VideoInfo& scaled);

// Tracks and escalates mid-stream size-change marks across retries of a pair.
// When a single FFmpeg decoded both videos and the culprit is unknown, tries
// marking `test` first, then `source` alone, then both.
class SizeChangeMarks {
public:
    SizeChangeMarks(VideoInfo& source, VideoInfo& test);

    // Marks the next candidate video after `changed`, logging the scale target.
    // Returns a status reason for decoding_again_status(), or nullopt if all
    // candidates have already been tried.
    std::optional<std::string> after(const VideoSizeChanged& changed, const std::string& scale_algorithm);

    // Persists marked videos in the process-wide cache after a pass completes.
    void finished() const;

private:
    std::string mark(VideoInfo& video, std::optional<std::pair<int, int>> new_size, const std::string& scale_algorithm);

    VideoInfo& source_;
    VideoInfo& test_;
    bool test_guessed_ = false;  // true if `test_` was marked speculatively (single FFmpeg)
};

// Error messages for unsupported mid-stream size/format changes.
inline constexpr const char* size_change_in_resample_test =
    "The video's picture size or format changes partway through; a resolution round-trip test needs a video of one "
    "size and format.";
inline constexpr const char* size_change_unfixed =
    "FFmpeg rebuilt its filters partway through the videos even with each scaled to one size; they cannot be "
    "compared";

}  // namespace vml
