// HandBrake-style black-bar detection (letterbox and pillarbox; see black_bars_rule.h):
// samples 10 preview frames across the video, checks each line for dark, uniform
// bars (rejecting bright details on black such as packed alpha mattes), and takes
// the median per edge. Previews decode keyframes in-process concurrently using the
// app's own decoders (VVdeC for VVC, splot for AV2, with sequential fallback when
// keyframes are unavailable), and both videos in a pair are scanned in parallel.
// Results and content-based picture placements are cached in memory and persisted
// in black_bars.json alongside saved scores.
#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "vml/black_bars_rule.h"
#include "vml/cancel.h"
#include "vml/picture_placement.h"
#include "vml/video.h"

namespace vml {

// Thrown when black-bar detection fails; what() describes the reason.
class CropDetectError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Configures persistent storage for black-bar results. `store` is queried on
// each access so relocating the storage directory takes effect immediately;
// an empty callback keeps results in memory only. Set `writes = false` to read
// cached entries without writing (used by CLI --no-save).
void set_crop_store(std::function<std::filesystem::path()> store, bool writes = true);

// Cache filename stored beside the saved scores.
inline constexpr std::string_view black_bars_file = "black_bars.json";

// Clears the in-process cache so the next lookup reloads from disk (called
// when clearing saved results).
void forget_crop_answers();

// Evicts one video's cached crop from memory and disk (e.g., after GPU
// decoding is distrusted and detection must be redone on the CPU).
void forget_crop_answer(const VideoInfo& info);

// Cached black-bar detection result for a single video.
struct CropAnswer {
    CropBox box;
    // Per-preview measurements used to decide `box`; absent in legacy cache entries.
    std::optional<BarFindings> findings;
    std::string found_utc;  // UTC timestamp (utc_text); empty in legacy entries
    double seconds = 0.0;   // detection wall time in seconds
};

// Returns the cached CropAnswer for `info`, checking memory first and then
// reloading from disk (a child process may have populated it), or std::nullopt.
std::optional<CropAnswer> kept_crop_answer(const VideoInfo& info);

// Detects the active picture CropBox for `info`. `hwaccel` selects the decoder
// for speed. When VideoInfo::scaled_to is set, previews are scaled with
// `scale_algorithm` before detection and the result is not cached. Throws
// CropDetectError on failure, Cancelled on cancellation, or VideoSizeChanged
// if FFmpeg reconfigured its filter graph mid-sample.
CropBox detect_crop(const std::string& ffmpeg, const VideoInfo& info, const CancelToken& cancel,
                    const std::optional<std::string>& hwaccel, const std::string& scale_algorithm);

// Returns true if black bars should be sampled via the app's own decoder
// (codecs listed in app_decoders.h, excluding raw streams) rather than FFmpeg's
// codec decoder (e.g., FFmpeg's VVC decoder fails on 10-bit VVenC --fga 3).
// Individual previews that fail in-app fall back to FFmpeg when supported.
bool samples_through_the_app(const VideoInfo& info);

// Progress of an in-flight black-bar detection in this process. `began` is set
// once a shared decoder slot is acquired.
struct DetectionProgress {
    int done = 0;
    int total = 0;
    std::chrono::steady_clock::time_point began{};
};

// Returns progress for an active detect_crop() on `path` (the furthest if
// multiple are running), or std::nullopt if none is active.
std::optional<DetectionProgress> detection_progress(const std::filesystem::path& path);

// Detects black bars for both videos in parallel.
std::pair<CropBox, CropBox> detect_pair(const std::string& ffmpeg, const VideoInfo& source,
                                        const VideoInfo& distorted, const CancelToken& cancel,
                                        const std::optional<std::string>& source_hwaccel,
                                        const std::optional<std::string>& distorted_hwaccel,
                                        const std::string& scale_algorithm);

// Aligns detected source and distorted crop boxes to their common picture on
// even coordinates (compensating for soft bar edges that shift a box by a row).
// Handles full-frame encodes, pre-cropped encodes (with or without thin dark
// borders), and scaled encodes. When resolutions differ by an exact ratio
// (e.g., 3840x2160 vs 2560x1440), scales the test box by that exact ratio so
// rows align cleanly; otherwise aligns within one pixel of the larger video.
// Already-matching or unrelated boxes are left unchanged.
std::pair<std::optional<CropBox>, std::optional<CropBox>> common_picture(const VideoInfo& source,
                                                                         const VideoInfo& distorted,
                                                                         std::optional<CropBox> source_crop,
                                                                         std::optional<CropBox> distorted_crop);

// Returns the crop applied to the test video in Source-only mode: none unless
// the test video has an odd dimension, in which case the trailing odd line is
// trimmed so it matches the even-sized source crop without 1-pixel stretching.
std::optional<CropBox> test_crop_beside_source_box(const CropBox& source_box, const VideoInfo& test);

// Converts manual `edges` into a CropBox for `video` (using scaled_to if set),
// returning std::nullopt if nothing is cropped. Dimensions are rounded down to
// even (so 0:0:0:0 still trims an odd trailing line). Throws CropEntryError
// naming `which` (e.g., "the source") if any edge is negative or odd (to avoid
// silent 4:2:0 chroma shifts) or if the remaining picture is smaller than 16x16.
std::optional<CropBox> box_from_edges(const CropEdges& edges, const VideoInfo& video, std::string_view which);

// Converts a CropBox back into per-edge margins (rounded down to even) for `video`.
CropEdges edges_of_box(const CropBox& box, const VideoInfo& video);

// Parses CLI crop syntax "top:bottom:left:right" (HandBrake order) into
// non-negative integers, or std::nullopt if invalid.
std::optional<CropEdges> parse_crop_edges(std::string_view text);

// Formats CropEdges as "top:bottom:left:right" (e.g., "22:22:0:0").
std::string crop_edges_text(const CropEdges& edges);

// Resolves the source video's crop for a resolution test: manual edges if set,
// detected box for Auto/Source-only, or std::nullopt for None.
std::optional<CropBox> source_own_crop(const CropChoice& choice, const std::string& ffmpeg, const VideoInfo& source,
                                       const CancelToken& cancel, const std::optional<std::string>& hwaccel,
                                       const std::string& scale_algorithm);

// Thrown when a user-supplied crop cannot be applied to a video (box_from_edges).
struct CropEntryError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// Resolves source and distorted crops according to `choice`:
// - none: neither cropped.
// - automatic: detects both (detect_pair) and aligns via crops_placed.
// - source_only: detects source and aligns against the test frame via crops_placed.
// - manual: converts user edges via box_from_edges without detection.
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_for(const CropChoice& choice, const std::string& ffmpeg,
                                                                    const VideoInfo& source,
                                                                    const VideoInfo& distorted,
                                                                    const CancelToken& cancel,
                                                                    const std::optional<std::string>& source_hwaccel,
                                                                    const std::optional<std::string>& distorted_hwaccel,
                                                                    const std::string& scale_algorithm);

// Computes comparison crops from already-detected boxes (Auto or Source-only):
// applies source_box to both sides in resolution tests, uses
// test_crop_beside_source_box for Source-only, and common_picture for Auto.
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_from_detected(CropMode mode, bool resolution_test,
                                                                              const VideoInfo& source,
                                                                              const VideoInfo& test,
                                                                              const CropBox& source_box,
                                                                              const std::optional<CropBox>& test_box);

// Returns true if crops_placed() needs to decode frames to disambiguate where
// the test picture sits inside the source frame (picture_placement.h).
bool placed_by_content(CropMode mode, const VideoInfo& source, const VideoInfo& test, const CropBox& source_box,
                       const std::optional<CropBox>& test_box);

// Refines crops_from_detected() (non-resolution tests) when the test video was
// pre-cropped differently from the source's detected box (e.g., kept a thin dark
// edge, cropped into the picture, or shifted by a few lines). When geometry alone
// leaves multiple candidate placements (placed_by_content), decodes frames to pick
// the best match (cached per pair alongside black_bars.json). Falls back to
// crops_from_detected() if frames are inconclusive (logging a warning unless the
// test already fits the source box). Throws Cancelled.
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_placed(
    CropMode mode, const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& test,
    const CropBox& source_box, const std::optional<CropBox>& test_box, const CancelToken& cancel,
    const std::optional<std::string>& source_hwaccel, const std::optional<std::string>& test_hwaccel,
    const std::string& scale_algorithm);

// Computes comparison crops from per-file detected boxes (either may be absent
// if detection failed). Uses crops_placed() when no frame decoding is needed or
// `ffmpeg` is provided; otherwise falls back to crops_from_detected(). Used by
// Frame Compare for unscored videos. Throws Cancelled.
std::pair<std::optional<CropBox>, std::optional<CropBox>> crops_of_files(
    CropMode mode, const VideoInfo& source, const VideoInfo& test, const std::optional<CropBox>& source_box,
    const std::optional<CropBox>& test_box, const std::string* ffmpeg = nullptr, const CancelToken* cancel = nullptr);

// Computes how much the compared test picture is shifted relative to the
// source's detected box (for Auto and Source-only modes). Returns std::nullopt
// for other modes, uncropped sources, or if the source's box is not cached.
std::optional<PictureShift> compared_picture_shift(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                                                   const std::optional<CropBox>& source_crop,
                                                   const std::optional<CropBox>& test_crop);

// Returns true if crops_of_files() will decode video frames for these boxes
// (so UI callers can move the call off the main thread).
bool crops_need_pictures(CropMode mode, const VideoInfo& source, const VideoInfo& test,
                         const std::optional<CropBox>& source_box, const std::optional<CropBox>& test_box);

}  // namespace vml
