// Still-frame PNG extraction for Video Compare: applies the same crop and
// scaling as metric scoring, plus display color conversion (PreviewColorSettings).
#pragma once

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "vml/cancel.h"
#include "vml/colour.h"
#include "vml/geometry.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/seek_timing.h"
#include "vml/video.h"

namespace vml {

// Which video in a comparison pair to extract from.
enum class FrameSide { source, distorted };

// HDR-to-SDR conversion mode for 8-bit SDR preview rendering: follow the OS
// display HDR state, always tone-map to 100-nit SDR (assuming PQ if untagged),
// or pass through unmanaged.
enum class PreviewColorMode { display_aware, hdr_to_sdr, unmanaged };

// Converts between PreviewColorMode and settings strings ("display_aware",
// "hdr_to_sdr", "unmanaged"; unknown strings default to display_aware).
std::string_view preview_color_mode_value(PreviewColorMode mode);
PreviewColorMode preview_color_mode_from(std::string_view value);

// Preview color settings combining the user's mode with Windows display HDR
// state when available.
struct PreviewColorSettings {
    PreviewColorMode mode = PreviewColorMode::display_aware;
    std::optional<bool> display_hdr_enabled;
    std::optional<double> display_sdr_white_nits;

    // Target SDR white level in nits: Windows SDR content brightness (clamped
    // to 40..1000 nits) when display-aware and HDR is enabled; otherwise 100.
    double target_nits() const;
    // Cache key capturing all color settings that affect rendered pixels.
    std::string cache_token() const;
    bool operator==(const PreviewColorSettings&) const = default;
};

// Thrown when still-frame extraction fails; what() explains why.
class FrameExtractError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Geometry and stream metadata for comparing frames side by side (independent
// of whether scores have been computed yet).
struct FrameComparison {
    VideoInfo source_info;
    VideoInfo distorted_info;
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    ScaleDirection scale_direction = ScaleDirection::source_to_distorted;
    std::string scale_algorithm = std::string(default_scaler);
    std::optional<ResampleTarget> resample_target;
    double fps = 0.0;
    // Total reference frames [0, frame_count), including any reference lead.
    long long frame_count = 0;
    // True when Auto black-bar detection has not finished yet (frames shown uncropped).
    bool auto_crop_pending = false;
    // True in CropMode::source_only (test video is compared uncropped).
    bool test_full_frame = false;
    // Per-video leads (VmafOptions::leads). Requested frame indices are in
    // reference coordinates; test video uses `frame + leads.shift()`.
    Leads leads{};

    // Builds a FrameComparison matching a completed run's geometry and shared colors.
    static FrameComparison from_result(const ComparisonResult& result);
    bool operator==(const FrameComparison&) const = default;
};

// Applies with_shared_colours() to `comparison` so untagged encodes inherit
// their source's HDR/color metadata in previews, playback, and exported stills.
void read_with_shared_colours(FrameComparison& comparison);

// Output dimensions at which metrics compare the two videos.
Size comparison_dimensions(const FrameComparison& comparison);
// Input file path for `side` (source path for both sides of a resolution test).
const std::filesystem::path& frame_input_path(const FrameComparison& comparison, FrameSide side);
// VideoInfo for `side`.
const VideoInfo& frame_video_info(const FrameComparison& comparison, FrameSide side);
// Offset from reference frame index to `side`'s own frame index (0 for source
// or resolution tests, leads.shift() for distorted). video_frame() applies it.
long long side_lead(const FrameComparison& comparison, FrameSide side);
inline long long video_frame(const FrameComparison& comparison, FrameSide side, long long frame) {
    return frame + side_lead(comparison, side);
}

// Returns true if scaling `info` (with `crop`) to output dimensions would
// distort its aspect ratio (only possible while auto black-bar crop is pending).
bool would_distort(const FrameComparison& comparison, const VideoInfo& info, const std::optional<CropBox>& crop,
                   int output_width, int output_height);

// Builds the FFmpeg filter chain for one side: crop, metric pixel format,
// scaling, square-pixel SAR, and display color conversion.
std::string frame_filter(const FrameComparison& comparison, FrameSide side, const PreviewColorSettings& colors = {},
                         std::optional<Size> output_size = std::nullopt);

// PNG compression trade-off (identical pixels): uncompressed `stored` for fast
// in-app preview caching (~24 MB at 4K), or `compressed` for user exports (~9 MB).
enum class PngEncoding { stored, compressed };

// Still-frame resolution: `compared` (common comparison canvas) or `native`
// (each video's own cropped resolution without scaling to the other).
enum class StillSize { compared, native };

// Returns the explicit output size for `size` (std::nullopt for `compared`,
// cropped native dimensions for `native`).
std::optional<Size> still_output_size(const FrameComparison& comparison, FrameSide side, StillSize size);

// Builds the FFmpeg command to extract `side`'s own `frame` index as PNG to
// stdout using `timing`. Throws FrameExtractError if fps is invalid, or
// std::invalid_argument if `frame < 0`.
std::vector<std::string> build_frame_command(const std::string& ffmpeg, const FrameComparison& comparison,
                                             FrameSide side, long long frame,
                                             const PreviewColorSettings& colors = {}, const SeekTiming& timing = {},
                                             PngEncoding png = PngEncoding::stored,
                                             StillSize size = StillSize::compared);

// Returns true if still frames for `info` should be decoded by the app's own
// decoder (preserving film grain) rather than FFmpeg.
bool still_from_the_app(const VideoInfo& info);

// Cache-key token capturing decoder and film-grain state for a still of `info`.
std::string still_grain(const VideoInfo& info);

// Extracts reference frame `frame` (mapped via video_frame(), clamped to >= 0)
// of `side` as PNG bytes, using the app's decoder when still_from_the_app()
// holds or FFmpeg otherwise. Throws FrameExtractError or Cancelled.
std::string extract_frame_png(const std::string& ffmpeg, const FrameComparison& comparison, FrameSide side,
                              long long frame, const CancelToken& cancel, const PreviewColorSettings& colors = {},
                              PngEncoding png = PngEncoding::stored, StillSize size = StillSize::compared);

}  // namespace vml
