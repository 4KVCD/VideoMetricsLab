// Preview types and helper declarations shared across crop_detect's files. Private to vml_core.
#pragma once

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/black_bars_rule.h"
#include "vml/cancel.h"
#include "vml/crop_detect.h"
#include "vml/video.h"

namespace vml::crop_parts {

// Number of HandBrake preview points, and initial frames sampled when duration is unknown.
constexpr int preview_count = 10;
constexpr int unknown_duration_pictures = 20;

// Pre-extraction filter configuration: optional hwdownload, mid-stream size-change
// scaling, RGB-to-YUV conversion, and whether luma can be kept at its native depth.
struct BeforeSampling {
    std::string download_format;
    std::optional<std::string> scale;
    bool rgb = false;
    bool own_depth = false;

    // Prefix filter chain (hwdownload and/or scale) with trailing comma, or empty.
    std::string filters(const std::optional<std::string>& hwaccel) const {
        return (hwaccel ? "hwdownload,format=" + download_format + "," : "") + (scale ? *scale + "," : "");
    }

    // Complete filter chain ending in Y plane output. Software-decoded planar
    // YUV avoids a 16-bit conversion; RGB is converted to limited-range YUV first
    // so black sits at 16 (matching black_bars_rule.h thresholds).
    std::string luma(const std::optional<std::string>& hwaccel) const {
        if (own_depth && !hwaccel && !scale && !rgb) {
            return "extractplanes=y";
        }
        return filters(hwaccel) + (rgb ? "format=yuv444p16le," : "") + "extractplanes=y,format=gray16le";
    }
};

// Y4M stdout output flags (-strict -1 allows >8-bit mono; passthrough prevents CFR frame duplication).
inline const std::vector<std::string> luma_output{"-fps_mode", "passthrough", "-f", "yuv4mpegpipe", "-strict", "-1", "-"};

// Detected bar edges and sub-threshold dark lines passed over for one picture.
struct JudgedPicture {
    BarEdges bars;
    BarEdges passed_over;
};

// Decoded preview batch: judged edges (nullopt = too dark), optional full luma, and digests.
struct Pictures {
    int width = 0;
    int height = 0;
    std::vector<std::optional<JudgedPicture>> edges;
    std::vector<LumaPicture> lumas;
    std::vector<std::size_t> digests;
};

// Whether to retain full luma planes (for content placement) or only judged edges.
enum class Keep { edges, luma };

// Raised when a preview command exceeds its active-time timeout.
class DetectionTimedOut : public CropDetectError {
public:
    using CropDetectError::CropDetectError;
};

// crop_previews.cpp helpers.
bool luma_in_its_own_depth(const std::string& pix_fmt);
std::vector<std::string> first_pictures_command(const std::string& ffmpeg, const std::vector<std::string>& input,
                                                int frames, const std::optional<std::string>& hwaccel,
                                                const BeforeSampling& before);
std::vector<std::string> preview_command(const std::string& ffmpeg, const std::string& path,
                                         std::vector<std::string> input, double start, int frames,
                                         const std::optional<std::string>& hwaccel, const BeforeSampling& before);
void add_picture(Pictures& pictures, LumaPicture&& picture, Keep keep);
Pictures run_detection(const std::function<std::vector<std::string>(const std::optional<std::string>&)>& command,
                       const std::string& path, const CancelToken& cancel, std::optional<std::string>& hwaccel,
                       std::chrono::seconds limit, Keep keep = Keep::edges);
Pictures run_preview(const std::string& ffmpeg, const VideoInfo& info, double start, int frames,
                     const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before,
                     Keep keep = Keep::edges);
Pictures exact_preview(const std::string& ffmpeg, const VideoInfo& info, double start, int frames,
                       const CancelToken& cancel, std::optional<std::string>& hwaccel, const BeforeSampling& before,
                       Keep keep = Keep::edges);
std::optional<std::vector<Pictures>> fed_previews_at(const std::string& ffmpeg, const VideoInfo& info,
                                                     const std::vector<double>& times, int frames,
                                                     const CancelToken& cancel, Keep keep);

// crop_raw_previews.cpp helpers: unseekable/raw stream preview sampling.
std::pair<std::vector<Pictures>, std::vector<std::string>> sample_raw_stream(
    const std::string& ffmpeg, const VideoInfo& info, const std::vector<double>& times, const CancelToken& cancel,
    std::optional<std::string>& hwaccel, const BeforeSampling& before);
bool sample_from_the_start_if_too_few(const std::string& ffmpeg, const VideoInfo& info,
                                      const std::vector<double>& times, const CancelToken& cancel,
                                      std::optional<std::string>& hwaccel, const BeforeSampling& before,
                                      std::vector<Pictures>& previews, std::vector<std::string>& failures);
std::size_t decoded_previews(const std::vector<Pictures>& previews);

}  // namespace vml::crop_parts
