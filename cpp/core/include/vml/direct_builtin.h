// Direct in-process pipeline for SSIMULACRA2, Butteraugli (CPU SIMD), and
// 3-SSIM / HDR PU21 (Vulkan GPU or CPU SIMD, using native 4:2:0 or RGB48
// fallback via cpu_pair_scorer.h).
#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/butteraugli.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/direct_metrics.h"
#include "vml/structural.h"

namespace vml {

// SDR display peak luminance (nits) assumed by Butteraugli (matches Vship's
// default; HDR frames use their own peak via butteraugli_intensity_of()).
inline constexpr double butteraugli_intensity_nits = 203.0;

// Worker count and per-worker thread count for CPU perceptual scoring.
struct InAppSchedule {
    std::size_t workers = 1;
    std::size_t threads = 1;
};

// Chooses worker/thread split for `metrics` at `width` x `height` across
// `cores` (typically cores/12 workers sharing threads, cores/5 on Apple with Butteraugli; no more than `pairs`,
// the frame pairs to score; capped to 60% of `free_memory`).
InAppSchedule in_app_schedule(int width, int height, const std::vector<std::string>& metrics, unsigned cores,
                              std::optional<unsigned long long> free_memory,
                              std::size_t pairs = std::numeric_limits<std::size_t>::max());

// Computes the Vship-compatible 3-norm (cube root of mean cube) of a top-row-first
// Butteraugli distortion map, summing in bottom-row-first order to match
// numpy's reduction of libjxl's PFM output bit-for-bit. Uses `engine`'s thread
// pool when provided.
double butteraugli_norm3_top_row_first(std::span<const float> distortion_map, std::size_t width,
                                       Butteraugli* engine = nullptr);

// Returns the FrameRange for CPU SSIMULACRA2/Butteraugli (no temporal padding needed).
FrameRange cpu_range(const VmafOptions& options, const VideoInfo& source, int step);

// Expected decoded frame count within `range` across both videos.
long long expected_frames(const VideoInfo& source, const VideoInfo& distorted, const FrameRange& range);

// Workers can finish in any order. Store each score in its final metric
// column at the sampled pair index. The caller serializes writes.
class DirectScores {
public:
    ScoringAdapter adapter{};
    DirectScores() = default;
    explicit DirectScores(const std::vector<std::string>& keys);
    void keep(std::size_t index, std::span<const double> row);
    void keep(std::size_t index, const StructuralScores& row);
    std::size_t size() const { return columns_.empty() ? 0 : columns_.front().values.size(); }

    MetricResultSet take_results(int step, double fps, bool hdr, const FrameRange& range,
                                 const std::optional<std::pair<int, int>>& resample_via,
                                 bool gpu = false, bool native = false) &&;

private:
    struct Column {
        std::string key;
        double StructuralScores::*field;
        std::vector<float> values;

        void set(std::size_t index, double value);
    };
    std::vector<Column> columns_;
};

// Builds the dual-input FFmpeg filtergraph producing matched 16-bit RGB48
// `[distorted]` and `[reference]` streams using Vship's color matrix/range rules.
std::string image_filtergraph(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
                              const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop,
                              int step);

// Builds the pair of FFmpeg commands ({test, source}) streaming raw rgb48le
// frames into `test_pipe` and `source_pipe` (accepting optional PictureFeed inputs).
std::vector<std::vector<std::string>> rgb_stream_commands(
    const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
    const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop, int step,
    const std::string& test_pipe, const std::string& source_pipe,
    const std::optional<std::vector<std::string>>& distorted_fed = {},
    const std::optional<std::vector<std::string>>& source_fed = {}, bool gray = false);

// Executes a built-in direct metric task (CPU SSIMULACRA2/Butteraugli, or
// GPU/CPU 3-SSIM and HDR PU21), using pre-resolved `crops` or detecting them.
// Throws Cancelled, ComparisonCutShortError, DirectRunError, or CropDetectError.
DirectTaskOutput run_direct_builtin_task(const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                             const std::optional<CropPair>& crops,
                                             const ProgressCallback& on_progress, const StatusCallback& on_status,
                                             const CancelToken& cancel);

// Isolated child-process entry point for task "cpu-perceptual".
nlohmann::json direct_builtin_task(const nlohmann::json& request, const std::filesystem::path& folder);

}  // namespace vml
