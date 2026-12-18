// Shared request, error, output, and pre-run validation types for perceptual
// metrics (SSIMULACRA2, Butteraugli, and CVVDP) across GPU and CPU backends.
#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/cvvdp.h"
#include "vml/device.h"
#include "vml/ffmpeg_run.h"
#include "vml/results.h"
#include "vml/video.h"

namespace vml {

// Inputs for a perceptual metric task (videos, options, backend choices, CVVDP display).
struct PerceptualRequest {
    RunEnvironment environment;
    VideoInfo source;
    VideoInfo distorted;
    VmafOptions options;
    // Per-metric CPU/GPU overrides for SSIMULACRA2 and Butteraugli (defaults to GPU).
    PerceptualBackends backends;
    CvvdpSettings cvvdp;

    // Target device for `key` (CVVDP is GPU-only; others follow `backends`).
    Device device_of(std::string_view key) const;

    // Frame subsampling step for `key` (perceptual_step()).
    int step_of(std::string_view key) const;
};

// Returns frame subsampling step for `key` (always 1 for temporal CVVDP; `n_subsample` otherwise).
int perceptual_step(std::string_view key, int n_subsample);

// Detected or configured {source, distorted} crop boxes.
using CropPair = std::pair<std::optional<CropBox>, std::optional<CropBox>>;

// Thrown when SSIMULACRA2, Butteraugli, or CVVDP scoring fails.
class PerceptualRunError : public std::runtime_error {
public:
    // `stderr_tail` holds trailing stderr from the failing subprocess, if any.
    explicit PerceptualRunError(const std::string& message, std::string stderr_tail = "")
        : std::runtime_error(message), stderr_tail_(std::move(stderr_tail)) {}

    const std::string& stderr_tail() const { return stderr_tail_; }

private:
    std::string stderr_tail_;
};

// Thrown when decoded frames fall well short of stated video duration (file
// truncation/corruption; not retried on CPU).
class ComparisonCutShortError : public PerceptualRunError {
public:
    using PerceptualRunError::PerceptualRunError;
};

// Ordered {metric_key, reason} list of per-metric failures (unique keys).
using PerceptualFailures = std::vector<std::pair<std::string, std::string>>;

// Inserts or updates `key`'s failure reason in `failures`.
void set_failure(PerceptualFailures& failures, const std::string& key, const std::string& reason);

// Looks up `key`'s failure reason, or nullptr.
const std::string* failure_of(const PerceptualFailures& failures, const std::string& key);

// Output of a perceptual task: computed scores, applied crops, compared frame
// count, and any partial per-metric failures.
struct PerceptualTaskOutput {
    MetricResultSet metrics;
    std::optional<CropBox> source_crop;
    std::optional<CropBox> distorted_crop;
    long long compared_frame_count = 0;
    PerceptualFailures failures;
};

// Threshold (10 minutes) above which intentional CPU SSIMULACRA2/Butteraugli
// runs require user confirmation (GPU-to-CPU fallback ignores this limit).
inline constexpr double long_cpu_run_seconds = 10 * 60;

// Warning summary for an estimated long CPU perceptual run.
struct LongCpuRun {
    std::vector<std::string> keys;  // subset of {"ssimulacra2", "butteraugli"}
    double video_seconds = 0;
    double scoring_seconds = 0;
};

// Returns a LongCpuRun estimate if `keys` includes SSIMULACRA2/Butteraugli over
// more than `long_cpu_run_seconds` of video, or std::nullopt.
std::optional<LongCpuRun> long_cpu_run(const std::vector<std::string>& keys, const VideoInfo& source,
                                       const VideoInfo& test, const VmafOptions& options);

// Rounds `seconds` to a coarse human-readable {count, unit} ("day", "hour", or "minute").
std::pair<long long, std::string_view> rough_time(double seconds);

// Validates `source` and `distorted` over `options`' range via pair_problem(),
// throwing PerceptualRunError on mismatch.
void validate_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options);

// Resolves crops via crops_for() (emitting a black-bar status when detecting)
// and validates post-crop aspect ratio. Throws PerceptualRunError,
// CropDetectError, VideoSizeChanged, or Cancelled.
CropPair resolve_crops(const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& distorted,
                       const CropChoice& crop, const std::string& scale_algorithm, const CancelToken& cancel,
                       const StatusCallback& on_status);

// Resolves crops for `request` (handles resolution tests using source_own_crop
// and checks that target width is smaller than the cropped source).
CropPair perceptual_crops(const PerceptualRequest& request, const StatusCallback& on_status,
                          const CancelToken& cancel);

// Throws PerceptualRunError if post-crop dimensions are too small for any metric in `keys`.
void refuse_too_small(const PerceptualRequest& request, const std::vector<std::string>& keys, const CropPair& crops);

// Populates `request.distorted` with synthetic resolution-test metadata
// (`resample_via`) derived from `crop`; returns `request` unchanged otherwise.
PerceptualRequest with_resample_test_video(PerceptualRequest request, const std::optional<CropBox>& crop);

}  // namespace vml
