#include "vml/direct_metrics.h"

#include <algorithm>
#include <cmath>

#include "vml/analysis_request.h"
#include "vml/crop_detect.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/direct_builtin.h"
#include "vml/vship_run.h"

namespace vml {

Device DirectMetricRequest::device_of(std::string_view key) const {
    if (scorer_of(key) == MetricScorer::structural) {
        return Device::cpu;
    }
    if (is_vship_only(key)) {
        return Device::gpu;
    }
    const auto found = backends.find(key);
    return found != backends.end() ? found->second : Device::gpu;
}

int DirectMetricRequest::step_of(std::string_view key) const { return metric_subsample_step(key, options.n_subsample); }

int metric_subsample_step(std::string_view key, int n_subsample) {
    return key == "cvvdp" ? 1 : std::max(1, n_subsample);
}

void set_failure(MetricFailures& failures, const std::string& key, const std::string& reason) {
    const auto found =
        std::find_if(failures.begin(), failures.end(), [&key](const auto& failure) { return failure.first == key; });
    if (found != failures.end()) {
        found->second = reason;
    } else {
        failures.emplace_back(key, reason);
    }
}

const std::string* failure_of(const MetricFailures& failures, const std::string& key) {
    const auto found =
        std::find_if(failures.begin(), failures.end(), [&key](const auto& failure) { return failure.first == key; });
    return found != failures.end() ? &found->second : nullptr;
}

namespace {

// Rough CPU scoring time per megapixel for SSIMULACRA2 (with or without Butteraugli),
// calibrated on a 24-core Core Ultra 9 285K at 4K (8.29 MP): ~0.34 s/pair with Butteraugli,
// ~0.17 s/pair for SSIMULACRA2 alone. Used only for long-run duration warnings.
double cpu_seconds_per_megapixel(bool butteraugli) { return (butteraugli ? 0.34 : 0.17) / 8.29; }

}  // namespace

std::optional<LongCpuRun> long_cpu_run(const std::vector<std::string>& keys, const VideoInfo& source,
                                       const VideoInfo& test, const VmafOptions& options,
                                       const std::function<bool(VshipBuild)>& gpu_can_score) {
    LongCpuRun run;
    for (const char* key : {"ssimulacra2", "butteraugli"}) {
        if (std::find(keys.begin(), keys.end(), key) != keys.end()) {
            run.keys.emplace_back(key);
        }
    }
    if (run.keys.empty()) {
        return std::nullopt;
    }
    // Count frames decoded across the selected range (including lead offsets).
    const int step = std::max(1, options.n_subsample);
    const auto frames = static_cast<double>(expected_frames(source, test, cpu_range(options, source, step)));
    const double seconds = source.fps > 0 ? frames / source.fps : std::min(test.duration, source.duration);
    if (seconds <= long_cpu_run_seconds) {
        return std::nullopt;
    }
    const auto gpu_chosen = [&options](const std::string& key) {
        return chosen_backend(key, options.on_gpu) == Device::gpu;
    };
    if (std::any_of(run.keys.begin(), run.keys.end(), gpu_chosen)) {
        if (gpu_can_score(options.vship_build)) {
            std::erase_if(run.keys, gpu_chosen);
            if (run.keys.empty()) {
                return std::nullopt;
            }
        } else {
            run.no_gpu = true;
        }
    }
    const double megapixels = static_cast<double>(test.width) * test.height / 1e6;
    run.video_seconds = seconds;
    run.scoring_seconds = frames / step * megapixels * cpu_seconds_per_megapixel(run.keys.back() == "butteraugli");
    return run;
}

std::pair<long long, std::string_view> rough_time(double seconds) {
    if (seconds >= 2 * 86400) {
        return {static_cast<long long>(std::nearbyint(seconds / 86400)), "day"};
    }
    if (seconds >= 2 * 3600) {
        return {static_cast<long long>(std::nearbyint(seconds / 3600)), "hour"};
    }
    return {std::max(1LL, static_cast<long long>(std::nearbyint(seconds / 60))), "minute"};
}

void validate_pair(const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options) {
    if (const auto problem = pair_problem(source, distorted, options.compared_range(), options.pair_leads())) {
        throw DirectRunError(problem->text);
    }
}

CropPair resolve_crops(const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& distorted,
                       const CropChoice& crop, const std::string& scale_algorithm, const CancelToken& cancel,
                       const StatusCallback& on_status) {
    // Match the wording used by FFmpeg metrics because concurrent tasks share one
    // cached black-bar detection (DetectionStatus relays progress from whichever task runs it).
    std::optional<DetectionStatus> detecting;
    if (detects_black_bars(crop.mode)) {
        const bool source_only = crop.mode == CropMode::source_only;
        detecting.emplace(on_status,
                          source_only ? "Detecting black bars in source\xE2\x80\xA6"
                                      : "Detecting black bars in source and distorted\xE2\x80\xA6",
                          source_only ? std::vector{source.path} : std::vector{source.path, distorted.path});
    }
    // Always detect black bars across the full video in software so a dark intro
    // inside a short comparison range cannot skew the crop box.
    CropPair crops{std::nullopt, std::nullopt};
    try {
        crops = crops_for(crop, ffmpeg, source, distorted, cancel, std::nullopt, std::nullopt, scale_algorithm);
    } catch (const CropEntryError& error) {
        throw DirectRunError(error.what());
    }
    detecting.reset();  // flush final detection status before scoring status begins
    // Reject mismatched display aspect ratios, matching validate_display_geometry().
    if (const std::optional<std::string> problem = shape_problem(source, distorted, crops.first, crops.second)) {
        throw DirectRunError(*problem);
    }
    return crops;
}

CropPair direct_metric_crops(const DirectMetricRequest& request, const StatusCallback& on_status,
                          const CancelToken& cancel) {
    const VmafOptions& options = request.options;
    if (!options.resample_test) {
        return resolve_crops(request.environment.ffmpeg, request.source, request.distorted, options.crop_choice(),
                             options.scale_algorithm, cancel, on_status);
    }
    // Resolution test uses the source's own crop for both sides (matching resample_test_run).
    std::optional<CropBox> crop;
    try {
        std::optional<DetectionStatus> detecting;
        if (detects_black_bars(options.crop_mode)) {
            detecting.emplace(on_status, "Detecting black bars in source...", std::vector{request.source.path});
        }
        crop = source_own_crop(options.crop_choice(), request.environment.ffmpeg, request.source, cancel,
                               std::nullopt, options.scale_algorithm);
    } catch (const CropEntryError& error) {
        throw DirectRunError(error.what());
    }
    if (options.resample_test->width >= resample_analysis_dimensions(request.source, crop).first) {
        throw DirectRunError(resample_not_smaller);
    }
    return {crop, crop};
}

void refuse_too_small(const DirectMetricRequest& request, const std::vector<std::string>& keys, const CropPair& crops) {
    const auto [width, height] = compared_dimensions(request.source, request.distorted,
                                                     request.options.scale_direction, crops.first, crops.second);
    if (const std::optional<std::string> problem = too_small_problem(keys, width, height)) {
        throw DirectRunError(*problem);
    }
}

DirectMetricRequest with_resample_test_video(DirectMetricRequest request, const std::optional<CropBox>& crop) {
    if (request.options.resample_test) {
        request.distorted.resample_via = resample_via_size(request.source, crop, request.options.resample_test->width);
    }
    return request;
}

}  // namespace vml
