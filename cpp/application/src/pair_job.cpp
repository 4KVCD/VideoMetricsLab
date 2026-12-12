#include "vml/pair_job.h"

#include <algorithm>
#include <utility>

#include "vml/ffmpeg_run.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"

namespace vml {

VmafOptions options_for_metrics(VmafOptions options, const std::vector<std::string>& metric_keys) {
    // Every one off first, so that those listed as features are listed
    // again in the asked order, whatever order they were switched on in.
    for (const MetricDefinition& metric : metrics()) {
        if (metric.ffmpeg_binding) {
            options.set_metric_enabled(metric.key, false);
        }
    }
    for (const std::string& key : metric_keys) {
        if (metric_definition(key).ffmpeg_binding) {
            options.set_metric_enabled(key, true);
        }
    }
    return options;
}

MetricResultSet kept_scores(const ComparisonResult& saved, const std::vector<MetricRequestSpec>& specs,
                            const std::vector<std::string>& metric_keys, const PerceptualBackends& backends,
                            const std::function<bool(const std::string&)>& gpu_can_score,
                            const std::vector<ColourTags>& infos) {
    MetricResultSet kept = reusable(saved, specs, backends, gpu_can_score, infos);
    keep_exact_lumas(kept, saved.metric_results, metric_keys);
    return kept;
}

PairSetup pair_setup(const VideoInfo& source, const VideoInfo& test, VmafOptions options,
                     const std::vector<std::string>& metric_keys, const std::string& ffmpeg) {
    // Leads given by hand, no range, and what each has left differs (a sample of the reference): the frames
    // both have after them are scored, as a lead found by lining up already does.
    if (const std::optional<ComparedRange> common =
            lead_common_range(source, test, options.compared_range(), options.pair_leads())) {
        options.set_compared_range(*common);
    }
    if (!options.resample_test) {  // a resolution test compares the source with itself
        validate_video_pair(source, test, options);
    }
    // A range with none of the frames subsampling scores: refused now, not after a run that scores none. Only
    // where a metric asked follows the subsampling: XPSNR alone and CVVDP score every frame. One to the end ends
    // at the pair's last frame, as far as their lengths say (a frame more: a duration's rounding).
    int step = 1;
    for (const std::string& key : metric_keys) {
        step = std::max(step, frame_coverage(key, metric_keys, options.n_subsample).step);
    }
    FrameRange range = run_range(options, source);
    if (!range.end) {
        if (const long long pairs = estimate_total_frames(source, options, options.resample_test ? nullptr : &test);
            pairs > 0) {
            range.end = range.start + pairs + 1;
        }
    }
    if (const std::optional<std::string> problem = subsampled_range_problem(range, step)) {
        throw VmafRunError(*problem);
    }
    // Sized by what the run will compare, not by the test video's own
    // resolution, because one side is scaled to the other before libvmaf
    // sees it; a resolution test by the source, whose black bars are not
    // known yet. The run works this out again after auto crop.
    const auto [width, height] = options.resample_test ? resample_analysis_dimensions(source, std::nullopt)
                                                       : analysis_dimensions(source, test, options);
    options.model = options.switches.on("vmaf") ? resolve_model(options, width, height) : "";
    // This PC's decoders are asked only when a video may be decoded on the
    // GPU (once per FFmpeg: Video Compare asks too).
    const DecodingCapabilities capabilities =
        options.gpu_decode ? DecodingCapabilities::remembered(ffmpeg) : DecodingCapabilities{};
    const bool share_decode = shares_decode(source, test, options, capabilities);
    const bool share_vship = feeds_vship(source, test, options, capabilities);
    return {std::move(options), share_decode, share_vship};
}

VmafJob pair_job(const VideoInfo& source, const VideoInfo& test, PairSetup setup,
                 const std::vector<std::string>& metric_keys, const PerceptualBackends& backends,
                 const CvvdpSettings& cvvdp, std::optional<ComparisonResult> saved, MetricResultSet kept,
                 const std::filesystem::path& path) {
    const GpuAnswers gpu_answers = plan_gpu_answers(setup.options, metric_keys, backends);
    std::vector<MetricTask> tasks = plan_tasks({.source = source,
                                                .test = test,
                                                .options = setup.options,
                                                .metric_keys = metric_keys,
                                                .perceptual_backends = backends,
                                                .saved = kept,
                                                .share_decode = setup.share_decode,
                                                .gpu = gpu_answers,
                                                .share_vship = setup.share_vship});
    return VmafJob{source,
                   test,
                   std::move(setup.options),
                   path,
                   metric_keys,
                   std::move(tasks),
                   backends,
                   cvvdp,
                   std::move(saved),
                   std::move(kept),
                   platform::path_text(path.stem()),
                   setup.share_decode,
                   gpu_answers,
                   setup.share_vship};
}

}  // namespace vml
