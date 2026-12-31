#include "vml/pair_job.h"

#include <algorithm>
#include <utility>

#include "vml/append.h"
#include "vml/ffmpeg_run.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/platform/system.h"

namespace vml {

VmafOptions options_for_metrics(VmafOptions options, const std::vector<std::string>& metric_keys) {
    options.switches.clear();
    for (const std::string& key : metric_keys) {
        const auto& metric = metric_definition(key);
        if (metric.has_switch()) options.switches.set(metric, true);
    }
    return options;
}

MetricResultSet kept_scores(const ComparisonResult& saved, const std::vector<MetricRequestSpec>& specs,
                            const std::vector<std::string>& metric_keys, const MetricBackends& backends,
                            const std::function<bool(const std::string&)>& gpu_can_score,
                            const std::vector<ColourTags>& infos) {
    MetricResultSet kept = reusable(saved, specs, backends, gpu_can_score, infos);
    keep_exact_lumas(kept, saved.metric_results, metric_keys);
    return kept;
}

PairSetup pair_setup(const VideoInfo& source, const VideoInfo& test, VmafOptions options,
                     const std::vector<std::string>& metric_keys, const std::string& ffmpeg) {
    // When manual leads are set with no explicit range and remaining durations
    // differ (e.g., a clip cut from the reference), restrict to the shared tail.
    if (const std::optional<ComparedRange> common =
            lead_common_range(source, test, options.compared_range(), options.pair_leads())) {
        options.set_compared_range(*common);
    }
    if (!options.resample_test) {  // Resolution tests compare the source against itself.
        validate_video_pair(source, test, options);
    }
    // Reject ranges containing zero subsampled frames before starting the run
    // (only when at least one requested metric honors subsampling; XPSNR and
    // CVVDP always score every frame). Add +1 frame to open-ended estimates to
    // absorb duration rounding.
    const int step = std::ranges::all_of(metric_keys, needs_every_frame) ? 1 : std::max(1, options.n_subsample);
    // Validate with the same grid the scorer uses, including the first pair after a lead.
    const int asked = std::exchange(options.n_subsample, step);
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
    options.n_subsample = asked;  // The run record distinguishes requested and effective steps.
    // Resolve the VMAF model from the compared dimensions (not the test video's
    // raw size, since one side is scaled before libvmaf). Re-evaluated after
    // auto-crop during the run.
    const auto [width, height] = options.resample_test ? resample_analysis_dimensions(source, std::nullopt)
                                                       : analysis_dimensions(source, test, options);
    options.model = options.switches.on("vmaf") ? resolve_model(options, width, height) : "";
    return {std::move(options), {width, height}, ffmpeg};
}

VmafJob pair_job(const VideoInfo& source, const VideoInfo& test, PairSetup setup,
                 const std::vector<std::string>& metric_keys, const MetricBackends& backends,
                 const CvvdpSettings& cvvdp, std::optional<ComparisonResult> saved, MetricResultSet kept,
                 const std::filesystem::path& path) {
    // Fully cached pairs need validated options but no hardware decoder.
    const DecoderSnapshot capabilities =
        setup.options.gpu_decode ? DecoderSnapshot::for_ffmpeg(setup.ffmpeg) : DecoderSnapshot{};
    auto sharing = decode_sharing(source, test, setup.options, capabilities.get(), setup.dimensions);
    if (!setup.allow_shared_decode) sharing.cpu_metrics = false;
    const GpuAnswers gpu_answers = plan_gpu_answers(setup.options, metric_keys, backends);
    std::vector<MetricTask> tasks = plan_tasks({.source = source,
                                                .test = test,
                                                .options = setup.options,
                                                .metric_keys = metric_keys,
                                                .metric_backends = backends,
                                                .saved = kept,
                                                .share_decode = sharing.cpu_metrics,
                                                .gpu = gpu_answers,
                                                .share_side_scorers = sharing.side_scorers});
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
                   sharing.cpu_metrics,
                   gpu_answers,
                   sharing.side_scorers};
}

RunFacts saved_run_facts(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                         const std::vector<std::string>& metric_keys, const MetricBackends& backends,
                         const CvvdpSettings& cvvdp, const ComparisonResult& shown,
                         const std::vector<std::pair<std::string, MetricOutcome>>& not_applicable) {
    RunFacts facts;
    facts.settings = VideoSettings{source, test, options, metric_keys, backends, cvvdp};
    for (const std::string& key : metric_keys) {
        facts.metrics.emplace_back(key, shown.has_metric(key)
                                            ? MetricOutcome{metric_saved, ""}
                                            : MetricOutcome{metric_not_run, "no saved score", "no_saved_score"});
    }
    append(facts.metrics, not_applicable);
    return facts;
}

std::vector<MetricRequestSpec> reusable_luma_specs(const std::vector<MetricRequestSpec>& companion_plane_specs) {
    std::vector<MetricRequestSpec> lumas;
    std::copy_if(companion_plane_specs.begin(), companion_plane_specs.end(), std::back_inserter(lumas),
                 [](const MetricRequestSpec& spec) { return spec.key == "psnr_yuv_y" || spec.key == "ssim_yuv_y"; });
    return lumas;
}

std::vector<std::string> metrics_to_calculate(const std::vector<std::string>& metric_keys,
                                              const MetricResultSet& kept) {
    std::vector<std::string> calculated = metric_keys;
    std::erase_if(calculated, [&kept](const std::string& key) { return kept.has(key); });
    return calculated;
}

}  // namespace vml
