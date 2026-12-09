#include "row_metrics.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

#include "formatting.h"
#include "i18n.h"
#include "main_window.h"  // metric_column_of
#include "vml/analysis_request.h"
#include "vml/metric_availability.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/pair_job.h"
#include "vml/score_identity.h"
#include "vml/vship.h"
#include "vship_names.h"
#include "window_helpers.h"

namespace vml::app {

// ------------------------------------------------------------- the metrics

bool default_metric_ticked(const VmafOptions& defaults, const std::set<std::string>& extras, int column) {
    // SSIMULACRA2, Butteraugli and CVVDP are not in VmafOptions: reading only
    // the options, their headings would show unticked even when the metric
    // is on.
    const char* key = metric_column_of(column)->key;
    return defaults.metric_enabled(key) || extras.contains(key);
}

std::vector<std::string> selected_metrics(const RowData& row_data) {
    return ticked_metrics(row_data.options, row_data.extra_metric_keys);
}

std::vector<std::string> RowMetrics::requested_metrics(const RowData& row_data) const {
    // Hiding a metric leaves the row's tick untouched, so showing it again
    // restores it.
    std::vector<std::string> requested;
    for (const std::string& key : selected_metrics(row_data)) {
        if (metric_shown(key) && !metric_unavailable_reason(row_data, key)) {
            requested.push_back(key);
        }
    }
    return with_metric_inputs(std::move(requested));  // VMAF with VMAF YUV, which is made from its score
}

std::optional<QString> RowMetrics::metric_unavailable_reason(const RowData& row_data, const std::string& key) const {
    // The command line's rule (metric_unavailable), in the window's words. A
    // GPU not checked yet counts as there (vship_available): the window never
    // waits for the check.
    const std::optional<MetricUnavailable> unavailable =
        metric_unavailable(key, row_data.options, rows_.reference() ? &*rows_.reference() : nullptr,
                           row_data.video_info ? &*row_data.video_info : nullptr, vship_available);
    if (!unavailable) {
        return std::nullopt;
    }
    switch (unavailable->why) {
    case MetricUnavailable::Why::needs_every_frame:
        return app::tr("CVVDP judges each frame together with the frames before it, so it needs every frame: it is "
                       "not available while libvmaf frame subsample is above 1.");
    case MetricUnavailable::Why::no_gpu:
        if (row_data.options.vship_build != VshipBuild::fast && vship_available(VshipBuild::fast)) {
            return app::tr("CVVDP is calculated on the GPU only, and no GPU that {build} can use was found; with "
                           "Vship compute set to GPU it can be calculated.",
                           {{"build", vship_short_name(row_data.options.vship_build)}});
        }
        return app::tr("CVVDP is calculated on the GPU only, and no GPU that Vship can use was found.");
    case MetricUnavailable::Why::not_pq:
        return QString::fromStdString(unavailable->detail);  // core's sentence, as the run's failure said it
    case MetricUnavailable::Why::resolution_test:
        return app::tr("HDR VMAF is not calculated in resolution tests.");
    }
    return std::nullopt;
}

bool row_metric_enabled(const RowData& row_data, int column) {
    const std::vector<std::string> selected = selected_metrics(row_data);
    return std::find(selected.begin(), selected.end(), metric_column_of(column)->key) != selected.end();
}

bool RowMetrics::metric_shown(std::string_view key) const {
    return metric_listed(key, hidden_, settings_.show_yuv_planes);
}

RowState RowMetrics::row_state(const RowData& row_data) const {
    // Above all what the metric cells cannot say: which stage a live job is
    // at, and why a finished job is not shown.
    if (row_data.analysis_status) {
        return *row_data.analysis_status;
    }
    if (requested_metrics(row_data).empty()) {
        return RowState::no_metrics;
    }
    if (has_requested_results(row_data)) {
        return RowState::complete;
    }
    return row_data.completed_run ? RowState::partial : RowState::not_calculated;
}

void RowMetrics::drop_hidden_planes(MetricResultSet& scores) const {
    std::vector<std::string> shown_planes;
    for (const std::string& key : scores.keys()) {
        if (const MetricDefinition* metric = find_metric(key); metric != nullptr && metric->is_plane() && metric_shown(key)) {
            shown_planes.push_back(key);
        }
    }
    drop_planes_not_in(scores, shown_planes);
}

// -------------------------------------------------------------- the scores

namespace {

// What the window reads a row's saved scores by (reusable_keys, kept_scores:
// the command line's rule too): the request the row makes now, a GPU answer
// for its Vship build as far as it is known (never probed: the window asks
// at each paint) and the two videos' colour tags.
struct SavedScoreRule {
    std::vector<MetricRequestSpec> specs;
    std::function<bool(const std::string&)> gpu_can_score;
    std::vector<ColourTags> infos;
};

SavedScoreRule saved_score_rule(const RowData& row_data, const ComparisonResult& result,
                                const std::optional<VideoInfo>& source, const std::vector<std::string>& requested) {
    SavedScoreRule rule{analysis_request(row_data.options, requested, automatic_perceptual_backends, row_data.cvvdp,
                                         result.source_info, result.distorted_info)
                            .metrics,
                        [build = row_data.options.vship_build](const std::string&) { return vship_available(build); },
                        {}};
    for (const std::optional<VideoInfo>* info : {&source, &row_data.video_info}) {
        if (*info) {
            rule.infos.push_back(colour_tags_of(**info));
        }
    }
    return rule;
}

}  // namespace

std::vector<std::string> RowMetrics::reusable_metric_keys(const RowData& row_data) const {
    if (!row_data.completed_run) {
        return {};
    }
    return reusable_metric_keys(row_data, requested_metrics(row_data));
}

std::vector<std::string> RowMetrics::reusable_metric_keys(const RowData& row_data,
                                                          const std::vector<std::string>& requested) const {
    if (!row_data.completed_run) {
        return {};
    }
    const ComparisonResult& result = row_data.completed_run->result;
    const SavedScoreRule rule = saved_score_rule(row_data, result, rows_.reference(), requested);
    return reusable_keys(result, rule.specs, automatic_perceptual_backends, rule.gpu_can_score, rule.infos);
}

MetricResultSet RowMetrics::kept_saved_scores(const RowData& row_data) const {
    // With PSNR YUV's and SSIM YUV's exact Y (keep_exact_lumas).
    if (!row_data.completed_run) {
        return {};
    }
    const ComparisonResult& result = row_data.completed_run->result;
    const std::vector<std::string> requested = requested_metrics(row_data);
    const SavedScoreRule rule = saved_score_rule(row_data, result, rows_.reference(), requested);
    return kept_scores(result, rule.specs, requested, automatic_perceptual_backends, rule.gpu_can_score, rule.infos);
}

bool RowMetrics::has_requested_results(const RowData& row_data) const {
    const std::vector<std::string> requested = requested_metrics(row_data);
    if (requested.empty()) {
        return false;
    }
    const std::vector<std::string> kept = reusable_metric_keys(row_data, requested);
    return std::all_of(requested.begin(), requested.end(), [&kept](const std::string& key) {
        return std::find(kept.begin(), kept.end(), key) != kept.end();
    });
}

bool backend_matches(const RowData& row_data, const std::string& key, const MetricProvenance& provenance) {
    // As metric_cache.h's made_as_chosen says: SSIMULACRA2 and Butteraugli
    // on the GPU where the row's Vship build can use one. The other metrics'
    // always are.
    const auto choice = automatic_perceptual_backends.find(key);
    const VshipBuild build = row_data.options.vship_build;
    return made_as_chosen(key,
                          choice == automatic_perceptual_backends.end() ? std::nullopt : std::optional(choice->second),
                          provenance, [build](const std::string&) { return vship_available(build); });
}

std::optional<VshipBuild> other_vship_build(const RowData& row_data, const MetricProvenance& provenance) {
    // Not those of the one that calculates for the row (vship_build_in_use):
    // Vship 5.1.2's after Vship-fast failed. Their scores differ slightly;
    // stock Vship's Vulkan, HIP and CUDA share theirs.
    const std::string& id = provenance.implementation_compatibility_id;
    const std::optional<VshipBuild> made = score_identity::is_vship51_id(id)      ? std::optional(VshipBuild::stock)
                                           : score_identity::is_vship_fast_id(id) ? std::optional(VshipBuild::fast)
                                                                                  : std::nullopt;
    const bool in_use_is_stock = vship_build_in_use(row_data.options.vship_build) != VshipBuild::fast;
    return made && (*made == VshipBuild::stock) != in_use_is_stock ? made : std::nullopt;
}

QString other_scale_note() {
    // A SSIMULACRA2 or Butteraugli score calculated on the CPU where the GPU
    // can calculate it (before a GPU was found, or after it failed).
    return app::tr("\n\nCalculated on the CPU, which gives different numbers from the GPU, so the next run calculates "
                   "it again on this PC's GPU.");
}

std::optional<double> score_of(CompletedRun& run, int column) {
    // CVVDP's one for the whole video, the others' mean of their frames.
    // Worked out once a run, not at each refresh of its row: for a two-hour
    // video that takes 0.6 ms a metric each time.
    if (const auto known = run.scores.find(column); known != run.scores.end()) {
        return known->second;
    }
    const std::string key = metric_column_of(column)->key;
    std::optional<double> score;
    if (const SequenceMetricResult* sequence = run.result.metric_results.sequence(key)) {
        score = sequence->score;
    } else if (const FrameMetricResult* frame = run.result.metric_results.frame(key)) {
        score = frame->aggregate();
    }
    run.scores.emplace(column, score);
    return score;
}

QString identical_frames_note(CompletedRun& run, int column) {
    // Without it, the mean silently describes fewer frames than the run
    // measured. Counted once a run.
    auto counted = run.identical.find(column);
    if (counted == run.identical.end()) {
        std::pair<long long, long long> found{0, 0};
        if (const FrameMetricResult* frame = run.result.metric_results.frame(metric_column_of(column)->key)) {
            found = {std::count_if(frame->values.begin(), frame->values.end(),
                                   [](float value) { return std::isinf(value) && value > 0; }),
                     static_cast<long long>(frame->values.size())};
        }
        counted = run.identical.emplace(column, found).first;
    }
    const auto [identical, count] = counted->second;
    if (identical == 0) {
        return {};
    }
    return app::tr("\n\n{identical} of {count} frames were identical to the reference and scored infinity; they "
                   "contribute zero distortion and are included in the frame count for the XPSNR sequence average.",
                   {{"identical", identical}, {"count", count}});
}

QString RowMetrics::cvvdp_note(const RowData& row_data) const {
    const std::optional<CvvdpPreset> preset =
        matching_cvvdp_preset(row_data.cvvdp, settings_.cvvdp_presets_json, row_data.cvvdp_preset);
    return app::tr("CVVDP of the whole video, in JOD (just-objectionable differences): 10 means no visible "
                   "difference, and one JOD lower means 75% of viewers would pick the reference as better.\n\nFor "
                   "the display {preset}: {display}",
                   {{"preset", preset ? preset_label(*preset) : app::tr("(custom)")},
                    {"display", display_description(row_data.cvvdp.display)}}) +
           (row_data.cvvdp.resize_to_display ? app::tr(", video scaled to fill it") : QString()) +
           app::tr(".\n\nThe JOD of each second is plotted in Metric Graphs.");
}

}  // namespace vml::app
