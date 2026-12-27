#include "row_metrics.h"

#include <QStringList>

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

#include "formatting.h"
#include "i18n.h"
#include "metric_order.h"
#include "row_cells.h"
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
    // SSIMULACRA2, Butteraugli, and CVVDP live in `extras` rather than VmafOptions.
    const char* key = metric_column_of(column)->key;
    return defaults.metric_enabled(key) || extras.contains(key);
}

std::vector<std::string> selected_metrics(const RowData& row_data) {
    return ticked_metrics(row_data.options, row_data.extra_metric_keys);
}

std::vector<std::string> RowMetrics::requested_metrics(const RowData& row_data) const {
    // Hidden metrics keep their stored tick state so re-showing them restores selection.
    std::vector<std::string> requested;
    for (const std::string& key : selected_metrics(row_data)) {
        if (metric_shown(key) && !metric_unavailable_reason(row_data, key)) {
            requested.push_back(key);
        }
    }
    return with_metric_inputs(std::move(requested));  // Include VMAF when VMAF YUV is requested
}

std::optional<QString> RowMetrics::metric_unavailable_reason(const RowData& row_data, const std::string& key) const {
    // Reuse core's metric_unavailable() rule and translate to UI text. An unprobed GPU
    // is treated as available so the UI thread never blocks on GPU probing.
    const std::optional<MetricUnavailable> unavailable =
        metric_unavailable(key, row_data.options, rows_.reference() ? &*rows_.reference() : nullptr,
                           row_data.video_info ? &*row_data.video_info : nullptr, vship_available);
    if (!unavailable) {
        return std::nullopt;
    }
    switch (unavailable->why) {
    case MetricUnavailable::Why::needs_every_frame:
        return app::tr("CVVDP judges each frame together with the frames before it, so it needs every frame: it is "
                       "not available while the frame subsample is above 1.");
    case MetricUnavailable::Why::no_gpu:
        if (const VshipBuild build = row_data.options.devices.vship_build(key);
            build != VshipBuild::fast && vship_available(VshipBuild::fast)) {
            return app::tr("CVVDP is calculated on the GPU only, and no GPU that {build} can use was found; with GPU "
                           "chosen for it in Options > Performance it can be calculated.",
                           {{"build", vship_short_name(build)}});
        }
        return app::tr("CVVDP is calculated on the GPU only, and no GPU that Vship can use was found.");
    case MetricUnavailable::Why::not_pq:
        return QString::fromStdString(unavailable->detail);  // Reuse core's explanation verbatim
    case MetricUnavailable::Why::resolution_test:
        return app::tr("HDR VMAF is not calculated in resolution tests.");
    }
    return std::nullopt;
}

bool row_metric_enabled(const RowData& row_data, int column) {
    return ticked_metric(row_data.options, row_data.extra_metric_keys, metric_definition(metric_column_of(column)->key));
}

std::set<std::string> RowMetrics::visible_metric_keys() const {
    std::set<std::string> shown;
    for (const auto* metric : shown_metrics()) {
        if (metric->is_plane()) continue;
        std::string key(metric->key);
        if (!hidden_.contains(key)) shown.insert(std::move(key));
    }
    return shown;
}

bool RowMetrics::metric_shown(std::string_view key) const {
    return metric_listed(key, hidden_, settings_.show_yuv_planes);
}

RowState RowMetrics::row_state(const RowData& row_data) const {
    return row_data.analysis_status ? *row_data.analysis_status : score_state(row_data);
}

RowState RowMetrics::score_state(const RowData& row_data) const {
    const auto requested = requested_metrics(row_data);
    if (requested.empty()) return RowState::no_metrics;
    if (!row_data.completed_run) return RowState::not_calculated;
    // Reusability filters the request in order, so a complete row keeps exactly those keys.
    return reusable_metric_keys(row_data, requested) == requested ? RowState::complete : RowState::partial;
}

void RowMetrics::drop_hidden_planes(MetricResultSet& scores) const {
    scores.remove_if([this](const auto& key) { return is_plane_metric(key) && !metric_shown(key); });
}

// -------------------------------------------------------------- the scores

namespace {

auto gpu_availability(const DeviceChoices& devices) {
    return [&devices](const std::string& key) { return vship_available(devices.vship_build(key)); };
}

// Inputs for checking saved-score compatibility (matching CLI rules): the current
// metric request specs, non-blocking GPU availability for each metric's Vship build,
// and both videos' color tags.
struct RowScoreQuery {
    MetricBackends backends;
    std::vector<MetricRequestSpec> specs;
    std::function<bool(const std::string&)> gpu_can_score;
    std::vector<ColourTags> infos;
};

RowScoreQuery score_query(const RowData& row, const std::optional<VideoInfo>& source,
                          const std::vector<std::string>& requested) {
    RowScoreQuery rule{metric_backends_of(row.options.devices), metric_specs(row.options, requested, row.cvvdp),
                       gpu_availability(row.options.devices), {}};
    for (const std::optional<VideoInfo>* info : {&source, &row.video_info}) {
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
    const auto rule = score_query(row_data, rows_.reference(), requested);
    return reusable_keys(result, rule.specs, rule.backends, rule.gpu_can_score, rule.infos);
}

MetricResultSet RowMetrics::kept_saved_scores(const RowData& row_data) const {
    // Preserves exact luma scores for PSNR YUV and SSIM YUV via kept_scores().
    if (!row_data.completed_run) {
        return {};
    }
    const ComparisonResult& result = row_data.completed_run->result;
    const std::vector<std::string> requested = requested_metrics(row_data);
    const auto rule = score_query(row_data, rows_.reference(), requested);
    return kept_scores(result, rule.specs, requested, rule.backends, rule.gpu_can_score, rule.infos);
}

bool RowMetrics::has_requested_results(const RowData& row_data) const {
    return row_data.completed_run && score_state(row_data) == RowState::complete;
}

bool backend_matches(const RowData& row_data, const std::string& key, const MetricProvenance& provenance) {
    const auto& devices = row_data.options.devices;
    return made_as_chosen(key, chosen_backend(key, devices), provenance, gpu_availability(devices));
}

std::optional<VshipBuild> other_vship_build(const RowData& row_data, std::string_view key,
                                            const MetricProvenance& provenance) {
    // Flag when a score came from a different Vship build than the row's active build
    // (e.g. stock Vship 5.1.2 fallback after Vship-fast failed). Stock Vulkan/HIP/CUDA share one ID.
    const std::string& id = provenance.implementation_compatibility_id;
    const std::optional<VshipBuild> made = score_identity::is_vship51_id(id)      ? std::optional(VshipBuild::stock)
                                           : score_identity::is_vship_fast_id(id) ? std::optional(VshipBuild::fast)
                                                                                  : std::nullopt;
    if (!made) return std::nullopt;  // No Vship device lookup for unrelated metrics.
    const bool in_use_is_stock = vship_build_in_use(row_data.options.devices.vship_build(key)) != VshipBuild::fast;
    return (*made == VshipBuild::stock) != in_use_is_stock ? made : std::nullopt;
}

QString other_scale_note(const MetricProvenance& provenance) {
    if (!made_on_cpu(provenance)) {
        return app::tr("\n\nCalculated on the GPU, which gives different numbers from the CPU, so the next run "
                       "calculates it again on this PC's CPU.");
    }
    return app::tr("\n\nCalculated on the CPU, which gives different numbers from the GPU, so the next run calculates "
                   "it again on this PC's GPU.");
}

std::optional<double> score_of(CompletedRun& run, int column) {
    // Return sequence score (CVVDP) or frame mean, cached per CompletedRun so table
    // repaints do not re-aggregate long frame vectors (~0.6 ms per metric for 2-hour videos).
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
    // Count +inf (identical) frames once per run so tooltips disclose frames excluded from the mean.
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
    return "\n\n" + infinite_frames_text(metric_definition(metric_column_of(column)->key), identical, count);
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

QString RowMetrics::cvvdp_elsewhere_note(const RowData& row_data) const {
    using Alternative = std::pair<CvvdpSettings, double>;
    std::vector<const Alternative*> others;
    for (const auto& saved : row_data.cvvdp_elsewhere) {
        if (!saved.first.same_as(row_data.cvvdp)) others.push_back(&saved);
    }
    if (others.empty()) return {};
    std::ranges::stable_sort(others, std::greater{}, &Alternative::second);
    const auto presets = cvvdp_presets(settings_.cvvdp_presets_json);
    QStringList lines;
    for (const auto* saved : others) {
        const auto& [settings, score] = *saved;
        const auto preset = matching_cvvdp_preset(settings, presets);
        const QString name =
            preset ? preset_label(*preset)
                   : app::tr("Custom ({display})", {{"display", display_description(settings.display)}});
        lines.append(app::tr("• {name}{scaled}: {score:.3f} JOD",
                             {{"name", name},
                              {"scaled", settings.resize_to_display ? app::tr(", video scaled to fill it") : QString()},
                              {"score", score}}));
    }
    return app::tr("\n\nNo CVVDP score for this video's display yet. Saved for other displays (choose one in CVVDP "
                   "display to show it; they are not scores for this display):\n") +
           lines.join("\n");
}

}  // namespace vml::app
