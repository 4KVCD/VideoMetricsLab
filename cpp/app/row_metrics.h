// Read-only metric rules for test-video rows: requested metrics, availability checks,
// column visibility, reusable saved scores, and score cell notes. Shared across the
// UI thread by rows, cells, run dispatch, and exports.
#pragma once

#include <QString>

#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "row_state.h"
#include "rows_model.h"
#include "vml/options.h"
#include "vml/results.h"
#include "vml/settings.h"

namespace vml::app {

// Holds const references to MainWindow's rows, hidden-metric set, and settings
// (which are mutated in place, never rebound). UI-thread only.
class RowMetrics {
public:
    RowMetrics(const RowsModel& rows, const std::set<std::string>& hidden, const Settings& settings)
        : rows_(rows), hidden_(hidden), settings_(settings) {}

    // Returns the metric keys a run will compute for `row_data` (ticked, visible, and available,
    // plus any required input metrics such as VMAF for VMAF YUV).
    std::vector<std::string> requested_metrics(const RowData& row_data) const;
    // Returns a localized explanation if `row_data` cannot compute `key`, or nullopt if available.
    std::optional<QString> metric_unavailable_reason(const RowData& row_data, const std::string& key) const;
    // Entries ticked in Add/remove metrics. Plane visibility is a separate setting.
    std::set<std::string> visible_metric_keys() const;
    // True if `key`'s column is visible (not hidden, and for planes, YUV planes and parent are shown).
    bool metric_shown(std::string_view key) const;
    // Returns requested metric keys that `row_data` already has valid, reusable scores for.
    std::vector<std::string> reusable_metric_keys(const RowData& row_data) const;
    // Extracts the reusable saved scores from `row_data` to carry into a new run.
    MetricResultSet kept_saved_scores(const RowData& row_data) const;
    // True if `row_data` already has reusable results for every requested metric.
    bool has_requested_results(const RowData& row_data) const;
    // Derives the display RowState for `row_data`.
    RowState row_state(const RowData& row_data) const;
    // Strips plane metrics whose columns are currently hidden from `scores`.
    void drop_hidden_planes(MetricResultSet& scores) const;
    // Builds the tooltip describing a CVVDP score and its target display preset.
    QString cvvdp_note(const RowData& row_data) const;
    QString cvvdp_elsewhere_note(const RowData& row_data) const;

private:
    RowState score_state(const RowData& row_data) const;
    // Overload taking a precomputed requested_metrics() list.
    std::vector<std::string> reusable_metric_keys(const RowData& row_data,
                                                  const std::vector<std::string>& requested) const;

    const RowsModel& rows_;
    const std::set<std::string>& hidden_;
    const Settings& settings_;
};

// True if `column`'s metric is ticked by default (either in VmafOptions or in `extras`
// for non-libvmaf metrics: SSIMULACRA2, Butteraugli, CVVDP).
bool default_metric_ticked(const VmafOptions& defaults, const std::set<std::string>& extras, int column);
// Returns all metric keys ticked on `row_data`, including hidden columns.
std::vector<std::string> selected_metrics(const RowData& row_data);
// True if `column`'s metric is ticked on `row_data`.
bool row_metric_enabled(const RowData& row_data, int column);
// True if `provenance` matches the compute backend currently expected for `key` on `row_data`.
bool backend_matches(const RowData& row_data, const std::string& key, const MetricProvenance& provenance);
// Returns the Vship build that produced `provenance`, a score of `key`, if it differs from the row's active build.
std::optional<VshipBuild> other_vship_build(const RowData& row_data, std::string_view key,
                                            const MetricProvenance& provenance);
// Tooltip note explaining why an SSIMULACRA2 or Butteraugli score is tagged "(CPU)" or "(GPU)": it was made on the
// device that is not the one chosen now.
QString other_scale_note(const MetricProvenance& provenance);
// Returns the cached aggregate score for `column` on `run`, computing it on first access.
std::optional<double> score_of(CompletedRun& run, int column);
// Returns a tooltip note if any frames scored +infinity (identical frames), cached per run.
QString identical_frames_note(CompletedRun& run, int column);

}  // namespace vml::app
