// The rules of a test video's metrics: which a run of its row asks for,
// which its kind of comparison cannot have and why, which are shown, and
// which saved scores the row can keep, with the notes its score cells carry.
// The window's one copy of them, read by its rows, cells, run and exports.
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

// Reads the window's rows (for the reference), the metrics hidden with
// Add/remove metrics and the settings (the planes shown, the CVVDP
// presets), each held by reference: the window reassigns them, never
// rebinds them. Changes nothing. On the UI thread, as the window.
class RowMetrics {
public:
    RowMetrics(const RowsModel& rows, const std::set<std::string>& hidden, const Settings& settings)
        : rows_(rows), hidden_(hidden), settings_(settings) {}

    // What a run of the row calculates: its ticks, less hidden metrics and
    // metrics the row's kind of comparison cannot produce.
    std::vector<std::string> requested_metrics(const RowData& row_data) const;
    // Why the row cannot have `key`, in the window's words; nothing when it
    // can.
    std::optional<QString> metric_unavailable_reason(const RowData& row_data, const std::string& key) const;
    // Whether `key`'s column is shown: not hidden with Add/remove metrics,
    // and for a plane, the planes shown and its metric too.
    bool metric_shown(std::string_view key) const;
    // The requested metrics the row already has and a run can keep.
    std::vector<std::string> reusable_metric_keys(const RowData& row_data) const;
    // Those metrics' scores, for a run to keep.
    MetricResultSet kept_saved_scores(const RowData& row_data) const;
    // Whether the row already has a result for every metric it asks for.
    bool has_requested_results(const RowData& row_data) const;
    // How the row's analysis stands, in one phrase.
    RowState row_state(const RowData& row_data) const;
    // Takes out of `scores` the planes whose columns are not shown (the
    // planes are saved with their metrics), as a row shows them: a run's
    // result, and saved scores found for a row.
    void drop_hidden_planes(MetricResultSet& scores) const;
    // A CVVDP score's tooltip: what the number means, and which display it
    // is for.
    QString cvvdp_note(const RowData& row_data) const;

private:
    // reusable_metric_keys for the metrics `requested` (requested_metrics,
    // worked out by the caller already).
    std::vector<std::string> reusable_metric_keys(const RowData& row_data,
                                                  const std::vector<std::string>& requested) const;

    const RowsModel& rows_;
    const std::set<std::string>& hidden_;
    const Settings& settings_;
};

// Whether new rows start with the metric of `column` ticked: in `defaults`,
// or among `extras`, the metrics VmafOptions does not hold (SSIMULACRA2,
// Butteraugli, CVVDP).
bool default_metric_ticked(const VmafOptions& defaults, const std::set<std::string>& extras, int column);
// The row's tick boxes, metrics whose column is hidden included.
std::vector<std::string> selected_metrics(const RowData& row_data);
// Whether the row's tick box of `column`'s metric is ticked.
bool row_metric_enabled(const RowData& row_data, int column);
// Whether a score was made where its metric is calculated now.
bool backend_matches(const RowData& row_data, const std::string& key, const MetricProvenance& provenance);
// The Vship build that made a GPU score, where it is not the one that
// calculates for the row; nothing otherwise.
std::optional<VshipBuild> other_vship_build(const RowData& row_data, const MetricProvenance& provenance);
// The tooltip's word on a score calculated on the CPU where the GPU can
// calculate it, marked "(CPU)" in the cell.
QString other_scale_note();
// A metric column's score, worked out once a run.
std::optional<double> score_of(CompletedRun& run, int column);
// Says when frames scored infinity, after a blank line (infinite_frames_text); empty where none did.
QString identical_frames_note(CompletedRun& run, int column);

}  // namespace vml::app
