// OptionsPanel field descriptors and pure per-field application logic
// (decoupled from MainWindow for unit testing).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "vml/options.h"

namespace vml::app {

// Individual OptionsPanel fields that map to VmafOptions members.
enum class PanelField {
    gpu,  // GPU decode checkbox and vendor combo.
    model,
    model_v1,
    model_hdr,
    crop_mode,
    // Separate fields per edge so multi-row edits change only the edited edge.
    manual_source_top,
    manual_source_bottom,
    manual_source_left,
    manual_source_right,
    manual_test_top,
    manual_test_bottom,
    manual_test_left,
    manual_test_right,
    range_in_frames,     // Time vs. Frames unit switch.
    range_start,
    range_end,
    source_lead_frames,  // Frame count or approximate timestamp.
    test_lead_frames,
    scale_algorithm,
    scale_direction,
    n_subsample,
    n_threads,
    first_device,  // From here on one field for each metric: what calculates it (device_field).
};

// Pointer-to-member pair addressing one edge of manual source or test crop.
struct ManualCropBox {
    CropEdges VmafOptions::*video;
    int CropEdges::*edge;

    int& in(VmafOptions& options) const { return (options.*video).*edge; }
    int in(const VmafOptions& options) const { return (options.*video).*edge; }
};
PanelField manual_crop_field(bool source, std::size_t column);
std::optional<ManualCropBox> manual_crop_box_of(PanelField field);

// The field for what calculates a metric (one of metrics_with_a_device), and the metric a field is for.
PanelField device_field(std::string_view metric_key);
std::optional<std::string_view> metric_of_device_field(PanelField field);

// True for pair-specific geometry/timing fields (crop, range, leads) that must
// not be copied into default_options_ for future rows (#22).
bool describes_one_pair(PanelField field);
// True for execution-only fields that don't affect scores: GPU decoding, threads, and what calculates a metric,
// except for those that Vship scores.
bool execution_only(PanelField field);
// Returns the subset of metrics invalidated by `field`, or nullopt if all metrics are affected.
std::optional<std::vector<std::string>> decided_metrics(PanelField field);

// Copy only `field` from `panel` into `target`; returns true if `target` changed.
// (`range_in_frames` is handled per-row by MainWindow::switch_range_unit_of_rows.)
bool apply_field(PanelField field, const VmafOptions& panel, VmafOptions& target, double reference_fps);

}  // namespace vml::app
