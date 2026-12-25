// OptionsPanel field descriptors and pure per-field application logic
// (decoupled from MainWindow for unit testing).
#pragma once

#include <cstddef>
#include <optional>
#include <string>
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
    vmaf_on_gpu,
    // Per-metric GPU/CPU route choices (metric_gpu_routes).
    cambi_on_gpu,
    ciede2000_on_gpu,
    ms_ssim_on_gpu,
    structural_on_gpu,
    psnr_on_gpu,
    ssim_on_gpu,
    xpsnr_on_gpu,
    psnr_hvs_on_gpu,
    vship_build,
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

PanelField metric_route_field(std::size_t route);
const MetricGpuRoute* metric_route_of(PanelField field);

// True for pair-specific geometry/timing fields (crop, range, leads) that must
// not be copied into default_options_ for future rows (#22).
bool describes_one_pair(PanelField field);
// True for execution-only fields (GPU/threads/routes) that don't affect scores.
bool execution_only(PanelField field);
// Returns the subset of metrics invalidated by `field`, or nullopt if all metrics are affected.
std::optional<std::vector<std::string>> decided_metrics(PanelField field);

// Copy only `field` from `panel` into `target`; returns true if `target` changed.
// (`range_in_frames` is handled per-row by MainWindow::switch_range_unit_of_rows.)
bool apply_field(PanelField field, const VmafOptions& panel, VmafOptions& target, double reference_fps);

}  // namespace vml::app
