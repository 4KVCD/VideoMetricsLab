// The Options panel's fields: what each of its controls sets in a video's
// options (OptionsPanel::field_edited), and what an edit of each means for
// the selected rows, for the videos added later and for the scores shown
// (MainWindow::on_panel_field_edited). Free of the window, so that what a
// field copies can be tested without one.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "vml/options.h"

namespace vml::app {

// The VmafOptions values one control of the panel sets.
enum class PanelField {
    gpu,  // the GPU decode box and its maker
    model,
    model_v1,
    model_hdr,
    crop_mode,
    // Manual's eight crop boxes: one field each, so that an edit made with
    // several rows selected changes that edge only, not the other seven
    // crops, which the rows may not share.
    manual_source_top,
    manual_source_bottom,
    manual_source_left,
    manual_source_right,
    manual_test_top,
    manual_test_bottom,
    manual_test_left,
    manual_test_right,
    range_in_frames,  // the range's unit, Time or Frames
    range_start,
    range_end,
    source_lead_frames,  // a lead in frames, or as a time
    test_lead_frames,
    scale_algorithm,
    scale_direction,
    n_subsample,
    n_threads,
    vmaf_on_gpu,
    // CAMBI's, CIEDE2000's and MS-SSIM's own GPU/CPU choices
    // (metric_gpu_routes).
    cambi_on_gpu,
    ciede2000_on_gpu,
    ms_ssim_on_gpu,
    vship_build,
};

// One of Manual's eight crop boxes: a video's crops and one edge of them.
struct ManualCropBox {
    CropEdges VmafOptions::*video;
    int CropEdges::*edge;

    int& in(VmafOptions& options) const { return (options.*video).*edge; }
    int in(const VmafOptions& options) const { return (options.*video).*edge; }
};
// The field of the crop box in `column` (top, bottom, left, right) of the
// source's row or the test video's.
PanelField manual_crop_field(bool source, std::size_t column);
// The box a field names; nothing for another field.
std::optional<ManualCropBox> manual_crop_box_of(PanelField field);

// The field of metric_gpu_routes[`route`]'s choice.
PanelField metric_route_field(std::size_t route);
// The route whose choice a field is; nothing for another field.
const MetricGpuRoute* metric_route_of(PanelField field);

// Black bars or the range (the leads too): they describe one pair's pictures
// and timing. Another video added later, even for another reference, would
// be cut by them unseen (issue #22), so new rows do not take them.
bool describes_one_pair(PanelField field);
// Which GPU and how many threads change how a comparison is made, not what
// it is (the recipe's identity): its scores stay.
bool execution_only(PanelField field);
// The metrics whose scores the field alone decides: a model its own VMAF
// column's, the Vship build Vship's metrics'. Nothing for a field that
// decides every score.
std::optional<std::vector<std::string>> decided_metrics(PanelField field);

// Copies `field` from `panel` (the options the panel shows) into `target`, a
// row's or the new rows' options; whether `target` changed. Only that field:
// copying the whole panel over a mixed multi-row selection would copy the
// first selected row's other values over all the others. `reference_fps`:
// the reference's frame rate, for a time typed over a range in frames.
// The range's unit is switched by the window, row by row
// (switch_range_unit): copied here, it changes nothing.
bool apply_field(PanelField field, const VmafOptions& panel, VmafOptions& target, double reference_fps);

}  // namespace vml::app
