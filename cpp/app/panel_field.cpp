#include "panel_field.h"

#include <algorithm>
#include <array>

#include "vml/frame_range.h"
#include "vml/metrics.h"
#include "vml/vship_run.h"

namespace vml::app {

namespace {

// Manual crop edges in Top, Bottom, Left, Right column order.
constexpr std::array<int CropEdges::*, 4> crop_edges{&CropEdges::top, &CropEdges::bottom, &CropEdges::left,
                                                     &CropEdges::right};
constexpr std::array<PanelField, 4> source_crop_fields{PanelField::manual_source_top, PanelField::manual_source_bottom,
                                                       PanelField::manual_source_left, PanelField::manual_source_right};
constexpr std::array<PanelField, 4> test_crop_fields{PanelField::manual_test_top, PanelField::manual_test_bottom,
                                                     PanelField::manual_test_left, PanelField::manual_test_right};

// Ordered to match metric_gpu_routes (verified by static_asserts below).
constexpr std::array<PanelField, 8> metric_route_fields{
    PanelField::cambi_on_gpu, PanelField::ciede2000_on_gpu, PanelField::ms_ssim_on_gpu, PanelField::structural_on_gpu,
    PanelField::psnr_on_gpu,  PanelField::ssim_on_gpu,      PanelField::xpsnr_on_gpu,   PanelField::psnr_hvs_on_gpu};
static_assert(metric_route_fields.size() == metric_gpu_routes.size());
static_assert(metric_gpu_routes[0].choice == RouteChoice::cambi &&
              metric_gpu_routes[1].choice == RouteChoice::ciede2000 &&
              metric_gpu_routes[2].choice == RouteChoice::ms_ssim &&
              metric_gpu_routes[3].choice == RouteChoice::structural &&
              metric_gpu_routes[4].choice == RouteChoice::psnr &&
              metric_gpu_routes[5].choice == RouteChoice::ssim &&
              metric_gpu_routes[6].choice == RouteChoice::xpsnr &&
              metric_gpu_routes[7].choice == RouteChoice::psnr_hvs);

template <std::size_t N>
std::optional<std::size_t> index_in(const std::array<PanelField, N>& fields, PanelField field) {
    const auto found = std::find(fields.begin(), fields.end(), field);
    return found == fields.end() ? std::nullopt : std::optional(static_cast<std::size_t>(found - fields.begin()));
}

// Apply an edited range start or end to `target`, preserving its existing
// unit/precision unless the panel uses a different unit (frames vs. time).
void apply_range_edge(PanelField field, const VmafOptions& panel, VmafOptions& target, double reference_fps) {
    const bool start_edited = field == PanelField::range_start;
    const bool panel_in_frames = panel.range_unit == RangeUnit::frames;
    if ((target.range_unit == RangeUnit::frames) != panel_in_frames) {
        // Target row uses the other unit: adopt the panel's full range.
        target.set_compared_range(panel.compared_range());
    } else if (!panel_in_frames) {
        long long start = target.range_time_ms(target.range_start);
        long long end = target.range_time_ms(target.range_end);
        (start_edited ? start : end) = panel.range_time_ms(start_edited ? panel.range_start : panel.range_end);
        // Preserve millisecond ranges converted from frames unless whole seconds match.
        if (target.range_unit == RangeUnit::milliseconds) {
            target.set_compared_range(time_range_at(start, end, reference_fps));
        } else {
            target.set_time_range(start, end);
        }
    } else if (start_edited) {
        target.range_start = panel.range_start;
    } else {
        target.range_end = panel.range_end;
    }
}

// Apply an edited source or test lead (exact frame count or approximate time).
// Setting a timed lead clears the opposite side's lead (alignment computes both);
// setting an exact frame count clears the opposite side's timed lead.
void apply_lead(PanelField field, const VmafOptions& panel, VmafOptions& target) {
    const bool source = field == PanelField::source_lead_frames;
    long long& frames = source ? target.leads.source : target.leads.test;
    double& near = source ? target.source_lead_near : target.test_lead_near;
    const long long panel_frames = source ? panel.leads.source : panel.leads.test;
    const double panel_near = source ? panel.source_lead_near : panel.test_lead_near;
    if (target.resample_test) {
        frames = 0;
        near = 0.0;
    } else if (panel_near > 0) {
        if (panel_near != near) {
            target.leads = {};
        }
        (source ? target.test_lead_near : target.source_lead_near) = 0.0;
        near = panel_near;
    } else {
        if (panel_frames != frames) {
            (source ? target.test_lead_near : target.source_lead_near) = 0.0;
        }
        frames = panel_frames;
        near = 0.0;
    }
}

}  // namespace

PanelField manual_crop_field(bool source, std::size_t column) {
    return (source ? source_crop_fields : test_crop_fields)[column];
}

std::optional<ManualCropBox> manual_crop_box_of(PanelField field) {
    if (const std::optional<std::size_t> column = index_in(source_crop_fields, field)) {
        return ManualCropBox{&VmafOptions::manual_source_crop, crop_edges[*column]};
    }
    if (const std::optional<std::size_t> column = index_in(test_crop_fields, field)) {
        return ManualCropBox{&VmafOptions::manual_test_crop, crop_edges[*column]};
    }
    return std::nullopt;
}

PanelField metric_route_field(std::size_t route) { return metric_route_fields[route]; }

const MetricGpuRoute* metric_route_of(PanelField field) {
    const std::optional<std::size_t> route = index_in(metric_route_fields, field);
    return route ? &metric_gpu_routes[*route] : nullptr;
}

bool describes_one_pair(PanelField field) {
    return field == PanelField::crop_mode || manual_crop_box_of(field).has_value() ||
           field == PanelField::range_in_frames || field == PanelField::range_start || field == PanelField::range_end ||
           field == PanelField::source_lead_frames || field == PanelField::test_lead_frames;
}

bool execution_only(PanelField field) {
    return field == PanelField::gpu || field == PanelField::n_threads || field == PanelField::vmaf_on_gpu ||
           metric_route_of(field) != nullptr;
}

std::optional<std::vector<std::string>> decided_metrics(PanelField field) {
    switch (field) {
    case PanelField::model:
        return std::vector<std::string>{"vmaf"};
    case PanelField::model_v1:
        return std::vector<std::string>{"vmaf_v1"};
    case PanelField::model_hdr:
        return std::vector<std::string>{"vmaf_hdr"};
    case PanelField::vship_build: {
        std::vector<std::string> keys;
        for (const MetricDefinition& metric : metrics()) {
            if (metric.scorer != MetricScorer::structural_cpu && is_perceptual_metric(metric.key)) {
                keys.emplace_back(metric.key);
            }
        }
        return keys;
    }
    default:
        return std::nullopt;
    }
}

bool apply_field(PanelField field, const VmafOptions& panel, VmafOptions& target, double reference_fps) {
    const VmafOptions before = target;
    switch (field) {
    case PanelField::gpu:
        target.gpu_decode = panel.gpu_decode;
        target.gpu_vendor = panel.gpu_vendor;
        break;
    case PanelField::model:
        target.model = panel.model;
        target.model_choice = panel.model_choice;
        target.custom_model_path = panel.custom_model_path;
        break;
    case PanelField::model_v1:
        target.model_v1 = panel.model_v1;
        target.model_choice_v1 = panel.model_choice_v1;
        break;
    case PanelField::model_hdr:
        target.model_hdr = panel.model_hdr;
        target.model_choice_hdr = panel.model_choice_hdr;
        break;
    case PanelField::crop_mode:
        target.crop_mode = panel.crop_mode;
        break;
    case PanelField::manual_source_top:
    case PanelField::manual_source_bottom:
    case PanelField::manual_source_left:
    case PanelField::manual_source_right:
    case PanelField::manual_test_top:
    case PanelField::manual_test_bottom:
    case PanelField::manual_test_left:
    case PanelField::manual_test_right: {
        const ManualCropBox box = *manual_crop_box_of(field);
        box.in(target) = box.in(panel);
        break;
    }
    case PanelField::range_in_frames:
        break;  // Handled per-row by MainWindow::switch_range_unit_of_rows().
    case PanelField::range_start:
    case PanelField::range_end:
        apply_range_edge(field, panel, target, reference_fps);
        break;
    case PanelField::source_lead_frames:
    case PanelField::test_lead_frames:
        apply_lead(field, panel, target);
        break;
    case PanelField::scale_algorithm:
        target.scale_algorithm = panel.scale_algorithm;
        break;
    case PanelField::scale_direction:
        target.scale_direction = panel.scale_direction;
        break;
    case PanelField::n_subsample:
        target.n_subsample = panel.n_subsample;
        break;
    case PanelField::n_threads:
        target.n_threads = panel.n_threads;
        break;
    case PanelField::vmaf_on_gpu:
        target.vmaf_on_gpu = panel.vmaf_on_gpu;
        break;
    case PanelField::cambi_on_gpu:
    case PanelField::ciede2000_on_gpu:
    case PanelField::structural_on_gpu:
    case PanelField::ms_ssim_on_gpu:
    case PanelField::psnr_on_gpu:
    case PanelField::ssim_on_gpu:
    case PanelField::xpsnr_on_gpu:
    case PanelField::psnr_hvs_on_gpu: {
        bool VmafOptions::*const on_gpu = metric_route_of(field)->on_gpu;
        target.*on_gpu = panel.*on_gpu;
        break;
    }
    case PanelField::vship_build:
        target.vship_build = panel.vship_build;
        break;
    }
    return !(target == before);
}

}  // namespace vml::app
