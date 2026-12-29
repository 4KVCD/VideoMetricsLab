#include "panel_field.h"

#include <algorithm>
#include <array>
#include <tuple>
#include <utility>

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

PanelField device_field(std::string_view metric_key) {
    const std::vector<std::string_view>& keys = metrics_with_a_device();
    const auto place = std::ranges::find(keys, metric_key) - keys.begin();
    return static_cast<PanelField>(static_cast<int>(PanelField::first_device) + static_cast<int>(place));
}

std::optional<std::string_view> metric_of_device_field(PanelField field) {
    const int place = static_cast<int>(field) - static_cast<int>(PanelField::first_device);
    return place >= 0 ? std::optional(metrics_with_a_device()[static_cast<std::size_t>(place)]) : std::nullopt;
}

bool describes_one_pair(PanelField field) {
    return field == PanelField::crop_mode || manual_crop_box_of(field).has_value() ||
           field == PanelField::range_in_frames || field == PanelField::range_start || field == PanelField::range_end ||
           field == PanelField::source_lead_frames || field == PanelField::test_lead_frames;
}

bool execution_only(PanelField field) {
    const std::optional<std::string_view> metric = metric_of_device_field(field);
    return field == PanelField::gpu || field == PanelField::n_threads || (metric && !is_vship_metric(*metric));
}

std::optional<std::vector<std::string>> decided_metrics(PanelField field) {
    if (const std::optional<std::string_view> metric = metric_of_device_field(field)) {
        return is_vship_metric(*metric) ? std::vector<std::string>{std::string(*metric)} : std::vector<std::string>();
    }
    switch (field) {
    case PanelField::model:
        return std::vector<std::string>{"vmaf"};
    case PanelField::model_v1:
        return std::vector<std::string>{"vmaf_v1"};
    case PanelField::model_hdr:
        return std::vector<std::string>{"vmaf_hdr"};
    default:
        return std::nullopt;
    }
}

bool apply_field(PanelField field, const VmafOptions& panel, VmafOptions& target, double reference_fps) {
    if (const auto metric = metric_of_device_field(field)) {
        const auto device = panel.devices.of(*metric);
        return target.devices.of(*metric) != device && target.devices.set(*metric, device);
    }
    // Compare only the members this edit can change, including resolved model paths.
    const auto copy = [&](auto... members) {
        const bool unchanged = ((target.*members == panel.*members) && ...);
        if (unchanged) return false;
        ((target.*members = panel.*members), ...);
        return true;
    };
    switch (field) {
    case PanelField::gpu:
        return copy(&VmafOptions::gpu_decode, &VmafOptions::gpu_vendor);
    case PanelField::model:
        return copy(&VmafOptions::model, &VmafOptions::model_choice, &VmafOptions::custom_model_path);
    case PanelField::model_v1:
        return copy(&VmafOptions::model_v1, &VmafOptions::model_choice_v1);
    case PanelField::model_hdr:
        return copy(&VmafOptions::model_hdr, &VmafOptions::model_choice_hdr);
    case PanelField::crop_mode:
        return copy(&VmafOptions::crop_mode);
    case PanelField::manual_source_top:
    case PanelField::manual_source_bottom:
    case PanelField::manual_source_left:
    case PanelField::manual_source_right:
    case PanelField::manual_test_top:
    case PanelField::manual_test_bottom:
    case PanelField::manual_test_left:
    case PanelField::manual_test_right: {
        const ManualCropBox box = *manual_crop_box_of(field);
        const int edge = box.in(panel);
        return std::exchange(box.in(target), edge) != edge;
    }
    case PanelField::range_start:
    case PanelField::range_end: {
        const auto before = target.compared_range();
        apply_range_edge(field, panel, target, reference_fps);
        return target.compared_range() != before;
    }
    case PanelField::source_lead_frames:
    case PanelField::test_lead_frames: {
        const auto before = std::tuple{target.leads, target.source_lead_near, target.test_lead_near};
        apply_lead(field, panel, target);
        return before != std::tie(target.leads, target.source_lead_near, target.test_lead_near);
    }
    case PanelField::scale_algorithm:
        return copy(&VmafOptions::scale_algorithm);
    case PanelField::scale_direction:
        return copy(&VmafOptions::scale_direction);
    case PanelField::n_subsample:
        return copy(&VmafOptions::n_subsample);
    case PanelField::n_threads:
        return copy(&VmafOptions::n_threads);
    case PanelField::range_in_frames:  // Handled per-row by MainWindow::switch_range_unit_of_rows().
    case PanelField::first_device:     // Handled above.
        return false;
    }
    return false;
}

}  // namespace vml::app
