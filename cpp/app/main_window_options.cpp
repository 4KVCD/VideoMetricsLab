// MainWindow Options panel handling: syncing selected rows' settings to the panel and applying edits back to rows.
#include <QComboBox>
#include <QLabel>
#include <QMenu>
#include <QPushButton>
#include <QSet>
#include <QTimer>
#include <QtConcurrent/QtConcurrentRun>

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "cvvdp_display_dialog.h"
#include "formatting.h"
#include "i18n.h"
#include "main_window.h"
#include "result_tabs.h"
#include "options_panel.h"
#include "panel_field.h"
#include "settings_panel.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/comparison_list.h"
#include "vml/cvvdp.h"
#include "vml/crop_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_range.h"
#include "vml/isolated.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/vship.h"

// Window text uses app::tr(), as in main_window.cpp.
namespace vml::app {

namespace {

// Returns true if `field` cannot be edited for `row`. Resolution tests fix
// their scaling algorithm and have no scale direction; "Test both" rows pin
// their scale direction.
bool field_is_fixed_for(const RowData& row, PanelField field) {
    return (field == PanelField::scale_algorithm && row.options.resample_test) ||
           (field == PanelField::scale_direction && (row.options.resample_test || row.scale_direction_pinned));
}

}  // namespace

void MainWindow::on_table_selection_changed() {
    // Show the selected rows' options in the Options panel.
    const std::set<int> rows = videos_->selected_rows();
    // Preserve any in-progress text edits when re-showing the same rows (e.g.
    // after background probing completes).
    const bool same_rows = std::vector<int>(rows.begin(), rows.end()) == panel_target_rows_;
    panel_target_rows_.assign(rows.begin(), rows.end());
    if (rows.empty()) {
        options_panel_->setEnabled(false);
        options_panel_->target_label->setText(
            app::tr("Select one or more videos in the table to view or edit their settings."));
        syncing_panel_ = true;
        options_panel_->show_vmaf_backend(default_options_.vmaf_on_gpu);
        options_panel_->show_metric_routes(default_options_);
        syncing_panel_ = false;
        return;
    }
    // Keep the panel disabled during a run so edits cannot be attached to
    // results computed with the previous settings (this slot also runs when
    // background work finishes).
    options_panel_->setEnabled(!run_active_);
    const RowData& first = *rows_[static_cast<std::size_t>(*rows.begin())];
    if (rows.size() == 1) {
        options_panel_->target_label->setText(app::tr("Editing settings for: {name}", {{"name", name_of(first.path)}}));
    } else {
        options_panel_->target_label->setText(
            ntr("Editing settings for {count} selected video -- editing anything below applies to all of them.",
                "Editing settings for {count} selected videos -- editing anything below applies to all of them.",
                static_cast<long long>(rows.size())));
    }
    options_panel_->keep_typing = same_rows;
    write_panel_options(first.options);
    options_panel_->keep_typing = false;
}

void MainWindow::write_panel_options(const VmafOptions& options) {
    // Populate the panel with `options` and sync header metric checkboxes to
    // the first selected row, suppressing edit handlers while updating.
    syncing_panel_ = true;
    const bool any_selected = !panel_target_rows_.empty();
    const RowData* first = any_selected ? rows_[static_cast<std::size_t>(panel_target_rows_.front())].get() : nullptr;
    std::vector<VmafOptions> selected;
    for (const int row : panel_target_rows_) {
        selected.push_back(rows_[static_cast<std::size_t>(row)]->options);
    }
    if (selected.empty()) {
        selected.push_back(options);
    }
    options_panel_->show_options(options, selected);
    // Refresh "Test both" availability whenever selection, rows, or reference change.
    options_panel_->show_test_both(test_both_refusal());
    const auto any_row_can_change = [this](PanelField field) {
        return panel_target_rows_.empty() || std::any_of(panel_target_rows_.begin(), panel_target_rows_.end(), [&](int row) {
                   return !field_is_fixed_for(*rows_[static_cast<std::size_t>(row)], field);
               });
    };
    options_panel_->scale_algo_combo->setEnabled(any_row_can_change(PanelField::scale_algorithm));
    options_panel_->scale_direction_combo->setEnabled(any_row_can_change(PanelField::scale_direction));
    const std::vector<std::string> requested =
        first != nullptr ? metrics_.requested_metrics(*first) : std::vector<std::string>();
    for (const MetricColumn& metric : metric_columns()) {
        videos_->set_header_tick(
            metric.column, first != nullptr
                               ? std::find(requested.begin(), requested.end(), metric.key) != requested.end()
                               : default_metric_ticked(default_options_, default_extra_metric_keys_, metric.column));
    }
    std::vector<CvvdpSettings> displays;
    bool automatic = !panel_target_rows_.empty();
    for (const int row : panel_target_rows_) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        displays.push_back(row_data.cvvdp);
        automatic = automatic && row_data.cvvdp_automatic;
    }
    std::string preferred = first != nullptr ? first->cvvdp_preset : std::string();
    if (displays.empty()) {
        // No video selected: show the defaults that a new row starts with.
        const CvvdpPreset preset = new_row_cvvdp_preset();
        CvvdpSettings settings;
        settings.display = preset.settings.display;
        displays.push_back(settings);
        preferred = preset.name;
        automatic = cvvdp_default_automatic();
    }
    options_panel_->show_cvvdp(displays, preferred, settings_.cvvdp_presets_json, automatic);
    show_panel_film_grain();
    syncing_panel_ = false;
}

void MainWindow::show_panel_film_grain() {
    // Update the film grain control for the selected rows.
    const bool syncing = std::exchange(syncing_panel_, true);
    std::vector<FilmGrainVideo> videos;
    for (const int row : panel_target_rows_) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        videos.push_back({row_data.video_info ? &*row_data.video_info : nullptr,
                          row_data.options.resample_test.has_value(), film_grain_twinned(row_data)});
    }
    options_panel_->show_film_grain(videos);
    syncing_panel_ = syncing;
}

VmafOptions MainWindow::read_panel_options() const {
    // Read options from the panel and merge FFmpeg-bound metric ticks from the
    // table column headers (PSNR, SSIM, and libvmaf features in registry order;
    // plane metrics follow their parent metric).
    VmafOptions options = options_panel_->read_options();
    for (const MetricDefinition& metric : metrics()) {
        if (!metric.ffmpeg_binding || metric.is_plane()) {
            continue;
        }
        for (const MetricColumn& column : metric_columns()) {
            if (column.key == metric.key) {
                options.set_metric_enabled(metric.key, videos_->header_ticked(column.column));
            }
        }
    }
    return options;
}

void MainWindow::on_panel_field_edited(PanelField field, const std::optional<std::vector<int>>& rows) {
    // Apply one edited panel field to the selected rows (or `rows`). Ignored
    // while a run owns these settings (disabling a text box commits its edit).
    if (syncing_panel_ || run_active_) {
        return;
    }
    const VmafOptions panel = read_panel_options();
    const double reference_fps = rows_.reference() ? rows_.reference()->fps : 0.0;
    // Propagate non-pair-specific choices to defaults so subsequent rows start
    // with the same settings.
    if (!describes_one_pair(field)) {
        apply_field(field, panel, default_options_, reference_fps);
    }
    remember_panel_choice(field, panel);
    if (field == PanelField::vship_build && !vship_probe_ready(panel.vship_build)) {
        // Probe non-default Vship builds lazily when a row selects them.
        (void)QtConcurrent::run([build = panel.vship_build] { detect_vship_device(build, gpu_probes_token()); });
    }
    const bool unit_switched = field == PanelField::range_in_frames;
    const std::vector<int>& edited = rows ? *rows : panel_target_rows_;
    const std::vector<int> applied =
        unit_switched ? switch_range_unit_of_rows(panel.range_unit == RangeUnit::frames, reference_fps, edited)
                      : apply_field_to_rows(field, panel, reference_fps, edited);
    bool filled = false;
    if (field == PanelField::crop_mode) {
        // When switching to Manual crop, seed manual boxes from each row's last run.
        for (const int row : applied) {
            filled = fill_manual_crops(*rows_[static_cast<std::size_t>(row)]) || filled;
        }
        detect_bars_ahead();  // Start background detection if crop mode switched to Auto.
    }
    // Re-sync the panel when applying the field populated extra values (manual
    // crop boxes, converted range units, or clearing the opposite lead).
    const bool lead = field == PanelField::source_lead_frames || field == PanelField::test_lead_frames;
    if (!panel_target_rows_.empty() && (filled || unit_switched || lead)) {
        write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
    }
    const std::vector<int> changed = execution_only(field) ? std::vector<int>() : applied;
    forget_scores_decided_by(field, changed);
    for (const int row : applied) {
        set_row_black_bars(row);
    }
    reload_saved_scores(changed);
    refresh_length_note();  // A range may have been set or cleared.
}

void MainWindow::remember_panel_choice(PanelField field, const VmafOptions& panel) {
    // Persist GPU/CPU routing choices for future sessions.
    if (field == PanelField::vmaf_on_gpu) {
        settings_.default_vmaf_on_gpu = panel.vmaf_on_gpu;
        settings_changed();
    }
    if (metric_route_of(field) != nullptr) {
        settings_.default_cambi_on_gpu = panel.cambi_on_gpu;
        settings_.default_ciede2000_on_gpu = panel.ciede2000_on_gpu;
        settings_.default_ms_ssim_on_gpu = panel.ms_ssim_on_gpu;
        settings_.default_structural_on_gpu = panel.structural_on_gpu;
        settings_.default_psnr_on_gpu = panel.psnr_on_gpu;
        settings_.default_ssim_on_gpu = panel.ssim_on_gpu;
        settings_.default_xpsnr_on_gpu = panel.xpsnr_on_gpu;
        settings_.default_psnr_hvs_on_gpu = panel.psnr_hvs_on_gpu;
        settings_changed();
    }
}

std::vector<int> MainWindow::apply_field_to_rows(PanelField field, const VmafOptions& panel, double reference_fps,
                                                 const std::vector<int>& rows) {
    // Apply `field` to every row in `rows` that allows changing it; return modified rows.
    std::vector<int> applied;
    for (const int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (!field_is_fixed_for(row_data, field) && apply_field(field, panel, row_data.options, reference_fps)) {
            applied.push_back(row);
        }
    }
    return applied;
}

std::vector<int> MainWindow::switch_range_unit_of_rows(bool to_frames, double reference_fps,
                                                       const std::vector<int>& rows) {
    // Convert compared ranges between frames and seconds at the reference FPS
    // (restoring the previous value verbatim on an unedited round-trip).
    // Returns the rows whose range changed.
    std::vector<int> applied;
    for (const int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        const ComparedRange current = row_data.options.compared_range();
        if (field_is_fixed_for(row_data, PanelField::range_in_frames) || current.in_frames() == to_frames) {
            continue;
        }
        row_data.options.set_compared_range(
            switch_range_unit(current, row_data.range_before_unit_switch, to_frames, reference_fps));
        row_data.range_before_unit_switch = current;
        if (!(row_data.options.compared_range() == current)) {
            applied.push_back(row);
        }
    }
    return applied;
}

void MainWindow::forget_scores_decided_by(PanelField field, const std::vector<int>& changed) {
    // Invalidate scores in `changed` that depend on `field`. Fields that only
    // affect specific metrics (e.g. VMAF model or Vship build) drop only those
    // metrics' scores.
    const std::optional<std::vector<std::string>> decided = decided_metrics(field);
    if (!decided) {
        invalidate_completed_results(changed);
        return;
    }
    std::vector<int> without_scores;
    for (const int row : changed) {
        if (rows_[static_cast<std::size_t>(row)]->completed_run) {
            drop_metric_results(row, *decided);
        } else {
            without_scores.push_back(row);
        }
    }
    invalidate_completed_results(without_scores);
}

void MainWindow::on_model_changed(int index) {
    // Set the selected rows' VMAF model, prompting for a .json file if Custom is chosen.
    if (syncing_panel_) {
        return;
    }
    if (vmaf_model_choices()[static_cast<std::size_t>(index)].choice != custom_model_choice) {
        on_panel_field_edited(PanelField::model);
        return;
    }
    const RowsModel::Held selected = rows_.hold(panel_target_rows_);
    const QString path = dialogs_.open_file(app::tr("Select VMAF model file (.json)"), QString());
    const std::vector<int> rows = path.isEmpty() ? std::vector<int>() : rows_to_change(selected);
    if (rows.empty()) {
        // Cancelled, or the target rows are gone/locked by a run: revert the
        // dropdown to the current rows' model without dropping scores.
        show_model_in_list(panel_target_rows_.empty()
                               ? default_options_.model_choice
                               : rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options.model_choice);
        return;
    }
    // Re-select Custom in case a background probe refreshed the panel while the dialog was open.
    show_model_in_list(custom_model_choice);
    options_panel_->custom_model_path = path.toStdString();
    on_panel_field_edited(PanelField::model, rows);
    on_table_selection_changed();  // Selection may have changed while the dialog was open.
}

void MainWindow::show_model_in_list(std::string_view choice) {
    // Update the model dropdown without triggering an edit event.
    const std::vector<ModelChoice>& choices = vmaf_model_choices();
    const auto found = std::find_if(choices.begin(), choices.end(),
                                    [&choice](const ModelChoice& item) { return item.choice == choice; });
    syncing_panel_ = true;
    options_panel_->model_combo->setCurrentIndex(
        found == choices.end() ? 0 : static_cast<int>(found - choices.begin()));
    syncing_panel_ = false;
}

void MainWindow::on_scale_direction_combo_changed(int index) {
    // Set scale direction for selected rows, or add opposite-direction companion rows for "Test both".
    if (syncing_panel_) {
        return;
    }
    if (index == 2) {
        // "Test both" is an action rather than a row value: add a companion row
        // for the opposite direction and restore the dropdown to this row's direction.
        add_opposite_scale_direction_rows(panel_target_rows_);
        if (!panel_target_rows_.empty()) {
            write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
        }
        return;
    }
    on_panel_field_edited(PanelField::scale_direction);
    // Update "Test both" availability for the new scale direction.
    options_panel_->show_test_both(test_both_refusal());
}

ComparisonEntry MainWindow::entry_of(const RowData& row_data) {
    ComparisonEntry entry;
    entry.path = row_data.path;
    entry.media_path = row_data.media_path;
    entry.options = row_data.options;
    entry.metrics = selected_metrics(row_data);
    entry.backends = automatic_perceptual_backends;
    entry.cvvdp = row_data.cvvdp;
    entry.cvvdp_preset = row_data.cvvdp_preset;
    entry.cvvdp_automatic = row_data.cvvdp_automatic;
    if (row_data.video_info) {
        entry.with_film_grain = row_data.video_info->with_film_grain;
    }
    entry.scale_direction_pinned = row_data.scale_direction_pinned;
    entry.film_grain_twin_of = row_data.film_grain_twin_of;
    entry.cvvdp_display_of = row_data.cvvdp_display_of;
    return entry;
}

void MainWindow::take_entry(RowData& row_data, const ComparisonEntry& entry) {
    row_data.media_path = entry.media_path;
    row_data.options = entry.options;
    // Copy metric ticks and CVVDP settings from `entry` instead of keeping row
    // defaults (FFmpeg-bound metric ticks live in `options`).
    row_data.extra_metric_keys.clear();
    for (const std::string& key : entry.metrics) {
        if (!metric_definition(key).ffmpeg_binding) {
            row_data.extra_metric_keys.insert(key);
        }
    }
    row_data.cvvdp = entry.cvvdp;
    row_data.cvvdp_preset = entry.cvvdp_preset;
    row_data.cvvdp_automatic = entry.cvvdp_automatic;
    row_data.scale_direction_pinned = entry.scale_direction_pinned;
    row_data.film_grain_twin_of = entry.film_grain_twin_of;
    row_data.cvvdp_display_of = entry.cvvdp_display_of;
}

int MainWindow::add_companion_row(int row, const ComparisonEntry& entry) {
    // Add a companion row for a variant `entry` derived from `row` (same media
    // file and choices except for the variant's override).
    const std::shared_ptr<RowData> original = rows_[static_cast<std::size_t>(row)];
    const int new_row = add_table_row(entry.path);
    RowData& companion = *rows_[static_cast<std::size_t>(new_row)];
    // Decodes the same file as `row`; saved scores distinguish variants via
    // options, CVVDP display, or film grain choice.
    take_entry(companion, entry);
    // Any entered frame rate propagates from the original file (enter_frame_rate),
    // so don't prompt separately for this companion.
    companion.frame_rate_asked = true;
    companion.video_info = original->video_info;
    if (entry.with_film_grain && companion.video_info) {
        companion.video_info->with_film_grain = entry.with_film_grain;
    }
    if (companion.options.resample_test) {
        // Resolution tests display their downscale/upscale target sizes.
        set_resample_row_info(new_row, *companion.options.resample_test);
    } else {
        set_row_info(new_row, std::optional<VideoInfo>(companion.video_info));
    }
    // Redraw metric cells with the copied settings (add_table_row used defaults).
    set_row_metrics(new_row);
    start_cache_lookup({entry.path});
    // Inherit pairing and alignment state from `row` last, since sharing
    // alignment may set a common range and trigger another cache lookup.
    companion.paired_with = original->paired_with;
    companion.given_range = original->given_range;
    if (rows_.reference()) {
        share_alignment(*original, companion, *rows_.reference(), settings_.align_whole_video);
    }
    refresh_length_note();
    return new_row;
}

void MainWindow::add_opposite_scale_direction_rows(const std::vector<int>& rows) {
    // For each row whose resolution differs from the reference, add a companion
    // row using the opposite scale direction so both can be compared side by side.
    if (!rows_.reference()) {
        // Defer the callout until the combo popup closes so it isn't dismissed with it.
        QTimer::singleShot(0, this, [this] { call_for_reference(options_panel_->scale_direction_combo); });
        return;
    }
    const InList in_list = [this](const std::filesystem::path& path) { return row_index_of_path(path).has_value(); };
    int added = 0;
    // Iterate a copy because adding rows can change the selection.
    for (const int row : std::vector<int>(rows)) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // Skips unprobed rows, resolution tests, CVVDP display rows, existing
        // companions, same-size videos, and already-listed companions.
        const RowAddition companion =
            opposite_direction_addition(entry_of(row_data), row_data.video_info, *rows_.reference(), in_list);
        if (companion.entry) {
            add_companion_row(row, *companion.entry);
            ++added;
        }
    }
    if (added == 0) {
        // "Test both" is disabled in the dropdown with a reason when nothing can be added.
        return;
    }
    notify_done(ntr("Added {count} row testing the opposite scaling direction -- check it and click Calculate "
                    "metrics.",
                    "Added {count} rows testing the opposite scaling direction -- check them and click Calculate "
                    "metrics.",
                    added));
}

InList MainWindow::rows_in_list() const {
    auto paths = std::make_shared<QSet<QString>>();
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        paths->insert(same_path_key(row_data->path));
    }
    return [paths](const std::filesystem::path& path) { return paths->contains(same_path_key(path)); };
}

QString MainWindow::test_both_refusal() const {
    if (!rows_.reference() || panel_target_rows_.empty()) {
        return {};
    }
    const InList in_list = rows_in_list();
    std::vector<RowAddition> additions;
    for (const int row : panel_target_rows_) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        additions.push_back(
            opposite_direction_addition(entry_of(row_data), row_data.video_info, *rows_.reference(), in_list));
    }
    const char* refusal = refusal_of(additions);
    return refusal != nullptr ? app::tr(refusal) : QString();
}

// ---------------------------------------------------------------- CVVDP display

void MainWindow::apply_cvvdp(const std::function<CvvdpSettings(const CvvdpSettings&)>& change,
                             const std::optional<std::vector<int>>& rows, const std::optional<std::string>& preset_name,
                             std::optional<bool> automatic) {
    // Apply `change(old)` to the CVVDP settings of selected rows (or `rows`),
    // optionally updating `preset_name` and `automatic`. Only CVVDP scores are
    // invalidated and re-checked in the cache.
    if (syncing_panel_ || run_active_) {
        return;
    }
    std::vector<int> changed;
    for (const int row : rows ? *rows : panel_target_rows_) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        const CvvdpSettings settings = change(row_data.cvvdp);
        if (row_data.cvvdp_display_of &&
            (automatic.value_or(false) || settings.display.identity() != row_data.cvvdp.display.identity())) {
            // CVVDP display companion rows keep their named display even when
            // selected alongside their parent, though resize_to_display still applies.
            continue;
        }
        if (automatic) {
            row_data.cvvdp_automatic = *automatic;
        }
        if (preset_name && *preset_name != row_data.cvvdp_preset) {
            row_data.cvvdp_preset = *preset_name;
            set_row_metrics(row);  // Refresh tooltip to show the updated preset name.
        }
        if (settings.same_as(row_data.cvvdp)) {
            continue;
        }
        row_data.cvvdp = settings;
        drop_metric_results(row, {"cvvdp"});
        changed.push_back(row);
    }
    reload_saved_scores(changed);
    if (!panel_target_rows_.empty()) {
        write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
    }
}

void MainWindow::on_cvvdp_preset_chosen(int index) {
    // Apply the chosen CVVDP preset's display to selected rows, preserving each
    // row's own `resize_to_display` setting.
    if (syncing_panel_) {
        return;
    }
    const QVariant name = options_panel_->cvvdp_preset_combo->itemData(index);
    if (!name.isValid()) {
        return;  // "Mixed" or "Custom" placeholder entries are not selectable presets.
    }
    // Empty item data represents "Automatic" (display follows the reference).
    const bool automatic = name.toString().isEmpty();
    const std::optional<CvvdpPreset> preset =
        automatic ? std::optional(automatic_cvvdp_preset(rows_.reference() ? &*rows_.reference() : nullptr))
                  : cvvdp_preset_named(name.toString().toStdString(), settings_.cvvdp_presets_json);
    if (preset) {
        apply_cvvdp(
            [&preset](const CvvdpSettings& old) {
                CvvdpSettings settings = old;
                settings.display = preset->settings.display;
                return settings;
            },
            std::nullopt, preset->name, automatic);
    }
}

void MainWindow::on_cvvdp_resize_toggled(bool checked) {
    // Toggle "Scale the video to fill the display" on the selected rows.
    apply_cvvdp([checked](const CvvdpSettings& old) {
        CvvdpSettings settings = old;
        settings.resize_to_display = checked;
        return settings;
    });
}

std::set<std::string> MainWindow::cvvdp_preset_names() const {
    // Return all CVVDP preset names (both built-in and user-defined).
    std::set<std::string> names;
    for (const CvvdpPreset& preset : cvvdp_presets(settings_.cvvdp_presets_json)) {
        names.insert(preset.name);
    }
    return names;
}

void MainWindow::on_cvvdp_add_preset() {
    // Create a new user CVVDP preset seeded from the first selected row's
    // display; saving makes it the default for newly added videos.
    if (panel_target_rows_.empty() || run_active_) {
        return;
    }
    const CvvdpSettings settings = rows_[static_cast<std::size_t>(panel_target_rows_.front())]->cvvdp;
    CvvdpDisplayDialog dialog(settings.display, this, std::nullopt, true, cvvdp_preset_names());
    if (run_cvvdp_dialog_(dialog) != QDialog::Accepted) {
        return;
    }
    save_cvvdp_preset(dialog, settings, std::nullopt, {});
}

void MainWindow::on_cvvdp_edit_display() {
    // Edit the first selected row's CVVDP display (update/rename an existing
    // user preset, save as a new preset, or apply only to selected rows).
    if (panel_target_rows_.empty() || run_active_) {
        return;
    }
    const RowData& first = *rows_[static_cast<std::size_t>(panel_target_rows_.front())];
    const CvvdpSettings settings = first.cvvdp;
    const std::optional<CvvdpPreset> match =
        matching_cvvdp_preset(settings, settings_.cvvdp_presets_json, first.cvvdp_preset);
    const std::optional<std::string> own = match && !match->builtin ? std::optional(match->name) : std::nullopt;
    const RowsModel::Held selected = rows_.hold(panel_target_rows_);
    CvvdpDisplayDialog dialog(settings.display, this, own, false, cvvdp_preset_names());
    if (run_cvvdp_dialog_(dialog) != QDialog::Accepted) {
        return;
    }
    if (dialog.action == "apply") {
        const std::vector<int> rows = rows_to_change(selected);
        if (rows.empty()) {
            return;
        }
        const CvvdpDisplay display = dialog.display();
        apply_cvvdp(
            [&display](const CvvdpSettings& old) {
                CvvdpSettings changed = old;
                changed.display = display;
                return changed;
            },
            rows, std::nullopt, false);
        return;
    }
    // If a run started while the dialog was open, still save the preset without modifying rows.
    save_cvvdp_preset(dialog, settings, dialog.action == "save" ? own : std::nullopt,
                      run_active_ ? std::vector<int>() : rows_.still_listed(selected));
}

void MainWindow::save_cvvdp_preset(const CvvdpDisplayDialog& dialog, const CvvdpSettings& settings,
                                   const std::optional<std::string>& replacing, const std::vector<int>& rows) {
    // Save the dialog's display as a user preset and optionally apply it to
    // `rows`. If `replacing` is set, replaces/renames that preset. New presets
    // become the default for future videos; renaming the default updates it.
    // "Add preset..." passes an empty `rows` so existing CVVDP scores aren't dropped.
    const std::string name = dialog.preset_name();
    const CvvdpDisplay saved = dialog.display();  // Presets store display parameters only, not resize_to_display.
    const bool same_display = saved.identity() == settings.display.identity();
    const bool in_run = run_active_;  // Capture before the confirmation dialog, during which a run could start.
    std::string presets = settings_.cvvdp_presets_json;
    // Find other rows using the replaced preset before modifying it so we can
    // offer to update them instead of silently turning them into "Custom".
    std::vector<int> others;
    if (replacing && !in_run) {
        for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
            const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
            const std::optional<CvvdpPreset> match =
                matching_cvvdp_preset(row_data.cvvdp, presets, row_data.cvvdp_preset);
            if (std::find(rows.begin(), rows.end(), row) == rows.end() && match && match->name == *replacing) {
                others.push_back(row);
            }
        }
    }
    if (replacing) {
        presets = without_user_preset(presets, *replacing);
    }
    try {
        settings_.cvvdp_presets_json = with_user_preset(presets, name, saved);
    } catch (const std::invalid_argument& error) {
        // The dialog validates inputs, but report any error that slips through.
        notify_failed(app::tr("CVVDP preset not saved"), tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (!replacing || settings_.cvvdp_default_preset == *replacing) {
        settings_.cvvdp_default_preset = name;
    }
    settings_changed();
    const auto with_saved_display = [&saved](const CvvdpSettings& old) {
        CvvdpSettings changed = old;
        changed.display = saved;
        return changed;
    };
    if (!rows.empty()) {
        apply_cvvdp(with_saved_display, rows, name, false);
    }
    bool refused = false;  // Avoid overwriting a "too late" notice with "Saved" below.
    if (!others.empty()) {
        const RowsModel::Held held = rows_.hold(others);
        if (same_display) {
            // Rename only: update preset name on other rows without dropping scores.
            apply_cvvdp([](const CvvdpSettings& old) { return old; }, others, name);
        } else if (dialogs_.ask(
                       app::tr("CVVDP preset"),
                       ntr("{count} other video uses your preset \"{name}\". Update it to the saved values too?\n\n"
                           "A CVVDP score made for the old values is cleared; one already saved for the new values "
                           "is shown instead. Choose No to keep the old values (shown as Custom).",
                           "{count} other videos use your preset \"{name}\". Update them to the saved values too?\n\n"
                           "A CVVDP score made for the old values is cleared; one already saved for the new values "
                           "is shown instead. Choose No to keep the old values (shown as Custom).",
                           static_cast<long long>(others.size()), {{"name", QString::fromStdString(*replacing)}}))) {
            refused = too_late_to_change();
            if (!refused) {
                apply_cvvdp(with_saved_display, rows_.still_listed(held), name);
            }
        }
    }
    // Refresh the panel even if no row values changed (e.g. a rename updates the dropdown).
    if (!panel_target_rows_.empty()) {
        write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
    }
    const QString quoted = QString::fromStdString(name);
    QString done;
    if (replacing && in_run && !same_display) {
        // Existing rows keep their old display (now shown as Custom).
        done = app::tr("Saved your CVVDP preset \"{name}\". To use it for these videos, choose it after the run.",
                       {{"name", quoted}});
    } else if (replacing) {
        done = name == *replacing ? app::tr("Saved your CVVDP preset \"{name}\".", {{"name", quoted}})
                                  : app::tr("Renamed your CVVDP preset \"{old}\" to \"{name}\" and saved it.",
                                            {{"old", QString::fromStdString(*replacing)}, {"name", quoted}});
    } else if (!rows.empty()) {
        done = app::tr("Saved the CVVDP preset \"{name}\". Videos added from now on use it (change that in Settings).",
                       {{"name", quoted}});
    } else {
        done = app::tr("Saved the CVVDP preset \"{name}\". Videos added from now on use it (change that in "
                       "Settings); choose it in the CVVDP display list to use it for the selected videos.",
                       {{"name", quoted}});
    }
    if (!refused) {
        notify_when_saved(done);
    }
}

void MainWindow::on_cvvdp_delete_preset() {
    // Delete the selected user CVVDP preset (confirmed by OptionsPanel's two-click guard).
    const QVariant chosen = options_panel_->cvvdp_preset_combo->currentData();
    const std::string name = chosen.isValid() ? chosen.toString().toStdString() : std::string();
    const std::optional<CvvdpPreset> preset =
        name.empty() ? std::nullopt : cvvdp_preset_named(name, settings_.cvvdp_presets_json);
    if (!preset || preset->builtin) {
        return;
    }
    const QString quoted = QString::fromStdString(name);
    settings_.cvvdp_presets_json = without_user_preset(settings_.cvvdp_presets_json, name);
    if (settings_.cvvdp_default_preset == name) {
        settings_.cvvdp_default_preset.clear();  // Fall back to Automatic.
    }
    settings_changed();
    if (!panel_target_rows_.empty()) {
        write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
    }
    notify_when_saved(app::tr("Deleted the CVVDP preset \"{name}\".", {{"name", quoted}}));
}

void MainWindow::on_cvvdp_other_display_requested() {
    // Show a menu of all CVVDP presets to add companion display rows for the selected rows.
    if (panel_target_rows_.empty() || run_active_) {
        return;
    }
    // Presets that cannot add any row are shown disabled with the reason.
    QMenu menu(this);
    const RowsModel::Held selected = rows_.hold(panel_target_rows_);
    const InList in_list = rows_in_list();
    for (const CvvdpPreset& preset : cvvdp_presets(settings_.cvvdp_presets_json)) {
        std::vector<RowAddition> additions;
        for (const int row : panel_target_rows_) {
            const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
            additions.push_back(cvvdp_display_addition(entry_of(row_data), row_data.video_info.has_value(), preset,
                                                       in_list));
        }
        if (const char* refusal = refusal_of(additions)) {
            add_refused_action(&menu, preset_label(preset), app::tr(refusal));
        } else {
            menu.addAction(preset_label(preset))->setData(QString::fromStdString(preset.name));
        }
    }
    const QPushButton* button = options_panel_->cvvdp_other_button;
    const QAction* chosen = menu.exec(button->mapToGlobal(QPoint(0, button->height())));
    const std::vector<int> rows = chosen != nullptr ? rows_to_change(selected) : std::vector<int>();
    if (rows.empty()) {
        return;
    }
    if (const std::optional<CvvdpPreset> preset =
            cvvdp_preset_named(chosen->data().toString().toStdString(), settings_.cvvdp_presets_json)) {
        add_cvvdp_display_rows(rows, *preset);
    }
}

void MainWindow::add_cvvdp_display_rows(const std::vector<int>& rows, const CvvdpPreset& preset) {
    // Add a companion row scoring only CVVDP on `preset`'s display for each
    // eligible row in `rows`.
    const InList in_list = [this](const std::filesystem::path& path) { return row_index_of_path(path).has_value(); };
    int added = 0;
    // Iterate a copy because adding rows can change the selection.
    for (const int row : std::vector<int>(rows)) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // Preserves resize_to_display; skips unprobed rows, existing display
        // companions, the row's own display, and already-listed companions.
        const RowAddition display_row =
            cvvdp_display_addition(entry_of(row_data), row_data.video_info.has_value(), preset, in_list);
        if (display_row.entry) {
            add_companion_row(row, *display_row.entry);
            ++added;
        }
    }
    const QString display = preset_label(preset);
    if (added == 0) {
        return;  // Unusable presets are shown disabled in the menu.
    }
    notify_done(ntr("Added {count} row scoring CVVDP on {display} -- click Calculate metrics.",
                    "Added {count} rows scoring CVVDP on {display} -- click Calculate metrics.", added,
                    {{"display", display}}));
}

// ------------------------------------------------------------------ film grain

std::vector<std::filesystem::path> MainWindow::choose_film_grain(const std::vector<int>& rows, bool reference,
                                                                 bool with) {
    // Set film grain scoring (`with`) for `rows` (and optionally the reference).
    // Invalidates and returns paths of rows whose cache lookup token changed.
    std::vector<int> affected = rows;
    if (reference) {
        affected.resize(rows_.size());
        std::iota(affected.begin(), affected.end(), 0);  // Reference change affects every row.
    }
    const auto token = [this](int row) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        return rows_.reference()
                   ? lookup_token(rows_.reference()->path, row_data.identity_path(), analysis_request_of(row_data))
                   : std::string();
    };
    std::vector<std::string> before;
    for (const int row : affected) {
        before.push_back(token(row));
    }
    if (reference && rows_.reference()) {
        rows_.set_reference_film_grain(with);
        for (const std::shared_ptr<RowData>& row_data : rows_) {
            if (row_data->options.resample_test && row_data->video_info) {
                take_film_grain(*row_data->video_info, *rows_.reference());  // Resolution tests mirror the reference.
            }
        }
        show_source_label();
    }
    for (const int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (!row_data.options.resample_test && row_data.video_info && film_grain_choosable(*row_data.video_info) &&
            !film_grain_twinned(row_data)) {
            row_data.video_info->with_film_grain = with;
            set_row_info(row, row_data.video_info);  // Refresh the Media info film-grain tag.
        }
    }
    std::vector<int> changed;
    std::vector<std::filesystem::path> paths;
    for (std::size_t i = 0; i < affected.size(); ++i) {
        if (token(affected[i]) != before[i]) {
            changed.push_back(affected[i]);
            paths.push_back(rows_[static_cast<std::size_t>(affected[i])]->path);
        }
    }
    invalidate_completed_results(changed);
    result_tabs_->sync_frame_compare();  // Keep viewers in sync with how videos are scored.
    return paths;
}

std::vector<std::filesystem::path> MainWindow::apply_film_grain_default() {
    // Apply Settings' default film grain choice to any unchosen videos (and
    // the reference), unless set to Ask. Returns paths needing cache re-lookup.
    const std::optional<bool> with = film_grain_default_choice(settings_.film_grain_default);
    if (!with) {
        return {};
    }
    const auto unchosen = [](const VideoInfo& info) { return film_grain_choosable(info) && !info.with_film_grain; };
    std::vector<int> rows;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (!row_data.options.resample_test && row_data.video_info && unchosen(*row_data.video_info)) {
            rows.push_back(row);
        }
    }
    const bool reference = rows_.reference() && unchosen(*rows_.reference());
    if (rows.empty() && !reference) {
        return {};
    }
    return choose_film_grain(rows, reference, *with);
}

void MainWindow::offer_film_grain_twins(const std::vector<std::filesystem::path>& paths) {
    // For duplicate video paths, offer to add a twin row scored with the
    // opposite film grain choice. Re-look up each row by path after its modal
    // dialog in case background probing changed row indices.
    if (run_active_) {
        return;
    }
    const auto twinnable = [this](const std::optional<int>& row) -> const RowData* {
        if (!row) {
            return nullptr;
        }
        // Eligible if not already a twin and no twin exists for this row yet.
        const RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
        ComparisonEntry entry = entry_of(row_data);
        const bool can =
            row_data.video_info && !film_grain_twinned(row_data) && film_grain_twin_entry(entry, *row_data.video_info);
        return can ? &row_data : nullptr;
    };
    for (const std::filesystem::path& path : paths) {
        const RowData* row_data = twinnable(row_index_of_path(path));
        if (row_data == nullptr) {
            continue;  // Ignore already-listed videos that cannot be twinned.
        }
        const bool with = effective_film_grain(*row_data->video_info).scoring == GrainScoring::with;
        const QString question =
            with ? app::tr("{name} is already in the list. Add it again, scored without its film grain, to compare "
                           "the two?",
                           {{"name", name_of(path)}})
                 : app::tr("{name} is already in the list. Add it again, scored with its film grain, to compare the "
                           "two?",
                           {{"name", name_of(path)}});
        if (!ask_to_change(app::tr("Already added"), question)) {
            if (run_active_) {
                return;
            }
            continue;
        }
        if (const std::optional<int> row = row_index_of_path(path); twinnable(row)) {
            add_film_grain_twin(*row);
        }
    }
}

void MainWindow::add_film_grain_twin(int row) {
    // Add a companion row scoring `row` with the opposite film grain choice,
    // explicitly locking the original row's current choice so a later prompt
    // cannot make both rows identical.
    const RowData& original = *rows_[static_cast<std::size_t>(row)];
    ComparisonEntry entry = entry_of(original);
    const std::optional<ComparisonEntry> twin = film_grain_twin_entry(entry, *original.video_info);
    if (!twin) {
        return;  // Only offered for twinnable rows (offer_film_grain_twins).
    }
    start_cache_lookup(choose_film_grain({row}, false, *entry.with_film_grain));
    add_companion_row(row, *twin);
    show_panel_film_grain();  // Original row's film grain choice is now locked.
    notify_done(app::tr("Added {name} again, scored with the other film grain choice -- check it and click "
                        "Calculate metrics.",
                        {{"name", name_of(entry.path)}}));
}

bool MainWindow::film_grain_twinned(const RowData& row_data) const {
    if (row_data.film_grain_twin_of) {
        return true;
    }
    return std::any_of(rows_.begin(), rows_.end(), [&row_data](const auto& row) {
        return row->film_grain_twin_of && same_path(*row->film_grain_twin_of, row_data.path);
    });
}

bool MainWindow::fill_manual_crops(RowData& row_data) {
    VmafOptions& options = row_data.options;
    const CompletedRun* run = row_data.completed_run.get();
    if (options.crop_mode != CropMode::manual || !options.manual_source_crop.none() ||
        !options.manual_test_crop.none() || run == nullptr) {
        return false;
    }
    // Seed manual crop edges from the last run's detected boxes for easy tweaking.
    const ComparisonResult& result = run->result;
    if (result.source_crop) {
        options.manual_source_crop = edges_of_box(*result.source_crop, result.source_info);
    }
    if (result.distorted_crop && !result.resample_target) {
        options.manual_test_crop = edges_of_box(*result.distorted_crop, result.distorted_info);
    }
    return !options.manual_source_crop.none() || !options.manual_test_crop.none();
}

void MainWindow::on_film_grain_chosen(bool with) {
    // Apply the Options panel's film grain choice to the selected rows.
    if (syncing_panel_ || run_active_) {
        return;
    }
    start_cache_lookup(choose_film_grain(panel_target_rows_, false, with));
    show_panel_film_grain();
}

}  // namespace vml::app
