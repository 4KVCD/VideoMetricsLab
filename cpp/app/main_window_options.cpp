// The window's Options panel part (the Python app's MainWindow, its
// "per-video settings panel"): the selected rows' settings shown in the
// panel, and each control the user edits applied to them.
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

// The window's text is app::tr's, as in main_window.cpp.
namespace vml::app {

namespace {

// The Options panel's fields a row cannot change. A resolution test has its
// own scaling algorithm and scales in no direction; a "Test both" row's
// direction is what its name says.
bool field_is_fixed_for(const RowData& row, PanelField field) {
    return (field == PanelField::scale_algorithm && row.options.resample_test) ||
           (field == PanelField::scale_direction && (row.options.resample_test || row.scale_direction_pinned));
}

}  // namespace

void MainWindow::on_table_selection_changed() {
    // Shows the selected rows' options in the Options panel.
    const std::set<int> rows = videos_->selected_rows();
    // The same rows shown again, as background work ends: what is being typed
    // in the panel for them stays.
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
    // A run owns these settings until it finishes. This is reached when
    // background work finishes as well as when the user clicks a row. Don't
    // enable the panel during a run: a change made there would be attached to
    // a result calculated with the previous settings.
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
    // Shows `options` in the panel, with the first selected row's metrics in
    // the headings, without the handlers reading their own changes back as
    // edits.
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
    // Each time the selection, its rows or the reference change, as each
    // of those shows the panel again.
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
        // No video selected: what a new one starts with.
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
    // The selected rows' videos' film grain choice.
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
    // The options the panel shows, with FFmpeg's metrics ticked in the
    // table's column headings (PSNR and SSIM, libvmaf features, in the
    // registry's order). The planes come with their metric's tick.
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
    // Applies one edited control to the selected rows, or `rows` (apply_field:
    // only that field). Nothing during a run, which owns these settings: a box
    // being typed in commits its value when the panel is disabled.
    if (syncing_panel_ || run_active_) {
        return;
    }
    const VmafOptions panel = read_panel_options();
    const double reference_fps = rows_.reference() ? rows_.reference()->fps : 0.0;
    // New rows start with the choices last made here, so that several similar
    // files need not each be set up from scratch; but not what describes one
    // pair alone.
    if (!describes_one_pair(field)) {
        apply_field(field, panel, default_options_, reference_fps);
    }
    remember_panel_choice(field, panel);
    if (field == PanelField::vship_build && !vship_probe_ready(panel.vship_build)) {
        // Its GPU check, for the rows to say what it can calculate: a build
        // other than the default is checked only when a row chooses it.
        (void)QtConcurrent::run([build = panel.vship_build] { detect_vship_device(build, gpu_probes_token()); });
    }
    const bool unit_switched = field == PanelField::range_in_frames;
    const std::vector<int>& edited = rows ? *rows : panel_target_rows_;
    const std::vector<int> applied =
        unit_switched ? switch_range_unit_of_rows(panel.range_unit == RangeUnit::frames, reference_fps, edited)
                      : apply_field_to_rows(field, panel, reference_fps, edited);
    bool filled = false;
    if (field == PanelField::crop_mode) {
        // Manual chosen: the boxes each row's last run cut, to start from.
        for (const int row : applied) {
            filled = fill_manual_crops(*rows_[static_cast<std::size_t>(row)]) || filled;
        }
        detect_bars_ahead();  // Black bars turned to Auto
    }
    // Shown again where the rows now hold more than the edit: the crops
    // filled in, the range in its new unit, or the other side's lead cleared
    // by a lead as a time.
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
    refresh_length_note();  // a range set or cleared
}

void MainWindow::remember_panel_choice(PanelField field, const VmafOptions& panel) {
    // VMAF's GPU/CPU choice, and the other metrics' own: the next session
    // starts with the last choice.
    if (field == PanelField::vmaf_on_gpu) {
        settings_.default_vmaf_on_gpu = panel.vmaf_on_gpu;
        settings_changed();
    }
    if (metric_route_of(field) != nullptr) {
        settings_.default_cambi_on_gpu = panel.cambi_on_gpu;
        settings_.default_ciede2000_on_gpu = panel.ciede2000_on_gpu;
        settings_.default_ms_ssim_on_gpu = panel.ms_ssim_on_gpu;
        settings_changed();
    }
}

std::vector<int> MainWindow::apply_field_to_rows(PanelField field, const VmafOptions& panel, double reference_fps,
                                                 const std::vector<int>& rows) {
    // Those of `rows` that `field` changed, where a row can change it.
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
    // Another unit for the ranges of `rows`: the same part of the videos
    // in it, at the reference's frame rate, or the range as it was typed
    // where it is switched back with no edit; the panel then shows it.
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
    // The `changed` rows' scores made with what `field` was. A model decides
    // its own VMAF column's score only, and the Vship build Vship's metrics'
    // scores: the rest stay.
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
    // Sets the selected rows' VMAF model, asking for the file of a custom one.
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
        // Cancelled, or the rows gone or a run's: the model stays the one the
        // selected rows have, and so do their scores.
        show_model_in_list(panel_target_rows_.empty()
                               ? default_options_.model_choice
                               : rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options.model_choice);
        return;
    }
    // Chosen again: a video read meanwhile has the panel show the rows' own.
    show_model_in_list(custom_model_choice);
    options_panel_->custom_model_path = path.toStdString();
    on_panel_field_edited(PanelField::model, rows);
    on_table_selection_changed();  // the rows selected now may be others
}

void MainWindow::show_model_in_list(std::string_view choice) {
    // Not read back as the user's choice.
    const std::vector<ModelChoice>& choices = vmaf_model_choices();
    const auto found = std::find_if(choices.begin(), choices.end(),
                                    [&choice](const ModelChoice& item) { return item.choice == choice; });
    syncing_panel_ = true;
    options_panel_->model_combo->setCurrentIndex(
        found == choices.end() ? 0 : static_cast<int>(found - choices.begin()));
    syncing_panel_ = false;
}

void MainWindow::on_scale_direction_combo_changed(int index) {
    // Sets which video the selected rows resize, or adds the other direction
    // for "Test both".
    if (syncing_panel_) {
        return;
    }
    if (index == 2) {
        // "Test both" is not a value a row can have: it is an action that adds
        // a row for the other direction and leaves this row's direction as it
        // is, so the dropdown goes back to that direction.
        add_opposite_scale_direction_rows(panel_target_rows_);
        if (!panel_target_rows_.empty()) {
            write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
        }
        return;
    }
    on_panel_field_edited(PanelField::scale_direction);
    // The row the other way is another one now: "Test both" may add it.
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
    // The entry's metric ticks and CVVDP display. Don't keep the defaults:
    // where they leave CVVDP out, a video with CVVDP ticked would get a
    // companion without it. The ticks FFmpeg calculates are in the options.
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
    // A row for `entry`, a variant of `row` a builder made (comparison_list.h):
    // a made-up stand-in that compares the same file as `row` with the same
    // choices, but for what the variant changes.
    const std::shared_ptr<RowData> original = rows_[static_cast<std::size_t>(row)];
    const int new_row = add_table_row(entry.path);
    RowData& companion = *rows_[static_cast<std::size_t>(new_row)];
    // It decodes the same file as the row it came from; what differs, the
    // saved scores tell apart through the options, the display or the film
    // grain.
    take_entry(companion, entry);
    // A frame rate entered for its file reaches it too (enter_frame_rate):
    // not asked for it on its own as it is added.
    companion.frame_rate_asked = true;
    companion.video_info = original->video_info;
    if (entry.with_film_grain && companion.video_info) {
        companion.video_info->with_film_grain = entry.with_film_grain;
    }
    if (companion.options.resample_test) {
        // A resolution test's display: what it scales the reference to, as its test's row.
        set_resample_row_info(new_row, *companion.options.resample_test);
    } else {
        set_row_info(new_row, std::optional<VideoInfo>(companion.video_info));
    }
    // Drawn again with the copied choices: the row was drawn with the
    // defaults when added.
    set_row_metrics(new_row);
    start_cache_lookup({entry.path});
    // The same pair as `row`: its check, under way or answered, is taken, and
    // what a new reference would take from `row` it would take from this one.
    // Last, as a common length may be set here and the scores looked up again.
    companion.paired_with = original->paired_with;
    companion.given_range = original->given_range;
    if (rows_.reference()) {
        share_alignment(*original, companion, *rows_.reference(), settings_.align_whole_video);
    }
    refresh_length_note();
    return new_row;
}

void MainWindow::add_opposite_scale_direction_rows(const std::vector<int>& rows) {
    // For each of `rows` whose resolution differs from the reference's, adds
    // a second row for the same test video with the other scale direction, so
    // that "scale the source down" and "scale the test video up" can be run
    // and compared side by side, rather than one picked and the other run
    // again later.
    if (!rows_.reference()) {
        // Said over the drop-down "Test both" was picked from, once its list
        // has closed: a popup opened while it closes would close with it.
        QTimer::singleShot(0, this, [this] { call_for_reference(options_panel_->scale_direction_combo); });
        return;
    }
    const InList in_list = [this](const std::filesystem::path& path) { return row_index_of_path(path).has_value(); };
    int added = 0;
    // By value: adding rows does not change these, but the selection can.
    for (const int row : std::vector<int>(rows)) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // None for a row not read yet, a resolution test (it scales the
        // reference itself, in no direction), a row scoring another display
        // (its own row is the one to test both ways), a companion already
        // (the row it was made from is the other direction: without this,
        // "Test both" on a companion adds a needless third row named
        // "x [upscale-...] [downscale-...]"), a video of the reference's size
        // (both directions are alike), or one added already.
        const RowAddition companion =
            opposite_direction_addition(entry_of(row_data), row_data.video_info, *rows_.reference(), in_list);
        if (companion.entry) {
            add_companion_row(row, *companion.entry);
            ++added;
        }
    }
    if (added == 0) {
        // The list shows "Test both" disabled, with why, when it would add
        // nothing (test_both_refusal).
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

// --------------------------------------------------------------- CVVDP's display

void MainWindow::apply_cvvdp(const std::function<CvvdpSettings(const CvvdpSettings&)>& change,
                             const std::optional<std::vector<int>>& rows, const std::optional<std::string>& preset_name,
                             std::optional<bool> automatic) {
    // Gives the selected rows (or `rows`) new CVVDP settings, `change(old)`,
    // and `preset_name` as the preset they were given; with `automatic`,
    // whether their display follows the reference from now on. Only CVVDP's
    // score depends on them: a row keeps every other score, loses a CVVDP
    // score made for the old settings, and gets back one saved for the new
    // ones, if there is one.
    if (syncing_panel_ || run_active_) {
        return;
    }
    std::vector<int> changed;
    for (const int row : rows ? *rows : panel_target_rows_) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        const CvvdpSettings settings = change(row_data.cvvdp);
        if (row_data.cvvdp_display_of &&
            (automatic.value_or(false) || settings.display.identity() != row_data.cvvdp.display.identity())) {
            // A row scoring another display (add_cvvdp_display_rows) keeps the
            // display its name says, when its own row, selected with it, is
            // given another; whether the video fills the display follows.
            continue;
        }
        if (automatic) {
            row_data.cvvdp_automatic = *automatic;
        }
        if (preset_name && *preset_name != row_data.cvvdp_preset) {
            row_data.cvvdp_preset = *preset_name;
            set_row_metrics(row);  // the score's tooltip names the preset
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
    // Gives the selected rows the display of the CVVDP preset chosen. The
    // display only: "Scale the video to fill the display" is the video's own
    // setting, which choosing a built-in preset must not switch off.
    if (syncing_panel_) {
        return;
    }
    const QVariant name = options_panel_->cvvdp_preset_combo->itemData(index);
    if (!name.isValid()) {
        return;  // "Mixed" or "Custom", which are no preset
    }
    // "Automatic" (an empty name, which no preset has): the display follows
    // the reference again.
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
    // Sets "Scale the video to fill the display" on the selected rows.
    apply_cvvdp([checked](const CvvdpSettings& old) {
        CvvdpSettings settings = old;
        settings.resize_to_display = checked;
        return settings;
    });
}

std::set<std::string> MainWindow::cvvdp_preset_names() const {
    // The names of every CVVDP preset, built-in and saved.
    std::set<std::string> names;
    for (const CvvdpPreset& preset : cvvdp_presets(settings_.cvvdp_presets_json)) {
        names.insert(preset.name);
    }
    return names;
}

void MainWindow::on_cvvdp_add_preset() {
    // A new preset of the user's own, starting from the first selected row's
    // display. Like every preset they save, it becomes the default for new
    // videos: someone who tunes CVVDP will keep using it.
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
    // Edits the first selected row's display. Saving can rename and update
    // the user's preset it came from, or keep it as a new one; "Apply without
    // saving" only changes the selected rows.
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
    // Once a run has started, only saved, so that what was typed is kept.
    save_cvvdp_preset(dialog, settings, dialog.action == "save" ? own : std::nullopt,
                      run_active_ ? std::vector<int>() : rows_.still_listed(selected));
}

void MainWindow::save_cvvdp_preset(const CvvdpDisplayDialog& dialog, const CvvdpSettings& settings,
                                   const std::optional<std::string>& replacing, const std::vector<int>& rows) {
    // Saves the dialog's display as a user preset, and from the display
    // editor gives it to `rows`, those selected as it opened. With
    // `replacing`, the new preset takes its place, and so renames it. A new
    // preset becomes the default for new videos, and a renamed default stays
    // the default under its new name.
    //
    // "Add preset..." does not change the rows (`rows` empty): making
    // a preset is not choosing it, and applying it would drop the selected
    // video's CVVDP score.
    const std::string name = dialog.preset_name();
    const CvvdpDisplay saved = dialog.display();  // a preset is a display, not the resize choice
    const bool same_display = saved.identity() == settings.display.identity();
    const bool in_run = run_active_;  // as it is saved: one can still start under the question below
    std::string presets = settings_.cvvdp_presets_json;
    // The other videos using the preset being replaced, found before it
    // changes. Don't update only the selected ones: the rest would keep the
    // old values and show as "Custom", unasked.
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
        // The dialog checked the name and the display: kept as a failure
        // in the indicator, should one get past it.
        notify_failed(app::tr("CVVDP preset not saved"), tr_message(QString::fromStdString(error.what())));
        return;
    }
    if (!replacing || settings_.cvvdp_default_preset == *replacing) {
        settings_.cvvdp_default_preset = name;
    }
    const std::optional<std::string> error = settings_changed();
    const auto with_saved_display = [&saved](const CvvdpSettings& old) {
        CvvdpSettings changed = old;
        changed.display = saved;
        return changed;
    };
    if (!rows.empty()) {
        apply_cvvdp(with_saved_display, rows, name, false);
    }
    bool refused = false;  // the other videos' change: said then, and not replaced by "Saved" below
    if (!others.empty()) {
        const RowsModel::Held held = rows_.hold(others);
        if (same_display) {
            // Renamed only: the videos keep their values, and the name.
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
    // apply_cvvdp shows the panel again only when a row changed; a rename
    // changes no row but does change the dropdown.
    if (!panel_target_rows_.empty()) {
        write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
    }
    const QString quoted = QString::fromStdString(name);
    QString done;
    if (replacing && in_run && !same_display) {
        // The videos keep the display they had, shown as Custom from now on.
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
    if (!error && !refused) {  // a failure is said already
        notify_done(done);
    }
}

void MainWindow::on_cvvdp_delete_preset() {
    // Deletes the user's chosen CVVDP preset: Delete preset was clicked
    // twice (OptionsPanel), its line saying what the second click deletes.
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
        settings_.cvvdp_default_preset.clear();  // Automatic
    }
    const std::optional<std::string> error = settings_changed();
    if (!panel_target_rows_.empty()) {
        write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
    }
    if (!error) {  // a failure is said already
        notify_done(app::tr("Deleted the CVVDP preset \"{name}\".", {{"name", quoted}}));
    }
}

void MainWindow::on_cvvdp_other_display_requested() {
    // A menu of every preset under the button; the one chosen is scored for
    // the selected rows beside their own displays.
    if (panel_target_rows_.empty() || run_active_) {
        return;
    }
    // A display that would add no row for any selected row is shown
    // disabled, with why beside it. The menu opens with every display so,
    // too: it says why there is nothing to add.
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
    // For each of `rows`, a row that scores CVVDP alone on `preset`'s display:
    // the other metrics stay the row's own, calculated once. Its saved scores
    // are its display's, as every row's, so a display added to a finished run
    // calculates only that display.
    const InList in_list = [this](const std::filesystem::path& path) { return row_index_of_path(path).has_value(); };
    int added = 0;
    // By value: adding rows does not change these, but the selection can.
    for (const int row : std::vector<int>(rows)) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // Whether the video fills the display stays the row's own. None for
        // a row not read (yet: its display row would copy no video, and stay
        // "Probe failed" when it is read), a display row already, the row's
        // own display, or one added already.
        const RowAddition display_row =
            cvvdp_display_addition(entry_of(row_data), row_data.video_info.has_value(), preset, in_list);
        if (display_row.entry) {
            add_companion_row(row, *display_row.entry);
            ++added;
        }
    }
    const QString display = preset_label(preset);
    if (added == 0) {
        return;  // the menu shows such a display disabled, with why
    }
    notify_done(ntr("Added {count} row scoring CVVDP on {display} -- click Calculate metrics.",
                    "Added {count} rows scoring CVVDP on {display} -- click Calculate metrics.", added,
                    {{"display", display}}));
}

// ------------------------------------------------------------- film grain

std::vector<std::filesystem::path> MainWindow::choose_film_grain(const std::vector<int>& rows, bool reference,
                                                                 bool with) {
    // Scores the videos of `rows` (a resolution test's is the reference) and,
    // with `reference`, the reference with their film grain or without. A
    // row whose saved scores are now filed otherwise (its lookup token: "with"
    // and no choice are the same scores) loses the scores it shows; returns
    // those rows, to be looked up again.
    std::vector<int> affected = rows;
    if (reference) {
        affected.resize(rows_.size());
        std::iota(affected.begin(), affected.end(), 0);  // every row is compared with it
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
                take_film_grain(*row_data->video_info, *rows_.reference());  // its copy of the reference
            }
        }
        show_source_label();
    }
    for (const int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (!row_data.options.resample_test && row_data.video_info && film_grain_choosable(*row_data.video_info) &&
            !film_grain_twinned(row_data)) {
            row_data.video_info->with_film_grain = with;
            set_row_info(row, row_data.video_info);  // its Media info tag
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
    result_tabs_->sync_frame_compare();  // the viewers show the videos as they are scored
    return paths;
}

std::vector<std::filesystem::path> MainWindow::apply_film_grain_default() {
    // Gives the videos with a film grain choice to make and none made yet
    // (the reference too) Settings' default, unless it is to ask. Returns the
    // rows whose saved scores are to be looked up again (choose_film_grain).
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
    // A video added again: rather than nothing, a second row scored with the
    // other film grain choice, to compare the video with its grain and without.
    // Each answer is waited for in the dialog's own event loop, where a video
    // being read can come in: the row is found again after it, by path.
    if (run_active_) {
        return;
    }
    const auto twinnable = [this](const std::optional<int>& row) -> const RowData* {
        if (!row) {
            return nullptr;
        }
        // One the film grain twin builder takes (not a twin itself), and not
        // a row that has one (film_grain_twinned).
        const RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
        ComparisonEntry entry = entry_of(row_data);
        const bool can =
            row_data.video_info && !film_grain_twinned(row_data) && film_grain_twin_entry(entry, *row_data.video_info);
        return can ? &row_data : nullptr;
    };
    for (const std::filesystem::path& path : paths) {
        const RowData* row_data = twinnable(row_index_of_path(path));
        if (row_data == nullptr) {
            continue;  // as before: a video already listed is not added again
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
    // A row scoring `row`'s video with the other film grain choice. The
    // video's own row is given its choice as it is scored now ("with" and no
    // choice are the same scores), so that being asked at Calculate metrics
    // cannot make the two alike.
    const RowData& original = *rows_[static_cast<std::size_t>(row)];
    ComparisonEntry entry = entry_of(original);
    const std::optional<ComparisonEntry> twin = film_grain_twin_entry(entry, *original.video_info);
    if (!twin) {
        return;  // offered only for a row that can have one (offer_film_grain_twins)
    }
    start_cache_lookup(choose_film_grain({row}, false, *entry.with_film_grain));
    add_companion_row(row, *twin);
    show_panel_film_grain();  // a selected original row's choice is now held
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
    // The boxes its last run cut, as the crops to start from: a correction is
    // then a change of a line or two.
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
    // The Options panel's Film grain, for the selected rows.
    if (syncing_panel_ || run_active_) {
        return;
    }
    start_cache_lookup(choose_film_grain(panel_target_rows_, false, with));
    show_panel_film_grain();
}

}  // namespace vml::app
