// Importing saved run files (.vml.json / .json) into the Videos table.
#include "main_window.h"
#include "result_tabs.h"

#include <QLabel>
#include <QLineEdit>

#include <algorithm>
#include <string_view>

#include "exports.h"
#include "formatting.h"
#include "graph_panel.h"
#include "i18n.h"
#include "options_controller.h"
#include "vml/comparison_list.h"
#include "vml/ffmpeg_commands.h"
#include "vml/film_grain_scoring.h"
#include "vml/hardware_decoding.h"
#include "vml/model_select.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/score_identity.h"
#include "vml/variant_names.h"
#include "vml/vship.h"
#include "vml/vship_run.h"
#include "window_helpers.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

namespace {

// Gives `devices` the Vship that made the score of `key` with compatibility id `id`, where that metric is on the GPU.
void take_vship_of(std::string_view key, std::string_view id, DeviceChoices& devices) {
    if (!is_vship_metric(key) || !devices.on_gpu(key)) {
        return;
    }
    if (score_identity::is_vship_fast_id(id)) {
        devices.set(key, MetricDevice::gpu);
    } else if (score_identity::is_vship51_id(id) && devices.of(key) == MetricDevice::gpu &&
               vship_build_bundled(VshipBuild::stock) && vship_build_in_use(VshipBuild::fast) == VshipBuild::fast) {
        devices.set(key, MetricDevice::vship);
    }
}

// Populates a row's VmafOptions from an imported ComparisonResult so the table
// columns, model selector, range, leads, and Vship build match how it was scored.
void take_run_options(VmafOptions& options, const ComparisonResult& result) {
    const auto has = [&result](std::string_view key) {
        return result.metric_results.frame(key) != nullptr;
    };
    for (const std::string_view key : switched_metrics()) {
        options.set_metric_enabled(key, has(key));
    }
    if (result.model_choice_v1 && !result.model_choice_v1->empty()) {
        options.model_choice_v1 = *result.model_choice_v1;
    }
    if (result.model_choice_hdr && !result.model_choice_hdr->empty()) {
        options.model_choice_hdr = *result.model_choice_hdr;
    }
    options.model = result.model;
    // Restore model_choice (falling back to inferring it from result.model for older run files).
    if (result.model_choice && !result.model_choice->empty()) {
        options.model_choice = *result.model_choice;
        if (const std::optional<std::string_view> file = model_file_of(result.model);
            options.model_choice == custom_model_choice && file) {
            options.custom_model_path = *file;
        }
    } else if (result.model.starts_with("version=")) {
        options.model_choice = result.model;
    } else if (const std::optional<std::string_view> file = model_file_of(result.model)) {
        options.model_choice = std::string(custom_model_choice);
        options.custom_model_path = *file;
    }
    if (!options.model_choice.empty() && is_builtin_model_choice(options.model_choice)) {
        // Legacy run file where a VMAF v1 model sat in model_choice: migrate it to model_choice_v1.
        options.model_choice_v1 = options.model_choice;
        options.model_choice = std::string(auto_model_choice);
    }
    options.scale_direction = result.scale_direction;
    options.scale_algorithm = result.scale_algorithm;
    options.resample_test = result.resample_target;
    // Take each metric's Vship and the scored frame/second range from provenance.
    std::optional<ComparedRange> range;
    std::optional<ComparedRange> cvvdp_range;
    for (const std::string& key : result.metric_results.keys()) {
        const FrameMetricResult* frame = result.metric_results.frame(key);
        const SequenceMetricResult* sequence = result.metric_results.sequence(key);
        const MetricProvenance& provenance = frame != nullptr ? frame->provenance : sequence->provenance;
        take_vship_of(key, provenance.implementation_compatibility_id, options.devices);
        if (frame != nullptr) {
            range = range ? range : scored_frames(provenance, result.source_info.fps);
        } else if (const auto seconds = scored_seconds(provenance, result.source_info.fps)) {
            cvvdp_range = ComparedRange{seconds->first, seconds->second, RangeUnit::seconds};
        }
    }
    const ComparedRange scored = range.value_or(cvvdp_range.value_or(ComparedRange{}));
    options.range_start = scored.start;
    options.range_end = scored.end;
    options.range_unit = scored.in_frames() ? RangeUnit::frames : RangeUnit::seconds;
    options.leads = result.resample_target ? Leads{} : result.leads;
}

// Restores synthetic variant metadata (resolution test, film-grain twin, CVVDP
// display, or pinned scale direction) from an imported ComparisonResult.
void take_run_kind(RowData& row_data, const ComparisonResult& result) {
    if (result.resample_target) {
        row_data.media_path = result.source_info.path;  // Underlying decoded file.
    }
    const std::filesystem::path& of = result.resample_target
                                          ? synthetic_resample_distorted_path(result.source, *result.resample_target)
                                          : result.distorted_info.path;
    const std::optional<VariantKind> kind = variant_kind(result.distorted, of);
    if (!kind) {
        return;
    }
    if (!result.resample_target) {
        row_data.media_path = of;
    }
    row_data.film_grain_twin_of = kind->film_grain_twin_of;
    row_data.cvvdp_display_of = kind->cvvdp_display_of;
    if (kind->scale_direction) {
        // Older run files did not persist scale_direction explicitly; recover it from the variant name.
        row_data.options.scale_direction = *kind->scale_direction;
        row_data.scale_direction_pinned = true;
    }
}

}  // namespace

void MainWindow::remove_replaced_row(const std::filesystem::path& path) {
    if (const std::optional<int> existing = rows_.index_of(path)) {
        const RowData& replaced = *rows_[static_cast<std::size_t>(*existing)];
        if (replaced.completed_run) {
            graph_panel_->remove_by_identities({replaced.completed_run->graph_identity}, {replaced.path});
        }
        videos_->remove_rows({*existing});
    }
}

void MainWindow::on_load_saved_run() {
    const QString chosen = dialogs_.open_file(app::tr("Import run file"), run_file_filter());
    if (!chosen.isEmpty() && !reject_edit_during_run()) {
        load_saved_run(path_of(chosen));
    }
}

void MainWindow::load_saved_run(const std::filesystem::path& path) {
    // Loads a saved run file as an unchecked row with its recorded scores and options.
    std::pair<ComparisonResult, std::string> loaded;
    try {
        loaded = load_run(path);
    } catch (const RunFileError& error) {
        notify_failed(app::tr("Not imported: {file}", {{"file", name_of(path)}}),
                      tr_message(QString::fromStdString(error.what())));
        return;
    }
    auto run = std::make_shared<CompletedRun>();
    run->result = std::move(loaded.first);
    const ComparisonResult& result = run->result;
    // Enforce one row per distorted path so path-based lookups stay unambiguous.
    if (rows_.index_of(result.distorted) &&
        !ask_to_change(app::tr("Already added"),
                       app::tr("{name} is already in the list. Show the saved run's scores in its place?",
                               {{"name", name_of(result.distorted)}}))) {
        return;
    }
    const auto pending = read_batches_.pending_reference();
    const auto chosen = !pending.isEmpty() ? path_of(pending)
                      : rows_.reference() ? rows_.reference()->path : std::filesystem::path();
    const bool same_path_as_run = !chosen.empty() && same_file(chosen, result.source);
    const bool same_reference =
        pending.isEmpty() && rows_.reference() && same_path_as_run &&
        film_grain_route_identity(*rows_.reference()) == film_grain_route_identity(result.source_info);
    if (!chosen.empty() && !same_path_as_run) {
        if (!offer_to_switch_source(result, chosen)) {
            return;
        }
    } else if (!pending.isEmpty() || !rows_.reference()) {
        // No conflicting reference: adopt the run's reference automatically.
        adopt_source_from_run(result);
    } else if (!offer_to_take_reference_film_grain(result)) {
        return;
    }
    // Preserve any footer note about items removed by the reference switch across add_table_row().
    const QString taken = same_reference ? QString() : removed_note_;
    const QString taken_tip = same_reference ? QString() : removed_note_tip_;
    remove_replaced_row(result.distorted);

    run->label = QString::fromStdString(loaded.second);
    // Match Metric Graphs' run-file identity so re-importing updates in place.
    run->graph_identity = saved_run_identity(path);
    auto item_row = default_row(result.distorted);
    RowData& row_data = *item_row;
    row_data.video_info = result.distorted_info;
    row_data.completed_run = run;
    take_run_options(row_data.options, result);
    row_data.given_range = row_data.options.compared_range();
    // Adopt the CVVDP display recorded with the score so the row and score stay consistent.
    if (const SequenceMetricResult* cvvdp = result.metric_results.sequence("cvvdp")) {
        row_data.extra_metric_keys.insert("cvvdp");
        if (const std::optional<CvvdpSettings> display = cvvdp_display_of(*cvvdp)) {
            row_data.cvvdp = *display;
            row_data.cvvdp_automatic = false;
        }
    }
    take_run_kind(row_data, result);
    row_data.status_detail = app::tr("Loaded from saved run");
    const int row = add_table_row(std::move(item_row));
    removed_note_ = taken;
    removed_note_tip_ = taken_tip;
    show_footer_note();
    refresh_length_note();
    videos_->set_checked(row, false);
    options_controller_->on_table_selection_changed();
    read_details_of_loaded_run(result);
}

void MainWindow::read_details_of_loaded_run(const ComparisonResult& result) {
    // Backfill stream metadata absent from run files (start_offset for Video
    // Compare alignment, and H.264/VVC codec profile for pre-2.3 files) in the background.
    QStringList paths{text_of(result.source_info.path), text_of(result.distorted_info.path)};
    const auto add = [&paths](const VideoInfo& info) {
        if (h264_profile_unknown(info)) paths.append(text_of(info.path));
    };
    if (rows_.reference()) add(*rows_.reference());
    for (const auto& row : rows_) {
        if (row->video_info) add(*row->video_info);
    }
    paths.removeDuplicates();  // Retain source-first order, including files shared by several rows.
    // Apply the imported pair immediately. Group any additional profile replies
    // already queued together, without waiting for a slower file to finish.
    const auto pending = std::make_shared<std::vector<VideoInfo>>();
    const auto flush = [this, pending] {
        if (rows_.take_read_details(*pending)) result_tabs_->sync_frame_compare_soon();
        pending->clear();
    };
    start_read(paths, StreamScan::h264_and_vvc,
               {.probed = [this, source = paths.front(), test = text_of(result.distorted_info.path),
                           pending, flush](Probed&& probed) {
                    if (!probed.info) return;
                    if (probed.path == source || probed.path == test) {
                        if (rows_.take_read_details(*probed.info)) result_tabs_->sync_frame_compare_soon();
                        return;
                    }
                    pending->push_back(std::move(*probed.info));
                    if (pending->size() == 1) QMetaObject::invokeMethod(this, flush, Qt::QueuedConnection);
                },
                .lane_probed = [this, flush] {
                    flush();
                    on_lane_probed();
                }});
}

void MainWindow::adopt_source_from_run(const ComparisonResult& result) {
    set_reference(result.source_info, ReferenceFrom::run_file);
}

bool MainWindow::offer_to_take_reference_film_grain(const ComparisonResult& result) {
    // Prompt before switching the active reference's film-grain mode to match the imported run.
    if (film_grain_route_identity(result.source_info) == film_grain_route_identity(*rows_.reference())) {
        return true;
    }
    const bool run_without = effective_film_grain(result.source_info).scoring == GrainScoring::without;
    if (!ask_to_change(app::tr("Different film grain setting"),
                       run_without ? app::tr("This saved run scored the reference without film grain, while the "
                                             "current reference is scored with film grain. Scores from different grain "
                                             "modes cannot be compared. Switch the reference to match this run?")
                                   : app::tr("This saved run scored the reference with film grain, while the current "
                                             "reference is scored without film grain. Scores from different grain "
                                             "modes cannot be compared. Switch the reference to match this run?"))) {
        return false;
    }
    adopt_source_from_run(result);
    return true;
}

bool MainWindow::offer_to_switch_source(const ComparisonResult& result, const std::filesystem::path& chosen) {
    // Prompt before switching to the imported run's reference video.
    if (!ask_to_change(
            app::tr("Different reference video"),
            app::tr("This saved run was measured against:\n    {source}\n\nbut the selected reference is:\n    "
                    "{path}\n\nScores from two different references cannot be compared. Switch the reference to "
                    "the one this run used?",
                    {{"source", text_of(result.source)}, {"path", text_of(chosen)}}))) {
        return false;
    }
    adopt_source_from_run(result);
    return true;
}

}  // namespace vml::app
