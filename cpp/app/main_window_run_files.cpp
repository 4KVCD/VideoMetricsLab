// The window's saved runs: rows' results saved to files of their own, and a
// saved run loaded into the table (the Python app's _on_save_selected and
// _on_load_saved_run); and Export results, the scores of every run shown.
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
#include "vml/film_grain_scoring.h"
#include "vml/hardware_decoding.h"
#include "vml/model_select.h"
#include "vml/results_summary.h"
#include "vml/run_file.h"
#include "vml/score_identity.h"
#include "vml/time_format.h"
#include "vml/vship.h"
#include "window_helpers.h"

// The window's text is app::tr's (i18n.h), always written so: see
// main_window.cpp.
namespace vml::app {

namespace {

// A saved run's options, taken by its row (`options`) from its `result`.
// The metric columns follow the row's options: they are set from the
// scores the run holds, or its PSNR, SSIM and XPSNR would show N/A.
void take_run_options(VmafOptions& options, const ComparisonResult& result) {
    const auto has = [&result](std::string_view key) {
        return result.metric_results.frame(std::string(key)) != nullptr;
    };
    options.extra_features.clear();
    if (has("psnr")) {
        options.extra_features.emplace_back("name=psnr");
    }
    if (has("ssim")) {
        options.extra_features.emplace_back("name=float_ssim");
    }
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
    // The model chosen too: without it, a later lookup or calculation would
    // put the row back to Auto. An older file has none, and its two forms
    // are told apart by the model.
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
        // A VMAF v1 model as the VMAF model, from before VMAF v1 had its own
        // column: it is VMAF v1's choice now, and VMAF v0.6.1 is on Auto.
        options.model_choice_v1 = options.model_choice;
        options.model_choice = std::string(auto_model_choice);
    }
    options.scale_direction = result.scale_direction;
    options.scale_algorithm = result.scale_algorithm;
    options.resample_test = result.resample_target;
    // The Vship build of its GPU scores: Vship-fast where one is Vship-fast's
    // (one of Vship 5.1.2's beside it was a fallback's, and is marked), else
    // Vship 5.1.2 where one is its and it is bundled, but where Vship-fast's
    // metrics run on 5.1.2 here (vship_build_in_use) anyway; with none, the
    // row's own. A row on stock Vship keeps its Vulkan, HIP or CUDA, which
    // share their scores: the one chosen may be the one that works here.
    std::vector<std::string> ids;
    // The range its scores are of: under another, a later run would keep them
    // and save them as that range's. A frame score's says whether it was a
    // range of frames; CVVDP's are whole seconds either way.
    std::optional<ComparedRange> range;
    std::optional<ComparedRange> cvvdp_range;
    for (const std::string& key : result.metric_results.keys()) {
        const FrameMetricResult* frame = result.metric_results.frame(key);
        const SequenceMetricResult* sequence = result.metric_results.sequence(key);
        const MetricProvenance& provenance = frame != nullptr ? frame->provenance : sequence->provenance;
        ids.push_back(provenance.implementation_compatibility_id);
        if (frame != nullptr) {
            range = range ? range : scored_frames(provenance, result.source_info.fps);
        } else if (const auto seconds = scored_seconds(provenance, result.source_info.fps)) {
            cvvdp_range = ComparedRange{seconds->first, seconds->second, RangeUnit::seconds};
        }
    }
    const ComparedRange scored = range.value_or(cvvdp_range.value_or(ComparedRange{}));
    options.range_start = scored.start;
    options.range_end = scored.end;
    // A saved run's range: its frames, or whole seconds.
    options.range_unit = scored.in_frames() ? RangeUnit::frames : RangeUnit::seconds;
    // And the leads its scores were made with, for the same reason.
    options.source_lead_frames = result.resample_target ? 0 : result.source_lead_frames;
    options.test_lead_frames = result.resample_target ? 0 : result.test_lead_frames;
    const auto any = [&ids](bool (*made_by)(std::string_view)) { return std::any_of(ids.begin(), ids.end(), made_by); };
    if (any(score_identity::is_vship_fast_id)) {
        options.vship_build = VshipBuild::fast;
    } else if (options.vship_build == VshipBuild::fast && any(score_identity::is_vship51_id) &&
               vship_build_bundled(VshipBuild::stock) &&
               vship_build_in_use(VshipBuild::fast) == VshipBuild::fast) {
        options.vship_build = VshipBuild::stock;
    }
}

// The kind of row a run was made for, taken by the row it is imported
// into: a resolution test's, another display's (of the row it scored the
// display for) or a film grain twin's.
void take_run_kind(RowData& row_data, const ComparisonResult& result) {
    if (result.resample_target) {
        row_data.media_path = result.source_info.path;  // what the test decodes
        // Another display's run of a resolution test: again of its test's row.
        row_data.cvvdp_display_of = cvvdp_display_variant_parent(result.distorted);
    } else if (const std::optional<std::filesystem::path> parent = cvvdp_display_variant_parent(result.distorted)) {
        // Another display's run: again of the row it scored the display for,
        // a film grain twin's with the twin's choice held.
        row_data.media_path = result.distorted_info.path;
        row_data.cvvdp_display_of = *parent;
        if (film_grain_variant_choice(*parent, result.distorted_info.path)) {
            row_data.film_grain_twin_of = result.distorted_info.path;
        }
    } else if (film_grain_variant_choice(result.distorted, result.distorted_info.path)) {
        // A film grain twin's run: a twin again, of the video's own row.
        row_data.media_path = result.distorted_info.path;
        row_data.film_grain_twin_of = result.distorted_info.path;
    }
}

}  // namespace

void MainWindow::remove_replaced_row(const std::filesystem::path& path) {
    if (const std::optional<int> existing = row_index_of_path(path)) {
        const RowData& replaced = *rows_[static_cast<std::size_t>(*existing)];
        if (replaced.completed_run && !graph_panel_->remove_by_identity(replaced.completed_run->graph_identity)) {
            graph_panel_->remove_by_path(replaced.path);
        }
        videos_->remove(*existing);
    }
}

void MainWindow::on_load_saved_run() {
    // Asks for a saved run and loads it into the table.
    const QString chosen = dialogs_.open_file(app::tr("Import run file"), run_file_filter());
    if (!chosen.isEmpty() && !too_late_to_change()) {
        load_saved_run(path_of(chosen));
    }
}

void MainWindow::load_saved_run(const std::filesystem::path& path) {
    // A saved run in the table: a row of its own, unticked, showing its
    // scores with the settings that made them.
    std::pair<ComparisonResult, std::string> loaded;
    try {
        loaded = load_run(path);
    } catch (const RunFileError& error) {
        notify_failed(app::tr("Not imported: {file}", {{"file", name_of(path)}}),
                      tr_message(QString::fromStdString(error.what())));
        return;
    }
    auto run = std::make_shared<CompletedRun>();
    run->result = std::move(loaded.first);  // a film's scores: moved, not copied
    const ComparisonResult& result = run->result;
    // A result belongs to a pair of reference and test video: under another
    // reference it would show a comparison never made. And one row per
    // video: with two rows for a path, every lookup by path (saved scores,
    // reads, a run's result) finds only the first.
    if (row_index_of_path(result.distorted) &&
        !ask_to_change(app::tr("Already added"),
                       app::tr("{name} is already in the list. Show the saved run's scores in its place?",
                               {{"name", name_of(result.distorted)}}))) {
        return;
    }
    // A run of the very reference shown, scored as it is now: nothing of the rows' changes.
    const bool same_reference =
        !source_reading_ && rows_.reference() && same_file(rows_.reference()->path, result.source) &&
        film_grain_route_identity(*rows_.reference()) == film_grain_route_identity(result.source_info);
    // The reference chosen: one still being read, or the one shown.
    const std::filesystem::path chosen = source_reading_      ? *source_reading_
                                         : rows_.reference() ? rows_.reference()->path
                                                              : std::filesystem::path();
    if (!chosen.empty() && !same_file(chosen, result.source)) {
        if (!offer_to_switch_source(result, chosen)) {
            return;
        }
    } else if (source_reading_ || !rows_.reference()) {
        // Nothing to contradict: the run's own reference is taken, so that
        // the window and the result agree about what was compared.
        adopt_source_from_run(result);
    } else if (!offer_to_take_reference_film_grain(result)) {
        return;
    }
    // What the run's reference took from the rows is said after its own row is in, as a change of the table
    // takes the note down.
    const QString taken = same_reference ? QString() : removed_note_;
    const QString taken_tip = same_reference ? QString() : removed_note_tip_;
    remove_replaced_row(result.distorted);

    run->label = QString::fromStdString(loaded.second);
    // Metric Graphs' line of the same file, if it is there: replaced, not
    // joined by a second (Import run file... there names it so too).
    run->graph_identity = saved_run_identity(path);
    const int row = add_table_row(result.distorted);
    removed_note_ = taken;
    removed_note_tip_ = taken_tip;
    show_footer_note();
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    row_data.video_info = result.distorted_info;
    row_data.completed_run = run;
    row_data.analysis_status.reset();
    refresh_length_note();  // scored already: compared
    take_run_options(row_data.options, result);
    row_data.given_range = row_data.options.compared_range();
    // A CVVDP score means something only with the display it was made for:
    // the row takes that display, so that the score and the row agree.
    if (const SequenceMetricResult* cvvdp = result.metric_results.sequence("cvvdp")) {
        row_data.extra_metric_keys.insert("cvvdp");
        if (const std::optional<CvvdpSettings> display = cvvdp_display_of(*cvvdp)) {
            row_data.cvvdp = *display;
            row_data.cvvdp_automatic = false;  // the run's display, whatever the reference
        }
    }
    take_run_kind(row_data, result);
    videos_->set_checked(row, false);
    if (result.resample_target) {
        // As one added or found in the saved scores: what the test scales the
        // reference to, not the reference's own details and bitrate.
        set_resample_row_info(row, *result.resample_target);
    } else {
        set_row_info(row, result.distorted_info);
    }
    set_row_metrics(row);
    row_data.status_detail = app::tr("Loaded from saved run");
    refresh_row_state(row);
    result_tabs_->sync_frame_compare();
    on_table_selection_changed();  // the row removed moved the rows after it
    read_details_of_loaded_run(result);
}

void MainWindow::read_details_of_loaded_run(const ComparisonResult& result) {
    // A run file does not say where its videos' pictures start, without which
    // Video Compare shows other frames than it says, and one saved before 2.3
    // gives no profile, and pick_decode leaves H.264 of no known profile to
    // software decoding on Intel's and AMD's GPUs: the run's files, and those
    // of the window's other videos without a profile, are read for them, off
    // the window's thread. A file that cannot be read leaves its video as it is.
    QStringList paths;
    paths.append(text_of(result.source_info.path));
    if (!paths.contains(text_of(result.distorted_info.path))) {
        paths.append(text_of(result.distorted_info.path));
    }
    const auto add = [&paths](const VideoInfo& info) {
        if (h264_profile_unknown(info) && !paths.contains(text_of(info.path))) {
            paths.append(text_of(info.path));
        }
    };
    if (rows_.reference()) {
        add(*rows_.reference());
    }
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (row_data->video_info) {
            add(*row_data->video_info);
        }
    }
    if (paths.isEmpty()) {
        return;
    }
    // Only those details are taken: H.264's first frames are read only for
    // whether it is monochrome, which runs saved before 2.5 do not say.
    // As the rows' reads end: a "Reading..." shown while this one read is
    // then taken down.
    start_read(paths, StreamScan::h264_only,
               {.probed = [this](const Probed& probed) { take_read_details_of_file(probed); },
                .lane_probed = [this] { on_lane_probed(); }});
}

void MainWindow::take_read_details_of_file(const Probed& probed) {
    // A file's details, just read, for every copy the window holds.
    if (probed.info && rows_.take_read_details(*probed.info)) {
        result_tabs_->sync_frame_compare();  // Video Compare's copies of the details
    }
}

void MainWindow::adopt_source_from_run(const ComparisonResult& result) {
    // Makes the reference a loaded run was measured against the window's, as
    // choosing it would: the rows are checked against it again. One still
    // being read is not taken after it, which would remove the run's scores.
    stop_reading_reference();
    drop_opening_list_unless(result.source);
    forget_recalculations_unless(result.source);
    rows_.set_reference(result.source_info);
    source_edit_->setText(text_of(result.source));
    const VideoInfo& info = result.source_info;
    source_info_label_->setText(app::tr("{media}, {bitrate}  ({duration})  [from saved run]",
                                        {{"media", media_info_string(info)},
                                         {"bitrate", bitrate_string(info)},
                                         {"duration", QString::fromStdString(format_hms(info.duration, 1))}}));
    source_info_label_->setToolTip(film_grain_note(info));
    check_rows_against_new_source(result.source);
    bitrate_viewer_follows_videos();  // the reference before, with no scores of it listed, goes
}

bool MainWindow::offer_to_take_reference_film_grain(const ComparisonResult& result) {
    // The same reference, but scored with its film grain where the run left
    // it out, or the other way round: asks as for another reference (yes:
    // the reference is scored as the run scored it) before the run is shown.
    if (film_grain_route_identity(result.source_info) == film_grain_route_identity(*rows_.reference())) {
        return true;
    }
    const bool run_without = effective_film_grain(result.source_info).scoring == GrainScoring::without;
    if (!ask_to_change(app::tr("Reference scored otherwise"),
                       run_without ? app::tr("This saved run scored the reference without its film grain, and it is "
                                             "now scored with it. Scores made the two ways cannot be compared. Score "
                                             "the reference as this run did?")
                                   : app::tr("This saved run scored the reference with its film grain, and it is now "
                                             "scored without it. Scores made the two ways cannot be compared. Score "
                                             "the reference as this run did?"))) {
        return false;
    }
    adopt_source_from_run(result);
    return true;
}

bool MainWindow::offer_to_switch_source(const ComparisonResult& result, const std::filesystem::path& chosen) {
    // Asks before showing a run measured against another reference than the
    // one chosen, and whether to go ahead: yes makes the run's reference the
    // window's, the only way the table and the result mean the same thing.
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
