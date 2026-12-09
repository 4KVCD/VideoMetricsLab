// The Videos tab's lining up of test videos whose length differs from the
// reference's, by content (KI-28, step 1; vml/pair_alignment.h, the command
// line's compare --align on by the same rules). As a video is read, a pair
// whose lengths alone differ is checked in the background: the row's Media
// info cell says so, and the note on Calculate metrics' line counts its
// progress; then says what was found. Lined up from the start, its common
// length becomes the row's range and is scored. Anything else is not scored:
// the row says why, and Calculate metrics leaves it out as it leaves out any
// pair it cannot compare. Not sure: Calculate metrics asks (a callout), with
// "Score the common length anyway" where that is safe. A run asked for while
// a check is under way waits for it, as for a read (wait_for_reads).
#include <QFileInfo>
#include <QRect>
#include <QTableWidgetItem>
#include <QTimer>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>

#include "callout.h"
#include "table_widgets.h"
#include "vml/frame_range.h"
#include "ffmpeg_presence.h"
#include "formatting.h"
#include "i18n.h"
#include "main_window.h"
#include "run_waits.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// By how much a row's video is longer (above 0) or shorter than the reference.
double seconds_apart(const VideoInfo& reference, const VideoInfo& video) {
    return video.length_seconds() - reference.length_seconds();  // as durations_match compares them
}

}  // namespace

bool alignment_due(const RowData& row_data, const std::optional<VideoInfo>& reference_info, bool align_by_content) {
    // As length_mismatch: not a row compared already, a stand-in, or one with
    // a range of its own; and only where the lengths alone differ.
    const VideoInfo* reference = reference_info ? &*reference_info : nullptr;
    // A lead set by hand in frames says how the two line up already (one the check set comes with a range);
    // a lead typed as a time asks for a check around it, whatever the lengths, as long as no range is set.
    if (reference == nullptr || !row_data.video_info || row_data.media_path || row_data.completed_run ||
        row_data.options.resample_test) {
        return false;
    }
    if (row_data.options.lead_center(reference->fps)) {
        return row_data.options.compared_range().whole() || alignment_range_kept(row_data, reference->fps);
    }
    return align_by_content && !row_data.options.has_lead() &&
           needs_alignment_check(*reference, *row_data.video_info, row_data.options.compared_range(),
                                 row_data.options.resample_test.has_value());
}

bool MainWindow::being_aligned(const RowData& row_data) const {
    return row_data.alignment && row_data.alignment->state == RowAlignment::State::checking && rows_.reference() &&
           row_data.alignment->reference == rows_.reference()->path;
}

namespace {

bool same_crops(const CropChoice& one, const CropChoice& other) {
    return one.mode == other.mode && one.source == other.source && one.test == other.test;
}

}  // namespace

AlignmentStep settle_alignment(RowData& row_data, const std::optional<VideoInfo>& reference,
                               AlignmentSettings settings, bool run_active) {
    AlignmentStep step;
    const double fps = reference ? reference->fps : 0.0;
    std::optional<RowAlignment>& alignment = row_data.alignment;
    const bool of_this_reference = alignment && reference && alignment->reference == reference->path;
    if (alignment && !of_this_reference) {
        // Of another reference, or none: a check under way is stopped, and the range it set, as it
        // set it, is that pair's, not this one's.
        if (alignment_range_kept(row_data, fps)) {
            row_data.options.set_compared_range(ComparedRange{});
            row_data.options.source_lead_frames = 0;
            row_data.options.test_lead_frames = 0;
            step.cleared = true;
        }
        alignment.reset();
    }
    if (alignment && !alignment->applied && !same_crops(alignment->crops, row_data.options.crop_choice())) {
        alignment.reset();  // its black bars changed: checked again as they are cut now
    }
    // Checked around another place (a lead typed as a time, changed or cleared, or frames typed for it):
    // the range it set goes with it, and it is checked again where asked. The leads are the field's as
    // edited (apply_field): a new time clears them for lining up to find; frames typed stay.
    const std::optional<long long> center = reference ? row_data.options.lead_center(reference->fps) : std::nullopt;
    if (alignment && alignment->center != center) {
        if (alignment_range_set(row_data, fps)) {
            row_data.options.set_compared_range(ComparedRange{});
            step.cleared = true;
        }
        alignment.reset();
    }
    // Checked, or being, with whole reads as they were: checked again as they are now (a pair that
    // needed them lined up once they are on; a check under way that may read whole videos stopped).
    // So is one not searched for in the whole reference for want of them (whole_search_off), once they
    // are on.
    if (alignment && alignment->whole_reads != settings.whole_video &&
        (alignment->state == RowAlignment::State::needs_whole_read ||
         alignment->state == RowAlignment::State::checking ||
         (alignment->state == RowAlignment::State::done && alignment->found &&
          alignment->found->whole_search_off))) {
        alignment.reset();
    }
    if (!alignment_due(row_data, reference, settings.by_content)) {
        // Its range set by hand, the setting turned off...: no longer asked. One put off for a run too,
        // else it says "checking" for good.
        if (alignment && (alignment->state == RowAlignment::State::checking ||
                          alignment->state == RowAlignment::State::needs_whole_read ||
                          (alignment->state == RowAlignment::State::stopped && alignment->waiting_for_run))) {
            alignment.reset();
        }
        return step;
    }
    if (run_active) {
        // Nothing starts or changes a row during a run, nor takes the CPU from it: a check under way
        // waits for the run's end, and what one found is applied then.
        if (alignment && alignment->state == RowAlignment::State::checking) {
            alignment->state = RowAlignment::State::stopped;
            alignment->waiting_for_run = true;
            alignment->stopper.reset();  // cancels it
        }
        return step;
    }
    if (alignment && alignment->state == RowAlignment::State::stopped && alignment->waiting_for_run) {
        alignment.reset();
    }
    if (!alignment) {
        step.start = true;
    } else if (alignment->state == RowAlignment::State::done && alignment->found->common && !alignment->applied) {
        step.apply = true;
    }
    return step;
}

bool MainWindow::alignment_due(const RowData& row_data) const {
    return app::alignment_due(row_data, rows_.reference(), settings_.align_by_content);
}

bool MainWindow::alignment_range_set(const RowData& row_data) const {
    return app::alignment_range_set(row_data, rows_.reference() ? rows_.reference()->fps : 0.0);
}

bool MainWindow::alignment_range_kept(const RowData& row_data) const {
    return app::alignment_range_kept(row_data, rows_.reference() ? rows_.reference()->fps : 0.0);
}

void MainWindow::start_alignment_checks() {
    if (closing_) {
        // The window is going (closeEvent, ~MainWindow): no check starts, nor one put off for a run
        // starts again as the run's end is told; those under way are cancelled with tasks_.
        return;
    }
    alignment_setting_ = settings_.align_by_content;
    alignment_whole_setting_ = settings_.align_whole_video;
    std::vector<int> cleared;
    std::vector<std::tuple<int, ComparedRange, AlignmentLeads>> to_apply;
    const auto checks_under_way = [this] {
        return std::ranges::count_if(rows_, [this](const auto& row_data) { return being_aligned(*row_data); });
    };
    const auto under_way_before = checks_under_way();
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        const AlignmentStep step = settle_alignment(
            *row_data, rows_.reference(), {settings_.align_by_content, settings_.align_whole_video}, run_active_);
        if (step.cleared) {
            if (const std::optional<int> at = row_index_of(row_data.get())) {
                cleared.push_back(*at);
            }
        }
        if (step.start) {
            start_alignment_check(row_data);
        } else if (step.apply) {
            if (const std::optional<int> at = row_index_of(row_data.get())) {
                RowAlignment& alignment = *row_data->alignment;
                alignment.applied = alignment.found->common;
                alignment.applied_leads = alignment.found->leads;
                to_apply.emplace_back(*at, *alignment.found->common, alignment.found->leads);
            }
        }
    }
    // A run waiting for checks counts again where one was dropped above: a dropped check's end
    // (on_alignment_ended) is not told, so nothing else would start the run.
    if (waits_->waiting_for_reads() && checks_under_way() < under_way_before) {
        QTimer::singleShot(0, this, [this] { reads_progressed(); });
    }
    if (!cleared.empty()) {
        invalidate_completed_results(cleared);
        if (std::ranges::any_of(cleared, [this](int row) {
                return std::ranges::find(panel_target_rows_, row) != panel_target_rows_.end();
            })) {
            write_panel_options(rows_[static_cast<std::size_t>(panel_target_rows_.front())]->options);
        }
        reload_saved_scores(cleared);
    }
    for (const auto& [row, range, leads] : to_apply) {
        apply_common_length(row, range, leads);
    }
}

void MainWindow::start_alignment_check(const std::shared_ptr<RowData>& row_data) {
    if (closing_) {
        return;  // every way in (restart_stopped_alignments too): nothing new starts as the window goes
    }
    PairAlignmentRequest request;
    request.ffmpeg = ffmpeg_->tools().ffmpeg.path;
    request.ffprobe = ffmpeg_->tools().ffprobe.path;
    request.reference = *rows_.reference();
    request.test = *row_data->video_info;
    request.crops = row_data->options.crop_choice();
    request.scale_algorithm = row_data->options.scale_algorithm;
    request.saved_folder = cache_folder();
    request.read_saved = settings_.use_cache;
    request.save = settings_.use_cache;
    request.whole_reads = settings_.align_whole_video;
    request.center = row_data->options.lead_center(rows_.reference()->fps);
    request.gpu_decode = row_data->options.gpu_decode;
    request.gpu_vendor = row_data->options.gpu_vendor;
    RowAlignment alignment;
    alignment.whole_reads = request.whole_reads;
    alignment.center = request.center;
    alignment.reference = rows_.reference()->path;
    alignment.crops = row_data->options.crop_choice();
    alignment.id = ++next_alignment_id_;
    alignment.stopper = std::make_shared<RowAlignment::Stopper>();
    const int id = alignment.id;
    const std::weak_ptr<RowData> row = row_data;
    alignment.stopper->cancel = tasks_.run(
        alignment_pool_, TaskPool::When::later,
        [this, request = std::move(request), row, id](const BackgroundTasks::Post& post, const CancelToken& cancel) {
            try {
                PairAlignment found = check_pair_alignment(request, cancel, {}, [this, &post, row, id](double share) {
                    post([this, row, id, share] { on_alignment_progress(row, id, share); });
                });
                post([this, row, id, found = std::move(found)] { on_alignment_ended(row, id, found, {}, false); });
            } catch (const Cancelled&) {
                post([this, row, id] { on_alignment_ended(row, id, std::nullopt, {}, true); });
            } catch (const WholeReadNeeded& error) {
                post([this, row, id, why = QString::fromStdString(error.what())] {
                    on_alignment_ended(row, id, std::nullopt, why, false, true);
                });
            } catch (const std::exception& error) {
                post([this, row, id, why = QString::fromStdString(error.what())] {
                    on_alignment_ended(row, id, std::nullopt, why, false);
                });
            }
        });
    row_data->alignment = std::move(alignment);
}

void MainWindow::on_alignment_progress(const std::weak_ptr<RowData>& row, int id, double share) {
    const std::shared_ptr<RowData> row_data = row.lock();
    if (!row_data || !row_data->alignment || row_data->alignment->id != id ||
        row_data->alignment->state != RowAlignment::State::checking) {
        return;
    }
    const int percent = std::clamp(static_cast<int>(std::floor(share * 100)), 0, 99);
    if (percent == row_data->alignment->percent) {
        return;
    }
    row_data->alignment->percent = percent;
    refresh_length_note(false);  // the note's percentage alone
}

void MainWindow::on_alignment_ended(const std::weak_ptr<RowData>& row, int id, std::optional<PairAlignment> found,
                                    const QString& error, bool cancelled, bool whole_read_needed) {
    const std::shared_ptr<RowData> row_data = row.lock();
    if (!row_data || !row_data->alignment || row_data->alignment->id != id) {
        return;  // the row went, or another check took its place
    }
    RowAlignment& alignment = *row_data->alignment;
    if (alignment.state != RowAlignment::State::checking) {
        return;  // stopped meanwhile (stop_alignments)
    }
    alignment.state = cancelled           ? RowAlignment::State::stopped
                      : found             ? RowAlignment::State::done
                      : whole_read_needed ? RowAlignment::State::needs_whole_read
                                          : RowAlignment::State::failed;
    alignment.error = error;
    alignment.found = std::move(found);
    alignment.stopper.reset();
    refresh_length_note();  // its common length applied (start_alignment_checks), unless a run is on
    // A run waiting for the check counts it done, after the window has taken it.
    if (waits_->waiting_for_reads()) {
        QTimer::singleShot(0, this, [this] { reads_progressed(); });
    }
}

void MainWindow::apply_common_length(int row, const ComparedRange& range, const AlignmentLeads& leads) {
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    row_data.options.set_compared_range(range);
    row_data.options.source_lead_frames = leads.source;
    row_data.options.test_lead_frames = leads.test;
    row_data.range_before_unit_switch.reset();
    invalidate_completed_results({row});
    if (std::ranges::find(panel_target_rows_, row) != panel_target_rows_.end()) {
        write_panel_options(row_data.options);
    }
    reload_saved_scores({row});
    refresh_length_note();
}

bool alignment_range_set(const RowData& row_data, double fps) {
    // The range alone, whatever the leads now say: in either unit, the one the check set.
    const std::optional<ComparedRange>& applied = row_data.alignment ? row_data.alignment->applied : std::nullopt;
    if (!applied) {
        return false;
    }
    const std::optional<ComparedRange> now = range_in_unit(row_data.options.compared_range(), true, fps);
    const std::optional<ComparedRange> set = range_in_unit(*applied, true, fps);
    return now && set && *now == *set;
}

bool alignment_range_kept(const RowData& row_data, double fps) {
    // The same frames in either unit: switched to Time, the range is still the one the check set.
    const std::optional<ComparedRange>& applied = row_data.alignment ? row_data.alignment->applied : std::nullopt;
    if (!applied) {
        return false;
    }
    const std::optional<ComparedRange> now = range_in_unit(row_data.options.compared_range(), true, fps);
    const std::optional<ComparedRange> set = range_in_unit(*applied, true, fps);
    const AlignmentLeads& leads = row_data.alignment->applied_leads;
    return now && set && *now == *set && row_data.options.source_lead_frames == leads.source &&
           row_data.options.test_lead_frames == leads.test;
}

MainWindow::AlignmentNote MainWindow::alignment_note(const RowData& row_data) const {
    if (!row_data.alignment || !rows_.reference() || row_data.alignment->reference != rows_.reference()->path ||
        !row_data.video_info) {
        return {};
    }
    const RowAlignment& alignment = *row_data.alignment;
    const VideoInfo& reference = *rows_.reference();
    const double apart = seconds_apart(reference, *row_data.video_info);
    const std::vector<NamedValue> values = {{"name", name_of(row_data.path)},
                                            {"difference", length_difference_string(std::abs(apart))},
                                            {"length", length_string(reference)},
                                            {"percent", alignment.percent}};
    // Put off for a run, it is said as checked: it starts again by itself once the run ends.
    const RowAlignment::State state = alignment.state == RowAlignment::State::stopped && alignment.waiting_for_run
                                          ? RowAlignment::State::checking
                                          : alignment.state;
    switch (state) {
        case RowAlignment::State::checking:
            return {apart < 0 ? app::tr("{name} is {difference} shorter than the reference ({length}): checking how "
                                        "they line up, by their content ({percent}%).",
                                        values)
                              : app::tr("{name} is {difference} longer than the reference ({length}): checking how "
                                        "they line up, by their content ({percent}%).",
                                        values),
                    AlignmentNote::Kind::checking};
        case RowAlignment::State::stopped:
            return {app::tr("{name}: its length differs from the reference's, and checking how they line up was "
                            "stopped. Calculate metrics checks it again.",
                            values),
                    AlignmentNote::Kind::warning};
        case RowAlignment::State::failed:
            return {app::tr("{name}: its length differs from the reference's, and lining them up failed: {error}",
                            {{"name", name_of(row_data.path)}, {"error", tr_message(alignment.error)}}),
                    AlignmentNote::Kind::warning};
        case RowAlignment::State::needs_whole_read:
            return {app::tr("{name}: {found}", {{"name", name_of(row_data.path)}, {"found", whole_read_note()}}),
                    AlignmentNote::Kind::warning};
        case RowAlignment::State::done:
            break;
    }
    // Its common length set as its range and kept: said until it is scored (then its scores say it, as a
    // video of the reference's length says nothing); its range changed by hand since: the range speaks.
    const bool kept = alignment_range_kept(row_data);
    if (alignment.applied && !kept) {
        return {};
    }
    if (kept && row_data.completed_run) {
        return {};
    }
    if (kept && !alignment.found->common) {
        return {app::tr("{name}: not sure it lines up with the reference; its common length is scored anyway.",
                        {{"name", name_of(row_data.path)}}),
                AlignmentNote::Kind::good};
    }
    QString found = tr_message(QString::fromStdString(alignment.found->message));
    if (alignment.found->whole_search_off) {
        found += " " + whole_search_note();
    }
    return {app::tr("{name}: {found}", {{"name", name_of(row_data.path)}, {"found", found}}),
            alignment.found->common ? AlignmentNote::Kind::good : AlignmentNote::Kind::warning};
}

QString MainWindow::alignment_line(const RowData& row_data) const { return alignment_note(row_data).text; }

QString MainWindow::alignment_mark(const RowData& row_data) const {
    if (!row_data.alignment || !rows_.reference() || row_data.alignment->reference != rows_.reference()->path ||
        !row_data.video_info) {
        return {};
    }
    const RowAlignment::State state =
        row_data.alignment->state == RowAlignment::State::stopped && row_data.alignment->waiting_for_run
            ? RowAlignment::State::checking
            : row_data.alignment->state;
    switch (state) {
        case RowAlignment::State::checking:
            return app::tr("checking alignment...");
        case RowAlignment::State::stopped:
            return app::tr("alignment check stopped");
        case RowAlignment::State::failed:
            return app::tr("alignment check failed");
        case RowAlignment::State::needs_whole_read:
            return app::tr("not lined up");
        case RowAlignment::State::done:
            break;
    }
    // Kept on the cell once scored: the cell says how the row's range came to be.
    const bool kept = alignment_range_kept(row_data);
    if (row_data.alignment->applied && !kept) {
        return {};  // its range changed by hand since
    }
    if (row_data.alignment->found->common) {
        // Another opening or ending left out (Alignment::head_frames, tail_frames): not the common length.
        const Alignment& found = row_data.alignment->found->alignment;
        if (found.head_frames > row_data.alignment->found->leads.test || found.tail_frames > 0) {
            return app::tr("lined up: part left out");
        }
        // Confirmed by the windows agreeing, below an encode's PSNR: two releases' masters (alignment_message).
        if (compares_masters(found)) {
            return app::tr("lined up: another release");
        }
        if (part_of_reference(found)) {
            return app::tr("lined up: part of the reference");
        }
        return row_data.alignment->found->leads == AlignmentLeads{} ? app::tr("lined up: common length")
                                                                    : app::tr("lined up: offset");
    }
    return kept ? app::tr("not sure: common length") : app::tr("not lined up");
}

QString MainWindow::whole_search_note() const {
    return app::tr("It may be a part of the reference from further in: type where it starts in the reference's "
                   "Lead, as a time (8:00, say), or allow whole reads (Settings > Storage > Reading videos) to "
                   "search the whole reference.");
}

QString MainWindow::whole_read_note() const {
    return app::tr("Its length differs from the reference's, and lining them up means decoding a video from its "
                   "start, as it can't be read from the middle; that's turned off (Settings > Storage > Reading "
                   "videos). Set a range within both videos to score it.");
}

QString MainWindow::alignment_refusal(const RowData& row_data) const {
    // A lead typed as a time with a range of the user's: where to look, and what to score, both given.
    if (rows_.reference() && row_data.options.lead_center(rows_.reference()->fps) &&
        !row_data.options.compared_range().whole() && !alignment_range_set(row_data)) {
        return app::tr("A lead typed as a time is where the test video starts, to be lined up around it, which "
                       "sets the range: clear the range, or type the lead in frames.");
    }
    // Not lined up for want of whole reads: said as the row says it, not "Durations do not match".
    if (row_data.alignment && row_data.alignment->state == RowAlignment::State::needs_whole_read &&
        row_data.options.compared_range().whole() && rows_.reference() &&
        row_data.alignment->reference == rows_.reference()->path) {
        return whole_read_note();
    }
    if (!row_data.alignment || row_data.alignment->state != RowAlignment::State::done ||
        row_data.alignment->found->common || !row_data.options.compared_range().whole() || !rows_.reference() ||
        row_data.alignment->reference != rows_.reference()->path) {
        return {};
    }
    QString refused = tr_message(QString::fromStdString(row_data.alignment->found->message));
    if (row_data.alignment->found->whole_search_off) {
        refused += " " + whole_search_note();
    }
    return refused;
}

void MainWindow::restart_stopped_alignments(const std::vector<int>& checked) {
    for (const int row : checked) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        // Stopped by Cancel, or failed (a share that dropped once): asked again by the click.
        if (row_data->alignment &&
            (row_data->alignment->state == RowAlignment::State::stopped ||
             row_data->alignment->state == RowAlignment::State::failed) &&
            alignment_due(*row_data)) {
            row_data->alignment.reset();
            start_alignment_check(row_data);
        }
    }
}

void MainWindow::stop_alignments(const std::vector<int>& checked) {
    bool stopped = false;
    for (const int row : checked) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (being_aligned(row_data)) {
            row_data.alignment->state = RowAlignment::State::stopped;
            row_data.alignment->stopper.reset();  // cancels it
            stopped = true;
        }
    }
    if (stopped) {
        refresh_length_note();
    }
}

bool MainWindow::call_for_alignment(const std::vector<int>& checked) {
    for (const int row : checked) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        const std::optional<RowAlignment>& alignment = row_data->alignment;
        if (!alignment || alignment->state != RowAlignment::State::done ||
            alignment->found->alignment.outcome != Alignment::Outcome::uncertain ||
            !row_data->options.compared_range().whole() || alignment->reference != rows_.reference()->path) {
            continue;
        }
        const QString name = QFileInfo(distorted_table_->item(row, col_path)->text()).completeBaseName();
        const auto row_area = [this, video = std::weak_ptr<RowData>(row_data)] {
            const std::shared_ptr<RowData> held = video.lock();
            const std::optional<int> at = held ? row_index_of(held.get()) : std::nullopt;
            if (!at) {
                return QRect();
            }
            const QRect cell = distorted_table_->visualRect(distorted_table_->model()->index(*at, col_check));
            return QRect(0, cell.top(), distorted_table_->viewport()->width(), cell.height());
        };
        const std::optional<ComparedRange> anyway =
            common_length_range(alignment->found->alignment, *rows_.reference(), *row_data->video_info);
        std::optional<Callout::Action> action;
        QString text = tr_message(QString::fromStdString(alignment->found->message));
        if (anyway) {
            action = Callout::Action{app::tr("Score the common length anyway"),
                                     [this, video = std::weak_ptr<RowData>(row_data), range = *anyway,
                                      id = alignment->id] {
                                         const std::shared_ptr<RowData> held = video.lock();
                                         const std::optional<int> at = held ? row_index_of(held.get()) : std::nullopt;
                                         // Still the check it was offered for, and no range set by hand since.
                                         if (at && !run_active_ && held->alignment && held->alignment->id == id &&
                                             held->options.compared_range().whole()) {
                                             held->alignment->applied = range;
                                             held->alignment->applied_leads = {};
                                             apply_common_length(*at, range, {});
                                         }
                                     }};
        } else {
            text += " " + app::tr("Uncheck it to calculate the others.");
        }
        call_out(run_button_, app::tr("{name} may not line up with the reference", {{"name", name}}), text,
                 std::move(action), {{distorted_table_->viewport(), row_area}});
        return true;
    }
    return false;
}

}  // namespace vml::app
