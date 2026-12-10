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
#include "frame_controls.h"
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
    // Not a row compared already, a resolution test (one video) or one with a range of its own; and only where
    // the lengths alone differ. A variant of a video (media_path) is the same pair, so it is lined up too.
    const VideoInfo* reference = reference_info ? &*reference_info : nullptr;
    // A lead set by hand in frames says how the two line up already (one the check set comes with a range);
    // a lead typed as a time asks for a check around it, whatever the lengths, as long as no range is set.
    if (reference == nullptr || !row_data.video_info || row_data.completed_run || row_data.options.resample_test) {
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

// Whether two ranges are the same frames, in either unit, at `fps`.
bool same_frames(const ComparedRange& one, const ComparedRange& other, double fps) {
    const std::optional<ComparedRange> one_frames = range_in_unit(one, true, fps);
    const std::optional<ComparedRange> other_frames = range_in_unit(other, true, fps);
    return one_frames && other_frames && *one_frames == *other_frames;
}

// What was set against the reference `row_data` was paired with before, another file than the one now:
// taken away as settle_alignment says. Ranges are compared at that reference's frame rate, as they were set.
void leave_former_reference(RowData& row_data, AlignmentStep& step) {
    const double fps = row_data.paired_with->fps;
    VmafOptions& options = row_data.options;
    const bool range_given = row_data.given_range && !options.compared_range().whole() &&
                             same_frames(options.compared_range(), *row_data.given_range, fps);
    step.cleared = range_given || options.has_lead();
    if (step.cleared && !alignment_range_kept(row_data, fps)) {
        step.lost = {.range = range_given ? std::optional(options.compared_range()) : std::nullopt,
                     .leads = {.source = options.source_lead_frames, .test = options.test_lead_frames}};
    }
    options.source_lead_frames = 0;
    options.test_lead_frames = 0;
    if (range_given) {
        options.set_compared_range(ComparedRange{});
        row_data.range_before_unit_switch.reset();
    }
    row_data.given_range.reset();
    row_data.alignment.reset();  // stops a check under way
}

// A range and the leads as the Options panel shows them, for typing them again: the range's first and last
// frame, or its times; the reference's lead, then the test video's.
QString lost_text(const AlignmentStep::Lost& lost) {
    QStringList parts;
    if (lost.range) {
        VmafOptions options;
        options.set_compared_range(*lost.range);
        const auto shown = [&options](long long value) {
            return options.range_unit == RangeUnit::frames
                       ? QString::number(value)
                       : FrameControls::time_text(static_cast<double>(options.range_time_ms(value)) / 1000.0);
        };
        const long long last = options.range_unit == RangeUnit::frames ? options.range_end - 1 : options.range_end;
        parts.append(QString("%1 %2 - %3").arg(app::tr("Range:"), shown(options.range_start),
                                               options.range_end > 0 ? shown(last) : app::tr("End")));
    }
    if (lost.leads != AlignmentLeads{}) {
        parts.append(QString("%1 %2 / %3").arg(app::tr("Lead:")).arg(lost.leads.source).arg(lost.leads.test));
    }
    return parts.join(", ");
}

}  // namespace

AlignmentStep settle_alignment(RowData& row_data, const std::optional<VideoInfo>& reference,
                               AlignmentSettings settings, bool run_active) {
    AlignmentStep step;
    std::optional<RowAlignment>& alignment = row_data.alignment;
    if (!reference) {
        alignment.reset();  // a check under way is stopped; the row's range and leads wait for the next reference
        return step;
    }
    const double fps = reference->fps;
    if (row_data.paired_with && row_data.paired_with->path != reference->path) {
        if (!same_file(row_data.paired_with->path, reference->path)) {
            leave_former_reference(row_data, step);
        } else if (alignment) {
            alignment->reference = reference->path;  // the same file, its path written otherwise
        }
    }
    row_data.paired_with = {.path = reference->path, .fps = fps};
    if (alignment && !alignment->applied && !(alignment->crops == row_data.options.crop_choice())) {
        alignment.reset();  // its black bars changed: checked again as they are cut now
    }
    // Checked around another place (a lead typed as a time, changed or cleared, or frames typed for it):
    // the range it set goes with it, and it is checked again where asked. The leads are the field's as
    // edited (apply_field): a new time clears them for lining up to find; frames typed stay.
    const std::optional<long long> center = row_data.options.lead_center(fps);
    if (alignment && !alignment->applied && !center && row_data.options.has_lead()) {
        alignment.reset();  // a lead typed in frames says how the two line up: what a check found no longer counts
    }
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

bool share_alignment(const RowData& from, RowData& row_data, const VideoInfo& reference, bool whole_video) {
    const std::optional<RowAlignment>& check = from.alignment;
    const bool usable = check && check->state != RowAlignment::State::stopped &&
                        check->state != RowAlignment::State::failed;
    if (!usable || check->reference != reference.path || !(check->crops == row_data.options.crop_choice()) ||
        check->center != row_data.options.lead_center(reference.fps) || check->whole_reads != whole_video) {
        return false;
    }
    row_data.alignment = check;
    if (alignment_range_kept(row_data, reference.fps)) {
        return true;
    }
    if (!row_data.options.compared_range().whole() || row_data.options.has_lead()) {
        row_data.alignment.reset();  // a range or a lead of its own
        return false;
    }
    row_data.alignment->applied.reset();
    row_data.alignment->applied_leads = {};
    return true;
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
    const AlignmentSettings settings{settings_.align_by_content, settings_.align_whole_video};
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        AlignmentStep step = settle_alignment(*row_data, rows_.reference(), settings, run_active_);
        if (step.cleared) {
            if (const std::optional<int> at = row_index_of(row_data.get())) {
                cleared.push_back(*at);
            }
        }
        if (step.lost) {
            lost_pairings_.append("  " + name_of(row_data->path) + " (" + lost_text(*step.lost) + ")");
        }
        if (step.start) {
            start_alignment_check(row_data);
            // Another row's answer taken is applied now.
            step = settle_alignment(*row_data, rows_.reference(), settings, run_active_);
        }
        if (step.apply) {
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
    for (const std::shared_ptr<RowData>& other : rows_) {
        if (other != row_data && same_path(other->identity_path(), row_data->identity_path()) &&
            share_alignment(*other, *row_data, *rows_.reference(), settings_.align_whole_video)) {
            return;
        }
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
    alignment.stopper->cancel = tasks_.run(
        alignment_pool_, TaskPool::When::later,
        [this, request = std::move(request), id](const BackgroundTasks::Post& post, const CancelToken& cancel) {
            try {
                PairAlignment found = check_pair_alignment(request, cancel, {}, [this, &post, id](double share) {
                    post([this, id, share] { on_alignment_progress(id, share); });
                });
                post([this, id, found = std::move(found)] { on_alignment_ended(id, found, {}, false); });
            } catch (const Cancelled&) {
                post([this, id] { on_alignment_ended(id, std::nullopt, {}, true); });
            } catch (const WholeReadNeeded& error) {
                post([this, id, why = QString::fromStdString(error.what())] {
                    on_alignment_ended(id, std::nullopt, why, false, true);
                });
            } catch (const std::exception& error) {
                post([this, id, why = QString::fromStdString(error.what())] {
                    on_alignment_ended(id, std::nullopt, why, false);
                });
            }
        });
    row_data->alignment = std::move(alignment);
}

std::vector<std::shared_ptr<RowData>> MainWindow::rows_checked_by(int id) const {
    // Not a row that went, one another check took over, or one stopped meanwhile (stop_alignments).
    std::vector<std::shared_ptr<RowData>> held;
    std::ranges::copy_if(rows_, std::back_inserter(held), [id](const std::shared_ptr<RowData>& row_data) {
        return row_data->alignment && row_data->alignment->id == id &&
               row_data->alignment->state == RowAlignment::State::checking;
    });
    return held;
}

void MainWindow::on_alignment_progress(int id, double share) {
    const int percent = std::clamp(static_cast<int>(std::floor(share * 100)), 0, 99);
    bool moved = false;
    for (const std::shared_ptr<RowData>& row_data : rows_checked_by(id)) {
        moved = moved || row_data->alignment->percent != percent;
        row_data->alignment->percent = percent;
    }
    if (moved) {
        refresh_length_note(false);  // the note's percentage alone
    }
}

void MainWindow::on_alignment_ended(int id, const std::optional<PairAlignment>& found, const QString& error,
                                    bool cancelled, bool whole_read_needed) {
    const std::vector<std::shared_ptr<RowData>> checked = rows_checked_by(id);
    if (checked.empty()) {
        return;
    }
    for (const std::shared_ptr<RowData>& row_data : checked) {
        RowAlignment& alignment = *row_data->alignment;
        alignment.state = cancelled           ? RowAlignment::State::stopped
                          : found             ? RowAlignment::State::done
                          : whole_read_needed ? RowAlignment::State::needs_whole_read
                                              : RowAlignment::State::failed;
        alignment.error = error;
        alignment.found = found;
        alignment.stopper.reset();
    }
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
    row_data.given_range = range;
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
    return row_data.alignment && row_data.alignment->applied &&
           same_frames(row_data.options.compared_range(), *row_data.alignment->applied, fps);
}

bool alignment_range_kept(const RowData& row_data, double fps) {
    // The same frames in either unit: switched to Time, the range is still the one the check set.
    return alignment_range_set(row_data, fps) &&
           row_data.options.source_lead_frames == row_data.alignment->applied_leads.source &&
           row_data.options.test_lead_frames == row_data.alignment->applied_leads.test;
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
    bool restarted = false;
    for (const int row : checked) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        // Stopped by Cancel, or failed (a share that dropped once): asked again by the click.
        if (row_data->alignment &&
            (row_data->alignment->state == RowAlignment::State::stopped ||
             row_data->alignment->state == RowAlignment::State::failed) &&
            alignment_due(*row_data)) {
            row_data->alignment.reset();
            start_alignment_check(row_data);
            restarted = true;
        }
    }
    if (restarted) {
        refresh_length_note();  // said as checked again, or another row's answer taken and applied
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

void MainWindow::score_common_length_anyway(const RowData& asked, const ComparedRange& range) {
    const RowAlignment answer = *asked.alignment;
    const std::filesystem::path file = asked.identity_path();
    std::vector<std::shared_ptr<RowData>> pair;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        const std::optional<RowAlignment>& alignment = row_data->alignment;
        if (alignment && alignment->state == RowAlignment::State::done && !alignment->found->common &&
            same_path(row_data->identity_path(), file) && alignment->reference == answer.reference &&
            alignment->crops == answer.crops && alignment->center == answer.center &&
            row_data->options.compared_range().whole()) {
            pair.push_back(row_data);
        }
    }
    for (const std::shared_ptr<RowData>& row_data : pair) {
        row_data->alignment->applied = range;
        row_data->alignment->applied_leads = {};
        if (const std::optional<int> at = row_index_of(row_data.get())) {
            apply_common_length(*at, range, {});
        }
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
        const QString name = QFileInfo(*videos_->text(row, col_path)).completeBaseName();
        const auto row_area = [this, video = std::weak_ptr<RowData>(row_data)] {
            const std::shared_ptr<RowData> held = video.lock();
            const std::optional<int> at = held ? row_index_of(held.get()) : std::nullopt;
            if (!at) {
                return QRect();
            }
            const QRect cell = videos_->cell_rect(*at, col_check);
            return QRect(0, cell.top(), videos_->table().viewport()->width(), cell.height());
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
                                             score_common_length_anyway(*held, range);
                                         }
                                     }};
        } else {
            text += " " + app::tr("Uncheck it to calculate the others.");
        }
        call_out(run_button_, app::tr("{name} may not line up with the reference", {{"name", name}}), text,
                 std::move(action), {{videos_->table().viewport(), row_area}});
        return true;
    }
    return false;
}

}  // namespace vml::app
