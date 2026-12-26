// Content-based pair alignment on the Videos tab (KI-28; vml/pair_alignment.h).
// Automatically checks pairs with mismatched durations (or a time-entered lead)
// in the background, applies the detected common range/leads when confident,
// and prompts with a callout when alignment is uncertain.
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

// Signed duration difference (positive = test video longer than reference).
double seconds_apart(const VideoInfo& reference, const VideoInfo& video) {
    return video.length_seconds() - reference.length_seconds();
}

}  // namespace

bool alignment_due(const RowData& row_data, const std::optional<VideoInfo>& reference_info, bool align_by_content) {
    // Skip already-scored rows and resolution tests. A time-entered lead triggers
    // alignment around that timestamp (unless the user set a manual range);
    // otherwise align when durations differ and align_by_content is enabled.
    const VideoInfo* reference = reference_info ? &*reference_info : nullptr;
    if (reference == nullptr || !row_data.video_info || row_data.completed_run || row_data.options.resample_test) {
        return false;
    }
    if (row_data.options.lead_center(reference->fps)) {
        return row_data.options.compared_range().whole() || alignment_range_kept(row_data, reference->fps);
    }
    return align_by_content && !row_data.options.leads.any() &&
           needs_alignment_check(*reference, *row_data.video_info, row_data.options.compared_range(),
                                 row_data.options.resample_test.has_value());
}

bool MainWindow::being_aligned(const RowData& row_data) const {
    return row_data.alignment && row_data.alignment->state == RowAlignment::State::checking && rows_.reference() &&
           row_data.alignment->reference == rows_.reference()->path;
}

namespace {

// Compares two ComparedRanges by their frame equivalents at `fps` (falling back
// to direct equality if `fps` is unknown).
bool same_frames(const ComparedRange& one, const ComparedRange& other, double fps) {
    const std::optional<ComparedRange> one_frames = range_in_unit(one, true, fps);
    const std::optional<ComparedRange> other_frames = range_in_unit(other, true, fps);
    return one_frames && other_frames ? *one_frames == *other_frames : one == other;
}

// Clears leads and app-assigned range when the reference changes to a different file,
// recording what was lost in `step.lost` unless alignment will rediscover it.
void leave_former_reference(RowData& row_data, AlignmentStep& step) {
    const double fps = row_data.paired_with->fps;
    VmafOptions& options = row_data.options;
    const bool range_given = row_data.given_range && !options.compared_range().whole() &&
                             same_frames(options.compared_range(), *row_data.given_range, fps);
    step.cleared = range_given || options.leads.any();
    if (step.cleared && !alignment_range_kept(row_data, fps)) {
        step.lost = {.range = range_given ? std::optional(options.compared_range()) : std::nullopt,
                     .leads = options.leads};
    }
    options.leads = {};
    if (range_given) {
        options.set_compared_range(ComparedRange{});
        row_data.range_before_unit_switch.reset();
    }
    row_data.given_range.reset();
    row_data.alignment.reset();  // Cancels any in-flight check.
}

// Formats a cleared range/lead pair for the status notification.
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
    if (lost.leads.any()) {
        parts.append(QString("%1 %2 / %3").arg(app::tr("Start offset:")).arg(lost.leads.source).arg(lost.leads.test));
    }
    return parts.join(", ");
}

}  // namespace

AlignmentStep settle_alignment(RowData& row_data, const std::optional<VideoInfo>& reference,
                               AlignmentSettings settings, bool run_active) {
    AlignmentStep step;
    std::optional<RowAlignment>& alignment = row_data.alignment;
    if (!reference) {
        alignment.reset();  // Cancel in-flight check; preserve range/leads for the next reference.
        return step;
    }
    const double fps = reference->fps;
    if (row_data.paired_with && row_data.paired_with->path != reference->path) {
        if (!same_file(row_data.paired_with->path, reference->path)) {
            leave_former_reference(row_data, step);
        } else if (alignment) {
            alignment->reference = reference->path;  // Same physical file under a different spelling.
        }
    }
    row_data.paired_with = {.path = reference->path, .fps = fps};
    if (alignment && !alignment->applied && !(alignment->crops == row_data.options.crop_choice())) {
        alignment.reset();  // Crop settings changed; re-check with new crops.
    }
    // Reset alignment if the target search center (time-entered lead) changed or
    // the user entered explicit frame leads.
    const std::optional<long long> center = row_data.options.lead_center(fps);
    if (alignment && !alignment->applied && !center && row_data.options.leads.any()) {
        alignment.reset();  // Explicit frame lead supersedes content alignment.
    }
    if (alignment && alignment->center != center) {
        if (alignment_range_set(row_data, fps)) {
            row_data.options.set_compared_range(ComparedRange{});
            step.cleared = true;
        }
        alignment.reset();
    }
    // Re-evaluate if the whole-video-read setting changed while pending or blocked on it.
    if (alignment && alignment->whole_reads != settings.whole_video &&
        (alignment->state == RowAlignment::State::needs_whole_read ||
         alignment->state == RowAlignment::State::checking)) {
        alignment.reset();
    }
    if (!alignment_due(row_data, reference, settings.by_content)) {
        // Drop active/deferred/blocked checks once alignment is no longer needed.
        if (alignment && (alignment->state == RowAlignment::State::checking ||
                          alignment->state == RowAlignment::State::put_off ||
                          alignment->state == RowAlignment::State::needs_whole_read)) {
            alignment.reset();
        }
        return step;
    }
    if (run_active) {
        // Defer alignment checks during an active scoring run to avoid competing for CPU.
        if (alignment && alignment->state == RowAlignment::State::checking) {
            alignment->state = RowAlignment::State::put_off;
            alignment->stopper.reset();  // Cancels worker task.
        }
        return step;
    }
    if (alignment && alignment->state == RowAlignment::State::put_off) {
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
    const bool usable = check && check->state != RowAlignment::State::put_off &&
                        check->state != RowAlignment::State::stopped && check->state != RowAlignment::State::failed;
    if (!usable || check->reference != reference.path || !(check->crops == row_data.options.crop_choice()) ||
        check->center != row_data.options.lead_center(reference.fps) || check->whole_reads != whole_video) {
        return false;
    }
    row_data.alignment = check;
    if (alignment_range_kept(row_data, reference.fps)) {
        return true;
    }
    if (!row_data.options.compared_range().whole() || row_data.options.leads.any()) {
        row_data.alignment.reset();  // Row has its own manual range or leads.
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
        // Do not start or resume checks during shutdown; in-flight checks are cancelled via tasks_.
        return;
    }
    alignment_setting_ = settings_.align_by_content;
    alignment_whole_setting_ = settings_.align_whole_video;
    std::vector<int> cleared;
    std::vector<std::tuple<int, ComparedRange, Leads>> to_apply;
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
            // Re-settle immediately in case share_alignment() copied a completed result.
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
    // Notify any run waiting on alignment checks if one was dropped above
    // (dropped checks never fire on_alignment_ended()).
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
        return;  // Guard all entry points (including restart_stopped_alignments) during shutdown.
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
    // Only rows still actively waiting on check `id` (excludes removed, superseded, or stopped rows).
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
        refresh_length_note(false);  // Update progress text only.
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
    refresh_length_note();  // Applies common length via start_alignment_checks() unless a run is active.
    // Notify any deferred run after the window has applied the alignment result.
    if (waits_->waiting_for_reads()) {
        QTimer::singleShot(0, this, [this] { reads_progressed(); });
    }
}

void MainWindow::apply_common_length(int row, const ComparedRange& range, const Leads& leads) {
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    row_data.options.set_compared_range(range);
    row_data.options.leads = leads;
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
    // True if the row's current range (in either unit) still matches the alignment-applied range.
    return row_data.alignment && row_data.alignment->applied &&
           same_frames(row_data.options.compared_range(), *row_data.alignment->applied, fps);
}

bool alignment_range_kept(const RowData& row_data, double fps) {
    // True if both range (in either unit) and leads still match what alignment applied.
    return alignment_range_set(row_data, fps) &&
           row_data.options.leads == row_data.alignment->applied_leads;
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
    switch (alignment.state) {
        case RowAlignment::State::checking:
        case RowAlignment::State::put_off:  // it starts again by itself once the run ends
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
    // Hide the alignment footer note once the row is scored or its range was manually overridden.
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
    const QString found = tr_message(QString::fromStdString(alignment.found->message));
    return {app::tr("{name}: {found}", {{"name", name_of(row_data.path)}, {"found", found}}),
            alignment.found->common ? AlignmentNote::Kind::good : AlignmentNote::Kind::warning};
}

QString MainWindow::alignment_line(const RowData& row_data) const { return alignment_note(row_data).text; }

QString MainWindow::alignment_mark(const RowData& row_data) const {
    if (!row_data.alignment || !rows_.reference() || row_data.alignment->reference != rows_.reference()->path ||
        !row_data.video_info) {
        return {};
    }
    switch (row_data.alignment->state) {
        case RowAlignment::State::checking:
        case RowAlignment::State::put_off:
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
    // Keep the alignment badge in Media info even after scoring so the range's origin stays visible.
    const bool kept = alignment_range_kept(row_data);
    if (row_data.alignment->applied && !kept) {
        return {};  // User overrode the range.
    }
    if (row_data.alignment->found->common) {
        // Opening or ending trimmed out because it did not match the reference.
        const Alignment& found = row_data.alignment->found->alignment;
        if (found.head_frames > row_data.alignment->found->leads.test || found.tail_frames > 0) {
            return app::tr("lined up: part left out");
        }
        // Aligned windows agree, but visual difference exceeds a normal encode (different master/release).
        if (compares_masters(found)) {
            return app::tr("lined up: another release");
        }
        if (part_of_reference(found)) {
            return app::tr("lined up: part of the reference");
        }
        return row_data.alignment->found->leads == Leads{} ? app::tr("lined up: common length")
                                                           : app::tr("lined up: offset");
    }
    return kept ? app::tr("not sure: common length") : app::tr("not lined up");
}

QString MainWindow::whole_read_note() const {
    return app::tr("Video lengths differ and this codec cannot be seeked directly, so alignment requires decoding "
                   "from the start (currently off in Settings > Storage > Extra video scans). Enable that option or set "
                   "a manual range within both videos.");
}

QString MainWindow::alignment_refusal(const RowData& row_data) const {
    // Conflict: time-entered lead requests alignment around that timestamp, which conflicts with a manual range.
    if (rows_.reference() && row_data.options.lead_center(rows_.reference()->fps) &&
        !row_data.options.compared_range().whole() && !alignment_range_set(row_data)) {
        return app::tr("A start offset entered as a timestamp triggers automatic alignment, which sets the range "
                       "automatically. Clear the range, or enter the start offset in frames.");
    }
    // Report the whole-read setting reason instead of a generic duration-mismatch error.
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
    return tr_message(QString::fromStdString(row_data.alignment->found->message));
}

void MainWindow::restart_stopped_alignments(const std::vector<int>& checked) {
    bool restarted = false;
    for (const int row : checked) {
        const std::shared_ptr<RowData>& row_data = rows_[static_cast<std::size_t>(row)];
        // Retry stopped, deferred, or previously failed checks when the user clicks Calculate metrics.
        if (row_data->alignment &&
            (row_data->alignment->state == RowAlignment::State::stopped ||
             row_data->alignment->state == RowAlignment::State::put_off ||
             row_data->alignment->state == RowAlignment::State::failed) &&
            alignment_due(*row_data)) {
            row_data->alignment.reset();
            start_alignment_check(row_data);
            restarted = true;
        }
    }
    if (restarted) {
        refresh_length_note();
    }
}

void MainWindow::stop_alignments(const std::vector<int>& checked) {
    bool stopped = false;
    for (const int row : checked) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (being_aligned(row_data)) {
            row_data.alignment->state = RowAlignment::State::stopped;
            row_data.alignment->stopper.reset();  // Cancels worker task.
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
                                         // Verify the alignment result is still current and no manual range was set.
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
