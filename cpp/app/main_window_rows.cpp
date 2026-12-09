// The window's test videos: their rows and cells (status, black bars,
// sizes, scores), adding and reading them, resample tests, and the rows'
// order, sorting, removal and best/worst highlighting.
#include "main_window.h"
#include "run_waits.h"
#include "result_tabs.h"
#include "remembered_videos.h"
#include "vml/comparison_list.h"
#include "vml/gpu_frames.h"

#include "bitrate_panel.h"
#include "click_twice.h"
#include "quick_save.h"

#include <QAbstractItemView>
#include <QtConcurrent/QtConcurrentRun>
#include <QCheckBox>
#include <QDialog>
#include <QHeaderView>
#include <QItemSelection>
#include <QItemSelectionModel>
#include <QScopedValueRollback>
#include <QTableWidgetItem>
#include <QTimer>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <tuple>
#include <utility>
#include <variant>

#include "app_dialog.h"
#include "ffmpeg_presence.h"
#include "formatting.h"
#include "graph_panel.h"
#include "i18n.h"
#include "resample_target_dialog.h"
#include "theme.h"
#include "vml/append.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/vship.h"
#include "window_helpers.h"

namespace vml::app {

namespace {

// A file name split into its runs of digits and of other text, for sorting
// "clip 9" before "clip 10" (the Python app's re.split(r"(\d+)", name)): the
// text casefolded, the digits compared as numbers.
std::vector<QString> natural_parts(const QString& name) {
    std::vector<QString> parts{QString()};
    bool digits = false;
    for (const QChar c : name) {
        if (c.isDigit() != digits) {
            digits = c.isDigit();
            parts.emplace_back();
        }
        parts.back() += c;
    }
    for (std::size_t i = 0; i < parts.size(); i += 2) {
        parts[i] = parts[i].toCaseFolded();
    }
    return parts;
}

// A run of digits as the number Python's int() reads in it, of any length
// and in any script's digits: its digits' values, without leading zeros.
std::vector<int> digit_values(const QString& digits) {
    std::vector<int> values;
    for (const QChar c : digits) {
        if (!values.empty() || c.digitValue() != 0) {
            values.push_back(c.digitValue());
        }
    }
    return values;
}

// Python's comparison of the parts' lists: the text parts (even places) as
// text, the digit parts (odd places) as whole numbers.
bool natural_less(const std::vector<QString>& a, const std::vector<QString>& b) {
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (i % 2 == 0) {
            if (const int order = QString::compare(a[i], b[i]); order != 0) {
                return order < 0;
            }
            continue;
        }
        const std::vector<int> x = digit_values(a[i]);
        const std::vector<int> y = digit_values(b[i]);
        if (x.size() != y.size()) {
            return x.size() < y.size();
        }
        if (x != y) {
            return x < y;
        }
    }
    return a.size() < b.size();
}

// What a column sorts a row by: one kind for every row of a column.
using SortKey = std::variant<std::vector<QString>, std::tuple<long long, double, double>, long long, int, QString,
                             double>;

bool sort_less(const SortKey& a, const SortKey& b) {
    if (const auto* x = std::get_if<std::vector<QString>>(&a)) {
        return natural_less(*x, std::get<std::vector<QString>>(b));
    }
    if (const auto* x = std::get_if<QString>(&a)) {
        return QString::compare(*x, std::get<QString>(b)) < 0;
    }
    return a < b;
}

}  // namespace

// --------------------------------------------------------- the test videos

int MainWindow::add_table_row(const std::filesystem::path& path) {
    waits_->drop();
    // Rows are added at the end, so the table is not in the order a heading's
    // sort arrow says any more.
    clear_sort_indicator();
    const int row = distorted_table_->rowCount();
    distorted_table_->insertRow(row);

    auto* check_item = new QTableWidgetItem;
    check_item->setFlags(Qt::ItemIsUserCheckable | Qt::ItemIsEnabled | Qt::ItemIsSelectable);
    check_item->setCheckState(Qt::Checked);
    distorted_table_->setItem(row, col_check, check_item);
    // The remove mark's cell, for what a screen reader says of it (new_item).
    if (const auto* marks = dynamic_cast<const RemoveMarkDelegate*>(distorted_table_->itemDelegateForColumn(col_remove))) {
        distorted_table_->setItem(row, col_remove, marks->new_item());
    }

    auto* path_item = new QTableWidgetItem(name_of(path));
    path_item->setToolTip(text_of(path));  // the full path on hover
    distorted_table_->setItem(row, col_path, path_item);
    distorted_table_->setItem(row, col_info, new QTableWidgetItem(app::tr("Probing...")));
    auto* bars_item = new QTableWidgetItem;
    bars_item->setTextAlignment(Qt::AlignCenter);
    distorted_table_->setItem(row, col_black_bars, bars_item);
    distorted_table_->setItem(row, col_scaling, new QTableWidgetItem(QString()));
    distorted_table_->setItem(row, col_bitrate, new QTableWidgetItem(QString()));
    for (const MetricColumn& item : metric_columns()) {
        auto* cell = new QTableWidgetItem(QString());
        cell->setTextAlignment(Qt::AlignCenter);
        // Coloured by the best/worst highlighting alone from here on.
        cell->setBackground(QColor(0, 0, 0, 0));
        distorted_table_->setItem(row, item.column, cell);
    }

    // New rows start with a copy of the defaults, so that several similar
    // files need not each be set up from scratch. Each row has its own copy,
    // so editing one row never changes another.
    auto row_data = std::make_shared<RowData>();
    row_data->path = path;
    row_data->options = default_options_;
    row_data->extra_metric_keys = default_extra_metric_keys_;
    // A preset is a display; scaling to fill it is each row's own choice and
    // starts off.
    const CvvdpPreset preset = new_row_cvvdp_preset();
    row_data->cvvdp.display = preset.settings.display;
    row_data->cvvdp_preset = preset.name;
    row_data->cvvdp_automatic = cvvdp_default_automatic();
    rows_.append(row_data);
    set_row_metrics(row);
    remembered_->changed();
    result_tabs_->sync_video_looks();  // its slot now, before anything asks for its look
    return row;
}

void MainWindow::refresh_metric_cells() {
    // Every row's metric cells again, after a GPU check: which metrics this
    // PC can calculate, and which saved scores answer the rows, depend on it.
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        set_row_metrics(row);
    }
    schedule_best_worst();
}

void MainWindow::on_vship_checked() {
    // A Vship probe finished: the rows say what can be calculated now. Where
    // Vship-fast turns out to use no GPU and 5.1.2 one, the rows set to
    // Vship-fast look their saved scores up again, as 5.1.2's
    // (vship_build_in_use): a lookup made before the probe asked for
    // Vship-fast's. Not during a run, whose rows take its scores; the next
    // probe to finish tries again.
    refresh_metric_cells();
    const bool vship51_in_use = vship_build_in_use(VshipBuild::fast) == VshipBuild::stock;
    if (vship51_in_use && !vship51_in_use_) {
        if (run_active_) {
            return;
        }
        std::vector<int> rows;
        for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
            if (rows_[static_cast<std::size_t>(row)]->options.vship_build == VshipBuild::fast) {
                rows.push_back(row);
            }
        }
        reload_saved_scores(rows);
    }
    vship51_in_use_ = vship51_in_use;
}

void MainWindow::set_row_metrics(int row) {
    const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    const QString cvvdp_elsewhere = cvvdp_elsewhere_note(row_data);
    // setCheckState/setData below emit itemChanged, which is also how a real
    // click arrives: without this the window would read its own repaint back
    // as the user asking for a change.
    syncing_table_ = true;
    for (const MetricColumn& metric : metric_columns()) {
        if (QTableWidgetItem* item = distorted_table_->item(row, metric.column)) {
            apply(*item, metric_cell_look(row_data, metric, metrics_, cvvdp_elsewhere));
        }
    }
    syncing_table_ = false;
    schedule_best_worst();
    refresh_row_state(row);
    set_row_black_bars(row);
    set_row_scaling(row);
}

void MainWindow::refresh_row_state(int row) {
    // The row's state on its file name (name_look).
    if (QTableWidgetItem* item = distorted_table_->item(row, col_path)) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        apply(*item, name_look(row_data, metrics_.row_state(row_data)));
    }
}

void MainWindow::set_row_black_bars(int row, bool probe_failed) {
    if (QTableWidgetItem* item = distorted_table_->item(row, col_black_bars)) {
        apply(*item, black_bars_look(*rows_[static_cast<std::size_t>(row)], probe_failed));
    }
}

void MainWindow::fit_columns(std::initializer_list<int> columns) {
    // Fitted once, when the window is next idle: fitting measures every
    // row's cell, and fitting for each row as it is drawn would take 90,000
    // measurements a column for 300 rows.
    if (columns_to_fit_.empty()) {
        QTimer::singleShot(0, this, [this] { fit_pending_columns(); });
    }
    columns_to_fit_.insert(columns.begin(), columns.end());
}

void MainWindow::fit_pending_columns() {
    const std::set<int> columns = std::exchange(columns_to_fit_, {});
    // Fitted as if no column were sorted: once one is, Qt makes room for the
    // sort arrow in every heading, so a column fitted after sorting would
    // come out wider (Video bitrate 112 px rather than 84), and File name
    // narrower.
    QHeaderView* header = distorted_table_->horizontalHeader();
    const bool sorted_shown = header->isSortIndicatorShown();
    header->setSortIndicatorShown(false);
    for (const int column : columns) {
        distorted_table_->resizeColumnToContents(column);
    }
    header->setSortIndicatorShown(sorted_shown);
}

void MainWindow::set_row_scaling(int row) {
    QTableWidgetItem* item = distorted_table_->item(row, col_scaling);
    if (item == nullptr) {
        return;
    }
    apply(*item, resize_mismatch(*rows_[static_cast<std::size_t>(row)], rows_.reference()));
    fit_columns({col_scaling});
}

void MainWindow::set_row_info(int row, const std::optional<VideoInfo>& info, const QString& error) {
    QTableWidgetItem* item = distorted_table_->item(row, col_info);
    QTableWidgetItem* scaling_item = distorted_table_->item(row, col_scaling);
    if (!error.isEmpty() || !info) {
        set_row_status(row, RowState::failed, error);
        // No length mark of the video as it was read before.
        apply(*item, InfoLook{.text = app::tr("Probe failed"),
                              .tooltip = error,
                              .warns = false,
                              .foreground = {CellForeground::Write::brush, theme::color("failed")}});
        distorted_table_->item(row, col_bitrate)->setText(QString());
        apply(*scaling_item, ScalingNote{});
        set_row_black_bars(row, true);
    } else {
        // Its length too, as the reference's line has it: a test video's was
        // nowhere on the Videos tab.
        const QString length = length_string(*info);
        // Back to normal text: the placeholder shown while probing greys the
        // cell, and leaving it grey makes a probed row look disabled.
        apply(*item, InfoLook{.text = media_info_string(*info) + (length.isEmpty() ? QString() : "  (" + length + ")"),
                              .tooltip = std::nullopt,
                              .warns = std::nullopt,
                              .foreground = {CellForeground::Write::clear, QColor()}});
        set_row_bitrate(row, *info);
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        row_data.video_info = info;
        // Whether its packets repeat timestamps, asked now off this thread, so that Video Compare knows before it
        // first plays it (its native player counts such a file's frames).
        if (!info->is_raw_stream() && !timestamps_repeat_known(info->path) && !ffmpeg_->tools().ffprobe.path.empty()) {
            (void)QtConcurrent::run([ffprobe = ffmpeg_->tools().ffprobe.path, path = info->path] {
                timestamps_repeat_early(ffprobe, path);
            });
        }
        if (row_data.completed_run && !row_data.options.resample_test) {
            // Saved scores found before the video was read (the lookup starts
            // with the probe) kept their saved details (on_saved_found).
            row_data.completed_run->result.distorted_info.take_current_reading(*info);
        }
        mark_row_length(row);  // its tooltip: the film grain, and its length against the reference's
        set_row_scaling(row);
        if (row_data.analysis_status == RowState::reading) {
            row_data.analysis_status.reset();
            set_row_metrics(row);
        }
        set_row_black_bars(row);
    }
    // Snug to what is in them, while staying draggable in between updates.
    fit_columns({col_info, col_bitrate, col_scaling});
}

void MainWindow::set_row_status(int row, RowState state, const QString& detail) {
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    row_data.analysis_status = state;
    row_data.status_detail = detail;
    refresh_row_state(row);
}

void MainWindow::on_add_distorted() {
    const QStringList paths =
        dialogs_.open_files_at(app::tr("Select test videos"), video_dialog_dir("test"));
    if (paths.isEmpty()) {
        return;
    }
    remember_video_dir("test", path_of(paths.front()));
    std::vector<std::filesystem::path> chosen;
    for (const QString& path : paths) {
        chosen.push_back(path_of(path));
    }
    add_test_videos(chosen);
}

void MainWindow::on_files_dropped_on_table(const QStringList& paths) {
    if (run_active_ || paths.isEmpty()) {
        return;
    }
    const std::vector<std::filesystem::path> videos = videos_of_drop(paths);
    if (!videos.empty()) {
        remember_video_dir("test", videos.front());
        add_test_videos(videos);
    }
}

void MainWindow::add_test_videos(const std::vector<std::filesystem::path>& paths) {
    // A row for each video not already in the table, in order. The rows
    // appear at once; reading each file and looking up its saved scores
    // happen off the window's thread, as for a handful of long videos they
    // take a couple of seconds. A video already listed can be added again
    // with the other film grain choice, asked once the new rows are in.
    std::vector<std::filesystem::path> added;
    std::vector<std::filesystem::path> listed;
    for (const std::filesystem::path& path : paths) {
        const auto same = [&path](const std::filesystem::path& other) { return same_path(path, other); };
        if (std::any_of(rows_.begin(), rows_.end(), [&same](const auto& row) { return same(row->path); })) {
            listed.push_back(path);
            continue;
        }
        if (std::any_of(added.begin(), added.end(), same)) {
            continue;
        }
        added.push_back(path);
    }
    const int first_added = distorted_table_->rowCount();  // rows are added at the end
    for (const std::filesystem::path& path : added) {
        const int row = add_table_row(path);
        set_row_status(row, RowState::reading);
    }
    if (!added.empty()) {
        // With no row selected, the first new one is, so the Options panel
        // shows its settings without a click on it first.
        distorted_table_->select_row_if_none_is(first_added);
        start_media_probe(added);
        start_cache_lookup(added);
    }
    offer_film_grain_twins(listed);
}

void MainWindow::on_add_resample_test() {
    // Adds a resolution test for the size the user picks; or says over the
    // button why it can't (issue #239).
    if (!rows_.reference()) {
        call_for_reference(add_resample_button_);
        return;
    }
    const Size reference(rows_.reference()->width, rows_.reference()->height);
    if (!resolution_test_possible(*rows_.reference())) {
        call_out(add_resample_button_, app::tr("No smaller size to test"),
                 app::tr("This reference is already as small as the smallest resolution test ({width} pixels wide).",
                         {{"width", resample_smallest_width(reference)}}));
        return;
    }
    // The Options' scaling algorithm first, which made every test before tests
    // had one of their own.
    // The tests the reference has are offered disabled, "already added".
    ResampleTargetDialog dialog(reference, default_options_.scale_algorithm, this,
                                [this](const ResampleTarget& target) { return resample_test_added(target); });
    if (dialog.exec() == QDialog::Accepted) {
        add_resample_test(dialog.target());
    }
}

bool MainWindow::resample_test_added(const ResampleTarget& target) const {
    return rows_.reference() &&
           row_index_of_path(
               resolution_test_entry(ComparisonEntry{}, *rows_.reference(), target.width, target.scaler).entry.path);
}

void MainWindow::add_resample_test(const ResampleTarget& target) {
    // A row for a resolution test of the reference at `target` (the
    // dialog's: an even width it can have), by the command line's rule.
    const ComparisonEntry entry =
        resolution_test_entry(ComparisonEntry{}, *rows_.reference(), target.width, target.scaler).entry;
    if (resample_test_added(target)) {
        // The dialog offers no test the reference has (resample_test_added),
        // so this is not reached from it; kept for any other way in.
        dialogs_.inform(app::tr("Already added"),
                        app::tr("A {label} resolution test for this reference is already in the list.",
                                {{"label", QString::fromStdString(target.label + " " + target.scaler)}}));
        return;
    }
    add_resample_row(entry, false);
}

void MainWindow::add_resample_row(const ComparisonEntry& entry, bool whole_entry) {
    const int row = add_table_row(entry.path);
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    // A resolution test decodes only the reference; its test video is made in
    // the filter graph. So the reference is the file the saved scores follow,
    // and the target is part of the options.
    if (whole_entry) {
        take_entry(row_data, entry);
    } else {
        row_data.media_path = entry.media_path;
        row_data.options.resample_test = entry.options.resample_test;
    }
    row_data.video_info = *rows_.reference();
    set_resample_row_info(row, *row_data.options.resample_test);
    set_row_metrics(row);  // drawn again now it has its video
    distorted_table_->select_row_if_none_is(row);  // as add_test_videos does
    start_cache_lookup({entry.path});
}

void MainWindow::set_resample_row_info(int row, const ResampleTarget& target) {
    // Shows what a resolution test scales the reference down to and back up
    // to, and with which scaling algorithm (named as FFmpeg names it, as the
    // Options' list shows it, in every language).
    const VideoInfo& info = *rows_.reference();
    RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    row_data.options.scale_algorithm = target.scaler;  // what the Options panel shows for it
    // With a result, the picture its black bars left, which is what it scaled.
    const std::shared_ptr<CompletedRun>& run = row_data.completed_run;
    const Size picture = run ? content_size(run->result.source_info, run->result.source_crop) : Size(info.width, info.height);
    const int down_h = resample_down_height(target.width, picture);
    QTableWidgetItem* item = distorted_table_->item(row, col_info);
    item->setText(app::tr("Downscale to {down}, upscale back to {back}",
                          {{"down", size_text(target.width, down_h)}, {"back", size_text(picture.first, picture.second)}}) +
                  " (" + QString::fromStdString(target.scaler) + ")");
    item->setToolTip(length_string(info));
    distorted_table_->item(row, col_bitrate)->setText("N/A");
    set_row_black_bars(row);
    fit_columns({col_info, col_bitrate});
}

ReadRules MainWindow::read_rules(StreamScan scan) const {
    ReadRules rules;
    rules.ffprobe = find_tool("ffprobe", settings_);
    rules.ffmpeg = find_tool("ffmpeg", settings_);
    rules.scan = scan;
    return rules;
}

int MainWindow::start_read(const QStringList& paths, StreamScan scan, ReadAnswers answers) {
    const int batch = next_read_batch_++;
    // Its answers come later, on this thread: the batch is listed by then.
    read_batches_[batch].unread = std::set<QString>(paths.begin(), paths.end());
    read_batches_[batch].reads = read_videos(paths, session_.videos(), read_rules(scan), tasks_.post(),
                                             batch_answers(batch, std::move(answers)));
    return batch;
}

ReadAnswers MainWindow::batch_answers(int batch, ReadAnswers answers) {
    // A run waiting for the videos counts each one read, and starts once
    // they are (reads_progressed): after the window has taken the answer,
    // and not from inside it, as the run's start can ask questions.
    const auto progressed = [this] {
        if (waits_->waiting_for_reads()) {
            QTimer::singleShot(0, this, [this] { reads_progressed(); });
        }
    };
    answers.probed = [this, batch, progressed, then = std::move(answers.probed)](const Probed& probed) {
        if (const auto found = read_batches_.find(batch); found != read_batches_.end()) {
            found->second.unread.erase(probed.path);
        }
        if (then) {
            then(probed);
        }
        progressed();
    };
    answers.lane_probed = [this, batch, progressed, then = std::move(answers.lane_probed)] {
        if (const auto found = read_batches_.find(batch); found != read_batches_.end()) {
            found->second.lane_taken = true;
            found->second.unread.clear();  // cancelled ones too
        }
        if (then) {
            then();
        }
        progressed();
    };
    answers.finished = [this, batch, then = std::move(answers.finished)] {
        read_batches_.erase(batch);
        if (then) {
            then();
        }
    };
    return answers;
}

bool MainWindow::reading_videos() const {
    return std::any_of(read_batches_.begin(), read_batches_.end(),
                       [](const auto& item) { return !item.second.lane_taken; });
}

bool MainWindow::reading_videos(std::optional<int> batch) const {
    const auto found = batch ? read_batches_.find(*batch) : read_batches_.end();
    return found != read_batches_.end() && !found->second.lane_taken;
}

void MainWindow::cancel_read(std::optional<int> batch) {
    if (const auto found = batch ? read_batches_.find(*batch) : read_batches_.end(); found != read_batches_.end()) {
        found->second.reads->cancel();
    }
}

void MainWindow::stop_background_reads() {
    for (auto& [number, batch] : read_batches_) {
        batch.reads->cancel();
    }
    tasks_.cancel_all();  // the saved scores' lookups
    bars_ahead_.cancel();
}

void MainWindow::start_media_probe(const std::vector<std::filesystem::path>& paths) {
    // Cancels nothing, on purpose: a probe answers a question about one file,
    // and the answer stays true whatever the user does next.
    if (paths.empty()) {
        return;
    }
    QStringList texts;
    for (const std::filesystem::path& path : paths) {
        texts.append(text_of(path));
    }
    start_read(texts, StreamScan::every_codec,
               {.probed = [this](const Probed& probed) { on_probed(probed); },
                .lane_probed = [this] { on_lane_probed(); },
                .rate_estimated = [this](const RateEstimated& estimated) { on_rate_estimated(estimated); }});
    show_reading(ntr("Reading {count} video...", "Reading {count} videos...", static_cast<long long>(paths.size())));
}

void MainWindow::on_probed(const Probed& probed) {
    const std::optional<int> row = row_index_of_path(path_of(probed.path));
    if (!row) {
        return;  // removed while the probe was in flight
    }
    // What the row's saved scores are filed under can depend on what reading
    // the video finds (its film grain), and the lookup started with the probe:
    // an answer to the request without it is dropped (a later one is refused
    // by its token), and the lookup made again when the lane ends, once for
    // all its videos.
    const RowData& row_data = *rows_[static_cast<std::size_t>(*row)];
    const auto token = [&] {
        return lookup_token(rows_.reference()->path, row_data.identity_path(), analysis_request_of(row_data));
    };
    const std::optional<std::string> asked = rows_.reference() ? std::optional(token()) : std::nullopt;
    std::optional<VideoInfo> info = probed.info;
    // Added again while the film grain twin made from it stayed: the twin's
    // choice is held, so the video takes the other, as a twin's video always
    // does. Settings' default could give both rows the same, locked.
    const auto twin = std::find_if(rows_.begin(), rows_.end(), [&row_data](const auto& other) {
        return other->film_grain_twin_of && other->video_info && same_path(*other->film_grain_twin_of, row_data.path);
    });
    const std::optional<bool> twin_other =
        twin != rows_.end() ? std::optional(effective_film_grain(*(*twin)->video_info).scoring != GrainScoring::with)
                            : std::nullopt;
    const std::optional<bool> with =
        film_grain_choice_on_read(row_data.film_grain_from_list, twin_other, settings_.film_grain_default);
    if (info && with && film_grain_choosable(*info)) {
        info->with_film_grain = *with;  // until the video is chosen for
    }
    set_row_info(*row, info, info ? QString() : probed.error);
    // Video Compare lists a test video only once it has been read, and is
    // brought up to date as it is opened: opened while videos were still
    // being read, it missed the rest. Only while it is open, as each update
    // rebuilds its whole list.
    if (tabs_->currentIndex() == tab_frame_compare) {
        result_tabs_->sync_frame_compare();
    }
    if (asked && token() != *asked) {
        invalidate_completed_results({*row});
        probed_lookups_.push_back(row_data.path);
    }
}

void MainWindow::on_lane_probed() {
    if (!probed_lookups_.empty()) {
        start_cache_lookup(std::exchange(probed_lookups_, {}));
    }
    if (reading_videos()) {
        return;  // another read is still reading videos
    }
    add_listed_variants();
    detect_bars_ahead();
    if (!run_active_) {
        show_ready();
    }
    on_table_selection_changed();
    // Not from inside this slot: a dialog's own event loop could end up back here.
    QTimer::singleShot(0, this, [this] { ask_new_frame_rates(); });
}

void MainWindow::detect_bars_ahead() {
    // The videos a run would detect black bars in: each test video whose
    // Black bars are Auto, and the reference where any video's (or the
    // Options' default) detect them. Black bars Off or set by hand detect
    // nothing.
    if (ffmpeg_->tools().ffmpeg.path.empty()) {
        return;  // no FFmpeg found: a run cannot start either
    }
    std::vector<VideoInfo> wanted;
    bool reference_wanted = detects_black_bars(default_options_.crop_mode);
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        reference_wanted = reference_wanted || detects_black_bars(row_data->options.crop_mode);
        if (row_data->video_info && !row_data->options.resample_test &&
            row_data->options.crop_mode == CropMode::automatic) {
            wanted.push_back(*row_data->video_info);
        }
    }
    if (reference_wanted && rows_.reference()) {
        wanted.insert(wanted.begin(), *rows_.reference());
    }
    bars_ahead_.detect(ffmpeg_->tools().ffmpeg.path, wanted, default_options_.scale_algorithm);
}

void MainWindow::on_rate_estimated(const RateEstimated& estimated) {
    const RowsModel::RateTaken taken = rows_.take_rate(estimated.estimate);
    if (taken.reference) {
        show_source_label();
    }
    if (run_ != nullptr) {
        run_->rate_sampled(estimated.estimate);  // the run's results, as they are saved
    }
    for (const std::size_t index : taken.rows) {
        if (!rows_[index]->options.resample_test) {  // a resolution test's Bitrate says N/A
            set_row_bitrate(static_cast<int>(index), *rows_[index]->video_info);
        }
    }
}

void MainWindow::set_row_bitrate(int row, const VideoInfo& info) {
    distorted_table_->item(row, col_bitrate)->setText(bitrate_string(info));
    distorted_table_->item(row, col_bitrate)->setToolTip(bitrate_note(info));
}

void MainWindow::ask_new_frame_rates() {
    // Once for each video, as it is added. In a loop, as a video may come in
    // while another's question is open. Cancel leaves the rest for Calculate
    // metrics (settle_frame_rates) to ask about.
    if (asking_frame_rates_ || run_active_ || closing_) {
        return;
    }
    while (true) {
        const bool reference =
            rows_.reference() && rows_.reference()->frame_rate_unknown() && !reference_frame_rate_asked_;
        reference_frame_rate_asked_ = reference_frame_rate_asked_ || reference;
        std::vector<std::filesystem::path> videos;
        for (const std::shared_ptr<RowData>& row_data : rows_) {
            if (!row_data->options.resample_test && row_data->video_info &&
                row_data->video_info->frame_rate_unknown() && !row_data->frame_rate_asked) {
                row_data->frame_rate_asked = true;
                videos.push_back(row_data->path);
            }
        }
        if (!reference && videos.empty()) {
            refresh_length_note();  // with the rates just entered
            return;
        }
        ask_frame_rates(reference, videos);
    }
}

void MainWindow::refresh_length_note(bool whole) {
    // Told as the videos are added, not only when Calculate metrics refuses
    // them (pair_problem), on Calculate metrics' line rather than in a
    // window: it is found again from the rows as they are, so it goes once
    // they match, whichever was changed first (the reference, or the videos).
    // Calculate metrics' refusal of every ticked video (refused_note_) goes
    // as they change: it was of the videos as they were.
    //
    // It names the video and says by how much, longer or shorter, and each
    // such video is marked in its Media info cell (mark_row_length): it said
    // only "1 test video does not last as long as the reference", which did
    // not say which of several, nor how far apart (a frame, or ten seconds),
    // and said "not as long" of a longer one too.
    //
    // A video whose length alone differs is lined up by content first
    // (start_alignment_checks): its line says how far that is, then what
    // was found, in place of its length.
    if (whole) {
        refused_note_.clear();  // a progress tick keeps Calculate metrics' refusal, which answers a click
        refused_note_tip_.clear();
        start_alignment_checks();
    }
    const QString length = rows_.reference() ? length_string(*rows_.reference()) : QString();
    QStringList lines;
    std::optional<std::pair<QString, double>> only;  // the one video, while there is one
    QString only_aligned;                               // the one video's alignment line, while it has one
    bool any_length = false;  // a video whose length differs and is not lined up by content
    // Of the videos lined up by content: how many are being checked (and the least done), went well, or not.
    int checking = 0;
    int checked_percent = 100;
    int good = 0;
    int warned = 0;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        if (whole) {
            mark_row_length(row);
        }
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (const AlignmentNote aligned = alignment_note(row_data); !aligned.text.isEmpty()) {
            lines.append(aligned.text);
            only_aligned = lines.size() == 1 ? aligned.text : QString();
            only.reset();
            checking += aligned.kind == AlignmentNote::Kind::checking ? 1 : 0;
            good += aligned.kind == AlignmentNote::Kind::good ? 1 : 0;
            warned += aligned.kind == AlignmentNote::Kind::warning ? 1 : 0;
            if (aligned.kind == AlignmentNote::Kind::checking) {
                checked_percent = std::min(checked_percent, row_data.alignment->percent);
            }
            continue;
        }
        const std::optional<double> apart = length_mismatch(row_data);
        if (!apart) {
            continue;
        }
        any_length = true;
        const QString name = name_of(row_data.path);
        const std::vector<app::NamedValue> values = {{"name", name},
                                                     {"video_length", length_string(*row_data.video_info)},
                                                     {"difference", length_difference_string(std::abs(*apart))}};
        lines.append(*apart < 0 ? app::tr("{name}: {video_length}, {difference} shorter", values)
                                : app::tr("{name}: {video_length}, {difference} longer", values));
        only = lines.size() == 1 ? std::optional(std::pair(name, *apart)) : std::nullopt;
        only_aligned.clear();
    }
    // What went well is said plainly, the rest as a warning.
    length_note_plain_ = !any_length && warned == 0 && checking == 0 && good > 0;
    if (lines.isEmpty()) {
        length_note_.clear();
        length_note_tip_.clear();
    } else if (!only_aligned.isEmpty()) {
        length_note_ = only_aligned;
        length_note_tip_ = only_aligned;
    } else if (!any_length && warned == 0) {
        // Several videos lined up by content, or being: how far the checks are, or that all lined up.
        length_note_ = checking > 0
                           ? ntr("Checking how {count} test video lines up with the reference ({percent}%).",
                                 "Checking how {count} test videos line up with the reference ({percent}%).",
                                 checking, {{"percent", checked_percent}})
                           : ntr("{count} test video lines up with the reference: its common length is scored.",
                                 "{count} test videos line up with the reference: each one's common length is "
                                 "scored.",
                                 good);
        length_note_tip_ = lines.join("\n");
    } else {
        if (only) {
            const QString difference = length_difference_string(std::abs(only->second));
            const std::vector<app::NamedValue> values = {
                {"name", only->first}, {"difference", difference}, {"length", length}};
            length_note_ = only->second < 0
                               ? app::tr("{name} is {difference} shorter than the reference ({length}).", values)
                               : app::tr("{name} is {difference} longer than the reference ({length}).", values);
        } else {
            length_note_ = app::tr("Test videos are not the reference's length ({length}): each is marked in Media "
                                   "info.",
                                   {{"length", length}});
        }
        // How to compare a video of another length, while one is not lined up by content.
        length_note_tip_ = lines.join("\n");
        if (any_length) {
            length_note_tip_ += app::tr("\n\nCalculating metrics needs a range within both videos (Range, under Video "
                                        "preparation). Video Compare shows the part they share.");
        }
    }
    show_footer_note();
}

std::optional<double> MainWindow::length_mismatch(const RowData& row_data) const {
    // Rows with scores were compared already; a row with a range end
    // compares only that part; a stand-in row (a resolution test, a "Test
    // both directions" companion) is its video's again.
    if (!rows_.reference() || rows_.reference()->frame_rate_unknown() || rows_.reference()->duration <= 0 || row_data.media_path ||
        !row_data.video_info || row_data.video_info->frame_rate_unknown() || row_data.completed_run ||
        row_data.options.range_end > 0 || row_data.options.has_lead() || row_data.options.source_lead_near > 0 ||
        row_data.options.test_lead_near > 0) {
        // (A lead given: the frames both have after it are scored, lead_common_range; one typed as a time is
        // lined up around it, alignment_note.)
        return std::nullopt;
    }
    const VideoInfo& info = *row_data.video_info;
    if (info.duration <= 0 || durations_match(*rows_.reference(), info)) {
        return std::nullopt;
    }
    return info.length_seconds() - rows_.reference()->length_seconds();  // as durations_match compares them
}

void MainWindow::mark_row_length(int row) {
    QTableWidgetItem* item = distorted_table_->item(row, col_info);
    const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
    if (item == nullptr || !row_data.video_info) {
        return;  // not read yet, or could not be: its cell says so (set_row_info)
    }
    QStringList tip;
    if (const QString grain = film_grain_note(*row_data.video_info); !grain.isEmpty()) {
        tip.append(grain);
    }
    // Lined up by content (main_window_alignment.cpp): said first, and marked on the cell's text.
    const QString aligned = alignment_line(row_data);
    const QString mark = alignment_mark(row_data);
    const QString length = length_string(*row_data.video_info);
    const QString text = media_info_string(*row_data.video_info) +
                         (length.isEmpty() ? QString() : "  (" + length + ")") +
                         (mark.isEmpty() ? QString() : QString::fromUtf8("  \xC2\xB7  ") + mark);
    InfoLook look;
    if (!row_data.options.resample_test && item->text() != text) {  // a resolution test's cell says its sizes
        look.text = text;
        fit_columns({col_info});
    }
    const std::optional<double> apart = aligned.isEmpty() ? length_mismatch(row_data) : std::nullopt;
    const bool lined_up = row_data.alignment && row_data.alignment->found && row_data.alignment->found->common;
    if (!aligned.isEmpty()) {
        tip.prepend(aligned);
    }
    if (apart) {
        const std::vector<app::NamedValue> values = {{"video_length", length_string(*row_data.video_info)},
                                                     {"difference", length_difference_string(std::abs(*apart))},
                                                     {"length", length_string(*rows_.reference())}};
        tip.prepend(*apart < 0
                        ? app::tr("Lasts {video_length}: {difference} shorter than the reference ({length}).", values)
                        : app::tr("Lasts {video_length}: {difference} longer than the reference ({length}).", values));
    }
    look.tooltip = tip.join("\n\n");
    look.warns = apart || (!aligned.isEmpty() && !lined_up);
    apply(*item, look);
}

void MainWindow::show_footer_note() {
    // The length note on Calculate metrics' line, as a warning (run_notice_);
    // beside Start over, an armed button's line in the error colour, else the
    // removed resolution tests, muted.
    if (run_notice_ != nullptr) {
        // Calculate metrics' refusal first: it answers the click.
        const bool refused = !refused_note_.isEmpty();
        run_notice_->set_text(refused ? refused_note_ : length_note_, refused ? refused_note_tip_ : length_note_tip_,
                              refused || !length_note_plain_);
    }
    if (footer_note_ == nullptr) {
        return;  // the footer is not built yet
    }
    if (click_twice_->armed() != nullptr) {
        ClickTwice::style_as_armed(footer_note_, true);
        footer_note_->setText(click_twice_->line());
        footer_note_->setToolTip(QString());
        return;
    }
    ClickTwice::style_as_armed(footer_note_, false);  // its role's: muted (hint)
    footer_note_->setText(removed_note_);
    footer_note_->setToolTip(removed_note_tip_);
}

bool MainWindow::settle_frame_rates(const std::vector<int>& checked) {
    std::vector<std::filesystem::path> videos;
    for (const int row : checked) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        // A resolution test's video is the reference.
        if (!row_data.options.resample_test && row_data.video_info && row_data.video_info->frame_rate_unknown()) {
            videos.push_back(row_data.path);
        }
    }
    return ask_frame_rates(rows_.reference()->frame_rate_unknown(), videos);
}

bool MainWindow::ask_frame_rates(bool reference, const std::vector<std::filesystem::path>& videos) {
    // Each answer is waited for in the dialog's own event loop, where a video
    // still being read can come in: everything is found again after it, by path.
    const QScopedValueRollback asking(asking_frame_rates_, true);
    if (reference) {
        const std::filesystem::path path = rows_.reference()->path;
        const std::optional<FrameRateAnswer> answer = dialogs_.ask_frame_rate(
            app::tr("{name} (the reference)", {{"name", name_of(path)}}), 0, 0);
        if (!answer) {
            return false;
        }
        enter_reference_frame_rate(path, answer->fps);
    }
    for (std::size_t video = 0; video < videos.size(); ++video) {
        const double reference_fps =
            rows_.reference() && !rows_.reference()->frame_rate_unknown() ? rows_.reference()->fps : 0;
        const std::optional<FrameRateAnswer> answer = dialogs_.ask_frame_rate(
            name_of(videos[video]), reference_fps, static_cast<int>(videos.size() - video - 1));
        if (!answer) {
            return false;
        }
        const std::size_t end = answer->for_the_others ? videos.size() : video + 1;
        for (std::size_t each = video; each < end; ++each) {
            enter_frame_rate(videos[each], answer->fps);
        }
        video = end - 1;
    }
    return true;
}

void MainWindow::enter_frame_rate(const std::filesystem::path& path, double fps) {
    // The rate is the file's: it goes to every row that decodes it (the
    // video's own, its "Test both directions" companions and film grain twin).
    const std::optional<int> asked = row_index_of_path(path);
    if (!asked) {
        return;  // removed while it was asked about
    }
    const std::filesystem::path file = rows_[static_cast<std::size_t>(*asked)]->identity_path();
    std::vector<std::filesystem::path> timed;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (row_data.options.resample_test || !same_path(row_data.identity_path(), file) || !row_data.video_info ||
            !row_data.video_info->frame_rate_unknown()) {
            continue;
        }
        VideoInfo info = *row_data.video_info;
        info.set_frame_rate(fps);
        set_row_info(row, info, QString());
        if (row_data.analysis_status == RowState::failed) {  // refused for having no rate
            row_data.analysis_status.reset();
            row_data.status_detail.clear();
            refresh_row_state(row);
        }
        set_row_metrics(row);
        timed.push_back(row_data.path);
    }
    result_tabs_->sync_frame_compare();  // Video Compare's copy of its details
    // A raw test stream's saved scores are known by the rate it was given:
    // looked up now (before a run, which waits for them).
    start_cache_lookup(timed);
}

void MainWindow::enter_reference_frame_rate(const std::filesystem::path& path, double fps) {
    if (!rows_.reference() || !same_path(rows_.reference()->path, path) || !rows_.reference()->frame_rate_unknown()) {
        return;  // another reference was chosen while it was asked about
    }
    rows_.set_reference_frame_rate(fps);
    for (std::size_t row = 0; row < rows_.size(); ++row) {
        RowData& row_data = *rows_[row];
        if (row_data.options.resample_test && row_data.video_info) {  // its copy of the reference
            row_data.video_info = *rows_.reference();
            set_resample_row_info(static_cast<int>(row), *row_data.options.resample_test);
        }
    }
    show_source_label();
    result_tabs_->sync_frame_compare();  // Video Compare's copy of its details
}

void MainWindow::apply_row_order(const std::vector<int>& order) {
    // The table's cells and the rows move together, and the same videos stay
    // selected. Every other piece of state finds its row by identity or by
    // path, never by position.
    QTableWidget* table = distorted_table_;
    std::set<const RowData*> selected;
    for (const QModelIndex& index : table->selectionModel()->selectedRows()) {
        selected.insert(rows_[static_cast<std::size_t>(index.row())].get());
    }
    const QModelIndex current = table->currentIndex();
    const RowData* current_row = current.isValid() ? rows_[static_cast<std::size_t>(current.row())].get() : nullptr;
    if (!rows_.reorder(order)) {
        return;  // not a new order of every row
    }
    const int columns = table->columnCount();
    table->blockSignals(true);
    table->selectionModel()->blockSignals(true);
    syncing_table_ = true;
    std::vector<std::vector<QTableWidgetItem*>> cells(order.size());
    for (int row = 0; row < static_cast<int>(order.size()); ++row) {
        for (int column = 0; column < columns; ++column) {
            cells[static_cast<std::size_t>(row)].push_back(table->takeItem(row, column));
        }
    }
    for (int position = 0; position < static_cast<int>(order.size()); ++position) {
        const int old = order[static_cast<std::size_t>(position)];
        for (int column = 0; column < columns; ++column) {
            if (QTableWidgetItem* item = cells[static_cast<std::size_t>(old)][static_cast<std::size_t>(column)]) {
                table->setItem(position, column, item);
            }
        }
    }
    table->clearSelection();
    QItemSelection selection;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        if (selected.contains(rows_[static_cast<std::size_t>(row)].get())) {
            selection.select(table->model()->index(row, 0), table->model()->index(row, columns - 1));
        }
    }
    table->selectionModel()->select(selection, QItemSelectionModel::Select);
    if (current_row != nullptr) {
        const auto found = std::find_if(rows_.begin(), rows_.end(),
                                        [current_row](const auto& row) { return row.get() == current_row; });
        table->selectionModel()->setCurrentIndex(
            table->model()->index(static_cast<int>(found - rows_.begin()), current.column()),
            QItemSelectionModel::NoUpdate);
    }
    syncing_table_ = false;
    table->selectionModel()->blockSignals(false);
    table->blockSignals(false);
    table->viewport()->update();
    on_table_selection_changed();
    result_tabs_->sync_frame_compare();  // Video Compare and Metric Graphs list the videos in the table's order
}

void MainWindow::on_rows_dragged(const QList<int>& rows, int target) {
    // Rows dragged within the table go, in their order, before `target`.
    if (run_active_ || rows.isEmpty()) {
        return;
    }
    const std::set<int> moved(rows.begin(), rows.end());
    std::vector<int> rest;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        if (!moved.contains(row)) {
            rest.push_back(row);
        }
    }
    const int at =
        target - static_cast<int>(std::count_if(rows.begin(), rows.end(), [target](int row) { return row < target; }));
    std::vector<int> order(rest.begin(), rest.begin() + at);
    append(order, moved);
    order.insert(order.end(), rest.begin() + at, rest.end());
    std::vector<int> identity(order.size());
    std::iota(identity.begin(), identity.end(), 0);
    if (order != identity) {
        clear_sort_indicator();
    }
    apply_row_order(order);
}

void MainWindow::on_header_clicked(int column) {
    // Sorts the rows by the column whose heading was clicked; the same
    // heading again reverses it. A row without a value goes last whichever
    // way.
    if (run_active_ || rows_.empty()) {
        return;
    }
    const Qt::SortOrder order = column == sort_column_ && sort_order_ == Qt::AscendingOrder ? Qt::DescendingOrder
                                                                                              : Qt::AscendingOrder;
    std::vector<std::optional<SortKey>> keys;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        const RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        const std::optional<VideoInfo>& info = row_data.video_info;
        std::optional<SortKey> key;
        if (column == col_path) {
            key = natural_parts(name_of(row_data.path));
        } else if (column == col_info) {
            if (info) {
                key = std::tuple{static_cast<long long>(info->width) * info->height, info->fps, info->duration};
            }
        } else if (column == col_bitrate) {
            if (info && info->bit_rate != 0) {
                key = info->bit_rate;
            }
        } else if (column == col_check) {
            const QTableWidgetItem* item = distorted_table_->item(row, col_check);
            key = item != nullptr && item->checkState() == Qt::Checked ? 0 : 1;
        } else if (column == col_scaling) {
            const QTableWidgetItem* item = distorted_table_->item(row, col_scaling);
            if (item != nullptr && !item->text().isEmpty()) {
                key = item->text().toCaseFolded();
            }
        } else if (metric_column_of(column) != nullptr && row_data.completed_run) {
            // NaN would scramble the sort.
            if (const std::optional<double> score = score_of(*row_data.completed_run, column);
                score && !std::isnan(*score)) {
                key = *score;
            }
        }
        keys.push_back(std::move(key));
    }
    std::vector<int> present;
    std::vector<int> missing;
    for (int row = 0; row < static_cast<int>(keys.size()); ++row) {
        (keys[static_cast<std::size_t>(row)] ? present : missing).push_back(row);
    }
    if (present.empty()) {
        return;  // nothing in that column to sort by
    }
    std::stable_sort(present.begin(), present.end(), [&keys, order](int a, int b) {
        const SortKey& x = *keys[static_cast<std::size_t>(a)];
        const SortKey& y = *keys[static_cast<std::size_t>(b)];
        return order == Qt::DescendingOrder ? sort_less(y, x) : sort_less(x, y);
    });
    sort_column_ = column;
    sort_order_ = order;
    QHeaderView* header = distorted_table_->horizontalHeader();
    header->setSortIndicator(column, order);
    header->setSortIndicatorShown(true);
    append(present, missing);
    apply_row_order(present);
}

void MainWindow::clear_sort_indicator() {
    if (!sort_column_) {
        return;
    }
    sort_column_.reset();
    distorted_table_->horizontalHeader()->setSortIndicatorShown(false);
}

std::optional<int> MainWindow::row_index_of_path(const std::filesystem::path& path) const {
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        if (same_path(rows_[static_cast<std::size_t>(row)]->path, path)) {
            return row;
        }
    }
    return std::nullopt;
}

void MainWindow::repaint_row_marks() {
    if (distorted_table_ == nullptr) {
        return;  // before the table is built
    }
    distorted_table_->viewport()->update();
    if (auto* frozen = distorted_table_->findChild<QAbstractItemView*>(QStringLiteral("frozenColumns"))) {
        frozen->viewport()->update();
    }
}

void MainWindow::on_remove_distorted() {
    std::set<int, std::greater<>> rows;
    for (const QModelIndex& index : distorted_table_->selectionModel()->selectedIndexes()) {
        rows.insert(index.row());
    }
    remove_distorted_rows(std::move(rows));
}

void MainWindow::remove_distorted_rows(std::set<int, std::greater<>> rows) {
    // A video's CVVDP display rows (add_cvvdp_display_rows) go with it: they
    // only score its CVVDP on other displays, and Export results lists them
    // under it. Its film grain twin, a comparison of its own, stays.
    waits_->drop();
    const std::set<int, std::greater<>> selected = rows;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        const std::optional<std::filesystem::path>& parent = rows_[static_cast<std::size_t>(row)]->cvvdp_display_of;
        if (parent && std::any_of(selected.begin(), selected.end(), [&](int removed) {
                return same_path(rows_[static_cast<std::size_t>(removed)]->path, *parent);
            })) {
            rows.insert(row);
        }
    }
    // Their lines leave the graph too: once its row is gone, nothing else
    // could remove a line.
    std::vector<std::string> lines;
    for (const int row : rows) {
        if (const std::shared_ptr<CompletedRun>& run = rows_[static_cast<std::size_t>(row)]->completed_run) {
            lines.push_back(run->graph_identity);
        }
    }
    graph_panel_->remove_by_identities(lines);
    for (const int row : rows) {
        distorted_table_->removeRow(row);
        rows_.remove(static_cast<std::size_t>(row));
    }
    on_table_selection_changed();
    result_tabs_->sync_frame_compare();
    refresh_length_note();
    bitrate_viewer_follows_videos();
}

void MainWindow::bitrate_viewer_follows_videos(bool everything) {
    std::vector<std::filesystem::path> listed;
    if (rows_.reference()) {
        listed.push_back(rows_.reference()->path);
    }
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        listed.push_back(row_data->path);
        if (row_data->completed_run) {  // its scores' pair, against an earlier reference too
            listed.push_back(row_data->completed_run->result.source);
            listed.push_back(row_data->completed_run->result.distorted);
        }
    }
    bitrate_panel_->follow_videos(listed, everything);
}

void MainWindow::on_remove_all_distorted() {
    if (rows_.empty()) {
        return;
    }
    // One click: the saved scores are kept, so each video added again shows
    // its scores at once.
    remove_all_rows();
}

void MainWindow::on_start_over() {
    if (rows_.empty() && !rows_.reference() && !source_reading_) {
        return;
    }
    const QString line =
        rows_.empty() ? app::tr("Click Start over again to clear the reference.")
                      : ntr("Click Start over again to clear the reference and remove {count} video. Saved results "
                            "are kept.",
                            "Click Start over again to clear the reference and remove all {count} videos. Saved "
                            "results are kept.",
                            static_cast<long long>(rows_.size()));
    if (!click_twice_->click(start_over_button_, line)) {
        return;
    }
    remove_all_rows();
    clear_reference();
    bitrate_viewer_follows_videos(true);  // files added there by hand too: the window as it starts
}

void MainWindow::remove_all_rows() {
    waits_->drop();
    std::vector<std::string> lines;
    for (const std::shared_ptr<RowData>& row_data : rows_) {
        if (row_data->completed_run) {
            lines.push_back(row_data->completed_run->graph_identity);
        }
    }
    graph_panel_->remove_by_identities(lines);
    distorted_table_->setRowCount(0);
    rows_.clear();
    opening_list_.reset();  // a comparison being opened goes with its rows
    on_table_selection_changed();
    result_tabs_->sync_frame_compare();
    refresh_length_note();
    bitrate_viewer_follows_videos();
}

void MainWindow::on_highlight_toggled(bool on) {
    settings_.highlight_best_worst = on;
    settings_changed();
    apply_best_worst();
}

void MainWindow::schedule_best_worst() { best_worst_timer_->start(); }

void MainWindow::apply_best_worst() {
    // Run once whatever lands in the table has landed (schedule_best_worst):
    // the test videos card's save button greyed or not for it too.
    videos_save_->refresh();
    // Colours each metric's best score green and its worst red, among the
    // test videos' (MetricDefinition::best_and_worst), while Highlight
    // best/worst results is ticked: only where two or more videos have a
    // score to compare. A score from the other implementation than its row
    // asks for, marked "(CPU)" or "(GPU)", is on another scale and is not
    // compared (set_row_metrics gives it no score_role). Unticked, no cell
    // has a colour.
    const bool on = highlight_check_->isChecked();
    const QColor none(0, 0, 0, 0);
    // setData emits itemChanged, as a click's edit does.
    const bool syncing = std::exchange(syncing_table_, true);
    for (const MetricColumn& column : metric_columns()) {
        std::vector<QTableWidgetItem*> items;
        std::vector<std::optional<double>> scores;
        for (int row = 0; row < distorted_table_->rowCount(); ++row) {
            if (QTableWidgetItem* item = distorted_table_->item(row, column.column)) {
                const QVariant score = item->data(score_role);
                items.push_back(item);
                scores.push_back(score.isValid() ? std::optional(score.toDouble()) : std::nullopt);
            }
        }
        const std::vector<ScoreMark> marks = on ? metric_definition(column.key).best_and_worst(scores)
                                                : std::vector<ScoreMark>(items.size(), ScoreMark::none);
        for (std::size_t index = 0; index < items.size(); ++index) {
            items[index]->setData(Qt::BackgroundRole, marks[index] == ScoreMark::best    ? theme::color("best")
                                                      : marks[index] == ScoreMark::worst ? theme::color("worst")
                                                                                         : none);
        }
    }
    syncing_table_ = syncing;
}

}  // namespace vml::app
