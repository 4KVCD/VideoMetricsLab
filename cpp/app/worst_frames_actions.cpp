// Worst Frames tab selection actions, sorting, legend popup, and CSV/JSON/PNG exports.
#include "worst_frames_tab.h"

#include <QComboBox>
#include <QEvent>
#include <QHeaderView>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QToolButton>

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chart.h"
#include "export_image.h"
#include "graph_legend.h"
#include "i18n.h"
#include "popup_panel.h"
#include "theme.h"
#include "widgets.h"
#include "window_helpers.h"
#include "vml/python_json.h"

namespace vml::app {

// -------------------------------------------------------------------- Actions

std::optional<int> WorstFramesTab::worst_frame_of_row(int row) const {
    const QTableWidgetItem* item = worst_table_->item(row, 0);
    return item != nullptr ? std::optional(item->data(Qt::UserRole).toInt()) : std::nullopt;
}

const WorstFrame* WorstFramesTab::selected_worst() const {
    const QList<QTableWidgetItem*> selected = worst_table_->selectedItems();
    const std::optional<int> frame =
        selected.isEmpty() ? std::nullopt : worst_frame_of_row(selected.front()->row());
    const auto found = frame ? std::ranges::find(worst_, *frame, &WorstFrame::frame) : worst_.end();
    return found == worst_.end() ? nullptr : &*found;
}

const WeakSegment* WorstFramesTab::selected_segment() const {
    const QList<QTableWidgetItem*> selected = segments_table_->selectedItems();
    const std::optional<std::size_t> index =
        selected.isEmpty() ? std::nullopt : segment_of_row(selected.front()->row());
    return index ? &segments_[*index] : nullptr;
}

void WorstFramesTab::open_legend() {
    if (metric_ == nullptr) {
        return;
    }
    const WeakFramesVideo* video = chosen_video();
    const std::optional<ScoreSamples> samples =
        video != nullptr ? score_samples(video->result->metric_results, metric_->key) : std::nullopt;
    refresh_mark_colors();  // ensure colors are populated before first chart render
    auto* legend = new GraphLegend({.metric = qt_text(metric_->label),
                                    .lower_is_better = metric_->direction == MetricDirection::lower_is_better,
                                    .per_second = samples && samples->per_second,
                                    .line = line_look(),
                                    .dot = mark_colors_[1],
                                    .selected_dot = mark_colors_[2]},
                                   this);
    legend->open_under(legend_button_);
}

void WorstFramesTab::changeEvent(QEvent* event) {
    QWidget::changeEvent(event);
    if (event->type() != QEvent::PaletteChange && event->type() != QEvent::StyleChange) {
        return;
    }
    if (legend_button_ != nullptr) {
        legend_button_->setIcon(info_icon(palette().color(QPalette::WindowText), devicePixelRatioF()));
    }
    // Update series line and dot colors for the new theme (series holds a span
    // into `mark_colors_`, so mutating in place + restyle() updates dots).
    if (mark_colors_.size() == 3) {
        refresh_mark_colors();
        chart_->set_series_look(0, line_look());
        chart_->restyle();
    }
}

void WorstFramesTab::refresh_mark_colors() {
    // Use chart text color for dots (visible against any series color) and
    // accent for the selected dot. Updated in place for the ChartSeries span.
    mark_colors_ = {QColor(), theme::chart_colours().text, theme::accent_shown()};
}

VideoLook WorstFramesTab::line_look() const {
    // Match Metric Graphs' line look, falling back to the theme's link color.
    const WeakFramesVideo* video = chosen_video();
    if (video != nullptr && video->look.color.isValid()) {
        return video->look;
    }
    return {.color = palette().color(QPalette::Link), .dash = LineDash::solid};
}

void WorstFramesTab::mark_picked(std::optional<int> frame) {
    bool changed = false;
    for (const auto& [listed, point] : marked_points_) {
        const std::uint8_t mark = frame && listed == *frame ? 2 : 1;
        if (point < marks_.size() && marks_[point] != mark) {
            marks_[point] = mark;
            changed = true;
        }
    }
    if (changed) {
        chart_->restyle();  // redraw with updated in-place `marks_` span
    }
}

void WorstFramesTab::apply_count(int count) {
    if (count == count_) {
        return;
    }
    count_ = count;
    refresh_worst(rules());
    emit count_changed(count_);
}

std::optional<std::size_t> WorstFramesTab::segment_of_row(int row) const {
    const QTableWidgetItem* item = segments_table_->item(row, 0);
    if (item == nullptr) {
        return std::nullopt;
    }
    const auto index = static_cast<std::size_t>(item->data(Qt::UserRole).toInt());
    return index < segments_.size() ? std::optional(index) : std::nullopt;
}

void WorstFramesTab::sort_list(QTableWidget* table, std::optional<ListSort>& sort) {
    QHeaderView* header = table->horizontalHeader();
    // Resolve sorted column by heading text since metric/condition columns vary.
    int column = -1;
    for (int c = 0; sort && c < table->columnCount() && column < 0; ++c) {
        if (const QTableWidgetItem* heading = table->horizontalHeaderItem(c);
            heading != nullptr && heading->text() == sort->heading) {
            column = c;
        }
    }
    if (column < 0) {
        if (table->columnCount() > 0) {
            sort.reset();  // drop sort when column no longer exists
        }
        header->setSortIndicator(-1, Qt::AscendingOrder);  // clear arrow but keep reserved width
        return;
    }
    header->setSortIndicator(column, sort->order);  // SortedItem reads indicator order
    table->sortItems(column, sort->order);
}

void WorstFramesTab::keep_worst_frame(const std::string& identity, const std::string& metric, int frame,
                                      bool segment) {
    // Only sync if Video Compare is stepping through the list opened from this tab.
    if (kept_ && kept_->segment == segment && kept_->identity == identity && (segment || kept_->metric == metric)) {
        kept_->frame = frame;
        select_kept();
    }
}

void WorstFramesTab::select_kept() {
    const WeakFramesVideo* video = chosen_video();
    if (!kept_ || video == nullptr || video->identity != kept_->identity) {
        return;  // preserve `kept_` in case that video is re-selected later
    }
    if (!kept_->segment && (metric_ == nullptr || metric_->key != kept_->metric)) {
        return;  // preserve `kept_` for when that metric is shown again
    }
    QTableWidget* table = kept_->segment ? segments_table_ : worst_table_;
    int found = -1;
    for (int row = 0; row < table->rowCount() && found < 0; ++row) {
        if (kept_->segment) {
            // Match whichever segment currently contains `kept_->frame`.
            const std::optional<std::size_t> index = segment_of_row(row);
            if (index && segments_[*index].first_frame <= kept_->frame && kept_->frame <= segments_[*index].last_frame) {
                found = row;
            }
        } else if (worst_frame_of_row(row) == kept_->frame) {
            found = row;
        }
    }
    if (found < 0) {
        return;  // not in current view (e.g. range/count/rules changed)
    }
    const Kept kept = *kept_;
    table->selectRow(found);
    kept_ = kept;  // preserve exact `kept_->frame` rather than segment start frame
    table->scrollTo(table->model()->index(found, 0), QAbstractItemView::PositionAtCenter);
}

WorstFrameList WorstFramesTab::shown_list() const {
    WorstFrameList list;
    const WeakFramesVideo* video = chosen_video();
    if (video == nullptr || metric_ == nullptr) {
        return list;
    }
    list.identity = video->identity;
    list.key = std::string(metric_->key);
    list.metric = qt_text(metric_->label);
    list.count = static_cast<std::size_t>(count_);  // dip count if Video Compare switches metrics
    list.range = range_;
    for (int row = 0; row < worst_table_->rowCount(); ++row) {
        const std::optional<int> frame = worst_frame_of_row(row);
        const QTableWidgetItem* score = worst_table_->item(row, 2);  // active metric score column
        if (frame && score != nullptr) {
            list.stops.push_back({*frame, score->text()});
        }
    }
    return list;
}

void WorstFramesTab::open_selected() {
    // Open the selected worst frame or segment's worst frame in Video Compare
    // along with the active list for Previous/Next stepping.
    const WeakFramesVideo* video = chosen_video();
    if (video == nullptr) {
        return;
    }
    if (const WorstFrame* worst = selected_worst()) {
        emit open_requested(video->identity, worst->frame, shown_list());
    } else if (const WeakSegment* segment = selected_segment()) {
        const WorstFrameList list = segment_list(video->identity, *video->result, rules(), std::string(metric_->key));
        const auto index = static_cast<std::size_t>(segment - segments_.data());
        const int frame =
            index < list.stops.size() ? static_cast<int>(list.stops[index].frame) : segment->first_frame;
        emit open_requested(video->identity, frame, list);
    }
}

QString WorstFramesTab::worst_stem() const {
    return chosen_video()->label + "." + qt_text(worst_frames_file_suffix(std::string(metric_->key)));
}

std::string WorstFramesTab::worst_text(const std::string& format) const {
    // Serialize currently listed dips with all metric scores.
    const std::string key(metric_->key);
    if (format == "json") {
        std::vector<FrameInterval> ranges;
        if (range_) {
            ranges.push_back({range_->first, range_->second});
        }
        return python_json_dumps(worst_frames_json(chosen_video()->result->metric_results, key, worst_,
                                                   static_cast<std::size_t>(count_), ranges)) +
               "\n";
    }
    return worst_frames_csv(chosen_video()->result->metric_results, worst_);
}

QString WorstFramesTab::graph_name() const {
    return suggested_file_name(chosen_video()->label + "_" + qt_text(metric_->key), ".png");
}

QString WorstFramesTab::graph_title() const {
    QString title = app::tr("{label} vs time", {{"label", qt_text(metric_->label)}}) + QStringLiteral(" — ") +
                    chosen_video()->label;
    if (range_) {
        title += app::tr(" — frames {first} to {last}", {{"first", range_->first}, {"last", range_->second}});
    }
    return title;
}

std::function<QPixmap(const QString& title)> WorstFramesTab::graph_picture() const {
    const theme::ChartColours colours = exports_.export_colours();
    return [chart = chart_->render(colours), font = font(), colours](const QString& title) {
        return export_image(chart, title, ExportTable{}, font, colours);
    };
}

bool WorstFramesTab::graph_shown() const { return chosen_video() != nullptr && metric_ != nullptr; }

bool WorstFramesTab::worst_shown() const { return chosen_video() != nullptr && metric_ != nullptr && !worst_.empty(); }

bool WorstFramesTab::segments_shown() const { return chosen_video() != nullptr && editor_ != nullptr; }

void WorstFramesTab::save_segments_as(const std::string& format) {
    const auto* video = chosen_video();
    if (!video || !editor_) return;
    auto shown = rules();
    const auto suffix = video_segments_file(*video->result, shown, false, false).suffix;
    // Snapshot before opening the dialog, but serialize only after the user chooses a destination.
    auto render = [result = video->result, shown = std::move(shown), json = format == "json"] {
        auto file = video_segments_file(*result, shown, json, !json);
        return std::move(json ? file.json : file.csv);
    };
    exports_.save_data_as(dialogs_, app::tr("Export weak segments"), video->label + "." + qt_text(suffix),
                          format, render);
}

void WorstFramesTab::save_worst_as(const std::string& format) {
    if (worst_shown()) {
        exports_.save_data_as(dialogs_, app::tr("Export worst frames"), worst_stem(), format,
                              [text = worst_text(format)] { return text; });
    }
}

void WorstFramesTab::save_graph_as() {
    if (graph_shown()) {
        exports_.save_graph_as(dialogs_, app::tr("Export graph"), graph_name(), graph_title(), graph_picture());
    }
}


}  // namespace vml::app
