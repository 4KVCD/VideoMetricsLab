// The window's metrics: which columns are shown, Add/remove metrics' panel,
// and the ticks of the rows and the header. Their rules are RowMetrics'
// (row_metrics.h).
#include "main_window.h"

#include <QLabel>
#include <QPushButton>
#include <QTableWidgetItem>

#include <numeric>
#include <utility>

#include "metric_list.h"
#include "metric_order.h"
#include "run_status.h"
#include "options_panel.h"
#include "settings_panel.h"
#include "table_widgets.h"
#include "vml/metrics.h"

namespace vml::app {

// ------------------------------------------------------------- the metrics

void MainWindow::apply_metric_visibility() {
    long long shown = 0;
    for (const MetricColumn& item : metric_columns()) {
        const bool visible = metrics_.metric_shown(item.key);
        distorted_table_->setColumnHidden(item.column, !visible);
        shown += visible && !metric_definition(item.key).is_plane() ? 1 : 0;
    }
    metrics_count_label_->setText(shown_count_text(shown, listed_metric_count()));
    show_metric_route_rows();
}

// The Options panel's GPU/CPU rows of CAMBI, CIEDE2000 and MS-SSIM, for the metrics listed. The video table is
// built before the panel, so the first call comes before it exists; the constructor calls this again after.
void MainWindow::show_metric_route_rows() {
    if (options_panel_) {
        options_panel_->show_metric_route_rows([this](std::string_view key) { return metrics_.metric_shown(key); });
    }
}

void MainWindow::show_metrics_panel(const QPoint& top_left, std::optional<QPoint> top_right, QWidget* anchor) {
    if (run_active_) {
        return;
    }
    auto* panel = new MetricsPanel(this);
    panel->set_anchor(anchor);
    MetricList* list = panel->list();
    std::set<std::string> shown;
    for (const MetricColumn& item : metric_columns()) {
        if (!metric_definition(item.key).is_plane() && !hidden_metrics_.contains(item.key)) {
            shown.insert(item.key);
        }
    }
    list->set_ticked(shown);
    list->set_planes_shown(settings_.show_yuv_planes);
    connect(list, &MetricList::ticks_changed, this, [this, list] { on_metrics_shown_changed(list->ticked()); });
    connect(list, &MetricList::planes_toggled, this, [this](bool shown_planes) { on_yuv_planes_toggled(shown_planes); });
    QPushButton* default_order = panel->default_order_button();
    default_order->setEnabled(!settings_.metric_order.empty());
    // A column dragged while the panel is open
    connect(&metric_order_signal(), &MetricOrderSignal::changed, default_order,
            [this, default_order] { default_order->setEnabled(!settings_.metric_order.empty()); });
    connect(default_order, &QPushButton::clicked, this, [this, default_order] {
        apply_metric_order({});
        default_order->setEnabled(false);
    });
    panel->show_at(top_left, top_right);
}

void MainWindow::on_metrics_shown_changed(const std::set<std::string>& shown) {
    // Hides or shows the metrics' columns as the panel's ticks say, keeping
    // at least one shown, and saves the choice. The rows' own ticks stay as
    // they are: they say what a row calculates of what is shown.
    if (shown.empty() || run_active_) {
        return;
    }
    bool more_shown = false;
    std::set<std::string> hidden;
    settings_.hidden_metrics.clear();
    for (const MetricColumn& item : metric_columns()) {
        if (metric_definition(item.key).is_plane()) {
            continue;
        }
        if (shown.contains(item.key)) {
            more_shown = more_shown || hidden_metrics_.contains(item.key);
        } else {
            hidden.insert(item.key);
            settings_.hidden_metrics.emplace_back(item.key);
        }
    }
    hidden_metrics_ = std::move(hidden);
    settings_changed();
    apply_metric_visibility();
    status_->check_ticks_soon();  // a hidden metric is not calculated: the ticks a run takes changed
    refresh_shown_metrics(more_shown);
}

void MainWindow::on_yuv_planes_toggled(bool shown) {
    // Shows or hides the planes' columns, and saves the choice.
    settings_.show_yuv_planes = shown;
    settings_changed();
    apply_metric_visibility();
    refresh_shown_metrics(shown);
    status_->check_ticks_soon();  // the planes a run asks for changed with them
}

void MainWindow::refresh_shown_metrics(bool more_shown) {
    // Every row's cells after columns were shown or hidden: what a run asks
    // for has changed with them.
    std::vector<int> every_row;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        set_row_metrics(row);
        every_row.push_back(row);
    }
    if (more_shown) {
        // Scores saved for the metrics while they were hidden come back.
        reload_saved_scores(every_row);
    }
}

void MainWindow::apply_metric_selection(const std::vector<int>& rows, int column, bool checked, bool set_default) {
    // Turns one metric on or off for `rows`. `set_default` carries the choice
    // to rows added later: true for the header shortcut, a statement about
    // the whole table; false for a tick in one row's own cell.
    if (syncing_panel_ || run_active_) {
        return;
    }
    const std::string key = metric_column_of(column)->key;
    const bool ffmpeg = metric_definition(key).ffmpeg_binding.has_value();
    for (const int row : rows) {
        RowData& row_data = *rows_[static_cast<std::size_t>(row)];
        if (!ffmpeg) {
            if (checked) {
                row_data.extra_metric_keys.insert(key);
            } else {
                row_data.extra_metric_keys.erase(key);
            }
        } else {
            row_data.options.set_metric_enabled(key, checked);
        }
        row_data.analysis_status.reset();
        set_row_metrics(row);
    }
    if (set_default) {
        if (!ffmpeg) {
            if (checked) {
                default_extra_metric_keys_.insert(key);
            } else {
                default_extra_metric_keys_.erase(key);
            }
        } else {
            default_options_.set_metric_enabled(key, checked);
        }
        // Saved as the default too, the same setting as Settings > Default
        // metrics.
        *settings_.default_compute(key) = checked;
        settings_changed();
    }
    reload_saved_scores(rows);
    on_table_selection_changed();
}

void MainWindow::on_table_item_changed(QTableWidgetItem* item) {
    // A metric tick box in the table was clicked. It applies to every
    // selected row when the clicked row is one of them, so ticking PSNR
    // across a selection is one click; otherwise to the clicked row alone.
    if (syncing_table_) {
        return;
    }
    const int column = item->column();
    if (metric_column_of(column) == nullptr) {
        return;
    }
    const int row = item->row();
    if (row >= static_cast<int>(rows_.size())) {
        return;  // a row still being built: its boxes are filled in after
    }
    if (!(item->flags() & Qt::ItemIsUserCheckable)) {
        return;  // a cell showing a score or live progress, not a tick box
    }
    const bool checked = item->checkState() == Qt::Checked;
    if (checked == row_metric_enabled(*rows_[static_cast<std::size_t>(row)], column)) {
        // itemChanged also fires for text, colour and font edits: only a box
        // that now disagrees with the row it stands for is a click.
        return;
    }
    if (run_active_) {
        set_row_metrics(row);  // nothing may change mid-run
        return;
    }
    std::set<int> selected;
    for (const QModelIndex& index : distorted_table_->selectionModel()->selectedIndexes()) {
        selected.insert(index.row());
    }
    const std::vector<int> rows = selected.contains(row) ? std::vector<int>(selected.begin(), selected.end())
                                                         : std::vector<int>{row};
    apply_metric_selection(rows, column, checked, false);
}

void MainWindow::on_metric_column_toggled(int column, bool checked) {
    // The header's shortcuts apply to every row. Not during a run, which owns
    // them: the box the click flipped goes back.
    if (run_active_) {
        metric_header_->set_checked(column, !checked);
        return;
    }
    std::vector<int> rows(rows_.size());
    std::iota(rows.begin(), rows.end(), 0);
    apply_metric_selection(rows, column, checked, true);
}

}  // namespace vml::app
