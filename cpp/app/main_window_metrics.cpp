// Metric column visibility, the Add/remove metrics popup, and per-row/header
// metric toggles (delegating metric selection rules to RowMetrics).
#include "main_window.h"

#include <QLabel>
#include <QPushButton>

#include <algorithm>
#include <numeric>
#include <utility>

#include "callout.h"
#include "i18n.h"
#include "metric_list.h"
#include "metric_order.h"
#include "run_status.h"
#include "options_panel.h"
#include "settings_panel.h"
#include "window_helpers.h"
#include "vml/metrics.h"

namespace vml::app {

namespace {

// "A", "A and B" or "A, B and C".
QString joined_names(const QStringList& names) {
    if (names.size() < 2) {
        return names.join(QString());
    }
    return app::tr("{first} and {second}",
                   {{"first", names.sliced(0, names.size() - 1).join(QStringLiteral(", "))}, {"second", names.last()}});
}

// Names of the metrics `keys`, in registry order with the YUV ones gathered at the end: "MS-SSIM, CAMBI and
// YUV versions of PSNR and VMAF".
QString metric_names(const std::set<std::string>& keys) {
    QStringList names;
    QStringList yuv_names;
    for (const MetricDefinition& metric : metrics()) {
        if (!keys.contains(std::string(metric.key))) {
            continue;
        }
        const QString label = qt_text(metric.short_label);
        const qsizetype yuv_at = label.indexOf(QStringLiteral(" YUV"));
        if (yuv_at < 0) {
            names.append(label);
        } else if (const QString name = label.left(yuv_at); !yuv_names.contains(name)) {  // PSNR YUV has two forms.
            yuv_names.append(name);
        }
    }
    if (!yuv_names.isEmpty()) {
        names.append(app::tr("YUV versions of {metrics}", {{"metrics", joined_names(yuv_names)}}));
    }
    return joined_names(names);
}

}  // namespace

// ------------------------------------------------------------------ Metrics

void MainWindow::apply_metric_visibility() {
    long long shown = 0;
    for (const MetricColumn& item : metric_columns()) {
        const bool visible = metrics_.metric_shown(item.key);
        videos_->set_column_shown(item.column, visible);
        shown += visible && !metric_definition(item.key).is_plane() ? 1 : 0;
    }
    metrics_count_label_->setText(shown_count_text(shown, listed_metric_count()));
    show_metric_route_rows();
}

// Syncs the Options panel's GPU/CPU route rows (CAMBI, CIEDE2000, MS-SSIM) to
// visible metrics. Guarded because the table is built before options_panel_.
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
    const auto show_choices = [this, list] {
        std::set<std::string> shown;
        for (const MetricColumn& item : metric_columns()) {
            if (!metric_definition(item.key).is_plane() && !hidden_metrics_.contains(item.key)) {
                shown.insert(item.key);
            }
        }
        list->set_ticked(shown);
        list->set_planes_shown(settings_.show_yuv_planes);
    };
    show_choices();
    // Revert toggles if a deferred run starts while the popup is open.
    connect(list, &MetricList::ticks_changed, this, [this, list, show_choices] {
        if (too_late_to_change()) {
            show_choices();
        } else {
            on_metrics_shown_changed(list->ticked());
        }
    });
    connect(list, &MetricList::planes_toggled, this, [this, show_choices](bool shown_planes) {
        if (too_late_to_change()) {
            show_choices();
        } else {
            on_yuv_planes_toggled(shown_planes);
        }
    });
    QPushButton* default_order = panel->default_order_button();
    default_order->setEnabled(!settings_.metric_order.empty());
    // Track column drags made while the popup is open.
    connect(&metric_order_signal(), &MetricOrderSignal::changed, default_order,
            [this, default_order] { default_order->setEnabled(!settings_.metric_order.empty()); });
    connect(default_order, &QPushButton::clicked, this, [this, default_order] {
        apply_metric_order({});
        default_order->setEnabled(false);
    });
    panel->show_at(top_left, top_right);
}

void MainWindow::on_metrics_shown_changed(const std::set<std::string>& shown) {
    // Updates hidden_metrics_ and persists to settings (keeping at least one metric
    // visible). Per-row checkboxes are preserved so re-showing a metric restores them.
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
    settings_.metrics_hint_shown = true;  // The user has found the list the hint points at.
    settings_changed();
    apply_metric_visibility();
    status_->check_ticks_soon();  // Hidden metrics are excluded from runs.
    refresh_shown_metrics(more_shown);
}

void MainWindow::on_yuv_planes_toggled(bool shown) {
    settings_.show_yuv_planes = shown;
    settings_changed();
    apply_metric_visibility();
    refresh_shown_metrics(shown);
    status_->check_ticks_soon();
}

void MainWindow::refresh_shown_metrics(bool more_shown) {
    std::vector<int> every_row;
    for (int row = 0; row < static_cast<int>(rows_.size()); ++row) {
        set_row_metrics(row);
        every_row.push_back(row);
    }
    if (more_shown) {
        // Reload saved scores so newly unhidden metrics populate immediately.
        reload_saved_scores(every_row);
    }
}

void MainWindow::show_metrics_hint() {
    const std::vector<std::string> hidden_at_first = metrics_hidden_at_first();
    const bool all_still_hidden = std::ranges::all_of(
        hidden_at_first, [this](const std::string& key) { return hidden_metrics_.contains(key); });
    if (settings_.metrics_hint_shown || !all_still_hidden || run_active_ || !metrics_button_->isVisible()) {
        return;
    }
    settings_.metrics_hint_shown = true;
    settings_changed();
    activateWindow();  // After a drop the app dragged from is still active, and would get the hint's keys.
    Callout::open(metrics_button_,
                  app::ntr("{count} more metric is available", "{count} more metrics are available",
                           static_cast<long long>(hidden_metrics_.size())),
                  app::tr("{metrics} are hidden. Click {button} to show the ones you want.",
                          {{"metrics", metric_names(hidden_metrics_)}, {"button", metrics_button_->text()}}),
                  Callout::Action{app::tr("Got it")}, {}, Callout::Sign::information);
}

void MainWindow::apply_metric_selection(const std::vector<int>& rows, int column, bool checked, bool set_default) {
    // Toggles a metric for `rows`. `set_default` also updates defaults for new
    // rows and persists to settings (true for header toggles, false for cell clicks).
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
        // Mirror into Settings > Default metrics.
        *settings_.default_compute(key) = checked;
        settings_changed();
    }
    reload_saved_scores(rows);
    on_table_selection_changed();
}

void MainWindow::on_metric_ticked(int row, int column, bool checked) {
    // Apply to all selected rows if `row` is part of the selection; otherwise just `row`.
    if (run_active_) {
        set_row_metrics(row);  // Revert click during an active run.
        return;
    }
    const std::set<int> selected = videos_->selected_rows();
    const std::vector<int> rows = selected.contains(row) ? std::vector<int>(selected.begin(), selected.end())
                                                         : std::vector<int>{row};
    apply_metric_selection(rows, column, checked, false);
}

void MainWindow::on_metric_column_toggled(int column, bool checked) {
    // Header checkbox toggles all rows and updates defaults (reverted if a run is active).
    if (run_active_) {
        videos_->set_header_tick(column, !checked);
        return;
    }
    std::vector<int> rows(rows_.size());
    std::iota(rows.begin(), rows.end(), 0);
    apply_metric_selection(rows, column, checked, true);
}

}  // namespace vml::app
