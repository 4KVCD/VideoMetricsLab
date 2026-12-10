// A graph to test, and what the graph's tests read of it: Metric Graphs' tab (graph_panel_test.cpp), and one metric's
// page alone with its readout (metric_page_test.cpp).
#pragma once

#include <QAction>
#include <QCheckBox>
#include <QCoreApplication>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPushButton>
#include <QRegularExpression>
#include <QResizeEvent>
#include <QSpinBox>
#include <QTabWidget>
#include <QTableWidget>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "chart.h"
#include "fake_hosts.h"
#include "frame_controls.h"
#include "graph_panel.h"
#include "label_widgets.h"
#include "series_colors.h"
#include "test_session.h"
#include "vml/results.h"

namespace vml::app {

// The graph shown, of `size` where one is given, with what the window gives
// it.
struct GraphRig {
    explicit GraphRig(QSize size = {}) {
        if (size.isValid()) {
            panel.resize(size);
        }
        panel.show();
    }

    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    GraphPanel panel{&colors, test_session().writes(), exports, host};
};

// The graph's parts, for its tests: the class GraphPanel, MetricPage and
// ChartWidget let in.
class GraphPanelTest : public ::testing::Test {
protected:
    static QTableWidget& table(GraphPanel& panel) { return *panel.stats_table_; }
    static QTabWidget& tabs(GraphPanel& panel) { return *panel.tabs_; }
    // The metrics with a tab (and a mean column), in order.
    static std::vector<std::string> shown_metrics(const GraphPanel& panel) {
        std::vector<std::string> keys;
        for (const MetricDefinition* metric : panel.shown_metrics_) {
            keys.emplace_back(metric->key);
        }
        return keys;
    }
    static int details_column(const GraphPanel& panel) { return panel.stats_table_->details_column(); }
    static QSpinBox& frame_spin(GraphPanel& panel) { return *panel.frame_controls_->frame_spin; }
    static QCheckBox& difference_box(GraphPanel& panel) { return *panel.difference_box_; }
    static QSpinBox& range_start_spin(GraphPanel& panel) { return *panel.frame_controls_->range_start_spin; }
    static QSpinBox& range_end_spin(GraphPanel& panel) { return *panel.frame_controls_->range_end_spin; }
    static QPushButton& clear_range_button(GraphPanel& panel) { return *panel.frame_controls_->clear_range_button; }
    static FrameControls& frame_controls(GraphPanel& panel) { return *panel.frame_controls_; }
    // A time typed into a time box, then Enter.
    static void type_time(QLineEdit& box, const QString& text) {
        box.setText(text);
        box.setModified(true);
        emit box.returnPressed();
        emit box.editingFinished();
    }
    static QString stats_hint(const GraphPanel& panel) { return panel.stats_hint_->text(); }
    static QLabel& stats_hint_label(GraphPanel& panel) { return *panel.stats_hint_; }
    static QString metric_hint(const GraphPanel& panel) { return panel.metric_hint_->full_text(); }
    // A page's note under its graph that no line has its metric's data.
    static const QLabel& no_data_note(const MetricPage& page) { return *page.no_data_label_; }
    static const ElidedLabel& metric_hint_label(const GraphPanel& panel) { return *panel.metric_hint_; }
    static void export_statistics(GraphPanel& panel, bool json) { panel.export_statistics(json); }
    // The statistics' right-click menu for the line labelled `label`: its
    // items' texts, in order, and those it offers disabled.
    static QStringList stats_menu(GraphPanel& panel, const QString& label, QStringList* disabled = nullptr) {
        int row = -1;
        for (int each = 0; each < panel.stats_table_->rowCount(); ++each) {
            if (panel.stats_table_->item(each, 0) != nullptr && panel.stats_table_->item(each, 0)->text() == label) {
                row = each;
            }
        }
        QMenu menu;
        panel.fill_stats_menu(menu, row);
        QStringList texts;
        for (const QAction* action : menu.actions()) {
            if (!action->isSeparator()) {
                texts << action->text();
                if (disabled != nullptr && !action->isEnabled()) {
                    *disabled << action->text();
                }
            }
        }
        return texts;
    }
    // The graph's right-click menu at `at` on `page`'s chart, filled into
    // `menu`: its items' texts, a submenu's as "submenu > item".
    static QStringList graph_menu(GraphPanel& panel, MetricPage& page, QPoint at, QMenu& menu) {
        panel.fill_graph_menu(menu, page, at);
        QStringList texts;
        for (const QAction* action : menu.actions()) {
            if (action->menu() != nullptr) {
                for (const QAction* item : action->menu()->actions()) {
                    texts << action->text() + " > " + item->text();
                }
            } else if (!action->isSeparator()) {
                texts << action->text();
            }
        }
        return texts;
    }
    // Every cell's text, row by row.
    static std::vector<QStringList> cell_texts(GraphPanel& panel) {
        std::vector<QStringList> rows;
        const QTableWidget& stats = *panel.stats_table_;
        for (int row = 0; row < stats.rowCount(); ++row) {
            QStringList cells;
            for (int column = 0; column < stats.columnCount(); ++column) {
                cells.append(stats.item(row, column) != nullptr ? stats.item(row, column)->text() : QString());
            }
            rows.push_back(cells);
        }
        return rows;
    }
    // The values of every line a page's chart draws, in the order the lines were added.
    static std::vector<std::vector<float>> line_values(MetricPage& page) {
        std::vector<std::vector<float>> lines;
        for (const auto& [id, series] : page.chart_->series_) {
            lines.emplace_back(series.values.begin(), series.values.end());
        }
        return lines;
    }
    // The difference a page's chart draws under its lines, if any.
    static std::optional<std::vector<float>> band_values(MetricPage& page) {
        const std::optional<ChartBand>& band = page.chart_->band_;
        if (!band) {
            return std::nullopt;
        }
        return std::vector<float>(band->series.values.begin(), band->series.values.end());
    }
    // Ticks or unticks a line's box in the table, as a click does.
    static void tick_row(GraphPanel& panel, int series_id, bool checked) {
        QTableWidget& stats = *panel.stats_table_;
        for (int row = 0; row < stats.rowCount(); ++row) {
            QTableWidgetItem* item = stats.item(row, 0);
            if (item != nullptr && item->data(Qt::UserRole).toInt() == series_id) {
                item->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
                return;
            }
        }
        ADD_FAILURE() << "no row for line " << series_id;
    }
    static const std::map<int, SeriesEntry>& entries(const GraphPanel& panel) { return panel.entries_; }
    // A metric's page, shown (and so built).
    static MetricPage& page(GraphPanel& panel, const std::string& key) {
        const std::vector<std::string> shown = shown_metrics(panel);
        const auto at = std::find(shown.begin(), shown.end(), key);
        EXPECT_NE(at, shown.end()) << "no tab for " << key;
        panel.tabs_->setCurrentIndex(static_cast<int>(at - shown.begin()));
        return *panel.pages_.at(key);
    }
    // The readout's text, each line on one row, and as shown.
    static QString readout(const MetricPage& page) {
        static const QRegularExpression spaces_at_end(QStringLiteral(" +$"));
        QStringList rows;
        for (const ReadoutLine& line : page.readout_->lines_) {
            rows.append(line.fields.isEmpty() ? line.text
                                              : (line.text + line.fields.join(QStringLiteral("  "))).remove(spaces_at_end));
        }
        return rows.join(QLatin1Char('\n'));
    }
    static QString shown_readout(const MetricPage& page) { return page.readout_->label_->text(); }
    // The chart as wide as a readout of `characters` a row needs: its text's indent and margins, its panel's edge, and
    // that panel's distance from the plot's sides.
    static void give_room(MetricPage& page, int characters) {
        ChartWidget& chart = page.chart();
        const qreal advance = QFontMetricsF(shown_font(page)).horizontalAdvance(QLatin1Char('x'));
        const int room = static_cast<int>(std::ceil((characters + 1) * advance)) + 2 * 6 + 2 * 3 + 2 * 8;
        // Tall enough for every row of the readout twice (FloatingReadout::fitted_text).
        chart.resize(room + chart.width() - chart.plot_rect().width(), 2000);
        QResizeEvent resized(chart.size(), QSize());  // resize() sends none to a hidden widget
        QCoreApplication::sendEvent(&chart, &resized);
    }
    // Whether the readout's panel is as large as its text.
    static bool readout_whole(const MetricPage& page) {
        const QSize text = page.readout_->label_->sizeHint();
        return page.readout_->width() >= text.width() + 2 * 3 && page.readout_->height() >= text.height() + 2 * 3;
    }
    // The width the readout has for its text, in the chart's pixels.
    static int readout_room(const MetricPage& page) { return page.readout_->label_->contentsRect().width(); }
    static int readout_height(const MetricPage& page) { return page.readout_->label_->maximumHeight(); }
    static QFont shown_font(const MetricPage& page) { return page.readout_->label_->font(); }
    // The readout's panel over the chart, and the chart's plotting area, in the chart's pixels.
    static QFrame& readout_panel(MetricPage& page) { return *page.readout_; }
    static QRect plot(MetricPage& page) { return page.chart_->plot_rect(); }
    // The crosshair's pixel column on a page's chart, if shown.
    static std::optional<int> cursor_x(MetricPage& page) { return page.chart_->cursor_pixel(); }
    // A page's chart zoomed to `span` seconds from `start`, and the seconds in view.
    static void zoom(MetricPage& page, double start, double span) { page.chart_->view_ = ChartWidget::View{start, span}; }
    static std::pair<double, double> in_view(MetricPage& page) { return page.chart_->x_range(); }
    // What a page's chart draws for a line.
    static const ChartSeries& drawn(MetricPage& page, int series_id) { return page.chart_->series_.at(series_id); }
    static void export_png(GraphPanel& panel) { panel.on_export_png(); }
    static ExportTable export_table_of(GraphPanel& panel) { return panel.export_table(); }
    static void export_difference(GraphPanel& panel) { panel.on_export_difference(); }
    // What the exported image's table says: its headings, and each line's
    // label, colour and cells.
    static auto export_table(GraphPanel& panel) { return panel.export_table(); }

    // The run whose label is `label`.
    static int id_of(const GraphPanel& panel, const QString& label) {
        for (const auto& [id, entry] : panel.entries_) {
            if (entry.label == label) {
                return id;
            }
        }
        ADD_FAILURE() << "no line " << label.toStdString();
        return -1;
    }

    static std::shared_ptr<const ComparisonResult> shared(ComparisonResult result) {
        return std::make_shared<const ComparisonResult>(std::move(result));
    }

    // A result with VMAF's `values`, a frame each at 30 a second.
    static ComparisonResult vmaf_result(const std::string& name, const std::vector<float>& values) {
        ComparisonResult result;
        result.source = "source.mkv";
        result.distorted = name;
        result.fps = 30.0;
        FrameMetricResult vmaf{"vmaf", {}, {}, values, current_ffmpeg_provenance("vmaf", "9.0.1")};
        for (std::size_t i = 0; i < values.size(); ++i) {
            vmaf.frame.push_back(static_cast<int>(i));
            vmaf.time.push_back(static_cast<double>(i) / 30.0);
        }
        result.metric_results.add(std::move(vmaf));
        return result;
    }

    // `metric`'s `values` at `frames` (`fps` a second) added to `result`.
    static void add_frames(ComparisonResult& result, const std::string& metric, const std::vector<int>& frames,
                           const std::vector<float>& values, double fps = 30.0) {
        FrameMetricResult scores{metric, frames, {}, values, current_ffmpeg_provenance(metric, "9.0.1")};
        for (const int frame : frames) {
            scores.time.push_back(frame / fps);
        }
        result.metric_results.add(std::move(scores));
    }
};

// A run with VMAF's `vmaf` (a frame each at 30 a second) and CVVDP's
// seconds: frames 0, 3 and 6 begin them, scoring 8.5, 9 and 8.
inline std::shared_ptr<const ComparisonResult> range_run(const std::string& name, const std::vector<float>& vmaf) {
    ComparisonResult result;
    result.source = "source.mkv";
    result.distorted = name;
    result.fps = 30.0;
    FrameMetricResult scores{"vmaf", {}, {}, vmaf, current_ffmpeg_provenance("vmaf", "9.0.1")};
    for (std::size_t i = 0; i < vmaf.size(); ++i) {
        scores.frame.push_back(static_cast<int>(i));
        scores.time.push_back(static_cast<double>(i) / 30.0);
    }
    result.metric_results.add(std::move(scores));
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.75, current_ffmpeg_provenance("vmaf", "9.0.1"),
                                                   {0, 3, 6}, {0.0, 0.1, 0.2}, {8.5F, 9.0F, 8.0F}});
    return std::make_shared<const ComparisonResult>(std::move(result));
}

}  // namespace vml::app
