// Shared by Metric Graphs and the stand-alone metric-page tests. Only the
// graph workflows create a panel, its table and the surrounding controls.
#pragma once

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

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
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
#include "test_data.h"
#include "test_session.h"

namespace vml::app {

class GraphPanelTest : public ::testing::Test {
public:
    // Bind controls once. Pages, rows and line IDs can change with every update.
    struct Graph {
        VideoColors colors;
        FakeExports exports;
        FakeGraphHost host;
        GraphPanel panel{&colors, test_session().writes(), exports, host};
        StatisticsTable& stats = *panel.stats_table_;
        FrameControls& controls = *panel.frame_controls_;
        QCheckBox& difference = *panel.difference_box_;
        QTabWidget& strip = *panel.tabs_;
        ElidedLabel& hint = *panel.stats_hint_;
        ElidedLabel& note = *panel.metric_hint_;

        std::vector<std::string> tabs() const {
            std::vector<std::string> keys;
            for (const auto* metric : panel.shown_metrics_) keys.emplace_back(metric->key);
            return keys;
        }
        MetricPage& show(const std::string& key = "vmaf") {
            const auto keys = tabs();
            const auto at = std::ranges::find(keys, key);
            EXPECT_NE(at, keys.end()) << "no tab for " << key;
            strip.setCurrentIndex(static_cast<int>(at - keys.begin()));
            return *panel.pages_.at(key);
        }
        int id(const QString& label) const {
            for (const auto& [line, entry] : panel.entries_) {
                if (entry.label == label) return line;
            }
            ADD_FAILURE() << "no line " << label.toStdString();
            return -1;
        }
        void tick(int row, bool visible) {
            ASSERT_NE(stats.item(row, 0), nullptr);
            stats.item(row, 0)->setCheckState(visible ? Qt::Checked : Qt::Unchecked);
        }
        void range(int first, int last) {
            controls.range_start_spin->setValue(first);
            controls.range_end_spin->setValue(last);
        }
        void stats_menu(QMenu& menu, int row) { panel.fill_stats_menu(menu, row); }
        void graph_menu(QMenu& menu, MetricPage& page, QPoint at) { panel.fill_graph_menu(menu, page, at); }
        void save_statistics(bool json) { panel.export_statistics(json); }
        void save_png() { panel.on_export_png(); }
        void save_delta() { panel.on_export_difference(); }
        ExportTable legend() { return panel.export_table(); }
    };

protected:
    static std::shared_ptr<const ComparisonResult> shared(ComparisonResult result) {
        return std::make_shared<const ComparisonResult>(std::move(result));
    }
    static ComparisonResult vmaf_result(const std::string& name, const std::vector<float>& scores) {
        return test::comparison("source.mkv", name, {test::scores("vmaf", scores)});
    }
    // Short synthetic CVVDP intervals share the VMAF timeline for range tests.
    static auto range_run(const std::string& name, const std::vector<float>& scores) {
        auto result = vmaf_result(name, scores);
        result.metric_results.add(SequenceMetricResult{"cvvdp", 8.75, current_ffmpeg_provenance("cvvdp", "9.0.1"),
                                                       {0, 3, 6}, {0.0, 0.1, 0.2}, {8.5F, 9.0F, 8.0F}});
        return shared(std::move(result));
    }
    static void add_frames(ComparisonResult& result, const std::string& key, const std::vector<int>& frames,
                           const std::vector<float>& values, double fps = 30.0) {
        FrameMetricResult scores{key, frames, {}, values, current_ffmpeg_provenance(key, "9.0.1")};
        for (const int frame : frames) scores.time.push_back(frame / fps);
        result.metric_results.add(std::move(scores));
    }

    static const QLabel& no_data_note(const MetricPage& page) { return *page.no_data_label_; }
    static void zoom(MetricPage& page, double start, double span) { page.chart_->view_ = ChartWidget::View{start, span}; }
    static const ChartSeries& drawn(MetricPage& page, int line) { return page.chart_->series_.at(line); }
    static std::vector<float> band_values(MetricPage& page) {
        const auto values = page.chart_->band_.value().series.values;
        return {values.begin(), values.end()};
    }
    static std::vector<std::vector<float>> line_values(MetricPage& page) {
        std::vector<std::vector<float>> lines;
        for (const auto& [id, series] : page.chart_->series_) {
            lines.emplace_back(series.values.begin(), series.values.end());
        }
        return lines;
    }

    // Logical rows before fitting, and the text actually shown.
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
};

}  // namespace vml::app
