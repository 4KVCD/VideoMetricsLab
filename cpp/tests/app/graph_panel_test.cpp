// Metric Graphs, held to the Python app's own panel (reference/graph.json):
// the table and the readouts for runs of every kind of score (but for the
// readouts' Δ lines, cut from graph.json where the Python app paired
// different frames or three lines were shown, and for a hover readout's
// "Time:", the first row's frame's here where the Python app gave the
// pointer's); and what the
// graph must keep: XPSNR's infinity in the scores while it is drawn at a
// stand-in, CVVDP's seconds at their middles, one line per run, a removed
// line kept away, an image to export.
#include "dev_tools.h"
#include "graph_panel.h"
#include "theme.h"
#include "fake_hosts.h"
#include "keyboard.h"
#include "vml/time_format.h"

#include <QFrame>
#include <QHeaderView>
#include <QPalette>
#include <QTest>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QFontDatabase>
#include <QFontMetrics>
#include <QImage>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QContextMenuEvent>
#include <QKeyEvent>
#include <QMenu>
#include <QRegularExpression>
#include <QTimer>
#include <QVBoxLayout>
#include <QMouseEvent>
#include <QPushButton>
#include <QResizeEvent>
#include <QScrollBar>
#include <QSignalSpy>
#include <QSpinBox>
#include <QTabWidget>
#include <QTableWidget>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "chart.h"
#include "frame_controls.h"
#include "label_widgets.h"
#include "metric_list.h"
#include "reference.h"
#include "series_colors.h"
#include "test_names.h"
#include "test_scopes.h"
#include "vml/platform/system.h"
#include "window_helpers.h"
#include "test_session.h"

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

namespace {

TEST_F(GraphPanelTest, ShowsTheRunsAsThePythonApp) {
    const nlohmann::json reference = test::load_reference("graph.json");
    ASSERT_FALSE(reference.at("pages").empty());
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    for (const nlohmann::json& run : reference.at("runs")) {
        panel.add_run({shared(test::result_from(run.at("result"))), QString::fromStdString(run.at("label")), {}});
    }
    for (const nlohmann::json& item : reference.at("pages")) {
        const std::string key = item.at("key");
        SCOPED_TRACE(key);
        MetricPage& shown = page(panel, key);
        shown.chart().resize(800, 400);
        const nlohmann::json& expected = item.at("table");
        QTableWidget& stats = table(panel);
        std::vector<std::string> headers;
        for (int column = 0; column < stats.columnCount(); ++column) {
            headers.push_back(stats.horizontalHeaderItem(column)->text().toStdString());
        }
        EXPECT_EQ(headers, expected.at("headers").get<std::vector<std::string>>());
        ASSERT_EQ(stats.rowCount(), static_cast<int>(expected.at("cells").size()));
        for (int row = 0; row < stats.rowCount(); ++row) {
            for (int column = 0; column < stats.columnCount(); ++column) {
                const nlohmann::json& cell =
                    expected.at("cells")[static_cast<std::size_t>(row)][static_cast<std::size_t>(column)];
                const QTableWidgetItem* actual = stats.item(row, column);
                EXPECT_EQ(actual == nullptr ? nlohmann::json() : nlohmann::json(actual->text().toStdString()), cell)
                    << "row " << row << ", column " << column;
            }
        }
        // The selected metric's statistics, Median to the last before the
        // remove column, are bold, as its mean is.
        const auto median = std::find(headers.begin(), headers.end(), "Median");
        ASSERT_NE(median, headers.end());
        for (int column = static_cast<int>(median - headers.begin()); column < stats.columnCount() - 1; ++column) {
            for (int row = 0; row < stats.rowCount(); ++row) {
                const QTableWidgetItem* cell = stats.item(row, column);
                EXPECT_TRUE(cell != nullptr && cell->font().bold()) << "row " << row << ", " << headers[column];
            }
        }
        EXPECT_EQ((std::vector<int>{frame_spin(panel).minimum(), frame_spin(panel).maximum()}),
                  item.at("frame_range").get<std::vector<int>>());
        for (const nlohmann::json& case_ : item.at("readouts")) {
            const std::vector<std::string> hidden = case_.at("hidden");
            panel.set_series_visible(id_of(panel, "b"), hidden.empty());
            if (case_.contains("frame")) {
                SCOPED_TRACE("frame " + std::to_string(case_.at("frame").get<int>()));
                shown.show_frame(case_.at("frame").get<int>());
            } else {
                shown.on_hover(*test::reference_number(case_.at("x")), *test::reference_number(case_.at("y")));
            }
            EXPECT_EQ(readout(shown).toStdString(), case_.at("text").get<std::string>());
        }
        panel.set_series_visible(id_of(panel, "b"), true);
    }
}

// The Difference box draws the first shown line minus the second, frame by
// frame, under them: where a page shows exactly two lines, on every page,
// those built later too; a frame missing in either is a gap, and XPSNR's
// infinity in both is no difference.
TEST_F(GraphPanelTest, DrawsTheDifferenceOfTwoShownLines) {
    constexpr float infinity = std::numeric_limits<float>::infinity();
    ComparisonResult a = vmaf_result("a.mkv", {90.0F, 80.0F, 70.0F, 60.0F});
    add_frames(a, "xpsnr", {0, 1, 2, 3}, {infinity, infinity, 40.0F, 41.0F});
    ComparisonResult b;
    b.source = "source.mkv";
    b.distorted = "b.mkv";
    b.fps = 30.0;
    add_frames(b, "vmaf", {0, 1, 3}, {85.0F, 82.0F, 50.0F});  // frame 2 not scored
    add_frames(b, "xpsnr", {0, 1, 3}, {infinity, 30.0F, 39.0F});
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(a), "a", {}},
                    {shared(b), "b", {}},
                    {shared(vmaf_result("c.mkv", {50.0F, 50.0F, 50.0F, 50.0F})), "c", {}}});
    MetricPage& vmaf = page(panel, "vmaf");
    QCheckBox& box = difference_box(panel);
    EXPECT_FALSE(box.isEnabled());  // three lines
    tick_row(panel, id_of(panel, "c"), false);
    ASSERT_TRUE(box.isEnabled());
    EXPECT_FALSE(band_values(vmaf));
    box.setChecked(true);
    ASSERT_TRUE(band_values(vmaf));
    const std::vector<float> vmaf_difference = *band_values(vmaf);
    ASSERT_EQ(vmaf_difference.size(), 4U);
    EXPECT_EQ(vmaf_difference[0], 5.0F);
    EXPECT_EQ(vmaf_difference[1], -2.0F);
    EXPECT_TRUE(std::isnan(vmaf_difference[2]));
    EXPECT_EQ(vmaf_difference[3], 10.0F);
    tick_row(panel, id_of(panel, "c"), true);
    EXPECT_FALSE(box.isEnabled());
    EXPECT_FALSE(band_values(vmaf));

    // XPSNR, built now, after the tick: c has none, so two lines show there.
    MetricPage& xpsnr = page(panel, "xpsnr");
    EXPECT_TRUE(box.isEnabled());
    ASSERT_TRUE(band_values(xpsnr));
    const std::vector<float> xpsnr_difference = *band_values(xpsnr);
    ASSERT_EQ(xpsnr_difference.size(), 4U);
    EXPECT_EQ(xpsnr_difference[0], 0.0F);          // identical frames in both
    EXPECT_TRUE(std::isnan(xpsnr_difference[1]));  // in one alone
    EXPECT_TRUE(std::isnan(xpsnr_difference[2]));  // not in b
    EXPECT_EQ(xpsnr_difference[3], 2.0F);
    box.setChecked(false);
    EXPECT_FALSE(band_values(xpsnr));
}

// Metric Graphs' Export CSV is gone (the right-click menus export each
// line's scores): with Difference on, the statistics' menu offers the
// difference the band shows, <first>_minus_<second>.csv after the two test
// videos rather than their lines' " (saved)" labels, of three runs shown the
// two with the page's metric; with it off, not. The difference is of the lines
// asked about, though one goes while the file is picked.
TEST_F(GraphPanelTest, ExportsTheDifferenceTheBandShows) {
    ComparisonResult c;  // PSNR only: not on VMAF's page
    add_frames(c, "psnr", {0, 1, 2}, {40.0F, 40.0F, 40.0F});
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("a.mkv", {90.0F, 80.0F, 70.0F})), "a (saved)", {}},
                    {shared(vmaf_result("b.mkv", {85.0F, 82.0F, 60.0F})), "b (saved)", {}},
                    {shared(c), "c", {}}});
    page(panel, "vmaf");
    const QStringList statistics{"Statistics as CSV...", "Statistics as JSON..."};
    EXPECT_EQ(stats_menu(panel, "a (saved)"), statistics);
    difference_box(panel).setChecked(true);
    EXPECT_EQ(stats_menu(panel, "a (saved)"), statistics + QStringList{"Difference as CSV..."});
    const test::Folder folder;
    QString suggested;
    panel.dialogs.save_file = [&](const QString&, const QString& name, const QString&) {
        suggested = name;
        return QString::fromStdString(platform::path_text(folder / name.toStdString()));
    };
    export_difference(panel);
    ASSERT_TRUE(test_session().writes().wait_until_idle(std::chrono::seconds(10)));
    EXPECT_EQ(suggested, "a_minus_b.csv");
    std::ifstream file(folder / "a_minus_b.csv", std::ios::binary);
    std::vector<std::string> difference;
    for (std::string line; std::getline(file, line);) {
        difference.push_back(line);
    }
    ASSERT_EQ(difference.size(), 4U);
    EXPECT_TRUE(difference[0].starts_with("frame,time_s,vmaf,")) << difference[0];
    // frame, time_s, then VMAF's column; the other metrics' are blank
    EXPECT_TRUE(difference[1].starts_with("0,0.000000,5.0,,")) << difference[1];
    EXPECT_TRUE(difference[2].starts_with("1,0.033333,-2.0,,")) << difference[2];
    EXPECT_TRUE(difference[3].starts_with("2,0.066667,10.0,,")) << difference[3];

    // Off: no difference to export.
    difference_box(panel).setChecked(false);
    EXPECT_EQ(stats_menu(panel, "a (saved)"), statistics);
    suggested.clear();
    export_difference(panel);
    EXPECT_TRUE(suggested.isEmpty());

    // On again, one of the two gone while the file is picked.
    difference_box(panel).setChecked(true);
    panel.dialogs.save_file = [&](const QString&, const QString&, const QString&) {
        panel.remove_runs({id_of(panel, "b (saved)")});
        return QString::fromStdString(platform::path_text(folder / "gone.csv"));
    };
    export_difference(panel);
    ASSERT_TRUE(test_session().writes().wait_until_idle(std::chrono::seconds(10)));
    EXPECT_TRUE(std::filesystem::exists(folder / "gone.csv"));
}

// Issue #19: an export's dialog starts in Settings' Export folder, read at
// each export, or in Documents where it is blank; never the working folder.
// A run file is imported under the name the Videos tab's button has, the
// counterpart of Export > Run file.
TEST_F(GraphPanelTest, RunFilesAreImported) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    QStringList texts;
    for (const QPushButton* button : panel.findChildren<QPushButton*>()) {
        texts << button->text();
    }
    EXPECT_TRUE(texts.contains("Import run file...")) << texts.join(", ").toStdString();
    EXPECT_FALSE(texts.contains("Add analysis results"));
    QString filter;
    panel.dialogs.open_file = [&filter](const QString&, const QString& asked) {
        filter = asked;
        return QString();
    };
    for (QPushButton* button : panel.findChildren<QPushButton*>()) {
        if (button->text() == "Import run file...") {
            button->click();
        }
    }
    EXPECT_EQ(filter.toStdString(), "Run files (*.metrics.json)");
}

TEST_F(GraphPanelTest, ExportsStartInTheExportFolder) {
    // A folder that is absolute on this system ("D:/..." is relative on macOS and Linux, so it went under Documents).
#ifdef _WIN32
    const QString folder = "D:/exports";
#else
    const QString folder = "/Volumes/exports";
#endif
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    std::string export_dir = folder.toStdString();
    panel.dialogs = standard_dialogs(&panel, [&export_dir] { return export_dir; });
    EXPECT_EQ(path_of(panel.dialogs.export_folder()), path_of(folder));
    export_dir.clear();
    EXPECT_EQ(path_of(panel.dialogs.export_folder()), platform::home_directory() / "Documents");
    // A save dialog: a bare name in the folder, a full path as it is.
    EXPECT_EQ(path_of(save_dialog_start("a.csv", folder)), path_of(folder + "/a.csv"));
    const QString full = text_of(platform::home_directory() / "elsewhere" / "log.zip");
    EXPECT_EQ(save_dialog_start(full, folder), full);
}

// The statistics' right-click menu offers the Videos table's exports: a
// line's video's own, where the window can export it (a line of a saved run
// loaded has no row: none), and all the videos', each named after what
// Settings' Exports include; off where nothing is ticked, and all the
// videos' while there is no run to export. Then the quick grabs of the
// table as shown, CSV and JSON (docs/ARCHITECTURE.md, "Exports").
TEST_F(GraphPanelTest, TheStatisticsMenuOffersTheVideosExports) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("a.mkv", {90.0F, 80.0F})), "a", "row-a"},
                    {shared(vmaf_result("b.mkv", {85.0F, 75.0F})), "b", "loaded-b"}});
    // Before the window says what it can export: the table's own alone.
    const QStringList statistics{"Statistics as CSV...", "Statistics as JSON..."};
    EXPECT_EQ(stats_menu(panel, "a"), statistics);
    const test::Folder folder;
    QString suggested;
    panel.dialogs.save_file = [&](const QString&, const QString& name, const QString&) {
        suggested = name;
        return QString::fromStdString(platform::path_text(folder / name.toStdString()));
    };
    export_statistics(panel, false);
    // Named as Graph as PNG names its file: of two lines, after the reference.
    EXPECT_TRUE(suggested.endsWith("_vmaf_statistics.csv")) << suggested.toStdString();
    std::ifstream csv(folder / suggested.toStdString(), std::ios::binary);
    std::string header;
    std::getline(csv, header);
    EXPECT_TRUE(header.starts_with("Series,Mean,Median,StDev,Min,Max,")) << header;
    std::string first;
    std::getline(csv, first);
    EXPECT_TRUE(first.starts_with("a,85.00,")) << first;
    export_statistics(panel, true);
    std::ifstream json(folder / suggested.toStdString(), std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(json)), std::istreambuf_iterator<char>());
    EXPECT_NE(text.find("\"metric\": \"vmaf\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"frames\": null"), std::string::npos) << text;
    // Keys and numbers, whatever the window's language: not the table's texts.
    const nlohmann::json exported = nlohmann::json::parse(text);
    EXPECT_EQ(exported["columns"][0], "label");
    EXPECT_EQ(exported["columns"][1], "mean");
    EXPECT_EQ(exported["columns"][2], "median");
    EXPECT_EQ(exported["rows"][0][0], "a");
    EXPECT_DOUBLE_EQ(exported["rows"][0][1].get<double>(), 85.0);
    // The line's video's archive, where the window can export it; every
    // video's is the tab bar's Export panel's.
    rig.host.items = {"results", "graphs", "weak_segments"};
    rig.host.exportable = {"row-a"};
    EXPECT_EQ(stats_menu(panel, "a"),
              QStringList{"Export this video's results, graphs and weak segments..."} + statistics);
    EXPECT_EQ(stats_menu(panel, "b"), statistics);
    EXPECT_EQ(stats_menu(panel, "nowhere"), statistics);
    rig.host.items = {"results", "frames"};
    EXPECT_EQ(stats_menu(panel, "a"),
              QStringList{"Export this video's results and per-frame scores..."} + statistics);
    rig.host.items.clear();
    QStringList disabled;
    EXPECT_EQ(stats_menu(panel, "a", &disabled),
              QStringList{"Export: nothing is ticked in Settings > Storage > Exports include"} + statistics);
    EXPECT_EQ(disabled.size(), 1);
}

// A video's scores that come while the Save dialog is open are not saved:
// the file holds the line shown at the click, whose name it has (RB83).
TEST_F(GraphPanelTest, SaveAsSavesWhatWasShownAtTheClick) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("a.mkv", {90.0F, 80.0F})), "a", "row-a"}});
    page(panel, "vmaf");
    const test::Folder folder;
    const std::filesystem::path file = folder / "statistics.csv";
    panel.dialogs.save_file = [&](const QString&, const QString&, const QString&) {
        panel.add_run({shared(vmaf_result("b.mkv", {20.0F, 10.0F})), "b", "row-b"});
        return QString::fromStdString(platform::path_text(file));
    };
    export_statistics(panel, false);
    EXPECT_EQ(panel.runs().size(), 2U);
    std::ifstream csv(file);
    std::vector<std::string> rows;
    for (std::string row; std::getline(csv, row);) {
        rows.push_back(row.substr(0, 2));
    }
    EXPECT_EQ(rows, (std::vector<std::string>{"Se", "a,"}));
}

// An export that cannot be written says so on the indicator, and not that it
// was saved.
TEST_F(GraphPanelTest, AFailedExportDoesNotSayItIsComplete) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("a.mkv", {90.0F})), "a", {}},
                    {shared(vmaf_result("b.mkv", {80.0F})), "b", {}}});
    page(panel, "vmaf");
    difference_box(panel).setChecked(true);
    const test::Folder folder;
    std::ofstream(folder / "a file") << "x";
    const QString out = QString::fromStdString(platform::path_text(folder / "a file" / "a_minus_b.csv"));
    panel.dialogs.save_file = [&out](const QString&, const QString&, const QString&) { return out; };
    rig.exports.told.clear();  // the reports from here on
    const std::vector<ExportOutcome>& told = rig.exports.told;
    export_difference(panel);
    ASSERT_TRUE(test_session().writes().wait_until_idle(std::chrono::seconds(10)));
    QCoreApplication::sendPostedEvents();  // what the writer's thread said
    ASSERT_EQ(told.size(), 1U);
    EXPECT_TRUE(told.front().files.isEmpty());
    EXPECT_FALSE(told.front().error.isEmpty());
    EXPECT_TRUE(told.front().details.startsWith("Could not")) << told.front().details.toStdString();
}

// Export graph as PNG draws in the colours Settings asks for (the window's
// export_colours), the space around the chart too.
TEST_F(GraphPanelTest, TheExportIsInTheColoursAskedFor) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("a.mkv", {90.0F, 80.0F})), "a", {}}});
    page(panel, "vmaf");
    EXPECT_EQ(panel.render_export_image().toImage().pixelColor(1, 1), theme::chart_colours(false).background);
    rig.exports.colours = theme::export_chart_colours("dark", "", "");
    EXPECT_EQ(panel.render_export_image().toImage().pixelColor(1, 1), theme::chart_colours(true).background);
}

// The readout pairs two lines by frame, as the Difference band does: every
// line at the frame the pointer picked, and the Δ row only for the same
// frame. (graph.json's Python app paired by time.)
TEST_F(GraphPanelTest, TheReadoutPairsTheLinesByFrame) {
    // 25 and 24 frames a second: at 0.8 s, the 24 fps run's nearest frame is
    // 19 (0.792 s), not 20.
    std::vector<int> frames(30);
    std::vector<float> frame_numbers(30);
    for (int i = 0; i < 30; ++i) {
        frames[static_cast<std::size_t>(i)] = i;
        frame_numbers[static_cast<std::size_t>(i)] = static_cast<float>(i);
    }
    ComparisonResult at_25;
    at_25.fps = 25.0;
    add_frames(at_25, "vmaf", frames, std::vector<float>(30, 90.0F), 25.0);
    ComparisonResult at_24;
    at_24.fps = 24.0;
    add_frames(at_24, "vmaf", frames, frame_numbers, 24.0);
    {
        GraphRig rig;
        GraphPanel& panel = rig.panel;
        panel.add_runs({{shared(at_25), "p25", "p25"}, {shared(at_24), "p24", "p24"}});
        MetricPage& vmaf = page(panel, "vmaf");
        vmaf.on_hover(0.8, 1000.0);  // every point at or below: the nearest in time, p25's frame 20
        const QString text = readout(vmaf);
        EXPECT_EQ(text.count(QStringLiteral("frame     20")), 2) << text.toStdString();
        EXPECT_TRUE(text.contains(QStringLiteral("Δ (p25 − p24) = +70.00"))) << text.toStdString();
    }

    // A shorter line first: the other's dip, at a frame it lacks, keeps its
    // own row, and there is no Δ of two different frames.
    std::vector<float> dip(10, 95.0F);
    dip[5] = 30.0F;
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("short.mkv", {80.0F, 80.0F, 80.0F})), "short", {}},
                    {shared(vmaf_result("a.mkv", dip)), "a", {}}});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().resize(800, 400);
    vmaf.on_hover(5 / 30.0, 60.0);
    const QString text = readout(vmaf);
    EXPECT_TRUE(text.contains(QStringLiteral("frame      5   t=0:00:00.17   VMAF v0.6.1=30.00"))) << text.toStdString();
    EXPECT_FALSE(text.contains(QStringLiteral("Δ"))) << text.toStdString();
    // The crosshair on the dip picked, not on the first line's point.
    EXPECT_EQ(cursor_x(vmaf), vmaf.chart().pixel_for_time(5 / 30.0));

    // Three lines, one without a score there: no Δ of the other two.
    std::vector<float> unscored(10, 90.0F);
    unscored[5] = std::numeric_limits<float>::quiet_NaN();
    panel.add_run({shared(vmaf_result("c.mkv", unscored)), "c", {}});
    vmaf.on_hover(5 / 30.0, 60.0);
    EXPECT_FALSE(readout(vmaf).contains(QStringLiteral("Δ"))) << readout(vmaf).toStdString();
}

// Settings > Appearance > Readout: the compact readout gives the metric shown
// alone (the time once, then each line's frame and score); the panel sits in
// the corner asked for; with flipping on, it moves to the other side while
// the pointer is over its own place, and back after. A readout not shown
// stays hidden when the style changes.
TEST_F(GraphPanelTest, TheReadoutsStyleSetsItsMetricsCornerAndFlip) {
    using Corner = ReadoutStyle::Corner;
    EXPECT_EQ(readout_style("compact", "lower_right", true),
              (ReadoutStyle{.compact = true, .corner = Corner::lower_right, .flip = true}));
    EXPECT_EQ(readout_style("", "nowhere", false),
              (ReadoutStyle{.compact = false, .corner = Corner::upper_left, .flip = false}));  // unknown: the defaults

    const std::vector<int> frames{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    ComparisonResult a = vmaf_result("a.mkv", std::vector<float>(10, 90.0F));
    add_frames(a, "psnr", frames, std::vector<float>(10, 40.0F));
    ComparisonResult b = vmaf_result("b.mkv", std::vector<float>(10, 80.0F));
    add_frames(b, "psnr", frames, std::vector<float>(10, 38.0F));
    GraphRig rig({1000, 700});
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(std::move(a)), "a", {}}, {shared(std::move(b)), "b", {}}});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().resize(800, 400);

    vmaf.show_frame(5);
    QString text = readout(vmaf);
    EXPECT_TRUE(text.contains(QStringLiteral("PSNR"))) << text.toStdString();  // every metric
    EXPECT_TRUE(text.contains(QStringLiteral("t=0:00:00.17"))) << text.toStdString();

    // Compact: rewritten at once, as it is shown.
    panel.set_readout_style({.compact = true, .corner = Corner::upper_left, .flip = false});
    text = readout(vmaf);
    EXPECT_TRUE(text.startsWith(QStringLiteral("Frame 5   Time: 0:00:00.17\n"))) << text.toStdString();
    EXPECT_FALSE(text.contains(QStringLiteral("PSNR"))) << text.toStdString();
    EXPECT_FALSE(text.contains(QStringLiteral("t="))) << text.toStdString();
    EXPECT_TRUE(text.contains(QStringLiteral("[a]  frame      5   VMAF v0.6.1=90.00"))) << text.toStdString();
    EXPECT_TRUE(text.contains(QStringLiteral("Δ (a − b) = +10.00"))) << text.toStdString();

    // Each corner, inside the plot by its margin.
    const QRect area = plot(vmaf);
    const QPoint middle = area.center();
    for (const Corner corner : {Corner::upper_left, Corner::upper_right, Corner::lower_left, Corner::lower_right}) {
        panel.set_readout_style({.compact = true, .corner = corner, .flip = false});
        const QRect at = readout_panel(vmaf).geometry();
        const bool right = corner == Corner::upper_right || corner == Corner::lower_right;
        const bool lower = corner == Corner::lower_left || corner == Corner::lower_right;
        EXPECT_EQ(at.center().x() > middle.x(), right) << static_cast<int>(corner);
        EXPECT_EQ(at.center().y() > middle.y(), lower) << static_cast<int>(corner);
        EXPECT_TRUE(area.contains(at)) << static_cast<int>(corner);
    }

    // Flipping: over its place, it goes to the other side, at the same
    // height; away from it, it comes back. Off, it stays put. On a chart
    // wide enough for the panel's two sides to leave a gap (the offscreen
    // stand-in font is wide).
    vmaf.chart().resize(1600, 400);
    const QPoint middle_wide = plot(vmaf).center();
    const QRect area_wide = plot(vmaf);
    const auto move_to = [&vmaf](QPoint at) {
        QMouseEvent move(QEvent::MouseMove, at, vmaf.chart().mapToGlobal(at), Qt::NoButton, Qt::NoButton,
                         Qt::NoModifier);
        QApplication::sendEvent(&vmaf.chart(), &move);
    };
    panel.set_readout_style({.compact = true, .corner = Corner::upper_left, .flip = true});
    vmaf.show_frame(5);
    const QRect home = readout_panel(vmaf).geometry();
    move_to(home.center());
    EXPECT_GT(readout_panel(vmaf).geometry().center().x(), middle_wide.x());
    EXPECT_EQ(readout_panel(vmaf).geometry().top(), home.top());
    move_to(QPoint(middle_wide.x(), area_wide.bottom() - 2));  // off its own place
    EXPECT_EQ(readout_panel(vmaf).geometry(), home);
    // A flip moves the panel and never resizes it: measured again, the same
    // text can come out a pixel apart (fractional advances, as on macOS), and
    // the panel came back a pixel off its home. A panel a pixel narrower than
    // its text measures stands in for that here.
    readout_panel(vmaf).setGeometry(home.adjusted(0, 0, -1, 0));
    const QRect narrower = readout_panel(vmaf).geometry();
    move_to(narrower.center());
    EXPECT_GT(readout_panel(vmaf).geometry().center().x(), middle_wide.x());
    EXPECT_EQ(readout_panel(vmaf).geometry().size(), narrower.size());
    move_to(QPoint(middle_wide.x(), area_wide.bottom() - 2));
    EXPECT_EQ(readout_panel(vmaf).geometry(), narrower);
    // From a lower corner: to the other side, at its own height.
    panel.set_readout_style({.compact = true, .corner = Corner::lower_right, .flip = true});
    vmaf.show_frame(5);
    const QRect lower = readout_panel(vmaf).geometry();
    move_to(lower.center());
    EXPECT_LT(readout_panel(vmaf).geometry().center().x(), middle_wide.x());
    EXPECT_EQ(readout_panel(vmaf).geometry().bottom(), lower.bottom());
    move_to(middle_wide);
    EXPECT_EQ(readout_panel(vmaf).geometry(), lower);
    panel.set_readout_style({.compact = true, .corner = Corner::upper_left, .flip = false});
    vmaf.show_frame(5);
    move_to(readout_panel(vmaf).geometry().center());
    EXPECT_EQ(readout_panel(vmaf).geometry().topLeft(), home.topLeft());

    // Every metric, on a plot too narrow for the panel's two sides to leave
    // a gap: flipped, it goes down instead, on its own side.
    vmaf.chart().resize(420, 400);
    panel.set_readout_style({.compact = false, .corner = Corner::upper_left, .flip = true});
    vmaf.show_frame(5);
    const QRect wide = readout_panel(vmaf).geometry();
    ASSERT_GT(2 * wide.width() + 24, plot(vmaf).width());
    move_to(wide.center());
    EXPECT_EQ(readout_panel(vmaf).geometry().left(), wide.left());
    EXPECT_GT(readout_panel(vmaf).geometry().center().y(), plot(vmaf).center().y());
    vmaf.chart().resize(800, 400);

    // The pointer gone, the readout hidden: a new style doesn't bring it back.
    emit vmaf.chart().left();
    ASSERT_TRUE(readout_panel(vmaf).isHidden());
    panel.set_readout_style({.compact = false, .corner = Corner::lower_left, .flip = false});
    EXPECT_TRUE(readout_panel(vmaf).isHidden());

    // Hovering in the compact readout: its one time is the frame's that the
    // rows give (snapped to), not the pointer's.
    panel.set_readout_style({.compact = true, .corner = Corner::upper_left, .flip = false});
    vmaf.on_hover(5.4 / 30.0, 1000.0);
    text = readout(vmaf);
    const QRegularExpressionMatch row = QRegularExpression(QStringLiteral(R"(\[a\]  frame +(\d+))")).match(text);
    ASSERT_TRUE(row.hasMatch()) << text.toStdString();
    const QString frame_time = QString::fromStdString(format_hms(row.captured(1).toInt() / 30.0, 2));
    EXPECT_TRUE(text.startsWith(QStringLiteral("Time: ") + frame_time + "\n")) << text.toStdString();
    // The full readout's too, as its rows' t= give it: it was the pointer's
    // (0:00:00.18 here), between the frames.
    panel.set_readout_style({.compact = false, .corner = Corner::upper_left, .flip = false});
    vmaf.on_hover(5.4 / 30.0, 1000.0);
    text = readout(vmaf);
    EXPECT_TRUE(text.startsWith(QStringLiteral("Time: ") + frame_time + "\n")) << text.toStdString();
    EXPECT_TRUE(text.contains(QStringLiteral("t=") + frame_time)) << text.toStdString();
}

// Past the palette's colours, a line is dashed on the chart, in the table's
// square and in the exported image's table, from the same VideoColors.
TEST_F(GraphPanelTest, TheEleventhVideoIsDashedOnTheGraphAndInItsExport) {
    VideoColors colors;
    std::vector<std::filesystem::path> paths;
    for (int index = 0; index < 11; ++index) {
        paths.emplace_back("crf" + std::to_string(20 + index) + ".mkv");
    }
    colors.set_list(std::nullopt, paths);
    FakeExports exports;
    FakeGraphHost host;
    GraphPanel panel(&colors, test_session().writes(), exports, host);
    panel.show();
    std::vector<GraphPanel::Run> runs;
    for (const std::filesystem::path& path : paths) {
        runs.push_back({shared(vmaf_result(path.string(), std::vector<float>(10, 90.0F))), {}, {}});
    }
    panel.add_runs(runs);
    page(panel, "vmaf");
    const auto [headers, rows] = export_table_of(panel);
    ASSERT_EQ(rows.size(), 11u);
    EXPECT_EQ(std::get<1>(rows[0]), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::solid}));
    EXPECT_EQ(std::get<1>(rows[10]), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::dashed}));
    // A look picked by hand: the line, and the export, follow at once.
    colors.pick(paths[1], std::nullopt, LineDash::dotted);
    EXPECT_EQ(std::get<1>(export_table_of(panel).second[1]).dash, LineDash::dotted);
}

// Settings > Appearance > Readout's text colour: read from the settings (an
// unknown choice, or "custom" without a "#rrggbb", is the default), and the
// colour every readout's text is then drawn in: the window's text colour, the
// accent in use, or the colour picked.
TEST_F(GraphPanelTest, TheReadoutsTextColor) {
    using Kind = ReadoutText::Kind;
    EXPECT_EQ(readout_text_of("accent", "#123456").kind, Kind::accent);
    EXPECT_EQ(readout_text_of("custom", "#12ab34"), (ReadoutText{.kind = Kind::custom, .custom = QColor("#12ab34")}));
    EXPECT_EQ(readout_text_of("custom", "").kind, Kind::standard);
    EXPECT_EQ(readout_text_of("custom", "red").kind, Kind::standard);
    EXPECT_EQ(readout_text_of("custom", "#12ab3").kind, Kind::standard);
    EXPECT_EQ(readout_text_of("purple", "#12ab34").kind, Kind::standard);

    QPalette palette;
    palette.setColor(QPalette::WindowText, QColor("#010203"));
    EXPECT_EQ(readout_text_colour(palette), QColor("#010203"));
    set_readout_text({.kind = Kind::accent});
    EXPECT_EQ(readout_text_colour(palette), theme::accent_shown());
    set_readout_text({.kind = Kind::custom, .custom = QColor("#12ab34")});
    EXPECT_EQ(readout_text_colour(palette), QColor("#12ab34"));
    set_readout_text({});
    EXPECT_EQ(readout_text_colour(palette), QColor("#010203"));
}

// A page built after the readout's style was set (each metric's page is made
// when first shown) takes it.
TEST_F(GraphPanelTest, APageBuiltLaterTakesTheReadoutsStyle) {
    const std::vector<int> frames{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    ComparisonResult a = vmaf_result("a.mkv", std::vector<float>(10, 90.0F));
    add_frames(a, "psnr", frames, std::vector<float>(10, 40.0F));
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    GraphPanel panel(&colors, test_session().writes(), exports, host);
    panel.set_readout_style({.compact = true, .corner = ReadoutStyle::Corner::upper_left, .flip = false});
    panel.show();
    panel.add_runs({{shared(std::move(a)), "a", {}}});
    MetricPage& psnr = page(panel, "psnr");  // built now
    psnr.show_frame(5);
    const QString text = readout(psnr);
    EXPECT_TRUE(text.startsWith(QStringLiteral("Frame 5   Time: "))) << text.toStdString();
    EXPECT_FALSE(text.contains(QStringLiteral("VMAF"))) << text.toStdString();
}

// The graph's keys read out the frame at their cursor
// (ChartWidget::move_key_cursor's infinite height), with one line or several:
// the frame itself, not a dip beside it, and not a scored neighbour of a
// frame without a score.
TEST_F(GraphPanelTest, TheKeysReadOutTheFrameAtTheirCursor) {
    constexpr double infinity = std::numeric_limits<double>::infinity();
    std::vector<float> dip(10, 95.0F);
    dip[5] = 30.0F;
    std::vector<float> unscored(10, 90.0F);
    unscored[4] = std::numeric_limits<float>::quiet_NaN();
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("c.mkv", unscored)), "c", {}}});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().resize(800, 400);
    vmaf.on_hover(4 / 30.0, infinity);  // no score at frame 4
    EXPECT_TRUE(readout(vmaf).contains(QStringLiteral("frame      4"))) << readout(vmaf).toStdString();
    vmaf.on_hover(6 / 30.0, infinity);
    EXPECT_TRUE(readout(vmaf).contains(QStringLiteral("frame      6"))) << readout(vmaf).toStdString();
    // Two lines, neither with a score at frame 4 in one case, a dip beside
    // the cursor in the other: each line's row at the cursor's frame.
    unscored[5] = 90.0F;
    std::vector<float> also_unscored = unscored;
    panel.add_run({shared(vmaf_result("d.mkv", also_unscored)), "d", {}});
    vmaf.on_hover(4 / 30.0, infinity);
    EXPECT_EQ(readout(vmaf).count(QStringLiteral("frame      4")), 2) << readout(vmaf).toStdString();
    panel.add_run({shared(vmaf_result("a.mkv", dip)), "a", {}});
    vmaf.on_hover(6 / 30.0, infinity);
    EXPECT_EQ(readout(vmaf).count(QStringLiteral("frame      6")), 3) << readout(vmaf).toStdString();
    EXPECT_FALSE(readout(vmaf).contains(QStringLiteral("nan"))) << readout(vmaf).toStdString();
}

// The graph's right-click offers the frame the readout reports there in
// Video Compare: with several lines, each line's video at its frame; none
// outside the plotting area.
TEST_F(GraphPanelTest, TheGraphsRightClickShowsTheFrameThereInVideoCompare) {
    std::vector<float> dip(10, 95.0F);
    dip[5] = 30.0F;
    const auto menu_at_dip = [](GraphPanel& panel, QMenu& menu) {
        MetricPage& vmaf = page(panel, "vmaf");
        vmaf.chart().resize(800, 400);
        int row = vmaf.chart().lines_rect().top();
        while (vmaf.chart().value_at(row) > 60.0) {  // the hover at the dip of TheReadoutPairsTheLinesByFrame
            ++row;
        }
        return graph_menu(panel, vmaf, QPoint(vmaf.chart().pixel_for_time(5 / 30.0), row), menu);
    };
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("short.mkv", {80.0F, 80.0F, 80.0F})), "short", "id-short"},
                    {shared(vmaf_result("a.mkv", dip)), "a", "id-a"}});
    QMenu menu;
    const QStringList texts = menu_at_dip(panel, menu);
    ASSERT_GE(texts.size(), 2);
    // The shorter line, without frame 5, at its frame nearest that moment, as its readout row.
    EXPECT_EQ(texts.mid(0, 2), (QStringList{"Show frame in Video Compare > short: frame 2",
                                            "Show frame in Video Compare > a: frame 5"}));
    std::vector<std::pair<std::string, int>> asked;
    QObject::connect(&panel, &GraphPanel::video_compare_requested,
                     [&asked](const std::string& identity, int frame) { asked.emplace_back(identity, frame); });
    menu.actions().front()->menu()->actions().back()->trigger();
    EXPECT_EQ(asked, (std::vector<std::pair<std::string, int>>{{"id-a", 5}}));
    QMenu outside;
    EXPECT_FALSE(graph_menu(panel, page(panel, "vmaf"), QPoint(0, 0), outside).join('\n').contains("Video Compare"));

    GraphPanel one(&rig.colors, test_session().writes(), rig.exports, rig.host);
    one.show();
    one.add_runs({{shared(vmaf_result("a.mkv", dip)), "a", "id-a"}});
    QMenu single;
    EXPECT_EQ(menu_at_dip(one, single).front(), QStringLiteral("Show frame 5 in Video Compare"));
}

// Lines ticked off or on after a hover: the readout's text is of the lines
// shown, and fits the height the readout is given for them, whatever the
// order (it kept the hidden lines' rows, cut off at the bottom).
TEST_F(GraphPanelTest, TheReadoutFollowsTheLinesShown) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("a.mkv", std::vector<float>(10, 90.0F))), "a", {}},
                    {shared(vmaf_result("b.mkv", std::vector<float>(10, 80.0F))), "b", {}},
                    {shared(vmaf_result("c.mkv", std::vector<float>(10, 70.0F))), "c", {}}});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().resize(800, 400);
    const auto lines_fit = [&vmaf] {
        // The readout's panel fitted to its text (place_readout): the text as Qt lays it out in the font it is
        // drawn in (readout_font_'s family at the window's size), and the label's 6 px margins above and below.
        const QRect drawn = QFontMetrics(shown_font(vmaf))
                                .boundingRect(QRect(0, 0, 2000, 2000), Qt::AlignLeft | Qt::AlignTop, shown_readout(vmaf));
        return drawn.height() + 12 <= readout_height(vmaf);
    };
    vmaf.on_hover(5 / 30.0, 1000.0);
    EXPECT_TRUE(readout(vmaf).contains(QStringLiteral("[c]"))) << readout(vmaf).toStdString();
    for (const auto& [label, shown] : std::vector<std::pair<QString, bool>>{
             {"c", false}, {"b", false}, {"c", true}, {"b", true}, {"a", false}, {"c", false}}) {
        tick_row(panel, id_of(panel, label), shown);
        const QString text = readout(vmaf);
        EXPECT_EQ(text.contains("[" + label + "]"), shown) << text.toStdString();
        EXPECT_TRUE(lines_fit()) << text.toStdString();
    }
    // Go to frame's readout too: b alone, then a and b with their Δ, then b
    // alone again, without it.
    vmaf.show_frame(3);
    tick_row(panel, id_of(panel, "a"), true);
    EXPECT_TRUE(readout(vmaf).contains(QStringLiteral("Δ (a − b)"))) << readout(vmaf).toStdString();
    tick_row(panel, id_of(panel, "a"), false);
    EXPECT_FALSE(readout(vmaf).contains(QStringLiteral("Δ"))) << readout(vmaf).toStdString();
    EXPECT_TRUE(lines_fit()) << readout(vmaf).toStdString();
}

// The readout leaves the graph beside it in view, but not at the cost of a
// row for each video.
TEST(ReadoutLayout, IsWiderOnlyWhereThatSavesARow) {
    ReadoutLayout layout(metric_definition("vmaf"));
    layout.set_lines({"film"},
                     {&metric_definition("psnr"), &metric_definition("ssim"), &metric_definition("xpsnr")}, false);
    const ReadoutLine line = layout.row(layout.prefix("film", 5, 0.2), 93.2,
                                        {{"psnr", 41.2}, {"ssim", 0.98}, {"xpsnr", 40.1}});
    const auto shown = [&](int room, int most) {
        layout.fit_rows(room, most);
        return layout.shown(line);
    };
    int one_row = 0;  // the least room for all of it on one row
    while (shown(one_row, one_row).contains('\n')) {
        ++one_row;
    }
    EXPECT_EQ(shown(one_row - 1, one_row), shown(one_row, one_row));
    EXPECT_EQ(shown(one_row - 9, one_row - 1).count('\n'), 1);
    EXPECT_EQ(shown(one_row - 9, one_row - 1), shown(one_row - 9, one_row - 9));
}

// A readout taller than the plot: its panel takes no wheel turns (the
// pointer over it reads the chart), so its scroll area could never be
// scrolled and the videos past the bottom were out of reach. It shows the
// whole videos that fit and says how many more there are, with no scroll
// bar; on a plot tall enough, every video again.
TEST_F(GraphPanelTest, AReadoutTallerThanThePlotSaysWhatIsNotShown) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    std::vector<GraphPanel::Run> runs;
    constexpr int videos = 12;
    for (int video = 0; video < videos; ++video) {
        const std::string name = "v" + std::to_string(video);
        runs.push_back({shared(vmaf_result(name + ".mkv", std::vector<float>(10, 80.0F + static_cast<float>(video)))),
                        QString::fromStdString(name),
                        {}});
    }
    panel.add_runs(runs);
    MetricPage& vmaf = page(panel, "vmaf");
    const QRegularExpression note(QStringLiteral(R"(\n(\d+) more videos? not shown$)"));
    const auto rows_of_videos = [&vmaf] {
        return static_cast<int>(shown_readout(vmaf).count(QRegularExpression(QStringLiteral(R"((^|\n)\[v\d+\])"))));
    };
    for (const bool hover : {false, true}) {
        SCOPED_TRACE(hover ? "hover" : "frame");
        vmaf.chart().resize(800, 200);
        if (hover) {
            vmaf.on_hover(5 / 30.0, 1000.0);
        } else {
            vmaf.show_frame(5);
        }
        ASSERT_EQ(readout(vmaf).count(QStringLiteral("[v")), videos) << readout(vmaf).toStdString();
        const QString shown = shown_readout(vmaf);
        const QRegularExpressionMatch cut = note.match(shown);
        ASSERT_TRUE(cut.hasMatch()) << shown.toStdString();
        EXPECT_GT(rows_of_videos(), 0) << shown.toStdString();
        EXPECT_EQ(rows_of_videos() + cut.captured(1).toInt(), videos) << shown.toStdString();
        EXPECT_TRUE(shown.startsWith(readout(vmaf).section(QLatin1Char('\n'), 0, 0) + "\n")) << shown.toStdString();
        // Within the plot, its text within it, and nothing to scroll.
        EXPECT_TRUE(plot(vmaf).contains(readout_panel(vmaf).geometry()));
        EXPECT_LE(readout_height(vmaf) + 2, readout_panel(vmaf).height()) << shown.toStdString();
        EXPECT_TRUE(readout_panel(vmaf).findChildren<QScrollBar*>().isEmpty());
        // Room for them all: every video, and no note.
        vmaf.chart().resize(800, 2000);
        EXPECT_EQ(shown_readout(vmaf), readout(vmaf));
        EXPECT_EQ(rows_of_videos(), videos);
        EXPECT_LE(readout_height(vmaf) + 2, readout_panel(vmaf).height());
    }
}

// On a plot too low for every video with its other metrics, each video's
// first row is shown, with this graph's score: no video was, only how many
// there are, and with room for one whole video that one alone. So too where
// they fit, but over more than half of the graph; below that, all of them.
TEST_F(GraphPanelTest, AReadoutOnALowPlotShowsEachVideosScore) {
    std::vector<GraphPanel::Run> runs;
    for (const char* name : {"a", "b"}) {
        ComparisonResult result = vmaf_result(std::string(name) + ".mkv", {90.0F, 80.0F});
        for (const char* key : {"psnr", "ssim", "xpsnr", "ms_ssim", "psnr_hvs", "ciede2000", "ssimulacra2", "butteraugli"}) {
            add_frames(result, key, {0, 1}, {10.0F, 20.0F});
        }
        runs.push_back({shared(std::move(result)), QString::fromLatin1(name), {}});
    }
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs(runs);
    MetricPage& vmaf = page(panel, "vmaf");
    give_room(vmaf, 68);  // a row for each of the other metrics
    ChartWidget& chart = vmaf.chart();
    const int around = chart.height() - plot(vmaf).height() + 40;  // the chart's axes, the readout's margins
    for (const int lines : {5, 12, 20}) {  // a whole video has 8 rows, both and the frame's 17
        chart.resize(chart.width(), around + lines * QFontMetrics(shown_font(vmaf)).lineSpacing());
        vmaf.show_frame(1);
        const QString shown = shown_readout(vmaf);
        const QStringList rows = shown.split(QLatin1Char('\n'));
        ASSERT_GE(rows.size(), 3) << shown.toStdString();
        EXPECT_TRUE(rows[1].startsWith("[a]") && rows[1].contains("=80.00")) << shown.toStdString();
        EXPECT_TRUE(rows[2].startsWith("[b]") && rows[2].contains("=80.00")) << shown.toStdString();
        EXPECT_FALSE(shown.contains("not shown")) << shown.toStdString();
        EXPECT_EQ(rows.size(), shown.contains(QStringLiteral("Δ")) ? 4 : 3) << shown.toStdString();
        EXPECT_TRUE(readout_whole(vmaf)) << shown.toStdString();
    }
    chart.resize(chart.width(), around + 45 * QFontMetrics(shown_font(vmaf)).lineSpacing());
    EXPECT_GE(shown_readout(vmaf).count(QLatin1Char('\n')), 16) << shown_readout(vmaf).toStdString();
    EXPECT_LT(2 * readout_panel(vmaf).height(), plot(vmaf).height());
}

// A line added or given new scores while a readout is shown (a run's next
// result, a run file imported): the readout tells it, as it does a line
// ticked on, rather than the numbers before.
TEST_F(GraphPanelTest, TheReadoutTellsALineAddedOrRescored) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({shared(vmaf_result("a.mkv", std::vector<float>(10, 90.0F))), "a", "row a"});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().resize(800, 400);
    vmaf.show_frame(3);
    ASSERT_TRUE(readout(vmaf).contains(QStringLiteral("[a]"))) << readout(vmaf).toStdString();
    panel.add_run({shared(vmaf_result("b.mkv", std::vector<float>(10, 80.0F))), "b", "row b"});
    EXPECT_TRUE(readout(vmaf).contains(QStringLiteral("[b]"))) << readout(vmaf).toStdString();
    EXPECT_TRUE(readout(vmaf).contains(QStringLiteral("80.00"))) << readout(vmaf).toStdString();
    panel.add_run({shared(vmaf_result("a.mkv", std::vector<float>(10, 70.0F))), "a", "row a"});
    EXPECT_TRUE(readout(vmaf).contains(QStringLiteral("70.00"))) << readout(vmaf).toStdString();
    EXPECT_FALSE(readout(vmaf).contains(QStringLiteral("90.00"))) << readout(vmaf).toStdString();
}

// The other metrics go on to more rows where they do not fit the page's
// width, the same columns on every video's rows: with Metric Graphs' 20-odd
// metrics, one row ran past the readout's right edge and was cut. The chart
// is sized in the readout font's characters: its width in pixels differs by
// platform, and the room was once counted in an advance rounded to whole
// pixels (macOS's Menlo, 7.22 px taken as 7, ran 20 px past the edge). On a
// chart narrower than the names and frame before the fields, the rows after
// the first start further left, still in the same columns.
TEST_F(GraphPanelTest, TheReadoutWrapsTheOtherMetricsInColumns) {
    const std::vector<std::string> others{"psnr", "ssim", "xpsnr", "psnr_yuv", "ssim_yuv", "ms_ssim",
                                          "psnr_hvs", "ciede2000", "vmaf_neg", "vmaf_v1", "ssimulacra2", "butteraugli"};
    std::vector<GraphPanel::Run> runs;
    for (const char* name : {"a", "b"}) {
        ComparisonResult result = vmaf_result(std::string(name) + ".mkv", {90.0F, 80.0F});
        for (const std::string& key : others) {
            add_frames(result, key, {0, 1}, {10.0F, 20.0F});
        }
        runs.push_back({shared(std::move(result)), QString::fromLatin1(name), {}});
    }
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs(runs);
    MetricPage& vmaf = page(panel, "vmaf");
    // 100 characters: the fields wrap after the names and frame (about 60);
    // 45: fewer than those, but more than the widest field.
    for (const int characters : {100, 45}) {
        const bool narrow = characters < 60;
        give_room(vmaf, characters);
        vmaf.show_frame(1);

        const QString shown = shown_readout(vmaf);
        const QStringList rows = shown.split(QLatin1Char('\n'));
        EXPECT_GT(rows.size(), readout(vmaf).count(QLatin1Char('\n')) + 1) << shown.toStdString();
        // Each field's row among its video's rows, and its column, by video.
        std::map<QString, std::map<QString, std::pair<int, qsizetype>>> places;
        QString video;
        int row_in_video = 0;
        for (const QString& row : rows) {
            if (row.startsWith(QStringLiteral("[a]")) || row.startsWith(QStringLiteral("[b]"))) {
                video = row.left(3);
                row_in_video = 0;
            } else {
                ++row_in_video;
            }
            // On the narrow page a video's first row, its name and frame
            // already wider than the room, is cut at the edge.
            if (!narrow || row_in_video > 0) {
                EXPECT_LE(row.size(), characters) << row.toStdString();
            }
            for (const std::string& key : others) {
                const std::string_view label = metric_definition(key).label;
                const QString field = " " + QString::fromUtf8(label.data(), static_cast<qsizetype>(label.size())) + "=";
                if (const qsizetype column = row.indexOf(field); column >= 0 && !video.isEmpty()) {
                    places[video][field] = {row_in_video, column};
                }
            }
        }
        ASSERT_EQ(places["[a]"].size(), others.size()) << characters << ":\n" << shown.toStdString();
        EXPECT_EQ(places["[a]"], places["[b]"]) << characters << ":\n" << shown.toStdString();
    }
}

// A score wider than its column (SSIMULACRA2 far below 0) is shown whole,
// and every row within the panel, at any width: it was cut to the column's
// width where the metrics go on to rows of their own, and at the panel's
// edge, which was no wider than a usual score needs, nor than the readout at
// 100 % of Windows' text size.
TEST_F(GraphPanelTest, AScoreWiderThanItsColumnIsShownWhole) {
    ComparisonResult a = vmaf_result("a.mkv", {90.0F, 80.0F});
    ComparisonResult b = vmaf_result("b.mkv", {90.0F, 80.0F});
    for (const char* key : {"ssimulacra2", "psnr", "ssim", "ms_ssim", "xpsnr"}) {
        add_frames(a, key, {0, 1}, {10.0F, 20.0F});
        add_frames(b, key, {0, 1}, {10.0F, key == std::string_view("ssimulacra2") ? -12345.67F : 20.0F});
    }
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(std::move(a)), "a", {}}, {shared(std::move(b)), "b", {}}});
    MetricPage& vmaf = page(panel, "vmaf");
    for (const int text_size : {9, 16}) {
        QFont font = shown_font(vmaf);
        font.setPointSize(text_size);
        vmaf.findChild<ReadoutLabel*>()->setFont(font);
        // From 68: the first row, the name to the first other metric, is 64.
        for (const int characters : {68, 75, 90, 105, 160}) {
            give_room(vmaf, characters);
            vmaf.show_frame(1);
            EXPECT_TRUE(shown_readout(vmaf).contains(QStringLiteral("=-12345.67"))) << shown_readout(vmaf).toStdString();
            EXPECT_TRUE(readout_whole(vmaf)) << text_size << " pt, " << characters << ":\n"
                                             << shown_readout(vmaf).toStdString();
        }
    }
}

// A readout over a long-named video: its line is cut at the edge, not made
// the chart's least width. It was, which widened the tab past the window
// (the tab scrolled sideways) and left Worst frames' divider nowhere to go.
TEST_F(GraphPanelTest, ALongReadoutDoesNotWidenTheTab) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    const QString name(400, QLatin1Char('W'));  // far wider than the hint the readout starts with
    panel.add_run({shared(vmaf_result(name.toStdString() + ".mkv", std::vector<float>(10, 90.0F))), name, {}});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().resize(800, 400);
    const auto least_width = [&vmaf] {
        vmaf.layout()->activate();
        return vmaf.minimumSizeHint().width();
    };
    const int before = least_width();
    vmaf.on_hover(5 / 30.0, 1000.0);
    ASSERT_TRUE(readout(vmaf).contains(name));
    const auto* label = vmaf.findChild<ReadoutLabel*>();
    ASSERT_NE(label, nullptr);
    const int text_width = QFontMetrics(label->font()).horizontalAdvance(name);
    EXPECT_LT(label->minimumSizeHint().width(), text_width / 4);
    EXPECT_LT(least_width(), std::max(before, text_width / 4));
    // Its preferred width still fits the text, where there is room.
    EXPECT_GT(label->sizeHint().width(), text_width);
}

// XPSNR's infinity in the readout's Δ, as in the band: in both, no
// difference; in one alone, none to give.
TEST_F(GraphPanelTest, TheReadoutsDeltaOfAnIdenticalXpsnrFrame) {
    constexpr float infinity = std::numeric_limits<float>::infinity();
    ComparisonResult a = vmaf_result("a.mkv", {90.0F, 90.0F});
    add_frames(a, "xpsnr", {0, 1}, {infinity, infinity});
    ComparisonResult b = vmaf_result("b.mkv", {80.0F, 80.0F});
    add_frames(b, "xpsnr", {0, 1}, {infinity, 40.0F});
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(a), "a", {}}, {shared(b), "b", {}}});
    MetricPage& xpsnr = page(panel, "xpsnr");
    xpsnr.show_frame(0);
    EXPECT_TRUE(readout(xpsnr).contains(QStringLiteral("Δ (a − b) = +0.00"))) << readout(xpsnr).toStdString();
    xpsnr.show_frame(1);
    EXPECT_FALSE(readout(xpsnr).contains(QStringLiteral("Δ"))) << readout(xpsnr).toStdString();
}

// The readout's Δ line has the videos' names as shown (Settings' Video
// names), as its other lines have: with the whole names it was twice as wide
// as its box, its number cut off.
TEST_F(GraphPanelTest, TheReadoutsDeltaHasTheNamesAsShown) {
    GraphRig rig({1400, 900});
    GraphPanel& panel = rig.panel;
    const QString show = "Show - S01E03 - A Rather Long Episode Title - 1080p WEB-DL x265 10-bit CRF ";
    panel.add_runs({{shared(vmaf_result("a.mkv", {90.0F})), show + "20", "a", show + "20"},
                    {shared(vmaf_result("b.mkv", {80.0F})), show + "22", "b", show + "22"}});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.show_frame(0);
    readout_panel(vmaf).layout()->activate();
    const QString delta = readout(vmaf).section('\n', -1);
    const QString first = shown_label(entries(panel).at(id_of(panel, show + "20")));
    const QString second = shown_label(entries(panel).at(id_of(panel, show + "22")));
    ASSERT_LT(first.size(), show.size());
    EXPECT_EQ(delta, QStringLiteral("Δ (%1 − %2) = +10.00").arg(first, second)) << delta.toStdString();
    EXPECT_LE(QFontMetrics(shown_font(vmaf)).horizontalAdvance(delta), readout_room(vmaf));
}

TEST_F(GraphPanelTest, AnIdenticalXpsnrFrameIsDrawnAboveTheOthersAndKeptInTheScores) {
    // XPSNR scores a frame identical to its reference as infinity: drawn at
    // a stand-in above every real score (not as a gap, nor below good
    // frames); its statistics, readout and exports keep infinity. Its mean's
    // tooltip says how many there are, of the run or of a range.
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    ComparisonResult result = vmaf_result("a.mkv", {90, 90, 90, 90});
    result.metric_results.add(FrameMetricResult{"xpsnr", {0, 1, 2, 3}, {0.0, 0.1, 0.2, 0.3},
                                                {110.0F, INFINITY, NAN, INFINITY},
                                                current_ffmpeg_provenance("xpsnr", "9.0.1")});
    panel.add_run({shared(std::move(result)), "a", {}});
    MetricPage& xpsnr = page(panel, "xpsnr");
    const int id = id_of(panel, "a");
    const std::span<const float> plotted = drawn(xpsnr, id).values;
    EXPECT_EQ(plotted[0], 110.0F);
    EXPECT_EQ(plotted[1], static_cast<float>(infinity_plot_db));
    EXPECT_TRUE(std::isnan(plotted[2]));
    EXPECT_EQ(plotted[3], static_cast<float>(infinity_plot_db));
    const MetricCurve* curve = xpsnr.curve(id);
    ASSERT_NE(curve, nullptr);
    EXPECT_TRUE(std::isinf(curve->values[1]));
    EXPECT_TRUE(std::isinf(curve->stats.maximum));
    const auto mean_tip = [&panel] { return table(panel).item(0, 2)->toolTip().toStdString(); };
    EXPECT_TRUE(mean_tip().starts_with("2 of 4 frames scored infinity: XPSNR found no difference")) << mean_tip();
    range_start_spin(panel).setValue(0);
    range_end_spin(panel).setValue(1);
    EXPECT_TRUE(mean_tip().starts_with("1 of 2 frames scored infinity: XPSNR")) << mean_tip();
    range_end_spin(panel).setValue(0);
    EXPECT_EQ(mean_tip().find("infinity"), std::string::npos) << mean_tip();
}

TEST_F(GraphPanelTest, CvvdpsSecondsAreDrawnAtTheirMiddles) {
    // Each value is a whole second's: drawn at the second's middle, so that
    // the pointer anywhere over the second lands on it.
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    ComparisonResult result = vmaf_result("a.mkv", {90, 90, 90, 90, 90, 90});
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.75, current_ffmpeg_provenance("vmaf", "9.0.1"),
                                                   {0, 3, 6}, {0.0, 1.0, 2.0}, {8.5F, 9.0F, 8.0F}});
    panel.add_run({shared(std::move(result)), "a", {}});
    MetricPage& cvvdp = page(panel, "cvvdp");
    const std::span<const double> times = drawn(cvvdp, id_of(panel, "a")).times;
    EXPECT_EQ((std::vector<double>(times.begin(), times.end())), (std::vector<double>{0.5, 1.5, 2.5}));
}

// A line's remove mark is the table's first column, at the start of its row
// (at the end of a wide table it was missed), whatever the metric shown;
// clicking it removes the line.
TEST_F(GraphPanelTest, TheRemoveMarkStartsALinesRow) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({shared(vmaf_result("a.mkv", {80, 80})), "a", {}});
    panel.add_run({shared(vmaf_result("b.mkv", {85, 85})), "b", {}});
    QTableWidget& stats = table(panel);
    const int remove = stats.columnCount() - 1;
    EXPECT_EQ(stats.horizontalHeader()->logicalIndex(0), remove);
    EXPECT_EQ(stats.horizontalHeader()->logicalIndex(1), 0);  // the line's name after it
    EXPECT_EQ(stats.item(0, remove)->toolTip(), "Remove a from the graph");
    stats.resize(900, 200);
    stats.show();
    const QRect mark = stats.visualRect(stats.model()->index(0, remove));
    ASSERT_LT(mark.left(), stats.visualRect(stats.model()->index(0, 0)).left());
    QTest::mouseClick(stats.viewport(), Qt::LeftButton, {}, mark.center());
    EXPECT_EQ(entries(panel).size(), 1u);
}

// Only a line of no Videos row (Import run file... here) has a remove mark:
// a row's line is hidden with its tick box and goes with its row (issue
// #257). Its cell is empty, and a click there removes nothing.
TEST_F(GraphPanelTest, OnlyALineOfNoRowHasARemoveMark) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    rig.host.rows = {"row a"};
    panel.add_run({shared(vmaf_result("a.mkv", {80, 80})), "a", "row a"});
    panel.add_run({shared(vmaf_result("b.mkv", {85, 85})), "b", "saved-file:b"});
    QTableWidget& stats = table(panel);
    const int remove = stats.columnCount() - 1;
    ASSERT_EQ(stats.item(0, 0)->text(), "a");
    EXPECT_TRUE(stats.item(0, remove)->text().isEmpty());
    EXPECT_TRUE(stats.item(0, remove)->toolTip().isEmpty());
    EXPECT_EQ(stats.item(1, remove)->toolTip(), "Remove b from the graph");
    stats.resize(900, 200);
    stats.show();
    const auto click = [&stats, remove](int row) {
        QTest::mouseClick(stats.viewport(), Qt::LeftButton, {},
                          stats.visualRect(stats.model()->index(row, remove)).center());
    };
    click(0);
    EXPECT_EQ(entries(panel).size(), 2u);
    click(1);
    ASSERT_EQ(entries(panel).size(), 1u);
    EXPECT_EQ(entries(panel).begin()->second.identity, "row a");
}

TEST_F(GraphPanelTest, AnUpdatedLineKeepsItsPlace) {
    // The table lists the lines in the order they were added, and a line set
    // again (a video's run going on) keeps its place on the page too: in the
    // readout, the difference's sign and the exported table. (The Python
    // app's page moved it to the end until release/v2.1 1408056.)
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({shared(vmaf_result("a.mkv", {90, 90, 90, 90})), "a", "row a"});
    panel.add_run({shared(vmaf_result("b.mkv", {80, 80, 80, 80})), "b", "row b"});
    MetricPage& vmaf = page(panel, "vmaf");
    panel.add_run({shared(vmaf_result("a.mkv", {91, 91, 91, 91})), "a", "row a"});
    ASSERT_EQ(entries(panel).size(), 2u);  // updated, not doubled
    EXPECT_EQ(entries(panel).at(id_of(panel, "a")).means.at("vmaf"), 91.0);

    ASSERT_TRUE(vmaf.show_frame(1));
    const QStringList lines = readout(vmaf).split('\n');
    ASSERT_EQ(lines.size(), 4) << readout(vmaf).toStdString();
    EXPECT_EQ((QStringList{lines[1].left(3), lines[2].left(3)}), (QStringList{"[a]", "[b]"}));
    EXPECT_EQ(lines[3].toStdString(), "Δ (a − b) = +11.00");
    QStringList exported;
    for (const auto& [label, color, cells] : export_table(panel).second) {
        exported.append(label);
    }
    EXPECT_EQ(exported, (QStringList{"a", "b"}));
}

TEST_F(GraphPanelTest, GoToFrameMovesAZoomedGraphToTheFrame) {
    // Issue #16: a frame out of a zoomed graph's view is brought into it.
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({shared(vmaf_result("a.mkv", std::vector<float>(3000, 90.0F))), "a", "row a"});
    MetricPage& vmaf = page(panel, "vmaf");
    zoom(vmaf, 10.0, 10.0);
    frame_spin(panel).setValue(2400);  // 80 s at 30 fps
    const auto [start, end] = in_view(vmaf);
    EXPECT_DOUBLE_EQ(start, 75.0);
    EXPECT_DOUBLE_EQ(end, 85.0);
}

TEST_F(GraphPanelTest, TheExportedPngIsTheGraphWithItsKeyedTable) {
    // The file the user chose is written, a readable image: the chart and
    // the table, each row keyed by a square of its line's colour (the bare
    // chart says nothing once the file leaves the app).
    const test::Folder folder;
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({shared(vmaf_result("a.mkv", std::vector<float>(10, 95.0F))), "encode-a", {}});
    const std::filesystem::path out = folder / "graph.png";
    const QString out_text = QString::fromStdString(platform::path_text(out));
    QString suggested;
    panel.dialogs.save_file = [&out_text, &suggested](const QString&, const QString& name, const QString&) {
        suggested = name;
        return out_text;
    };
    // The title is asked first (issue #259), starting at the graph's own.
    QString asked;
    std::optional<QString> typed;
    panel.dialogs.ask_text = [&asked, &typed](const QString&, const QString&, const QString& text) {
        asked = text;
        return typed ? typed : std::optional<QString>(text);
    };
    export_png(panel);
    EXPECT_EQ(asked.toStdString(), "VMAF v0.6.1 vs time");
    // Named after the one line's test video, and its metric.
    EXPECT_EQ(suggested.toStdString(), "encode-a_vmaf.png");
    const QImage image(out_text);
    ASSERT_FALSE(image.isNull());
    // A title of the user's own is drawn instead; left blank, the graph's own.
    typed = QStringLiteral("x265 slow, CRF 20 against CRF 24");
    export_png(panel);
    EXPECT_NE(QImage(out_text), image);
    typed = QStringLiteral(" ");
    EXPECT_EQ(ask_graph_title(panel.dialogs, {}, QStringLiteral("own")), QStringLiteral("own"));
    // Cancel exports nothing: no save dialog.
    suggested.clear();
    panel.dialogs.ask_text = [](const QString&, const QString&, const QString&) { return std::optional<QString>(); };
    export_png(panel);
    EXPECT_TRUE(suggested.isEmpty());
    panel.dialogs.ask_text = [](const QString&, const QString&, const QString& text) {
        return std::optional<QString>(text);
    };
    // The square: a block of the line's colour, which no line is thick
    // enough to make.
    constexpr int block = 8;
    const QRgb color = entries(panel).at(id_of(panel, "encode-a")).color.rgb();
    const auto solid_at = [&image, color](int left, int top) {
        for (int y = top; y < top + block; ++y) {
            for (int x = left; x < left + block; ++x) {
                if (image.pixel(x, y) != color) {
                    return false;
                }
            }
        }
        return true;
    };
    bool keyed = false;
    for (int y = 0; y + block <= image.height() && !keyed; ++y) {
        for (int x = 0; x + block <= image.width() && !keyed; ++x) {
            keyed = solid_at(x, y);
        }
    }
    EXPECT_TRUE(keyed) << "no square of the line's colour in the image";

    // With the lines of two test videos: after their reference.
    panel.add_run({shared(vmaf_result("b.mkv", std::vector<float>(10, 90.0F))), "encode-b", {}});
    export_png(panel);
    EXPECT_EQ(suggested.toStdString(), "source_vmaf.png");

    // A file that cannot be written says so, on the indicator: no window.
    // (Its folder's name is a file's: a missing folder would be made.)
    std::ofstream(folder / "a file", std::ios::binary) << "x";
    const QString unwritable = QString::fromStdString(platform::path_text(folder / "a file" / "graph.png"));
    panel.dialogs.save_file = [&unwritable](const QString&, const QString&, const QString&) { return unwritable; };
    rig.exports.told.clear();  // the reports from here on
    const std::vector<ExportOutcome>& told = rig.exports.told;
    export_png(panel);
    ASSERT_EQ(told.size(), 1U);
    EXPECT_TRUE(told.front().files.isEmpty());
    EXPECT_EQ(told.front().error.toStdString(), "Could not write " + unwritable.toStdString());
}

TEST_F(GraphPanelTest, ALineWithNoScoresForTheMetricShowsDashesAndExports) {
    // b's VMAF scored no frame (every score NaN): no value in any of its
    // statistics, rather than zeros or the PSNR page's shares, and the graph
    // still exports. b comes first, as the exported table took its bands
    // from the first line and read past the end of b's. (The Python app's
    // table and export went wrong too until release/v2.1 c4ac19c.)
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    const auto run = [](const std::string& name, float vmaf, float psnr) {
        ComparisonResult result = vmaf_result(name, std::vector<float>(10, vmaf));
        FrameMetricResult scores{"psnr", {}, {}, std::vector<float>(10, psnr),
                                 current_ffmpeg_provenance("psnr", "9.0.1")};
        for (int i = 0; i < 10; ++i) {
            scores.frame.push_back(i);
            scores.time.push_back(i / 30.0);
        }
        result.metric_results.add(std::move(scores));
        return shared(std::move(result));
    };
    panel.add_run({run("b.mkv", NAN, 44.0F), "b", {}});
    panel.add_run({run("a.mkv", 90.0F, 40.0F), "a", {}});
    page(panel, "psnr");
    page(panel, "vmaf");

    QTableWidget& stats = table(panel);
    const int b = 0;  // added first
    ASSERT_EQ(stats.item(b, 0)->text(), "b");
    // After the means, before the ✕.
    for (int column = details_column(panel); column < stats.columnCount() - 1; ++column) {
        const QTableWidgetItem* cell = stats.item(b, column);
        ASSERT_NE(cell, nullptr) << column;
        EXPECT_EQ(cell->text().toStdString(), "—") << stats.horizontalHeaderItem(column)->text().toStdString();
    }
    const auto [headers, rows] = export_table(panel);
    ASSERT_EQ(rows.size(), 2u);
    for (const auto& [label, color, cells] : rows) {
        ASSERT_EQ(cells.size() + 1, headers.size()) << label.toStdString();
    }
    EXPECT_FALSE(panel.render_export_image().isNull());
}

// A run with VMAF's `vmaf` (a frame each at 30 a second) and CVVDP's
// seconds: frames 0, 3 and 6 begin them, scoring 8.5, 9 and 8.
std::shared_ptr<const ComparisonResult> range_run(const std::string& name, const std::vector<float>& vmaf) {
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

// The full readout on a frame metric's page reports CVVDP beside the other
// metrics: the JOD of the second the frame is in (it was left out, CVVDP
// being a whole-video metric), and none past its last second: where its run
// reached, as saved, else as long as its longest second (a ranged run's
// seconds, rounded to whole ones, can end before its frames do).
TEST_F(GraphPanelTest, TheReadoutReportsCvvdpsSecond) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99}), "a", {}});
    MetricPage& vmaf = page(panel, "vmaf");
    const std::string cvvdp(find_metric("cvvdp")->label);
    const auto shown = [&](int frame) {
        vmaf.show_frame(frame);
        return readout(vmaf).toStdString();
    };
    const auto jod = [&](double value) { return cvvdp + "=" + find_metric("cvvdp")->format_value(value); };
    EXPECT_NE(shown(0).find(jod(8.5)), std::string::npos) << shown(0);
    EXPECT_NE(shown(5).find(jod(9.0)), std::string::npos) << shown(5);  // frames 3 to 5
    EXPECT_NE(shown(8).find(jod(8.0)), std::string::npos) << shown(8);  // the last second, 6 to 8
    EXPECT_EQ(shown(9).find(cvvdp + "="), std::string::npos) << shown(9);  // past it

    // Its run saved as reaching frame 10: the last second is 6 to 9.
    ComparisonResult reached = *range_run("b.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99});
    SequenceMetricResult seconds = *reached.metric_results.sequence("cvvdp");
    seconds.provenance.parameters["cvvdp_frames_reached"] = "10";
    reached.metric_results.add(std::move(seconds));
    GraphPanel whole(&rig.colors, test_session().writes(), rig.exports, rig.host);
    whole.show();
    whole.add_run({shared(std::move(reached)), "b", {}});
    MetricPage& whole_vmaf = page(whole, "vmaf");
    whole_vmaf.show_frame(9);
    EXPECT_NE(readout(whole_vmaf).toStdString().find(jod(8.0)), std::string::npos) << readout(whole_vmaf).toStdString();
}

// A film-length name (test_names.h) in the stats table, held to a few rows:
// its row is shown whole, not under a sideways scroll bar.
TEST_F(GraphPanelTest, TheStatsTableShowsAFilmLengthNamesRowWhole) {
    GraphRig rig({1280, 800});
    GraphPanel& panel = rig.panel;
    panel.add_run({shared(vmaf_result(test_names::text(test_names::film), std::vector<float>(10, 90.0F))),
                   test_names::stem(test_names::film), "row film"});
    QCoreApplication::processEvents();
    const QTableWidget& stats = table(panel);
    ASSERT_GE(stats.rowCount(), 1);
    EXPECT_TRUE(test_names::row_shown_whole(stats, 0));
}

// Times reach every line, not only the first: the frame boxes reach the
// longest line's last frame, and so do the time boxes and the range shaded
// (as issue #140 had it in the Bitrate Viewer).
TEST_F(GraphPanelTest, TimesAndTheRangeReachTheLongestLine) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    FrameControls& controls = frame_controls(panel);
    // 30 fps: the first line 100 frames long (to 3.3 s), the second 200.
    panel.add_run({shared(vmaf_result("short.mkv", std::vector<float>(100, 90.0F))), "short", "row short"});
    panel.add_run({shared(vmaf_result("long.mkv", std::vector<float>(200, 80.0F))), "long", "row long"});
    MetricPage& vmaf = page(panel, "vmaf");
    type_time(*controls.time_edit, "0:00:05.000");
    EXPECT_EQ(frame_spin(panel).value(), 150);

    type_time(*controls.range_start_time, "0:00:04.000");
    type_time(*controls.range_end_time, "0:00:06.000");
    EXPECT_EQ(range_start_spin(panel).value(), 120);
    EXPECT_EQ(range_end_spin(panel).value(), 180);

    range_start_spin(panel).setValue(50);
    range_end_spin(panel).setValue(150);
    ASSERT_TRUE(vmaf.chart().highlight());
    EXPECT_NEAR(vmaf.chart().highlight()->first, 49.5 / 30, 1e-9);
    EXPECT_NEAR(vmaf.chart().highlight()->second, 150.5 / 30, 1e-9);
    EXPECT_EQ(controls.range_end_time->text(), "0:00:05.000");
}

// Go to time and a range in times, to the millisecond, as complements of the
// frame boxes: a time is the frame shown then; a range of times the frames
// from the first at its start or after to the last at its end or before.
// The time boxes and the frame boxes show the same frames.
TEST_F(GraphPanelTest, GoToTimeAndARangeOfTimes) {
    EXPECT_EQ(FrameControls::parse_time("1:02.5"), 62.5);
    EXPECT_EQ(FrameControls::parse_time(" 0:01:02.500 "), 62.5);
    EXPECT_EQ(FrameControls::parse_time("62,25"), 62.25);
    EXPECT_EQ(FrameControls::parse_time("1:00:00"), 3600.0);
    EXPECT_EQ(FrameControls::parse_time("0.0405"), std::nullopt);  // past a millisecond
    EXPECT_EQ(FrameControls::parse_time("1:75"), std::nullopt);
    EXPECT_EQ(FrameControls::parse_time(""), std::nullopt);
    EXPECT_EQ(FrameControls::time_text(80.0333333), "0:01:20.033");
    EXPECT_EQ(FrameControls::time_text(5576.279), "1:32:56.279");

    GraphRig rig;
    GraphPanel& panel = rig.panel;
    FrameControls& controls = frame_controls(panel);
    EXPECT_TRUE(controls.time_edit->isVisibleTo(&panel));
    EXPECT_TRUE(controls.range_start_time->isVisibleTo(&panel));

    // 30 fps: frame 2400 is at 80 s, 2401 at 80.0333 s.
    panel.add_run({shared(vmaf_result("a.mkv", std::vector<float>(3000, 90.0F))), "a", "row a"});
    type_time(*controls.time_edit, "1:20.017");  // frame 2400 is still shown
    EXPECT_EQ(frame_spin(panel).value(), 2400);
    type_time(*controls.time_edit, "0:01:20.033");  // 2401's time as shown
    EXPECT_EQ(frame_spin(panel).value(), 2401);
    frame_spin(panel).setValue(2700);
    EXPECT_EQ(controls.time_edit->text(), "0:01:30.000");
    type_time(*controls.time_edit, "nonsense");
    EXPECT_EQ(frame_spin(panel).value(), 2700);

    // A range of times: 0.1 s is frame 3, and frame 7 (0.2333 s) is the last
    // at 0.234 s or before.
    GraphPanel ranged(&rig.colors, test_session().writes(), rig.exports, rig.host);
    ranged.show();
    FrameControls& range_controls = frame_controls(ranged);
    ranged.add_run({range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99}), "a", {}});
    MetricPage& ranged_vmaf = page(ranged, "vmaf");
    type_time(*range_controls.range_start_time, "0:00:00.100");
    EXPECT_FALSE(ranged_vmaf.chart().highlight());  // one end: no range yet
    type_time(*range_controls.range_end_time, "0.234");
    EXPECT_EQ(range_start_spin(ranged).value(), 3);
    EXPECT_EQ(range_end_spin(ranged).value(), 7);
    EXPECT_TRUE(stats_hint(ranged).contains("frames 3 to 7")) << stats_hint(ranged).toStdString();
    ASSERT_TRUE(ranged_vmaf.chart().highlight());
    EXPECT_NEAR(ranged_vmaf.chart().highlight()->first, 2.5 / 30, 1e-9);
    // The times then shown are the frames': 0.234 s typed, frame 7's shown.
    EXPECT_EQ(range_controls.range_start_time->text(), "0:00:00.100");
    EXPECT_EQ(range_controls.range_end_time->text(), "0:00:00.233");

    // Frames chosen in their boxes: the time boxes show their times.
    range_start_spin(ranged).setValue(2);
    range_end_spin(ranged).setValue(4);
    EXPECT_EQ(range_controls.range_start_time->text(), "0:00:00.067");
    EXPECT_EQ(range_controls.range_end_time->text(), "0:00:00.133");
    // And those times typed back are the same frames.
    type_time(*range_controls.range_start_time, "0:00:00.067");
    type_time(*range_controls.range_end_time, "0:00:00.133");
    EXPECT_EQ(range_start_spin(ranged).value(), 2);
    EXPECT_EQ(range_end_spin(ranged).value(), 4);

    // No frame between the times: no range.
    clear_range_button(ranged).click();
    type_time(*range_controls.range_start_time, "0:00:00.040");
    type_time(*range_controls.range_end_time, "0:00:00.060");
    EXPECT_FALSE(ranged_vmaf.chart().highlight());
    EXPECT_EQ(range_start_spin(ranged).value(), range_start_spin(ranged).minimum());

    EXPECT_TRUE(clear_range_button(ranged).isEnabled());  // times typed to clear
    clear_range_button(ranged).click();
    EXPECT_TRUE(range_controls.range_start_time->text().isEmpty());
    EXPECT_TRUE(range_controls.range_end_time->text().isEmpty());
}

// Only the end typed moves: the other keeps its frame, even where its time
// as shown is another frame's. Here the timeline knows the last second's
// first frame only, 240, as CVVDP's page does, and gives its later frames'
// times: typing a start made frame 249, the end, 240.
TEST(FrameControls, ATimeTypedMovesItsOwnEndOfTheRange) {
    FrameControls controls;
    controls.set_bounds(0, 299);
    controls.set_timeline({[](int frame) { return std::optional(frame / 30.0); },
                           [](double seconds, bool at_or_after) {
                               const double frame = seconds * 30.0;
                               const double whole = at_or_after ? std::ceil(frame - 0.01) : std::floor(frame + 0.01);
                               return std::optional(std::min(240, static_cast<int>(whole)));
                           }});
    const auto type_time = [](QLineEdit& box, const QString& text) {
        box.setText(text);
        box.setModified(true);
        emit box.editingFinished();
    };
    controls.set_dragged_range(10, 249, true);
    type_time(*controls.range_start_time, "1");
    EXPECT_EQ(controls.selected_frames(), (std::optional<std::pair<int, int>>{{30, 249}}));
    type_time(*controls.range_end_time, "2");
    EXPECT_EQ(controls.selected_frames(), (std::optional<std::pair<int, int>>{{30, 60}}));

    // A range moved later, its start first, then earlier, its end first: each
    // time stays in its own box while they are the wrong way round, also
    // where the tab sets the bounds again after each change (Metric Graphs;
    // the Bitrate Viewer does not). In frames, then in seconds.
    for (const bool bounds_again : {false, true}) {
        const QMetaObject::Connection bounds =
            QObject::connect(&controls, &FrameControls::range_changed, &controls, [&controls, bounds_again] {
                if (bounds_again) {
                    controls.set_bounds(0, 299);
                }
            });
        controls.set_dragged_range(60, 30, true);  // from right to left
        EXPECT_EQ(controls.range_start_spin->value(), 30);
        EXPECT_EQ(controls.range_start_time->text(), "0:00:01.000");
        type_time(*controls.range_start_time, "4.99");  // between frames 149 and 150: from 150
        EXPECT_EQ(controls.selected_frames(), (std::optional<std::pair<int, int>>{{60, 150}}));
        EXPECT_EQ(controls.range_start_spin->value(), 150);
        EXPECT_EQ(controls.range_end_time->text(), "0:00:02.000");
        type_time(*controls.range_end_time, "6");
        EXPECT_EQ(controls.selected_frames(), (std::optional<std::pair<int, int>>{{150, 180}}));
        type_time(*controls.range_end_time, "3");
        EXPECT_EQ(controls.selected_frames(), (std::optional<std::pair<int, int>>{{90, 150}}));
        type_time(*controls.range_start_time, "1");
        EXPECT_EQ(controls.selected_frames(), (std::optional<std::pair<int, int>>{{30, 90}}));

        controls.set_range_in_seconds(true);
        controls.set_dragged_seconds(5.5, 6.7, true);
        type_time(*controls.range_start_time, "20");
        EXPECT_EQ(controls.selected_seconds(), (std::optional<std::pair<double, double>>{{6.7, 20.0}}));
        type_time(*controls.range_end_time, "30");
        EXPECT_EQ(controls.selected_seconds(), (std::optional<std::pair<double, double>>{{20.0, 30.0}}));
        controls.set_range_in_seconds(false);
        QObject::disconnect(bounds);
    }
}

// One up-arrow click on each range box, from "—", is frames 0 to 0, and the
// table's statistics are then frame 0's alone: said only in the hint, it
// went unseen, and they were taken for the whole video's. The Series heading
// names the range, and the hint stands out, until it is cleared.
TEST_F(GraphPanelTest, ARangeIsNamedOnTheTableItself) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99}), "a", {}});
    QLabel& hint = stats_hint_label(panel);
    const QString plain_style = hint.styleSheet();
    EXPECT_EQ(table(panel).horizontalHeaderItem(0)->text(), "Series");
    range_start_spin(panel).stepUp();
    range_end_spin(panel).stepUp();
    EXPECT_EQ(table(panel).horizontalHeaderItem(0)->text(), "Series, frames 0 to 0");
    EXPECT_TRUE(stats_hint(panel).contains("frames 0 to 0")) << stats_hint(panel).toStdString();
    EXPECT_NE(hint.styleSheet(), plain_style);
    EXPECT_TRUE(hint.styleSheet().contains("font-weight: 600")) << hint.styleSheet().toStdString();
    clear_range_button(panel).click();
    EXPECT_EQ(table(panel).horizontalHeaderItem(0)->text(), "Series");
    EXPECT_EQ(hint.styleSheet(), plain_style);
}

TEST_F(GraphPanelTest, AFrameRangesStatisticsAndShading) {
    // Issue #17: frames 7 to 3 (either way round) typed into the range's own
    // boxes give their statistics in the table and are shaded on the graph;
    // one end alone is no range yet, and Go to frame leaves the range alone.
    // A run with none of the frames has none, and CVVDP no score for part of
    // a video. Clear range brings back the whole videos' table exactly.
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    const std::vector<float> a_vmaf{80, 82, 84, 86, 88, 90, 70, 60, 95, 99};
    panel.add_run({range_run("a.mkv", a_vmaf), "a", {}});
    panel.add_run({range_run("b.mkv", {50, 51, 52}), "b", {}});
    MetricPage& vmaf = page(panel, "vmaf");
    const std::vector<QStringList> whole = cell_texts(panel);

    range_start_spin(panel).setValue(7);
    EXPECT_FALSE(vmaf.chart().highlight());
    EXPECT_EQ(cell_texts(panel), whole);
    EXPECT_TRUE(clear_range_button(panel).isEnabled());
    range_end_spin(panel).setValue(3);
    EXPECT_TRUE(stats_hint(panel).contains("frames 3 to 7")) << stats_hint(panel).toStdString();
    frame_spin(panel).setValue(1);
    EXPECT_EQ(range_start_spin(panel).value(), 7);
    EXPECT_TRUE(stats_hint(panel).contains("frames 3 to 7")) << stats_hint(panel).toStdString();

    const MetricDefinition& spec = *find_metric("vmaf");
    const std::vector<double> in_range(a_vmaf.begin() + 3, a_vmaf.begin() + 8);
    const ScoreStats stats = compute_stats(in_range, spec.thresholds, spec.aggregation, spec.direction);
    const auto text = [&spec](std::optional<double> value) { return QString::fromStdString(spec.format_value(value)); };
    const std::vector<std::string> shown = shown_metrics(panel);
    const auto column_of = [&shown](std::string_view key) {
        return 1 + static_cast<int>(std::find(shown.begin(), shown.end(), key) - shown.begin());
    };
    const int details = details_column(panel);
    QTableWidget& cells = table(panel);
    ASSERT_EQ(cells.item(0, 0)->text(), "a");
    EXPECT_EQ(cells.item(0, column_of("vmaf"))->text(), text(aggregate_scores(in_range, spec.aggregation)));
    EXPECT_EQ(cells.item(0, details)->text(), text(stats.median));
    EXPECT_EQ(cells.item(0, details + 1)->text(), text(stats.stdev));
    EXPECT_EQ(cells.item(0, details + 2)->text(), text(stats.minimum));
    EXPECT_EQ(cells.item(0, details + 3)->text(), text(stats.maximum));
    EXPECT_EQ(cells.item(0, column_of("cvvdp"))->text(), "—");
    EXPECT_EQ(cells.item(1, column_of("vmaf"))->text(), "—");  // b's frames end at 2
    EXPECT_EQ(cells.item(1, details)->text(), "—");
    // Half a frame either side of frames 3 and 7.
    ASSERT_TRUE(vmaf.chart().highlight());
    EXPECT_NEAR(vmaf.chart().highlight()->first, 2.5 / 30, 1e-9);
    EXPECT_NEAR(vmaf.chart().highlight()->second, 7.5 / 30, 1e-9);

    clear_range_button(panel).click();
    EXPECT_FALSE(vmaf.chart().highlight());
    EXPECT_FALSE(clear_range_button(panel).isEnabled());
    EXPECT_EQ(range_start_spin(panel).value(), range_start_spin(panel).minimum());
    EXPECT_EQ(range_end_spin(panel).value(), range_end_spin(panel).minimum());
    EXPECT_EQ(cell_texts(panel), whole);
}

TEST_F(GraphPanelTest, AFrameRangeOnCvvdpsPageIsTheSecondsItIsIn) {
    // Frames 3 to 7 are in the seconds beginning at frames 3 and 6: their
    // statistics and shading; no whole-video score, in the table or the
    // exported image's.
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99}), "a", {}});
    MetricPage& cvvdp = page(panel, "cvvdp");
    range_start_spin(panel).setValue(3);
    range_end_spin(panel).setValue(7);
    const MetricDefinition& spec = *find_metric("cvvdp");
    const ScoreStats seconds =
        compute_stats(std::vector<double>{9.0, 8.0}, spec.thresholds, spec.aggregation, spec.direction);
    const int details = details_column(panel);
    EXPECT_EQ(table(panel).item(0, details)->text(), QString::fromStdString(spec.format_value(seconds.median)));
    EXPECT_TRUE(stats_hint(panel).contains("whole seconds")) << stats_hint(panel).toStdString();
    ASSERT_TRUE(cvvdp.chart().highlight());
    EXPECT_NEAR(cvvdp.chart().highlight()->first, 0.1, 1e-9);
    EXPECT_NEAR(cvvdp.chart().highlight()->second, 0.3, 1e-9);
    const auto [headers, rows] = export_table(panel);
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(std::get<2>(rows.front())[0], "—");
}

// Issue #222: a tab and a mean column for each metric some line has scores
// of, in the app's order, as Worst Frames and the graph export show them
// (scored_metrics): they come with the first line that has the metric and go
// with the last. The preferred metric (Settings' graph_metric) is shown when
// a line has it, the first shown otherwise, and stays preferred; with no
// line, its tab alone.
TEST_F(GraphPanelTest, TabsAndColumnsAreTheScoredMetrics) {
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    std::vector<std::string> chosen;
    QObject::connect(&panel, &GraphPanel::metric_changed, [&chosen](const QString& key) {
        chosen.push_back(key.toStdString());
    });
    const auto means = [&panel] {
        std::vector<std::string> headers;
        for (int column = 1; column < details_column(panel); ++column) {
            headers.push_back(table(panel).horizontalHeaderItem(column)->text().toStdString());
        }
        return headers;
    };
    const auto tab_texts = [&panel] {
        std::vector<std::string> texts;
        for (int index = 0; index < tabs(panel).count(); ++index) {
            texts.push_back(tabs(panel).tabText(index).toStdString());
        }
        return texts;
    };
    const auto current = [&panel] {
        return shown_metrics(panel).at(static_cast<std::size_t>(tabs(panel).currentIndex()));
    };
    panel.set_preferred_metric("psnr");
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"psnr"}));
    EXPECT_EQ(means(), (std::vector<std::string>{"PSNR"}));

    // VMAF and PSNR; then VMAF and CVVDP (a whole-video score), which goes
    // after PSNR, the registry's order, not the order lines came in.
    ComparisonResult a = vmaf_result("a.mkv", std::vector<float>(10, 90.0F));
    add_frames(a, "psnr", {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, std::vector<float>(10, 40.0F));
    panel.add_run({shared(std::move(a)), "a", {}});
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"vmaf", "psnr"}));
    EXPECT_EQ(tab_texts(), (std::vector<std::string>{"VMAF v0.6.1", "PSNR"}));
    EXPECT_EQ(means(), (std::vector<std::string>{"VMAF v0.6.1", "PSNR"}));
    EXPECT_EQ(current(), "psnr");
    panel.add_run({range_run("b.mkv", std::vector<float>(10, 80.0F)), "b", {}});
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"vmaf", "psnr", "cvvdp"}));
    EXPECT_EQ(means(), (std::vector<std::string>{"VMAF v0.6.1", "PSNR", "CVVDP"}));
    EXPECT_EQ(table(panel).item(0, 3)->text(), "—");  // a has no CVVDP
    EXPECT_TRUE(chosen.empty());

    // CVVDP chosen, then its only line removed: the first tab shown, the
    // choice kept, and shown again when a line brings it back.
    page(panel, "cvvdp");
    EXPECT_EQ(chosen, (std::vector<std::string>{"cvvdp"}));
    panel.remove_runs({id_of(panel, "b")});
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"vmaf", "psnr"}));
    EXPECT_EQ(means(), (std::vector<std::string>{"VMAF v0.6.1", "PSNR"}));
    EXPECT_EQ(current(), "vmaf");
    EXPECT_EQ(chosen.size(), 1u);
    panel.add_run({range_run("b.mkv", std::vector<float>(10, 80.0F)), "b", {}});
    EXPECT_EQ(current(), "cvvdp");
    ASSERT_NE(page(panel, "cvvdp").curve(id_of(panel, "b")), nullptr);

    // No line left: the preferred metric's tab alone, its page empty.
    panel.remove_runs({id_of(panel, "a"), id_of(panel, "b")});
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"cvvdp"}));
    EXPECT_EQ(means(), (std::vector<std::string>{"CVVDP"}));
    EXPECT_EQ(table(panel).rowCount(), 0);
    EXPECT_TRUE(page(panel, "cvvdp").curves().empty());
    EXPECT_EQ(metric_hint(panel), "Calculate metrics or import a run file to view graphs.");

    // A YUV metric's Y, U and V planes (MetricDefinition::plane_of): their
    // columns and tabs too only where a line has their scores, after their
    // metric. c has PSNR YUV alone; d its planes as well.
    const std::vector<int> frames{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    ComparisonResult c = vmaf_result("c.mkv", std::vector<float>(10, 85.0F));
    add_frames(c, "psnr_yuv", frames, std::vector<float>(10, 41.0F));
    ComparisonResult d = c;
    d.distorted = "d.mkv";
    for (const char* plane : {"psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"}) {
        add_frames(d, plane, frames, std::vector<float>(10, 42.0F));
    }
    panel.add_run({shared(std::move(c)), "c", {}});
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"vmaf", "psnr_yuv"}));
    panel.add_run({shared(std::move(d)), "d", {}});
    EXPECT_EQ(shown_metrics(panel),
              (std::vector<std::string>{"vmaf", "psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"}));
    EXPECT_EQ(means(), (std::vector<std::string>{"VMAF v0.6.1", "PSNR YUV avg. dB (6:1:1)", "PSNR Y", "PSNR U",
                                                 "PSNR V"}));
    EXPECT_EQ(table(panel).item(0, 3)->text(), "—");  // c has no Y plane
    EXPECT_EQ(table(panel).item(1, 3)->text(), "42.00");
    panel.remove_runs({id_of(panel, "d")});
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"vmaf", "psnr_yuv"}));
}

TEST_F(GraphPanelTest, AShiftDragAcrossTheGraphSelectsFrames) {
    // Shift+drag from frame 2 to frame 6 fills the range's two boxes and
    // shades the frames, leaving Go to frame as it was; a plain drag pans and
    // leaves the range as it is.
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_run({range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99}), "a", {}});
    MetricPage& vmaf = page(panel, "vmaf");
    ChartWidget& chart = vmaf.chart();
    chart.resize(800, 400);
    const int y = chart.plot_rect().center().y();
    const auto press_move_release = [&chart, y](double from, double to, Qt::KeyboardModifiers modifiers) {
        const QPointF start(chart.pixel_for_time(from), y);
        const QPointF end(chart.pixel_for_time(to), y);
        QMouseEvent press(QEvent::MouseButtonPress, start, start, Qt::LeftButton, Qt::LeftButton, modifiers);
        QMouseEvent move(QEvent::MouseMove, end, end, Qt::NoButton, Qt::LeftButton, modifiers);
        QMouseEvent release(QEvent::MouseButtonRelease, end, end, Qt::LeftButton, Qt::NoButton, modifiers);
        QCoreApplication::sendEvent(&chart, &press);
        QCoreApplication::sendEvent(&chart, &move);
        QCoreApplication::sendEvent(&chart, &release);
    };
    press_move_release(2 / 30.0, 6 / 30.0, Qt::ShiftModifier);
    EXPECT_EQ(range_start_spin(panel).value(), 2);
    EXPECT_EQ(range_end_spin(panel).value(), 6);
    EXPECT_EQ(frame_spin(panel).value(), 0);
    EXPECT_TRUE(stats_hint(panel).contains("frames 2 to 6")) << stats_hint(panel).toStdString();
    ASSERT_TRUE(chart.highlight());
    EXPECT_NEAR(chart.highlight()->first, 1.5 / 30, 1e-9);

    zoom(vmaf, 0.1, 0.1);
    press_move_release(0.12, 0.15, Qt::NoModifier);
    EXPECT_LT(in_view(vmaf).first, 0.1);  // panned
    EXPECT_EQ(range_end_spin(panel).value(), 6);
    EXPECT_TRUE(chart.highlight());
}
// A hidden panel (another tab in front) takes in its lines but draws them
// only once shown (GraphPanel::refresh_view); what it then shows is what a
// panel shown all along shows.
TEST_F(GraphPanelTest, AHiddenPanelShowsWhatAShownOneDoesOnceShown) {
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    GraphPanel always(&colors, test_session().writes(), exports, host);
    always.show();
    GraphPanel later(&colors, test_session().writes(), exports, host);
    const auto change = [](GraphPanel& panel) {
        ComparisonResult b = vmaf_result("b.mkv", {80.0F, 81.0F, 82.0F});
        add_frames(b, "psnr", {0, 1, 2}, {40.0F, 41.0F, 42.0F});
        panel.add_runs({{shared(vmaf_result("a.mkv", {90.0F, 91.0F, 92.0F})), "a", "a"},
                        {shared(b), "b", "b"},
                        {shared(vmaf_result("c.mkv", {70.0F, 71.0F, 72.0F})), "c", "c"}});
        panel.add_run({shared(vmaf_result("a.mkv", {60.0F, 61.0F, 62.0F})), "a", "a"});  // a's new result
        panel.remove_by_identities({"c"});
        panel.set_order({"b", "a"});
    };
    change(always);
    change(later);
    later.show();
    EXPECT_EQ(cell_texts(later), cell_texts(always));
    ASSERT_EQ(shown_metrics(later), (std::vector<std::string>{"vmaf", "psnr"}));
    for (const std::string key : {"vmaf", "psnr"}) {
        SCOPED_TRACE(key);
        EXPECT_EQ(line_values(page(later, key)), line_values(page(always, key)));
    }
    std::vector<std::vector<float>> vmaf_lines = line_values(page(later, "vmaf"));
    std::ranges::sort(vmaf_lines);  // a's new result: drawn in place of its first
    EXPECT_EQ(vmaf_lines, (std::vector<std::vector<float>>{{60.0F, 61.0F, 62.0F}, {80.0F, 81.0F, 82.0F}}));
}
// The keys' menu names the frame their readout shows, on a video longer than
// the chart is wide (3,000 frames on 800 px): read back from the menu's
// pixel, frame 1500 was offered as 1499 and 1501 as 1502. From an
// independent pass (Fable).
TEST_F(GraphPanelTest, TheKeysMenuNamesTheFrameAtTheCursor) {
    std::vector<float> values(3000, 95.0F);
    values[1503] = 30.0F;  // a dip three frames from where the cursor will be
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.add_runs({{shared(vmaf_result("long.mkv", values)), "long", {}}});
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().resize(800, 400);
    const auto press = [&vmaf](int key, Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
        QKeyEvent event(QEvent::KeyPress, key, modifiers);
        QCoreApplication::sendEvent(&vmaf.chart(), &event);
    };
    for (const int target : {1500, 1501, 777}) {
        press(Qt::Key_Home);
        for (int step = 0; step < target / 10; ++step) {
            press(Qt::Key_Right, Qt::ShiftModifier);
        }
        for (int step = 0; step < target % 10; ++step) {
            press(Qt::Key_Right);
        }
        const QString read = readout(vmaf);
        QStringList items;
        QTimer::singleShot(0, [&items] {
            if (auto* menu = qobject_cast<QMenu*>(QApplication::activePopupWidget())) {
                for (const QAction* action : menu->actions()) {
                    items << action->text();
                }
                menu->close();
            }
        });
        QContextMenuEvent keyboard_menu(QContextMenuEvent::Keyboard, vmaf.chart().rect().center(),
                                        vmaf.chart().mapToGlobal(vmaf.chart().rect().center()));
        QCoreApplication::sendEvent(&vmaf.chart(), &keyboard_menu);
        ASSERT_FALSE(items.isEmpty());
        EXPECT_TRUE(read.contains(QRegularExpression(QStringLiteral("frame +%1 ").arg(target)))) << read.toStdString();
        EXPECT_EQ(items.front(), QStringLiteral("Show frame %1 in Video Compare").arg(target));
    }
}

// Tab goes on from the graph's Save button to the chart and the Go to frame
// row: the metrics' tab widget, its bar hidden for the pills, was a Tab
// stop that could not take the focus, and Tab stayed on the Save button.
// From an independent pass (Fable).
TEST_F(GraphPanelTest, TabReachesTheChart) {
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* panel_owned = new GraphPanel(&colors, test_session().writes(), exports, host);
    GraphPanel& panel = *panel_owned;
    layout->addWidget(panel_owned);
    window.resize(1200, 900);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    panel.add_runs({{shared(vmaf_result("a.mkv", {80.0F, 81.0F, 82.0F, 83.0F})), "a", {}}});
    QApplication::processEvents();
    MetricPage& vmaf = page(panel, "vmaf");
    for (const bool chart_takes_focus : {true, false}) {
        if (!chart_takes_focus) {
            vmaf.chart().setFocusPolicy(Qt::NoFocus);  // as before the graphs' keys
        }
        QWidget* start = nullptr;
        for (QWidget* widget : panel.findChildren<QWidget*>()) {
            if (widget->inherits("vml::app::TabPills")) {
                start = widget;
            }
        }
        ASSERT_NE(start, nullptr);
        start->setFocus(Qt::TabFocusReason);
        QApplication::processEvents();
        std::vector<QWidget*> seen;
        for (int press = 0; press < 5; ++press) {
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
            QApplication::processEvents();
            seen.push_back(QApplication::focusWidget());
        }
        if (chart_takes_focus) {
            EXPECT_NE(std::find(seen.begin(), seen.end(), &vmaf.chart()), seen.end()) << "Tab never reached the chart";
        }
        EXPECT_NE(seen[1], seen[2]) << "Tab stayed where it was";
    }
}

// A metric's page built when first shown has its graph in Tab's order where
// it is read, right after the graph's Save button, as the first page's is:
// made after the window, it came last, after the status line.
TEST_F(GraphPanelTest, APageBuiltLaterHasItsGraphAfterSaveGraphInTabOrder) {
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* panel_owned = new GraphPanel(&colors, test_session().writes(), exports, host);
    GraphPanel& panel = *panel_owned;
    layout->addWidget(panel_owned);
    window.resize(1200, 900);
    window.show();
    ComparisonResult result = vmaf_result("a.mkv", {80.0F, 81.0F, 82.0F, 83.0F});
    add_frames(result, "psnr", {0, 1, 2, 3}, {40.0F, 41.0F, 42.0F, 43.0F});
    panel.add_runs({{shared(std::move(result)), "a", {}}});
    QApplication::processEvents();
    for (const std::string key : {"vmaf", "psnr"}) {  // the first page, then one built now
        SCOPED_TRACE(key);
        QWidget* chart = &page(panel, key).chart();
        QWidget* before = chart->previousInFocusChain();
        while (before != chart && ((before->focusPolicy() & Qt::TabFocus) == 0 || !before->isVisible())) {
            before = before->previousInFocusChain();
        }
        const auto* button = qobject_cast<QAbstractButton*>(before);
        ASSERT_NE(button, nullptr) << before->metaObject()->className();
        EXPECT_EQ(button->text().toStdString(), "Save graph");
    }
}

// The chart keeps the focus while the metric tabs are laid out again (a run
// that brings a metric the graphs didn't have): the page stays, and so does
// the focus on its chart, ringed if it was, with its keys still working.
TEST_F(GraphPanelTest, TheChartKeepsTheFocusWhenARunAddsAMetric) {
    keyboard::install();
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* panel_owned = new GraphPanel(&colors, test_session().writes(), exports, host);
    GraphPanel& panel = *panel_owned;
    layout->addWidget(panel_owned);
    window.resize(1200, 900);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    panel.add_runs({{shared(vmaf_result("a.mkv", {80.0F, 81.0F, 82.0F, 83.0F})), "a", {}}});
    QApplication::processEvents();
    MetricPage& vmaf = page(panel, "vmaf");
    vmaf.chart().setFocus(Qt::TabFocusReason);
    QApplication::processEvents();
    ASSERT_EQ(QApplication::focusWidget(), &vmaf.chart());
    ASSERT_TRUE(keyboard::focus_visible());
    ComparisonResult with_psnr = vmaf_result("b.mkv", {70.0F, 71.0F, 72.0F, 73.0F});
    add_frames(with_psnr, "psnr", {0, 1, 2, 3}, {40.0F, 41.0F, 42.0F, 43.0F});
    panel.add_runs({{shared(with_psnr), "b", {}}});
    QApplication::processEvents();
    EXPECT_EQ(&page(panel, "vmaf"), &vmaf);
    EXPECT_EQ(QApplication::focusWidget(), &vmaf.chart());
    EXPECT_TRUE(keyboard::focus_visible());
    keyboard::set_focus_visible(false);
}

// Switching metrics moves nothing: one video scored with many metrics, its
// name long, in a window of a laptop's and a desktop's width. The table's
// columns differ by metric (its thresholds, its Lows or Highs), so some
// metrics' tables are wider than the card and others not; the table and the
// chart below it stayed put for some switches and jumped 14 px for others,
// as the table's height followed its sideways scroll bar. And the chart's
// height changed: XPSNR's and CVVDP's note under the graph took a line the
// others gave back, and each page's readout was as tall as its own text
// (CVVDP's seconds have no other metrics' columns). The readout now floats
// over the chart while it reads a frame, as tall as its own text: it takes
// no room from the chart, and never reaches past the plot.
TEST_F(GraphPanelTest, SwitchingMetricsMovesNothing) {
    const std::vector<int> frames{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::string name = "Example Feature Title (2019) 2160p UHD x265 HEVC 10-bit CRF 19.5";
    ComparisonResult run = vmaf_result(name + ".mkv", std::vector<float>(10, 93.0F));
    for (const char* key : {"vmaf_neg", "vmaf_v1", "psnr", "ssim", "xpsnr", "ssimulacra2", "butteraugli"}) {
        add_frames(run, key, frames, std::vector<float>(10, 0.9F));
    }
    run.metric_results.add(SequenceMetricResult{"cvvdp", 8.75, current_ffmpeg_provenance("cvvdp", "9.0.1"),
                                                {0, 3, 6}, {0.0, 0.1, 0.2}, {8.5F, 9.0F, 8.0F}});
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    // Windows' own font, where there is one: Qt's offscreen platform's
    // stand-in has widths no window has. Taken out again after the window:
    // it stays for every later test in the program otherwise.
    struct WindowsFont {
        ~WindowsFont() {
            if (id >= 0) {
                QFontDatabase::removeApplicationFont(id);
            }
        }
        const int id = QFontDatabase::addApplicationFont("C:/Windows/Fonts/segoeui.ttf");
    } const segoe;
    QWidget window;
    if (segoe.id >= 0) {
        window.setFont(QFont(QFontDatabase::applicationFontFamilies(segoe.id).value(0), 9));
    }
    auto* layout = new QVBoxLayout(&window);
    auto* panel_owned = new GraphPanel(&colors, test_session().writes(), exports, host);
    GraphPanel& panel = *panel_owned;
    layout->addWidget(panel_owned);
    window.show();
    panel.add_runs({{shared(std::move(run)), QString::fromStdString(name), {}}});
    const std::vector<std::string> keys = shown_metrics(panel);
    ASSERT_EQ(keys.size(), 9u);
    // Laid out, not painted: the layouts' requests, each of which may post
    // the next, and the table's scroll bars' queued showing or hiding.
    const auto settle = [] {
        for (int round = 0; round < 3; ++round) {
            QCoreApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
            QCoreApplication::sendPostedEvents(nullptr, QEvent::MetaCall);
        }
    };
    // Two widths by the tables as this PC's fonts lay them out: in one the
    // narrowest metric's fits and the widest's scrolls, in the other all fit.
    window.resize(1600, 900);
    int narrowest = std::numeric_limits<int>::max();
    int widest = 0;
    for (const std::string& key : keys) {
        page(panel, key);
        settle();
        narrowest = std::min(narrowest, table(panel).horizontalHeader()->length());
        widest = std::max(widest, table(panel).horizontalHeader()->length());
    }
    const int around = window.width() - table(panel).viewport()->width();
    const int some_scroll = (narrowest + widest) / 2 + around;
    ASSERT_GT(widest - narrowest, 2);
    std::set<bool> scroll_bar_shown;
    for (const int width : {some_scroll, widest + around}) {
        SCOPED_TRACE(width);
        window.resize(width, 900);
        // Where the parts are with each metric chosen, in the window's
        // pixels: with the hint under the chart, then with a frame's readout.
        std::vector<std::array<int, 10>> placed;
        int tallest_readout = 0;
        for (const std::string& key : keys) {
            MetricPage& shown = page(panel, key);
            for (const bool readout : {false, true}) {
                if (readout) {
                    shown.show_frame(5);
                }
                settle();
                const QRect stats(table(panel).mapTo(&window, QPoint(0, 0)), table(panel).size());
                const QLabel& hint = stats_hint_label(panel);
                const QFrame& area = readout_panel(shown);
                placed.push_back({stats.y(), stats.height(), hint.mapTo(&window, QPoint(0, 0)).y(), hint.height(),
                                  shown.chart().mapTo(&window, QPoint(0, 0)).y(), shown.chart().height(),
                                  readout ? area.mapTo(&window, QPoint(0, 0)).y() : 0, readout ? area.height() : 0,
                                  metric_hint_label(panel).mapTo(&window, QPoint(0, 0)).y(),
                                  metric_hint_label(panel).height()});
            }
            // The readout's panel within the plot, its text within the panel.
            EXPECT_TRUE(plot(shown).contains(readout_panel(shown).geometry())) << key;
            EXPECT_LE(readout_height(shown) + 2, readout_panel(shown).height()) << key;
            // Every metric's note says what it measures, as Add/remove
            // metrics does; XPSNR's and CVVDP's go on with how to read their
            // graphs. On one line: cut where it is longer, whole in its tooltip.
            const QString note = metric_hint(panel);
            EXPECT_TRUE(note.startsWith(metric_tip(key).section(QStringLiteral("\n\n"), 0, 0))) << key;
            EXPECT_EQ(note.contains(QStringLiteral("∞ is plotted")), key == "xpsnr") << key;
            EXPECT_EQ(note.contains(QStringLiteral("JOD of each second")), key == "cvvdp") << key;
            const ElidedLabel& note_label = metric_hint_label(panel);
            if (note_label.text() != note) {
                EXPECT_EQ(note_label.toolTip(), note) << key;
            }
            tallest_readout = std::max(tallest_readout, readout_height(shown));
            if (width == some_scroll) {
                scroll_bar_shown.insert(table(panel).horizontalScrollBar()->isVisible());
            }
        }
        // Each state as the first metric's in the same state, but for the readout's own height (its text's):
        // it floats over the chart only while it reads a frame (hidden before), and nothing else moves.
        for (std::size_t i = 2; i < placed.size(); ++i) {
            std::array<int, 10> here = placed[i];
            here[7] = placed[i % 2][7];
            EXPECT_EQ(here, placed[i % 2])
                << "table top, height; hint top, height; chart top, height; readout top, height; note top, height with "
                << keys[i / 2] << (i % 2 == 1 ? ", its readout shown" : "") << " (first " << keys[0] << ")";
        }
        // No readout reaches past the plot: the tallest is within the chart's height.
        EXPECT_LE(tallest_readout, placed[0][5]);
    }
    EXPECT_EQ(scroll_bar_shown.size(), 2u) << "no metric's table scrolled, or every one's did";
}

// With nothing scored the tab names no metric (#320, #321), and so neither
// does the note under the graph that no line has the page's metric. A
// Butteraugli page looked at, its line removed and another run started: the
// note said "No Butteraugli data among the currently visible series" under
// "Graphs appear here as each metric's scores arrive."
TEST_F(GraphPanelTest, WithNothingScoredNoNoteNamesAMetric) {
    const std::vector<int> frames{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    GraphRig rig;
    GraphPanel& panel = rig.panel;
    panel.set_preferred_metric("butteraugli");
    ComparisonResult first = vmaf_result("crf20.mkv", std::vector<float>(10, 90.0F));
    add_frames(first, "butteraugli", frames, std::vector<float>(10, 0.9F));
    panel.add_run({shared(std::move(first)), "crf20", {}});
    EXPECT_TRUE(no_data_note(page(panel, "butteraugli")).isHidden());
    // The pills say what they are, as Worst Frames' do (KI-40): "Metric".
    const auto* label = panel.findChild<QLabel*>("graphMetricLabel");
    ASSERT_NE(label, nullptr);
    EXPECT_EQ(label->text(), "Metric");
    EXPECT_TRUE(label->isVisible());

    // Its line removed (Remove all), then the next run's line, before any
    // scores: the page kept, empty, naming nothing.
    panel.remove_runs({id_of(panel, "crf20")});
    EXPECT_EQ(shown_metrics(panel), (std::vector<std::string>{"butteraugli"}));
    EXPECT_TRUE(page(panel, "butteraugli").curves().empty());
    EXPECT_TRUE(no_data_note(page(panel, "butteraugli")).isHidden());
    EXPECT_EQ(metric_hint(panel), "Calculate metrics or import a run file to view graphs.");
    EXPECT_FALSE(label->isVisible());  // no pills, nothing to label
    panel.set_run_active(true);
    ComparisonResult next;
    next.source = "source.mkv";
    next.distorted = "crf22.mkv";
    next.fps = 30.0;
    panel.add_run({shared(std::move(next)), "crf22", {}});
    EXPECT_TRUE(no_data_note(page(panel, "butteraugli")).isHidden());
    EXPECT_EQ(metric_hint(panel), "Graphs appear here as each metric's scores arrive.");

    // A page that names its metric still says when no line has its data.
    MetricPage alone(*find_metric("butteraugli"));
    SeriesEntry entry;
    entry.result = shared(vmaf_result("crf24.mkv", std::vector<float>(10, 90.0F)));
    entry.label = "crf24";
    alone.set_curve(1, entry);
    EXPECT_FALSE(no_data_note(alone).isHidden());
    EXPECT_TRUE(no_data_note(alone).text().contains("Butteraugli"));
    alone.set_metric_named(false);
    EXPECT_TRUE(no_data_note(alone).isHidden());
    alone.set_metric_named(true);
    EXPECT_FALSE(no_data_note(alone).isHidden());
}

// The metrics' bar is at the tab's top, above Series and statistics, as Worst Frames' is (one place on every
// tab to change the metric in focus), and first in reading order: Tab goes from it to the statistics, then
// the graph's Save. With nothing scored it is hidden whole, not left empty.
TEST_F(GraphPanelTest, TheMetricBarIsAtTheTopAndFirstToTab) {
    GraphRig rig({1200, 800});
    GraphPanel& panel = rig.panel;
    QWidget* bar = panel.findChild<QWidget*>("graphMetricBar");
    ASSERT_NE(bar, nullptr);
    EXPECT_FALSE(bar->isVisible());  // nothing scored
    panel.add_run({shared(vmaf_result("a.mkv", {90.0F, 80.0F})), "a", {}});
    QApplication::processEvents();
    EXPECT_TRUE(bar->isVisible());
    QTableWidget& stats = table(panel);
    EXPECT_LT(bar->mapTo(&panel, QPoint()).y(), stats.mapTo(&panel, QPoint()).y());
    const std::vector<QWidget*> stops = dev::tab_stops(&panel);
    ASSERT_GE(stops.size(), 3U);
    EXPECT_NE(qobject_cast<TabPills*>(stops[0]), nullptr) << "the metrics' pills first";
    EXPECT_EQ(stops[1], &stats);
    EXPECT_EQ(stops[2]->accessibleName(), "Save graph");
}

}  // namespace
}  // namespace vml::app