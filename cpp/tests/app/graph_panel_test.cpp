// Metric Graphs. Follow a run from its first scores to the visible lines,
// frame selection, statistics and exports the user sees.
#include "dev_tools.h"
#include "graph_fixtures.h"
#include "keyboard.h"
#include "metric_list.h"
#include "reference.h"
#include "test_names.h"
#include "test_scopes.h"
#include "theme.h"
#include "vml/csv_rows.h"
#include "vml/metric_presentation.h"
#include "vml/platform/paths.h"
#include "vml/platform/system.h"
#include "vml/run_file.h"
#include "window_helpers.h"

#include <QApplication>
#include <QContextMenuEvent>
#include <QFontDatabase>
#include <QFontMetrics>
#include <QHeaderView>
#include <QImage>
#include <QLayout>
#include <QMouseEvent>
#include <QScrollBar>
#include <QSignalSpy>
#include <QSplitter>
#include <QTest>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <tuple>
#include <vector>
#include <nlohmann/json.hpp>

namespace vml::app {
namespace {

using Json = nlohmann::json;
using GraphRun = GraphPanel::Run;
using Scores = std::vector<float>;
using Keys = std::vector<std::string>;
const QStringList statistics{"Statistics as CSV...", "Statistics as JSON..."};

void type_time(QLineEdit* box, const QString& text, bool enter = true) {
    box->setText(text);
    box->setModified(true);
    if (enter) emit box->returnPressed();
    emit box->editingFinished();
}

std::vector<QStringList> cells(const QTableWidget& table) {
    std::vector<QStringList> rows;
    for (int row = 0; row < table.rowCount(); ++row) {
        auto& fields = rows.emplace_back();
        for (int column = 0; column < table.columnCount(); ++column) {
            const auto* cell = table.item(row, column);
            fields << (cell ? cell->text() : QString());
        }
    }
    return rows;
}

QStringList titles(const QMenu& menu) {
    QStringList items;
    for (const auto* action : menu.actions()) {
        if (!action->isSeparator()) items << action->text();
    }
    return items;
}

class GraphTest : public GraphPanelTest, protected GraphPanelTest::Graph {
protected:
    GraphTest() { panel.show(); }
    QSpinBox& frame = *controls.frame_spin;
    QSpinBox& first_frame = *controls.range_start_spin;
    QSpinBox& last_frame = *controls.range_end_spin;
    QPushButton& clear = *controls.clear_range_button;

    static GraphRun run(const std::string& name, const Scores& scores, const std::string& identity = {}) {
        return {shared(vmaf_result(name + ".mkv", scores)), QString::fromStdString(name), identity};
    }
    static GraphRun sample() {
        return {range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99}), "a", {}};
    }
    static void expect_shading(const ChartWidget& chart, double first, double last) {
        const auto bounds = chart.highlight();
        ASSERT_TRUE(bounds);
        EXPECT_NEAR(bounds->first, first, 1e-9);
        EXPECT_NEAR(bounds->second, last, 1e-9);
    }
};

TEST_F(GraphTest, TablesAndReadoutsMatchTheReference) {
    const auto reference = test::load_reference("graph.json");
    for (const auto& item : test::rows(reference, "runs", 3)) {
        panel.add_run({shared(test::result_from(item.at("result"))), QString::fromStdString(item.at("label")), {}});
    }
    for (const auto& item : test::rows(reference, "pages", 6)) {
        const std::string key = item.at("key");
        SCOPED_TRACE(key);
        auto& metric = show(key);
        metric.chart().resize(800, 400);
        const auto& expected = item.at("table");
        ASSERT_EQ(stats.rowCount(), static_cast<int>(expected.at("cells").size()));
        ASSERT_EQ(stats.columnCount(), static_cast<int>(expected.at("headers").size()));
        for (int column = 0; column < stats.columnCount(); ++column) {
            SCOPED_TRACE(column);
            const auto* header = stats.horizontalHeaderItem(column);
            ASSERT_NE(header, nullptr);
            if (column == stats.details_column()) {
                EXPECT_EQ(header->text(), has_harmonic_mean(key) ? "Harmonic" : "Median");
            }
            EXPECT_EQ(Json(header->text().toStdString()), expected.at("headers").at(column));
            for (int row = 0; row < stats.rowCount(); ++row) {
                const auto* cell = stats.item(row, column);
                EXPECT_EQ(cell ? Json(cell->text().toStdString()) : Json(),
                          expected.at("cells").at(row).at(column)) << row;
                if (column >= stats.details_column() && column < stats.columnCount() - 1) {
                    EXPECT_TRUE(cell && cell->font().bold()) << row;
                }
            }
        }
        EXPECT_EQ((Json{frame.minimum(), frame.maximum()}), item.at("frame_range"));
        for (const auto& read : item.at("readouts")) {
            SCOPED_TRACE(read.dump());
            panel.set_series_visible(id("b"), read.at("hidden").empty());
            if (read.contains("frame")) {
                metric.show_frame(read.at("frame").get<int>());
            } else {
                metric.on_hover(test::reference_number(read.at("x")), test::reference_number(read.at("y")));
            }
            EXPECT_EQ(readout(metric).toStdString(), read.at("text").get<std::string>());
        }
        panel.set_series_visible(id("b"), true);
    }
}

TEST_F(GraphTest, TabsAndMeansFollowAvailableScoresButOnlyUserChoicesChangeThePreference) {
    const std::map<std::string, QString> labels{
        {"vmaf", "VMAF v0.6.1"}, {"psnr", "PSNR"}, {"cvvdp", "CVVDP"}, {"psnr_yuv", "PSNR YUV avg. dB (6:1:1)"},
        {"psnr_yuv_y", "PSNR Y"}, {"psnr_yuv_u", "PSNR U"}, {"psnr_yuv_v", "PSNR V"}};
    QStringList choices;
    QObject::connect(&panel, &GraphPanel::metric_changed, [&](const QString& key) { choices << key; });
    // Read the current tab before show() could change it.
    const auto check = [&](const Keys& keys, const char* active, QStringList expected = {}) {
        SCOPED_TRACE(::testing::PrintToString(keys));
        ASSERT_EQ(tabs(), keys);
        ASSERT_EQ(strip.count(), static_cast<int>(keys.size()));
        EXPECT_EQ(stats.details_column(), 1 + strip.count());
        EXPECT_EQ(strip.tabText(strip.currentIndex()), labels.at(active));
        EXPECT_EQ(choices, expected);
        for (int i = 0; i < strip.count(); ++i) {
            const auto& label = labels.at(keys.at(i));
            EXPECT_EQ(strip.tabText(i), label);
            auto* header = stats.horizontalHeaderItem(i + 1);
            ASSERT_NE(header, nullptr);
            EXPECT_EQ(header->text(), label);
            EXPECT_EQ(header->font().bold(), i == strip.currentIndex());
        }
    };
    panel.set_preferred_metric("psnr");
    check({"psnr"}, "psnr");
    auto a = vmaf_result("a.mkv", Scores(10, 90));
    a.metric_results.add(test::scores("psnr", Scores(10, 40)));
    panel.add_run({shared(a), "a", {}});
    check({"vmaf", "psnr"}, "psnr");
    const GraphRun b{range_run("b.mkv", Scores(10, 80)), "b", {}};
    panel.add_run(b);
    check({"vmaf", "psnr", "cvvdp"}, "psnr");
    EXPECT_EQ(stats.item(0, 3)->text(), "—");
    show("cvvdp");
    check({"vmaf", "psnr", "cvvdp"}, "cvvdp", {"cvvdp"});
    panel.remove_runs({id("b")});
    check({"vmaf", "psnr"}, "vmaf", {"cvvdp"});
    panel.add_run(b);
    check({"vmaf", "psnr", "cvvdp"}, "cvvdp", {"cvvdp"});
    EXPECT_NE(show("cvvdp").curve(id("b")), nullptr);
    panel.remove_runs({id("a"), id("b")});
    check({"cvvdp"}, "cvvdp", {"cvvdp"});
    EXPECT_EQ(stats.rowCount(), 0);
    EXPECT_TRUE(show("cvvdp").curves().empty());
    EXPECT_EQ(note.full_text(), "Calculate metrics or import a run file to view graphs.");

    auto c = vmaf_result("c.mkv", Scores(10, 85));
    c.metric_results.add(test::scores("psnr_yuv", Scores(10, 41)));
    panel.add_run({shared(c), "c", {}});
    check({"vmaf", "psnr_yuv"}, "vmaf", {"cvvdp"});
    c.distorted = "d.mkv";
    for (const auto* key : {"psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"}) {
        c.metric_results.add(test::scores(key, Scores(10, 42)));
    }
    panel.add_run({shared(c), "d", {}});
    check({"vmaf", "psnr_yuv", "psnr_yuv_y", "psnr_yuv_u", "psnr_yuv_v"}, "vmaf", {"cvvdp"});
    EXPECT_EQ(stats.item(0, 3)->text(), "—");
    EXPECT_EQ(stats.item(1, 3)->text(), "42.00");
    panel.remove_runs({id("d")});
    check({"vmaf", "psnr_yuv"}, "vmaf", {"cvvdp"});
    emit stats.cellClicked(0, 2);
    check({"vmaf", "psnr_yuv"}, "psnr_yuv", {"cvvdp", "psnr_yuv"});
}

TEST_F(GraphTest, UnscoredGraphsHaveNoMetricName) {
    panel.set_preferred_metric("butteraugli");
    auto first = vmaf_result("crf20.mkv", Scores(10, 90));
    first.metric_results.add(test::scores("butteraugli", Scores(10, 0.9F)));
    panel.add_run({shared(first), "crf20", {}});
    const auto* label = panel.findChild<QLabel*>("graphMetricLabel");
    ASSERT_NE(label, nullptr);
    EXPECT_EQ(label->text(), "Metric");
    EXPECT_TRUE(label->isVisible());
    EXPECT_TRUE(no_data_note(show("butteraugli")).isHidden());
    panel.remove_runs({id("crf20")});
    ASSERT_EQ(tabs(), Keys{"butteraugli"});
    auto& empty = show("butteraugli");
    EXPECT_TRUE(empty.curves().empty());
    EXPECT_TRUE(no_data_note(empty).isHidden());
    EXPECT_FALSE(label->isVisible());
    EXPECT_EQ(empty.chart().accessibleName(), "Graph");
    EXPECT_EQ(note.full_text(), "Calculate metrics or import a run file to view graphs.");
    panel.set_run_active(true);
    auto next = test::comparison("source.mkv", "crf22.mkv", {});
    panel.add_run({shared(next), "crf22", {}});
    EXPECT_TRUE(no_data_note(show("butteraugli")).isHidden());
    EXPECT_EQ(note.full_text(), "Graphs appear here as each metric's scores arrive.");

    MetricPage named(*find_metric("butteraugli"));
    SeriesEntry entry;
    entry.result = run("crf24", Scores(10, 90)).result;
    entry.label = "crf24";
    named.set_curve(1, entry);
    EXPECT_TRUE(no_data_note(named).text().contains("Butteraugli"));
    for (bool visible : {true, false, true}) {
        named.set_metric_named(visible);
        EXPECT_EQ(no_data_note(named).isHidden(), !visible);
    }
}

TEST_F(GraphTest, TheReadoutBandAndExportFollowTheSameVisibleLines) {
    const auto a = run("a", Scores(10, 90), "row a");
    panel.add_runs({a, run("b", Scores(10, 80), "row b")});
    auto& vmaf = show();
    vmaf.chart().resize(800, 400);
    QSignalSpy changes(&panel, &GraphPanel::lines_changed);
    panel.add_run(a);
    panel.remove_by_identities({"missing"});
    EXPECT_EQ(changes.count(), 0);
    difference.setChecked(true);
    panel.add_run(run("a", Scores(10, 91), "row a"));
    EXPECT_EQ(changes.count(), 1);
    ASSERT_EQ(panel.runs().size(), 2U);
    EXPECT_EQ(stats.item(0, 1)->text(), "91.00");
    stats.selectAll();
    EXPECT_EQ(panel.selected_identities(), (Keys{"row a", "row b"}));

    const auto check = [&](QString labels, int delta = 0) {
        SCOPED_TRACE(labels.toStdString());
        const auto lines = readout(vmaf).split('\n');
        const bool pair = labels.size() == 2;
        ASSERT_EQ(lines.size(), 1 + labels.size() + int(pair));
        QString exported;
        const auto rows = legend().second;
        for (const auto& row : rows) exported += std::get<0>(row);
        EXPECT_EQ(exported, labels);
        for (qsizetype i = 0; i < labels.size(); ++i) {
            EXPECT_EQ(lines[i + 1].left(3), QStringLiteral("[%1]").arg(labels[i]));
        }
        EXPECT_EQ(difference.isEnabled(), pair);
        ASSERT_EQ(vmaf.chart().has_band(), pair);
        if (pair) {
            EXPECT_EQ(lines.last(), QStringLiteral("Δ (%1 − %2) = +%3.00").arg(labels[0]).arg(labels[1]).arg(delta));
            EXPECT_EQ(band_values(vmaf), Scores(10, static_cast<float>(delta)));
        } else {
            EXPECT_FALSE(readout(vmaf).contains("Δ"));
        }
        const auto bounds = QFontMetrics(shown_font(vmaf)).boundingRect(
            QRect(0, 0, 2000, 2000), Qt::AlignLeft | Qt::AlignTop, shown_readout(vmaf));
        EXPECT_LE(bounds.height() + 12, readout_height(vmaf));
    };
    ASSERT_TRUE(vmaf.show_frame(1));
    check("ab", 11);
    panel.add_run(run("c", Scores(10, 70)));
    vmaf.on_hover(5 / 30.0, 1000.0);
    check("abc");
    struct Toggle { int row; QString visible; int delta = 0; };
    const Toggle hover[] = {{2, "ab", 11}, {1, "a"}, {2, "ac", 21}, {1, "abc"}, {0, "bc", 10}, {2, "b"}};
    for (const auto& step : hover) {
        tick(step.row, step.visible.contains(QStringLiteral("abc").at(step.row)));
        check(step.visible, step.delta);
    }

    ASSERT_TRUE(vmaf.show_frame(3));
    tick(0, true);
    check("ab", 11);
    tick(0, false);
    check("b");
    for (int score : {60, 50}) {
        panel.add_run(run("d", Scores(10, static_cast<float>(score)), "row d"));
        check("bd", 80 - score);
        EXPECT_TRUE(readout(vmaf).contains(QString::number(score, 'f', 2)));
    }
    EXPECT_FALSE(readout(vmaf).contains("60.00"));
}

TEST_F(GraphTest, DifferencePairsSparseFramesAndInfiniteScoresOnEachPage) {
    auto a = vmaf_result("a.mkv", {90, 80, 70, 60});
    a.metric_results.add(test::scores("xpsnr", {INFINITY, INFINITY, 40, 41}));
    auto b = test::comparison("source.mkv", "b.mkv", {});
    add_frames(b, "vmaf", {0, 1, 3}, {85, 82, 50});
    add_frames(b, "xpsnr", {0, 1, 3}, {INFINITY, 30, 39});
    panel.add_runs({{shared(a), "a", {}}, {shared(b), "b", {}}, run("c", Scores(4, 50))});
    auto& vmaf = show();
    EXPECT_FALSE(difference.isEnabled());
    tick(2, false);
    EXPECT_TRUE(difference.isEnabled());
    EXPECT_FALSE(vmaf.chart().has_band());
    difference.setChecked(true);
    const auto check_band = [](MetricPage& page, const Scores& wanted) {
        SCOPED_TRACE(std::string(page.definition().key));
        ASSERT_TRUE(page.chart().has_band());
        const auto actual = band_values(page);
        ASSERT_EQ(actual.size(), wanted.size());
        for (std::size_t i = 0; i < wanted.size(); ++i) {
            EXPECT_TRUE(std::isnan(wanted[i]) ? std::isnan(actual[i]) : actual[i] == wanted[i])
                << "frame " << i << " expected " << wanted[i] << ", got " << actual[i];
        }
    };
    check_band(vmaf, {5, -2, NAN, 10});
    tick(2, true);
    EXPECT_FALSE(difference.isEnabled());
    EXPECT_FALSE(vmaf.chart().has_band());

    auto& xpsnr = show("xpsnr");  // Created after the toggle. Only a and b have scores.
    EXPECT_TRUE(difference.isEnabled());
    check_band(xpsnr, {0, NAN, NAN, 2});
    difference.setChecked(false);
    EXPECT_FALSE(xpsnr.chart().has_band());
}

class GraphExportTest : public GraphTest {
protected:
    const test::Folder folder;
    QString suggested;
    QString destination;
    std::function<void()> during_save;

    void SetUp() override {
        panel.dialogs.save_file = [this](const QString&, const QString& name, const QString&) {
            suggested = name;
            if (during_save) during_save();
            return destination.isEmpty() ? text_of(folder / name.toStdString()) : destination;
        };
    }
    QStringList menu_for(int row) {
        QMenu menu;
        stats_menu(menu, row);
        return titles(menu);
    }
    std::string saved() const { return platform::read_file(folder / suggested.toStdString()).value(); }
    // Compare the columns under test and reject a malformed trailing column too.
    Json csv_prefix(std::size_t count) const {
        const auto rows = csv_rows(saved());
        Json result = Json::array();
        for (const auto& row : rows) {
            EXPECT_EQ(row.fields.size(), rows.front().fields.size()) << row.line;
            if (row.fields.size() < count) return nullptr;
            result.push_back(Keys(row.fields.begin(), row.fields.begin() + count));
        }
        return result;
    }
    void save_difference() {
        exports.told.clear();
        save_delta();
        test_session().writes().wait_until_idle();
        QCoreApplication::sendPostedEvents();
    }
};

TEST_F(GraphExportTest, StatisticsUseTheVisibleRowsAtTheStartOfEachSave) {
    EXPECT_TRUE(menu_for(-1).isEmpty());
    save_statistics(false);
    EXPECT_TRUE(suggested.isEmpty());
    auto b = run("b", {85, 75}, "loaded-b");
    b.label = "b, saved";
    panel.add_runs({run("a", {90, 80}, "row-a"), b});
    EXPECT_EQ(menu_for(0), statistics);

    during_save = [&] { panel.add_run(run("c", {20, 10}, "row-c")); };
    save_statistics(false);
    during_save = {};
    EXPECT_EQ(suggested, "source_vmaf_statistics.csv");
    ASSERT_EQ(panel.runs().size(), 3U);
    EXPECT_EQ(csv_prefix(7), (Json{{"Series", "Mean", "Harmonic", "Median", "StDev", "Min", "Max"},
                                 {"a", "85.00", "84.71", "85.00", "5.00", "80.00", "90.00"},
                                 {"b, saved", "80.00", "79.69", "80.00", "5.00", "75.00", "85.00"}}));

    save_statistics(true);
    EXPECT_EQ(suggested, "source_vmaf_statistics.json");
    const auto data = Json::parse(saved());
    EXPECT_EQ(data.at("metric"), "vmaf");
    EXPECT_TRUE(data.at("frames").is_null());
    EXPECT_EQ(data.at("columns").at(0), "label");
    EXPECT_EQ(data.at("columns").at(1), "mean");
    EXPECT_EQ(data.at("columns").at(2), "harmonic_mean");
    EXPECT_EQ(data.at("columns").at(3), "median");
    Json summaries = Json::array();
    for (const auto& row : data.at("rows")) {
        EXPECT_EQ(row.size(), data.at("columns").size());
        summaries.push_back({row.at(0), row.at(1), row.at(3)});
    }
    EXPECT_EQ(summaries, (Json{{"a", 85, 85}, {"b, saved", 80, 80}, {"c", 15, 15}}));

    host.items = {"results", "graphs", "weak_segments"};
    host.exportable = {"row-a"};
    EXPECT_EQ(menu_for(0), QStringList{"Export this video's results, graphs and weak segments..."} + statistics);
    EXPECT_EQ(menu_for(1), statistics);
    EXPECT_EQ(menu_for(-1), statistics);
    host.items = {"results", "frames"};
    EXPECT_EQ(menu_for(0), QStringList{"Export this video's results and per-frame scores..."} + statistics);
    host.items.clear();
    QMenu menu;
    stats_menu(menu, 0);
    const QStringList disabled{"Export: nothing is checked in Settings > Storage > Exports include"};
    ASSERT_EQ(titles(menu), disabled + statistics);
    EXPECT_FALSE(menu.actions().first()->isEnabled());
    for (const auto* action : menu.actions().mid(1)) {
        if (!action->isSeparator()) {
            EXPECT_TRUE(action->isEnabled());
        }
    }
}

TEST_F(GraphExportTest, DifferenceUsesTheTwoLinesOnScreenWhenSaveWasClicked) {
    ComparisonResult c;
    add_frames(c, "psnr", {0, 1, 2}, {40, 40, 40});
    panel.add_runs({{shared(vmaf_result("a.mkv", {90, 80, 70})), "a (saved)", {}},
                    {shared(vmaf_result("b.mkv", {85, 82, 60})), "b (saved)", {}}, {shared(c), "c", {}}});
    EXPECT_EQ(menu_for(0), statistics);
    difference.setChecked(true);
    EXPECT_EQ(menu_for(0), statistics + QStringList{"Difference as CSV..."});
    save_difference();
    EXPECT_EQ(suggested, "a_minus_b.csv");
    EXPECT_EQ(csv_prefix(5), (Json{{"frame", "time_s", "vmaf", "vmaf_neg", "psnr"},
                                 {"0", "0.000000", "5.0", "", ""},
                                 {"1", "0.033333", "-2.0", "", ""},
                                 {"2", "0.066667", "10.0", "", ""}}));
    ASSERT_EQ(exports.told.size(), 1U);
    EXPECT_EQ(exports.told.front().files, QStringList{text_of(folder / "a_minus_b.csv")});

    difference.setChecked(false);
    EXPECT_EQ(menu_for(0), statistics);
    suggested.clear();
    save_delta();
    EXPECT_TRUE(suggested.isEmpty());
    difference.setChecked(true);
    destination = text_of(folder.write("file") / "a_minus_b.csv");
    save_difference();
    ASSERT_EQ(exports.told.size(), 1U);
    const auto& failed = exports.told.front();
    EXPECT_TRUE(failed.files.isEmpty());
    EXPECT_FALSE(failed.error.isEmpty());
    EXPECT_TRUE(failed.details.startsWith("Could not")) << failed.details.toStdString();

    destination = text_of(folder / "gone.csv");
    during_save = [&] { panel.remove_runs({id("b (saved)")}); };
    save_difference();
    EXPECT_EQ(platform::read_file(folder / "gone.csv"), platform::read_file(folder / "a_minus_b.csv"));
}

TEST_F(GraphExportTest, ImportAcceptsRunFilesAndUpdatesTheSameLine) {
    QString chosen;
    panel.dialogs.open_file = [&](const QString&, const QString& filter) {
        EXPECT_EQ(filter, "Run files (*.metrics.json)");
        return chosen;
    };
    QPushButton* import_button = nullptr;
    for (auto* button : panel.findChildren<QPushButton*>()) {
        EXPECT_NE(button->text(), "Add analysis results");
        if (button->text() == "Import run file...") import_button = button;
    }
    ASSERT_NE(import_button, nullptr);
    import_button->click();  // Cancel.
    EXPECT_TRUE(panel.empty());
    const auto path = folder / "saved.metrics.json";
    chosen = text_of(path);
    for (float score : {80.0F, 90.0F}) {
        save_run(vmaf_result("a.mkv", {score}), path, "saved");
        import_button->click();
        ASSERT_EQ(panel.runs().size(), 1U);
        EXPECT_EQ(panel.runs().front().identity, saved_run_identity(path));
        EXPECT_EQ(stats.item(0, 1)->text(), QString::number(score, 'f', 2));
    }
    chosen = text_of(folder.write("bad.metrics.json", "{"));
    import_button->click();
    EXPECT_EQ(panel.runs().size(), 1U);
    ASSERT_EQ(exports.failures.size(), 1U);
    EXPECT_EQ(exports.failures.front().first, "Not imported: bad.metrics.json");
}

TEST_F(GraphExportTest, ExportFolderIsReadAtEachSave) {
    const QString root = text_of(folder.path());
    std::string configured = root.toStdString();
    panel.dialogs = standard_dialogs(&panel, [&] { return configured; });
    EXPECT_EQ(path_of(panel.dialogs.export_folder()), folder.path());
    configured.clear();
    EXPECT_EQ(path_of(panel.dialogs.export_folder()), platform::home_directory() / "Documents");
    EXPECT_EQ(path_of(save_dialog_start("a.csv", root)), folder / "a.csv");
    const QString full = text_of(platform::home_directory() / "elsewhere" / "log.zip");
    EXPECT_EQ(save_dialog_start(full, root), full);
}

// Only the legend key can make a solid square this large, not the graph line.
bool has_key(const QImage& image, QRgb color) {
    std::vector<int> heights(static_cast<std::size_t>(image.width()));
    for (int y = 0; y < image.height(); ++y) {
        int width = 0;
        for (int x = 0; x < image.width(); ++x) {
            int& height = heights[static_cast<std::size_t>(x)];
            height = image.pixel(x, y) == color ? height + 1 : 0;
            width = height >= 8 ? width + 1 : 0;
            if (width == 8) return true;
        }
    }
    return false;
}

TEST_F(GraphExportTest, PngHasATitleAndAColourKeyAndUsesTheRightFilename) {
    panel.add_run({shared(vmaf_result("a.mkv", Scores(10, 95))), "encode-a", {}});
    QString asked;
    std::optional<QString> title = QStringLiteral("VMAF v0.6.1 vs time");
    panel.dialogs.ask_text = [&](const QString&, const QString&, const QString& initial) {
        asked = initial;
        return title;
    };
    save_png();
    EXPECT_EQ(asked, "VMAF v0.6.1 vs time");
    EXPECT_EQ(suggested, "encode-a_vmaf.png");
    const QString path = text_of(folder / suggested.toStdString());
    const QImage image(path);
    ASSERT_FALSE(image.isNull());
    EXPECT_TRUE(has_key(image, panel.look_of(*panel.runs().front().result).color.rgb()));
    title = QStringLiteral("x265 slow, CRF 20 against CRF 24");
    save_png();
    EXPECT_NE(QImage(path), image);
    title = QStringLiteral(" ");
    EXPECT_EQ(ask_graph_title(panel.dialogs, {}, "own"), QStringLiteral("own"));
    title.reset();
    suggested.clear();
    save_png();
    EXPECT_TRUE(suggested.isEmpty());

    title = QStringLiteral("VMAF v0.6.1 vs time");
    panel.add_run({shared(vmaf_result("b.mkv", Scores(10, 90))), "encode-b", {}});
    save_png();
    EXPECT_EQ(suggested, "source_vmaf.png");
    destination = text_of(folder.write("file") / "graph.png");
    exports.told.clear();
    save_png();
    ASSERT_EQ(exports.told.size(), 1U);
    EXPECT_TRUE(exports.told.front().files.isEmpty());
    EXPECT_EQ(exports.told.front().error, "Could not write " + destination);
}

TEST_F(GraphTest, PaletteRepeatsWithDashesAndCustomLooksReachTheChartAndExport) {
    std::vector<std::filesystem::path> paths;
    std::vector<GraphRun> runs;
    for (int index = 0; index < 11; ++index) {
        const auto name = "crf" + std::to_string(20 + index);
        paths.emplace_back(name + ".mkv");
        runs.push_back({shared(vmaf_result(name + ".mkv", Scores(10, 90))), {}, {}});
    }
    colors.set_list(std::nullopt, paths);
    panel.add_runs(runs);
    const auto rows = legend().second;
    ASSERT_EQ(rows.size(), 11U);
    EXPECT_EQ(std::get<1>(rows[0]), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::solid}));
    EXPECT_EQ(std::get<1>(rows[10]), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::dashed}));
    colors.pick(paths[1], std::nullopt, LineDash::dotted);
    EXPECT_EQ(std::get<1>(legend().second[1]).dash, LineDash::dotted);
    EXPECT_EQ(drawn(show(), id("crf21")).dash, LineDash::dotted);
    EXPECT_EQ(panel.render_export_image().toImage().pixelColor(1, 1), theme::chart_colours(false).background);
    exports.colours = theme::export_chart_colours("dark", "", "");
    EXPECT_EQ(panel.render_export_image().toImage().pixelColor(1, 1), theme::chart_colours(true).background);
}

TEST_F(GraphTest, CompactReadoutsUseShownNamesEvenOnNewPages) {
    panel.resize(1400, 900);
    const QString prefix = "Show - S01E03 - A Rather Long Episode Title - 1080p WEB-DL x265 10-bit CRF ";
    for (const auto& [crf, score] : {std::pair{"20", 90.0F}, std::pair{"22", 80.0F}}) {
        auto result = vmaf_result(std::string(crf) + ".mkv", {score});
        add_frames(result, "psnr", {0}, {score / 2});
        panel.add_run({shared(result), prefix + crf, crf});
    }
    auto& vmaf = show();
    vmaf.show_frame(0);
    panel.set_readout_style({.compact = true, .corner = ReadoutStyle::Corner::upper_left, .flip = false});
    const QString says = QStringLiteral("Frame 0   Time: 0:00:00.00\n[…CRF 20]  frame      0   %1\n"
                                       "[…CRF 22]  frame      0   %2\nΔ (…CRF 20 − …CRF 22) = %3");
    EXPECT_EQ(readout(vmaf), says.arg("VMAF v0.6.1=90.00", "VMAF v0.6.1=80.00", "+10.00"));
    readout_panel(vmaf).layout()->activate();
    EXPECT_LE(QFontMetrics(shown_font(vmaf)).horizontalAdvance(readout(vmaf).section('\n', -1)), readout_room(vmaf));
    auto& psnr = show("psnr");
    psnr.show_frame(0);
    EXPECT_EQ(readout(psnr), says.arg("PSNR=45.00", "PSNR=40.00", "+5.00"));
    panel.set_video_name_rule({.kind = VideoNameRule::Kind::full});
    ASSERT_TRUE(stats.item(0, 0) && stats.item(1, 0));
    EXPECT_EQ(stats.item(0, 0)->text(), prefix + "20");
    EXPECT_EQ(stats.item(1, 0)->text(), prefix + "22");
}

TEST_F(GraphTest, OnlyThePlotReplacesInfiniteXpsnr) {
    auto result = vmaf_result("a.mkv", {90, 90, 90, 90});
    add_frames(result, "xpsnr", {0, 1, 2, 3}, {110, INFINITY, NAN, INFINITY}, 10);
    panel.add_run({shared(result), "a", {}});
    auto& metric = show("xpsnr");
    const int line = id("a");
    const auto plotted = drawn(metric, line).values;
    ASSERT_EQ(plotted.size(), 4U);
    EXPECT_EQ(plotted[0], 110);
    EXPECT_EQ(plotted[1], static_cast<float>(infinity_plot_db));
    EXPECT_TRUE(std::isnan(plotted[2]));
    EXPECT_EQ(plotted[3], plotted[1]);
    ASSERT_NE(metric.curve(line), nullptr);
    EXPECT_TRUE(std::isinf(metric.curve(line)->values[1]));
    EXPECT_TRUE(std::isinf(metric.curve(line)->stats.maximum));
    const auto tip = [&] { return stats.item(0, 2)->toolTip(); };
    EXPECT_TRUE(tip().startsWith("2 of 4 frames scored infinity: XPSNR found no difference"));
    range(0, 1);
    EXPECT_TRUE(tip().startsWith("1 of 2 frames scored infinity: XPSNR"));
    range(0, 0);
    EXPECT_FALSE(tip().contains("infinity"));
}

TEST_F(GraphTest, CvvdpsSecondsAreDrawnAtTheirMiddles) {
    auto result = vmaf_result("a.mkv", {90, 90, 90, 90, 90, 90});
    result.metric_results.add(SequenceMetricResult{"cvvdp", 8.75, current_ffmpeg_provenance("cvvdp", "9.0.1"),
                                                  {0, 3, 6}, {0.0, 1.0, 2.0}, {8.5F, 9.0F, 8.0F}});
    panel.add_run({shared(result), "a", {}});
    const auto times = drawn(show("cvvdp"), id("a")).times;
    EXPECT_EQ(std::vector<double>(times.begin(), times.end()), (std::vector<double>{0.5, 1.5, 2.5}));
}

TEST_F(GraphTest, OnlyStandaloneRowsHaveALeadingRemoveMark) {
    host.rows = {"row a"};
    panel.add_runs({run("a", {80, 80}, "row a"), run("b", {85, 85}, "saved-file:b"), run("c", {80, 80})});
    const int remove = stats.columnCount() - 1;
    EXPECT_EQ(stats.horizontalHeader()->logicalIndex(0), remove);
    EXPECT_EQ(stats.horizontalHeader()->logicalIndex(1), 0);
    ASSERT_EQ(stats.item(0, 0)->text(), "a");
    EXPECT_TRUE(stats.item(0, remove)->text().isEmpty());
    EXPECT_TRUE(stats.item(0, remove)->toolTip().isEmpty());
    stats.resize(900, 200);
    stats.show();
    const auto click = [&](int row) {
        const auto mark = stats.visualItemRect(stats.item(row, remove));
        ASSERT_LT(mark.left(), stats.visualItemRect(stats.item(row, 0)).left());
        QTest::mouseClick(stats.viewport(), Qt::LeftButton, {}, mark.center());
    };
    click(0);
    EXPECT_EQ(panel.runs().size(), 3U);
    for (const auto* tip : {"Remove b from the graph", "Remove c from the graph"}) {
        ASSERT_GE(stats.rowCount(), 2);
        EXPECT_EQ(stats.item(1, remove)->toolTip(), tip);
        click(1);
    }
    ASSERT_EQ(panel.runs().size(), 1U);
    EXPECT_EQ(panel.runs().front().identity, "row a");
}

TEST_F(GraphTest, MissingScoresShowDashesAndStillExport) {
    for (const auto& [name, vmaf, psnr] : {std::tuple{"b", NAN, 44.0F}, std::tuple{"a", 90.0F, 40.0F}}) {
        auto result = vmaf_result(std::string(name) + ".mkv", Scores(10, vmaf));
        result.metric_results.add(test::scores("psnr", Scores(10, psnr)));
        panel.add_run({shared(result), name, {}});
    }
    show("psnr");
    show();
    ASSERT_EQ(stats.item(0, 0)->text(), "b");
    for (int column = stats.details_column(); column < stats.columnCount() - 1; ++column) {
        ASSERT_NE(stats.item(0, column), nullptr);
        EXPECT_EQ(stats.item(0, column)->text(), "—") << column;
    }
    const auto [headers, rows] = legend();
    ASSERT_EQ(rows.size(), 2U);
    for (const auto& [label, look, fields] : rows) EXPECT_EQ(fields.size() + 1, headers.size()) << label.toStdString();
    EXPECT_FALSE(panel.render_export_image().isNull());
}

TEST_F(GraphTest, HiddenAndVisiblePanelsAgreeAfterReorderingReplacingAndRemovingRuns) {
    GraphPanelTest::Graph later;
    auto b = vmaf_result("b.mkv", {80, 81, 82});
    b.metric_results.add(test::scores("psnr", {40, 41, 42}));
    const std::vector<GraphRun> initial{
        run("a", {90, 91, 92}, "a"), {shared(b), "b", "b"}, {shared(vmaf_result("a.mkv", {70, 71, 72})), "c", "c"}};
    for (auto* target : {&panel, &later.panel}) {
        SCOPED_TRACE(target->isVisible());
        const auto order = [&] {
            Keys keys;
            for (const auto& item : target->runs()) keys.push_back(item.identity);
            return keys;
        };
        target->add_runs(initial);
        target->set_order({"missing", "c", "c", "a"});
        EXPECT_EQ(order(), (Keys{"c", "a", "b"}));
        // The fallback picks c. Its repeated identity cannot remove a at that same path.
        target->remove_by_identities({"old", "c", "c"}, {"a.mkv", "a.mkv", "a.mkv"});
        EXPECT_EQ(order(), (Keys{"a", "b"}));
        target->add_run(run("c", {75, 76, 77}, "c"));
        target->remove_by_identities({"c"});
        target->set_order({"b", "a"});
        target->add_run(run("a", {60, 61, 62}, "a"));
        EXPECT_EQ(order(), (Keys{"b", "a"}));
    }
    later.panel.show();
    EXPECT_EQ(cells(later.stats), cells(stats));
    ASSERT_EQ(later.tabs(), (Keys{"vmaf", "psnr"}));
    for (const auto& key : later.tabs()) {
        EXPECT_EQ(line_values(later.show(key)), line_values(show(key))) << key;
    }
    EXPECT_EQ(line_values(later.show()), (std::vector<Scores>{{80, 81, 82}, {60, 61, 62}}));
}

TEST_F(GraphTest, TimeAndFrameNavigationUseTheLongestLineAndPanTheZoomedView) {
    EXPECT_EQ(FrameControls::parse_time("1:02.5"), 62.5);
    EXPECT_EQ(FrameControls::parse_time(" 0:01:02.500 "), 62.5);
    EXPECT_EQ(FrameControls::parse_time("62,25"), 62.25);
    EXPECT_EQ(FrameControls::parse_time("1:00:00"), 3600.0);
    for (const auto* bad : {"0.0405", "1:75", "1:60:00", ""}) EXPECT_FALSE(FrameControls::parse_time(bad)) << bad;
    EXPECT_EQ(FrameControls::time_text(80.0333333), "0:01:20.033");
    EXPECT_EQ(FrameControls::time_text(5576.279), "1:32:56.279");
    EXPECT_TRUE(controls.time_edit->isVisibleTo(&panel));
    EXPECT_TRUE(controls.range_start_time->isVisibleTo(&panel));
    panel.add_run(run("short", Scores(100, 90), "row short"));
    panel.add_run(run("long", Scores(3000, 80), "row long"));
    auto& vmaf = show();
    type_time(controls.time_edit, "0:00:05.000");
    EXPECT_EQ(frame.value(), 150);
    type_time(controls.range_start_time, "0:00:04.000");
    type_time(controls.range_end_time, "0:00:06.000");
    EXPECT_EQ(first_frame.value(), 120);
    EXPECT_EQ(last_frame.value(), 180);
    range(50, 150);
    expect_shading(vmaf.chart(), 49.5 / 30, 150.5 / 30);
    EXPECT_EQ(controls.range_end_time->text(), "0:00:05.000");
    clear.click();
    zoom(vmaf, 10, 10);
    frame.setValue(2400);
    EXPECT_DOUBLE_EQ(vmaf.chart().x_range().first, 75);
    EXPECT_DOUBLE_EQ(vmaf.chart().x_range().second, 85);
    frame.setValue(0);
    type_time(controls.time_edit, "1:20.017");
    EXPECT_EQ(frame.value(), 2400);
    type_time(controls.time_edit, "0:01:20.033");
    EXPECT_EQ(frame.value(), 2401);
    frame.setValue(2700);
    EXPECT_EQ(controls.time_edit->text(), "0:01:30.000");
    type_time(controls.time_edit, "nonsense");
    EXPECT_EQ(frame.value(), 2700);
}

TEST(FrameControls, TypingChangesOnlyOneEndpointEvenWhenTheTimesCross) {
    FrameControls boxes;
    boxes.set_bounds(0, 299);
    // Several frames share one recorded timestamp. A round trip would turn 249 into 240.
    boxes.set_timeline({[](int frame) { return std::optional(frame / 30.0); },
                        [](double seconds, bool after) {
                            const double f = seconds * 30;
                            const double whole = after ? std::ceil(f - 0.01) : std::floor(f + 0.01);
                            return std::optional(std::min(240, static_cast<int>(whole)));
                        }});
    auto* start = boxes.range_start_time;
    auto* end = boxes.range_end_time;
    const auto frames = [&](QLineEdit* box, const QString& text, int lo, int hi) {
        type_time(box, text, false);
        EXPECT_EQ(boxes.selected_frames(), std::make_pair(lo, hi)) << text.toStdString();
    };
    boxes.set_dragged_range(10, 249, true);
    frames(start, "1", 30, 249);
    frames(end, "2", 30, 60);
    for (bool refresh : {false, true}) {
        SCOPED_TRACE(refresh);
        const auto bounds = QObject::connect(&boxes, &FrameControls::range_changed, [&] {
            if (refresh) boxes.set_bounds(0, 299);
        });
        boxes.set_dragged_range(60, 30, true);
        EXPECT_EQ(boxes.range_start_spin->value(), 30);
        EXPECT_EQ(start->text(), "0:00:01.000");
        frames(start, "4.99", 60, 150);
        EXPECT_EQ(boxes.range_start_spin->value(), 150);
        EXPECT_EQ(end->text(), "0:00:02.000");
        frames(end, "6", 150, 180);
        frames(end, "3", 90, 150);
        frames(start, "1", 30, 90);
        boxes.set_range_in_seconds(true);
        boxes.set_dragged_seconds(5.5, 6.7, true);
        type_time(start, "20", false);
        EXPECT_EQ(boxes.selected_seconds(), std::make_pair(6.7, 20.0));
        type_time(end, "30", false);
        EXPECT_EQ(boxes.selected_seconds(), std::make_pair(20.0, 30.0));
        boxes.set_range_in_seconds(false);
        QObject::disconnect(bounds);
    }
}

TEST_F(GraphTest, TimesAndFramesFilterTheSameRowsUntilCleared) {
    panel.add_runs({sample(), {range_run("b.mkv", {50, 51, 52}), "b", {}}});
    auto& chart = show().chart();
    auto* start = controls.range_start_time;
    auto* end = controls.range_end_time;
    const auto plain = hint.styleSheet();
    const auto whole = cells(stats);
    EXPECT_EQ(stats.horizontalHeaderItem(0)->text(), "Series");
    first_frame.stepUp();
    last_frame.stepUp();
    EXPECT_EQ(stats.horizontalHeaderItem(0)->text(), "Series, frames 0 to 0");
    EXPECT_TRUE(hint.full_text().contains("frames 0 to 0"));
    EXPECT_NE(hint.styleSheet(), plain);
    EXPECT_TRUE(hint.styleSheet().contains("font-weight: 600"));
    clear.click();
    EXPECT_EQ(stats.horizontalHeaderItem(0)->text(), "Series");
    EXPECT_EQ(hint.styleSheet(), plain);

    // VMAF 86, 88, 90, 70, 60. CVVDP has no partial score. b ends at frame 2.
    const auto check_and_clear = [&](int from, int to) {
        SCOPED_TRACE(from);
        EXPECT_EQ(first_frame.value(), from);
        EXPECT_EQ(last_frame.value(), to);
        EXPECT_EQ(controls.selected_frames(), std::make_pair(3, 7));
        EXPECT_TRUE(hint.full_text().contains("frames 3 to 7"));
        expect_shading(chart, 2.5 / 30, 7.5 / 30);
        const auto rows = cells(stats);
        EXPECT_EQ(rows.size(), 2U);
        if (rows.size() == 2) {
            EXPECT_EQ(rows[0].mid(0, 8), (QStringList{"a", "78.80", "—", "76.89", "86.00", "11.77", "60.00", "90.00"}));
            EXPECT_EQ(rows[1].value(1), "—");
            EXPECT_EQ(rows[1].value(stats.details_column()), "—");
        }
        clear.click();
        EXPECT_FALSE(chart.highlight());
        EXPECT_FALSE(clear.isEnabled());
        EXPECT_EQ(first_frame.value(), first_frame.minimum());
        EXPECT_EQ(last_frame.value(), last_frame.minimum());
        EXPECT_EQ(cells(stats), whole);
    };
    first_frame.setValue(7);
    EXPECT_FALSE(chart.highlight());
    EXPECT_EQ(cells(stats), whole);
    EXPECT_TRUE(clear.isEnabled());
    last_frame.setValue(3);
    EXPECT_TRUE(hint.full_text().contains("frames 3 to 7"));
    frame.setValue(1);  // Navigation leaves the reversed endpoints alone.
    check_and_clear(7, 3);

    type_time(start, "0:00:00.100");
    EXPECT_FALSE(chart.highlight());
    type_time(end, "0.234");
    EXPECT_EQ(start->text(), "0:00:00.100");
    EXPECT_EQ(end->text(), "0:00:00.233");
    check_and_clear(3, 7);

    range(2, 4);
    EXPECT_EQ(start->text(), "0:00:00.067");
    EXPECT_EQ(end->text(), "0:00:00.133");
    range(0, 1);  // Retyping must change both endpoints of an existing selection.
    ASSERT_EQ(controls.selected_frames(), std::make_pair(0, 1));
    type_time(start, "0:00:00.067");
    type_time(end, "0:00:00.133");
    EXPECT_EQ(first_frame.value(), 2);
    EXPECT_EQ(last_frame.value(), 4);
    clear.click();
    type_time(start, "0:00:00.040");
    type_time(end, "0:00:00.060");
    EXPECT_FALSE(chart.highlight());
    EXPECT_EQ(first_frame.value(), first_frame.minimum());
    EXPECT_TRUE(clear.isEnabled());
    clear.click();
    EXPECT_TRUE(start->text().isEmpty());
    EXPECT_TRUE(end->text().isEmpty());
}

TEST_F(GraphExportTest, CvvdpRangeUsesWholeSecondsButHasNoWholeVideoScore) {
    panel.add_run(sample());
    // Select 7 before changing pages. CVVDP's last second starts at 6.
    range(3, 7);
    auto& chart = show("cvvdp").chart();
    EXPECT_EQ(stats.item(0, stats.details_column())->text(), "8.500");
    EXPECT_TRUE(hint.full_text().contains("whole seconds"));
    expect_shading(chart, 0.1, 0.3);
    const auto table_rows = legend().second;
    ASSERT_EQ(table_rows.size(), 1U);
    EXPECT_EQ(std::get<2>(table_rows.front()).at(0), "—");
    save_statistics(true);
    const auto data = Json::parse(saved());
    EXPECT_EQ(data.at("frames"), (Json{{"first_frame", 3}, {"last_frame", 7}}));
    EXPECT_EQ(data.at("columns").at(1), "score");
    EXPECT_TRUE(data.at("rows").at(0).at(1).is_null());
    panel.remove_runs({id("a")});
    EXPECT_FALSE(panel.highlighted_frames());
}

TEST_F(GraphTest, ShiftDragSelectsFramesAndPlainDragPans) {
    panel.add_run(sample());
    auto& vmaf = show();
    auto& chart = vmaf.chart();
    chart.resize(800, 400);
    const auto drag = [&](double from, double to, Qt::KeyboardModifiers modifiers) {
        const int y = chart.plot_rect().center().y();
        const QPointF start(chart.pixel_for_time(from), y);
        const QPointF end(chart.pixel_for_time(to), y);
        QMouseEvent press(QEvent::MouseButtonPress, start, start, Qt::LeftButton, Qt::LeftButton, modifiers);
        QMouseEvent move(QEvent::MouseMove, end, end, Qt::NoButton, Qt::LeftButton, modifiers);
        QMouseEvent release(QEvent::MouseButtonRelease, end, end, Qt::LeftButton, Qt::NoButton, modifiers);
        for (auto* event : {&press, &move, &release}) QCoreApplication::sendEvent(&chart, event);
    };
    drag(2 / 30.0, 6 / 30.0, Qt::ShiftModifier);
    EXPECT_EQ(first_frame.value(), 2);
    EXPECT_EQ(last_frame.value(), 6);
    EXPECT_EQ(frame.value(), 0);
    EXPECT_TRUE(hint.full_text().contains("frames 2 to 6"));
    expect_shading(chart, 1.5 / 30, 6.5 / 30);
    zoom(vmaf, 0.1, 0.1);
    drag(0.12, 0.15, Qt::NoModifier);
    EXPECT_LT(vmaf.chart().x_range().first, 0.1);
    EXPECT_EQ(last_frame.value(), 6);
    EXPECT_TRUE(chart.highlight());
}

TEST_F(GraphTest, GraphMenuOffersEachVideosNearestFrameAtADip) {
    std::vector<float> dip(10, 95);
    dip[5] = 30;
    panel.add_runs({run("short", {80, 80, 80}, "id-short"), run("a", dip, "id-a")});
    auto& vmaf = show();
    auto& chart = vmaf.chart();
    chart.resize(800, 400);
    int y = chart.lines_rect().top();
    while (y <= chart.lines_rect().bottom() && chart.value_at(y) > 60) ++y;
    const QPoint at(chart.pixel_for_time(5 / 30.0), y);
    QMenu menu, outside, single;
    graph_menu(menu, vmaf, at);
    ASSERT_FALSE(menu.actions().isEmpty());
    auto* videos = menu.actions().front()->menu();
    ASSERT_NE(videos, nullptr);
    EXPECT_EQ(videos->title(), "Show frame in Video Compare");
    ASSERT_EQ(titles(*videos), (QStringList{"short: frame 2", "a: frame 5"}));
    std::vector<std::pair<std::string, int>> asked;
    QObject::connect(&panel, &GraphPanel::video_compare_requested,
                     [&](const std::string& identity, int target) { asked.emplace_back(identity, target); });
    for (auto* action : videos->actions()) action->trigger();
    EXPECT_EQ(asked, (std::vector<std::pair<std::string, int>>{{"id-short", 2}, {"id-a", 5}}));
    graph_menu(outside, vmaf, {});
    EXPECT_FALSE(titles(outside).join('\n').contains("Video Compare"));
    panel.remove_by_identities({"id-short"});
    chart.resize(800, 400);
    graph_menu(single, vmaf, at);
    EXPECT_EQ(titles(single).value(0), "Show frame 5 in Video Compare");
}

TEST_F(GraphTest, KeyboardMenuKeepsTheExactCursorFrameOnASubpixelTimeline) {
    std::vector<float> values(3000, 95);
    values[1503] = 30;
    panel.add_run(run("long", values, "id-long"));
    QSignalSpy asked(&panel, &GraphPanel::video_compare_requested);
    auto& vmaf = show();
    auto& chart = vmaf.chart();
    chart.resize(800, 400);
    const auto press = [&](int key, Qt::KeyboardModifiers modifiers = {}) {
        QKeyEvent event(QEvent::KeyPress, key, modifiers);
        QCoreApplication::sendEvent(&chart, &event);
    };
    press(Qt::Key_Home);
    int current = 0;
    for (int target : {777, 1500, 1501}) {
        SCOPED_TRACE(target);
        for (; current + 10 <= target; current += 10) press(Qt::Key_Right, Qt::ShiftModifier);
        for (; current < target; ++current) press(Qt::Key_Right);
        EXPECT_TRUE(readout(vmaf).contains(QRegularExpression(QStringLiteral("frame +%1 ").arg(target))));
        QObject lifetime;
        QTimer::singleShot(0, &lifetime, [&] {
            if (auto* menu = qobject_cast<QMenu*>(QApplication::activePopupWidget())) {
                auto* action = menu->actions().value(0);
                const auto text = QStringLiteral("Show frame %1 in Video Compare").arg(target);
                if (action && action->text() == text) action->trigger();
                menu->close();
            }
        });
        const auto center = chart.rect().center();
        QContextMenuEvent event(QContextMenuEvent::Keyboard, center, chart.mapToGlobal(center));
        QCoreApplication::sendEvent(&chart, &event);
        ASSERT_EQ(asked.size(), 1);
        const auto request = asked.takeFirst();
        EXPECT_EQ(request[0].value<std::string>(), "id-long");
        EXPECT_EQ(request[1].toInt(), target);
    }
}

TEST_F(GraphPanelTest, TabReachesEachChartAndKeepsFocusAsNewScoresArrive) {
    keyboard::install();
    QWidget window;
    Graph graph;
    auto& panel = graph.panel;
    (new QVBoxLayout(&window))->addWidget(&panel);
    window.resize(1200, 900);
    window.show();
    window.activateWindow();
    auto* bar = panel.findChild<QWidget*>("graphMetricBar");
    ASSERT_NE(bar, nullptr);
    EXPECT_FALSE(bar->isVisible());
    panel.add_run({shared(vmaf_result("a.mkv", {80, 81, 82, 83})), "a", {}});
    QApplication::processEvents();
    EXPECT_TRUE(bar->isVisible());
    EXPECT_LT(bar->mapTo(&panel, QPoint()).y(), graph.stats.mapTo(&panel, QPoint()).y());
    auto* pills = panel.findChild<TabPills*>();
    ASSERT_NE(pills, nullptr);
    const auto stops = dev::tab_stops(&window);
    ASSERT_GE(stops.size(), 5U);
    EXPECT_EQ(stops[0], pills);
    EXPECT_EQ(stops[1]->objectName(), "statsMetricsFirst");
    EXPECT_EQ(stops[2]->objectName(), "statsBesideMetric");
    EXPECT_EQ(stops[3], &graph.stats);
    EXPECT_EQ(stops[4]->accessibleName(), "Save graph");
    const auto* save = qobject_cast<QAbstractButton*>(stops[4]);
    ASSERT_NE(save, nullptr);
    EXPECT_EQ(save->text(), "Save graph");

    auto& vmaf = graph.show().chart();
    const auto walk = [&](ChartWidget& chart, bool focusable) {
        pills->setFocus(Qt::TabFocusReason);
        QApplication::processEvents();
        ASSERT_EQ(QApplication::focusWidget(), pills);
        for (auto* next : {stops[1], static_cast<QWidget*>(&graph.stats), stops[4]}) {
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
            QApplication::processEvents();
            ASSERT_EQ(QApplication::focusWidget(), next);
        }
        QTest::keyClick(stops[4], Qt::Key_Tab);
        QApplication::processEvents();
        EXPECT_NE(QApplication::focusWidget(), stops[4]) << "Tab stuck on Save graph";
        EXPECT_EQ(QApplication::focusWidget() == &chart, focusable);
    };
    walk(vmaf, true);
    vmaf.setFocusPolicy(Qt::NoFocus);
    walk(vmaf, false);
    vmaf.setFocusPolicy(Qt::StrongFocus);
    vmaf.setFocus(Qt::TabFocusReason);
    QApplication::processEvents();
    ASSERT_EQ(QApplication::focusWidget(), &vmaf);
    ASSERT_TRUE(keyboard::focus_visible());
    auto b = vmaf_result("b.mkv", {70, 71, 72, 73});
    b.metric_results.add(test::scores("psnr", {40, 41, 42, 43}));
    panel.add_run({shared(b), "b", {}});
    QApplication::processEvents();
    EXPECT_EQ(QApplication::focusWidget(), &vmaf);
    EXPECT_TRUE(keyboard::focus_visible());
    EXPECT_EQ(&graph.show().chart(), &vmaf);
    for (const auto* key : {"vmaf", "psnr"}) {
        SCOPED_TRACE(key);
        auto& chart = graph.show(key).chart();
        walk(chart, true);
    }
    keyboard::set_focus_visible(false);
}

TEST_F(GraphTest, FilmLengthNameDoesNotHideUnderTheScrollBar) {
    panel.resize(1280, 800);
    panel.add_run({shared(vmaf_result(test_names::text(test_names::film), Scores(10, 90))),
                   test_names::stem(test_names::film), "row film"});
    QCoreApplication::processEvents();
    ASSERT_EQ(stats.rowCount(), 1);
    EXPECT_TRUE(test_names::row_shown_whole(stats, 0));
}

TEST_F(GraphPanelTest, SwitchingMetricsPreservesLayoutWithAndWithoutHorizontalScrolling) {
    const std::string name = "Example Feature Title (2019) 2160p UHD x265 HEVC 10-bit CRF 19.5";
    auto result = *range_run(name + ".mkv", Scores(10, 93));
    for (const char* key : {"vmaf_neg", "vmaf_v1", "psnr", "ssim", "xpsnr", "ssimulacra2", "butteraugli", "psnr_yuv_u"}) {
        result.metric_results.add(test::scores(key, Scores(10, 0.9F)));
    }
    // Qt's offscreen font has unusual widths. Release the real font after closing the window.
    struct WindowsFont {
        int id = QFontDatabase::addApplicationFont("C:/Windows/Fonts/segoeui.ttf");
        ~WindowsFont() {
            if (id >= 0) QFontDatabase::removeApplicationFont(id);
        }
    } const segoe;
    QWidget window;
    if (segoe.id >= 0) window.setFont(QFont(QFontDatabase::applicationFontFamilies(segoe.id).value(0), 9));
    Graph graph;
    auto& panel = graph.panel;
    (new QVBoxLayout(&window))->addWidget(&panel);
    window.resize(1600, 900);
    window.show();
    panel.add_run({shared(result), QString::fromStdString(name), {}});
    const auto keys = graph.tabs();
    ASSERT_EQ(keys.size(), 10U);
    auto& stats = graph.stats;
    const auto settle = [] {
        for (int i = 0; i < 3; ++i) {
            QCoreApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
            QCoreApplication::sendPostedEvents(nullptr, QEvent::MetaCall);
        }
    };
    std::set<int> lengths;
    for (const auto& key : keys) {
        graph.show(key);
        settle();
        lengths.insert(stats.horizontalHeader()->length());
    }
    const int narrow = *lengths.begin(), wide = *lengths.rbegin();
    ASSERT_GT(wide - narrow, 2);
    const int margin = window.width() - stats.viewport()->width();
    const auto top = [&](const QWidget& widget) { return widget.mapTo(&window, QPoint()).y(); };
    for (int width : {(narrow + wide) / 2, wide}) {
        SCOPED_TRACE(width);
        window.resize(width + margin, 900);
        std::set<bool> scrolling;
        std::array<std::array<int, 9>, 2> baseline{};
        for (const auto& key : keys) {
            SCOPED_TRACE(key);
            auto& shown = graph.show(key);
            auto& chart = shown.chart();
            const auto& hint = graph.hint;
            const auto& note = graph.note;
            const auto& area = readout_panel(shown);
            for (bool reading : {false, true}) {
                SCOPED_TRACE(reading);
                if (reading) shown.show_frame(5);
                settle();
                // Only the floating readout's height varies with its contents.
                const std::array here{top(stats), stats.height(), top(hint), hint.height(), top(chart),
                                      chart.height(), reading ? top(area) : 0, top(note), note.height()};
                if (key == keys.front()) baseline[reading] = here;
                EXPECT_EQ(here, baseline[reading]);
            }
            EXPECT_TRUE(plot(shown).contains(area.geometry()));
            EXPECT_LE(readout_height(shown) + 2, area.height());
            EXPECT_LE(readout_height(shown), baseline[0][5]);
            const auto text = note.full_text();
            EXPECT_TRUE(text.startsWith(metric_tip(key).section("\n\n", 0, 0)));
            EXPECT_EQ(text.contains("∞ is plotted"), key == "xpsnr");
            EXPECT_EQ(text.contains("JOD of each second"), key == "cvvdp");
            if (note.text() != text) {
                EXPECT_EQ(note.toolTip(), text);
            }
            scrolling.insert(stats.horizontalScrollBar()->isVisible());
        }
        if (width != wide) {
            EXPECT_EQ(scrolling.size(), 2U);
        }
    }
}

TEST_F(GraphPanelTest, StatisticsSplitterResizesTableAndKeepsHeightAcrossMetrics) {
    Graph graph;
    auto& panel = graph.panel;
    for (int i = 0; i < 8; ++i) {
        auto result = vmaf_result("encode_" + std::to_string(i) + ".mkv", Scores(10, 90.0F + i));
        result.metric_results.add(test::scores("psnr", Scores(10, 40.0F + i)));
        panel.add_run({shared(result), QStringLiteral("encode_%1").arg(i), {}});
    }
    panel.resize(1000, 900);
    panel.show();
    QApplication::processEvents();

    auto* split = panel.findChild<QSplitter*>(QStringLiteral("graphSplitter"));
    ASSERT_NE(split, nullptr);
    EXPECT_FALSE(split->childrenCollapsible());
    const int initial_stats = graph.stats.height();
    const QList<int> before = split->sizes();
    ASSERT_EQ(before.size(), 2);
    split->setSizes({before[0] + 150, std::max(180, before[1] - 150)});
    QApplication::processEvents();
    const int dragged_stats = graph.stats.height();
    EXPECT_GT(dragged_stats, initial_stats + 100);

    // Switching metrics keeps the user-dragged splitter height.
    graph.show("psnr");
    QApplication::processEvents();
    EXPECT_EQ(graph.stats.height(), dragged_stats);
    panel.hide();
}

TEST_F(GraphPanelTest, StatsBesideMetricMovesDetailsNextToSelectedMetric) {
    Graph graph;
    auto& panel = graph.panel;
    auto result = vmaf_result("a.mkv", {92.0F, 94.0F});
    result.metric_results.add(test::scores("psnr", {41.0F, 43.0F}));
    result.metric_results.add(test::scores("ssim", {0.98F, 0.99F}));
    panel.add_run({shared(result), "a", {}});
    panel.resize(1200, 900);
    panel.show();
    QApplication::processEvents();

    auto* metrics_first = panel.findChild<QPushButton*>(QStringLiteral("statsMetricsFirst"));
    auto* beside = panel.findChild<QPushButton*>(QStringLiteral("statsBesideMetric"));
    ASSERT_NE(metrics_first, nullptr);
    ASSERT_NE(beside, nullptr);
    EXPECT_TRUE(metrics_first->isChecked());
    EXPECT_FALSE(beside->isChecked());

    const auto visual_headers = [&] {
        QStringList headers;
        const QHeaderView* header = graph.stats.horizontalHeader();
        for (int visual = 0; visual < graph.stats.columnCount(); ++visual) {
            const int logical = header->logicalIndex(visual);
            const QTableWidgetItem* item = graph.stats.horizontalHeaderItem(logical);
            headers.append(item ? item->text() : QString());
        }
        return headers;
    };

    // Default ("Metrics first"): Remove, Series, VMAF, PSNR, SSIM, Harmonic, Median, ...
    EXPECT_EQ(visual_headers().mid(0, 7),
              (QStringList{"", "Series", "VMAF v0.6.1", "PSNR", "SSIM", "Harmonic", "Median"}));

    // Toggle "Stats beside metric": VMAF's details move immediately after VMAF; PSNR and SSIM follow at the end.
    beside->click();
    QApplication::processEvents();
    const QStringList vmaf_inline = visual_headers();
    EXPECT_EQ(vmaf_inline.mid(0, 5), (QStringList{"", "Series", "VMAF v0.6.1", "Harmonic", "Median"}));
    EXPECT_EQ(vmaf_inline.mid(vmaf_inline.size() - 2), (QStringList{"PSNR", "SSIM"}));

    // Selecting PSNR places PSNR's details (starting with Median) between PSNR and SSIM.
    graph.show("psnr");
    QApplication::processEvents();
    const QStringList psnr_inline = visual_headers();
    EXPECT_EQ(psnr_inline.mid(0, 5), (QStringList{"", "Series", "VMAF v0.6.1", "PSNR", "Median"}));
    EXPECT_EQ(psnr_inline.back(), "SSIM");

    // Switching back to "Metrics first" restores all metric columns together on the left.
    metrics_first->click();
    QApplication::processEvents();
    EXPECT_EQ(visual_headers().mid(0, 6), (QStringList{"", "Series", "VMAF v0.6.1", "PSNR", "SSIM", "Median"}));
    panel.hide();
}

}  // namespace
}  // namespace vml::app
