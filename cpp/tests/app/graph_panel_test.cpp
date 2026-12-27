// Metric Graphs. The Python reference fixes the table and readout text. The
// scenarios below check what changes when the user interacts with the graph.
#include "dev_tools.h"
#include "graph_fixtures.h"
#include "keyboard.h"
#include "metric_list.h"
#include "reference.h"
#include "test_names.h"
#include "test_scopes.h"
#include "theme.h"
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
#include <QTest>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <fstream>
#include <numeric>
#include <set>
#include <tuple>
#include <vector>
#include <nlohmann/json.hpp>

namespace vml::app {
namespace {

using Json = nlohmann::json;
using GraphRun = GraphPanel::Run;
const QStringList statistics{"Statistics as CSV...", "Statistics as JSON..."};

class GraphTest : public GraphPanelTest, protected GraphRig {
protected:
    QTableWidget& stats = table(panel);
    FrameControls& controls = frame_controls(panel);
    QCheckBox& difference = difference_box(panel);

    static GraphRun run(const std::string& name, const std::vector<float>& scores, const std::string& id = {}) {
        return {shared(vmaf_result(name + ".mkv", scores)), QString::fromStdString(name), id};
    }
    static GraphRun sample() {
        return {range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99}), "a", {}};
    }
    static void add_metric(ComparisonResult& result, const char* key, float score) {
        std::vector<int> frames(10);
        std::iota(frames.begin(), frames.end(), 0);
        add_frames(result, key, frames, std::vector<float>(10, score));
    }
    MetricPage& show(const std::string& key = "vmaf") { return page(panel, key); }
    void tick(const QString& name, bool visible) { tick_row(panel, id_of(panel, name), visible); }
    void range(int first, int last) {
        controls.range_start_spin->setValue(first);
        controls.range_end_spin->setValue(last);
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
    ASSERT_FALSE(reference.at("pages").empty());
    for (const auto& item : reference.at("runs")) {
        panel.add_run({shared(test::result_from(item.at("result"))), QString::fromStdString(item.at("label")), {}});
    }
    for (const auto& item : reference.at("pages")) {
        const std::string key = item.at("key");
        SCOPED_TRACE(key);
        auto& metric = show(key);
        metric.chart().resize(800, 400);
        const auto& expected = item.at("table");
        ASSERT_EQ(stats.rowCount(), static_cast<int>(expected.at("cells").size()));
        ASSERT_EQ(stats.columnCount(), static_cast<int>(expected.at("headers").size()));
        ASSERT_EQ(stats.horizontalHeaderItem(details_column(panel))->text(), "Median");
        for (int column = 0; column < stats.columnCount(); ++column) {
            SCOPED_TRACE(column);
            const auto index = static_cast<std::size_t>(column);
            EXPECT_EQ(stats.horizontalHeaderItem(column)->text().toStdString(),
                      expected.at("headers").at(index).get<std::string>());
            for (int row = 0; row < stats.rowCount(); ++row) {
                SCOPED_TRACE(row);
                const auto* cell = stats.item(row, column);
                EXPECT_EQ(cell ? Json(cell->text().toStdString()) : Json(),
                          expected.at("cells").at(static_cast<std::size_t>(row)).at(index));
                if (column >= details_column(panel) && column < stats.columnCount() - 1) {
                    EXPECT_TRUE(cell && cell->font().bold());
                }
            }
        }
        EXPECT_EQ((Json{frame_spin(panel).minimum(), frame_spin(panel).maximum()}), item.at("frame_range"));
        for (const auto& read : item.at("readouts")) {
            SCOPED_TRACE(read.dump());
            panel.set_series_visible(id_of(panel, "b"), read.at("hidden").empty());
            if (read.contains("frame")) {
                metric.show_frame(read.at("frame").get<int>());
            } else {
                metric.on_hover(*test::reference_number(read.at("x")), *test::reference_number(read.at("y")));
            }
            EXPECT_EQ(readout(metric).toStdString(), read.at("text").get<std::string>());
        }
        panel.set_series_visible(id_of(panel, "b"), true);
    }
}

TEST_F(GraphTest, TabsAndMeanColumnsFollowScoresButOnlyUserChoicesChangeThePreference) {
    struct Metric { const char* key; const char* label; };
    const Metric vmaf{"vmaf", "VMAF v0.6.1"}, psnr{"psnr", "PSNR"}, cvvdp{"cvvdp", "CVVDP"};
    const Metric yuv{"psnr_yuv", "PSNR YUV avg. dB (6:1:1)"};
    const Metric y{"psnr_yuv_y", "PSNR Y"}, u{"psnr_yuv_u", "PSNR U"}, v{"psnr_yuv_v", "PSNR V"};
    QStringList choices;
    QObject::connect(&panel, &GraphPanel::metric_changed, [&choices](const QString& key) { choices << key; });
    auto& strip = tabs(panel);
    // Inspect currentIndex before page() can select a different tab.
    const auto check = [&](const char* step, std::initializer_list<Metric> metrics, Metric active,
                           QStringList emitted = {}) {
        SCOPED_TRACE(step);
        const auto keys = shown_metrics(panel);
        ASSERT_EQ(keys.size(), metrics.size());
        ASSERT_EQ(strip.count(), static_cast<int>(keys.size()));
        ASSERT_EQ(details_column(panel), 1 + strip.count());
        ASSERT_GE(strip.currentIndex(), 0);
        EXPECT_EQ(keys.at(static_cast<std::size_t>(strip.currentIndex())), active.key);
        EXPECT_EQ(choices, emitted);
        int i = 0;
        for (const auto& [key, label] : metrics) {
            SCOPED_TRACE(key);
            EXPECT_EQ(keys.at(static_cast<std::size_t>(i)), key);
            EXPECT_EQ(strip.tabText(i), label);
            const auto* header = stats.horizontalHeaderItem(i + 1);
            EXPECT_EQ(header->text(), label);
            EXPECT_EQ(header->font().bold(), i == strip.currentIndex());
            ++i;
        }
    };
    auto a = vmaf_result("a.mkv", std::vector<float>(10, 90));
    add_metric(a, "psnr", 40);
    const GraphRun b{range_run("b.mkv", std::vector<float>(10, 80)), "b", {}};
    panel.set_preferred_metric("psnr");
    check("empty", {psnr}, psnr);
    panel.add_run({shared(a), "a", {}});
    check("add a", {vmaf, psnr}, psnr);
    panel.add_run(b);
    check("add b", {vmaf, psnr, cvvdp}, psnr);
    EXPECT_EQ(stats.item(0, 3)->text(), "—");
    show("cvvdp");
    check("choose CVVDP", {vmaf, psnr, cvvdp}, cvvdp, {"cvvdp"});
    panel.remove_runs({id_of(panel, "b")});
    check("missing preference", {vmaf, psnr}, vmaf, {"cvvdp"});
    panel.add_run(b);
    check("restored", {vmaf, psnr, cvvdp}, cvvdp, {"cvvdp"});
    EXPECT_NE(show("cvvdp").curve(id_of(panel, "b")), nullptr);
    panel.remove_runs({id_of(panel, "a"), id_of(panel, "b")});
    check("remove all", {cvvdp}, cvvdp, {"cvvdp"});
    EXPECT_EQ(stats.rowCount(), 0);
    EXPECT_TRUE(show("cvvdp").curves().empty());
    EXPECT_EQ(metric_hint(panel), "Calculate metrics or import a run file to view graphs.");

    auto c = vmaf_result("c.mkv", std::vector<float>(10, 85));
    add_metric(c, yuv.key, 41);
    panel.add_run({shared(c), "c", {}});
    check("combined only", {vmaf, yuv}, vmaf, {"cvvdp"});
    c.distorted = "d.mkv";
    for (const auto plane : {y, u, v}) add_metric(c, plane.key, 42);
    panel.add_run({shared(c), "d", {}});
    check("with planes", {vmaf, yuv, y, u, v}, vmaf, {"cvvdp"});
    EXPECT_EQ(stats.item(0, 3)->text(), "—");
    EXPECT_EQ(stats.item(1, 3)->text(), "42.00");
    panel.remove_runs({id_of(panel, "d")});
    check("remove planes", {vmaf, yuv}, vmaf, {"cvvdp"});
    emit stats.cellClicked(0, 2);
    check("choose mean", {vmaf, yuv}, yuv, {"cvvdp", "psnr_yuv"});
}

TEST_F(GraphTest, UnscoredGraphsHaveNoMetricName) {
    panel.set_preferred_metric("butteraugli");
    auto first = vmaf_result("crf20.mkv", std::vector<float>(10, 90));
    add_metric(first, "butteraugli", 0.9F);
    panel.add_run({shared(first), "crf20", {}});
    const auto* label = panel.findChild<QLabel*>("graphMetricLabel");
    ASSERT_NE(label, nullptr);
    EXPECT_EQ(label->text(), "Metric");
    EXPECT_TRUE(label->isVisible());
    EXPECT_TRUE(no_data_note(show("butteraugli")).isHidden());
    panel.remove_runs({id_of(panel, "crf20")});
    ASSERT_EQ(shown_metrics(panel), std::vector<std::string>{"butteraugli"});
    auto& empty = show("butteraugli");
    EXPECT_TRUE(empty.curves().empty());
    EXPECT_TRUE(no_data_note(empty).isHidden());
    EXPECT_FALSE(label->isVisible());
    EXPECT_EQ(empty.chart().accessibleName(), "Graph");
    EXPECT_EQ(metric_hint(panel), "Calculate metrics or import a run file to view graphs.");
    panel.set_run_active(true);
    ComparisonResult next;
    next.source = "source.mkv";
    next.distorted = "crf22.mkv";
    next.fps = 30;
    panel.add_run({shared(next), "crf22", {}});
    EXPECT_TRUE(no_data_note(show("butteraugli")).isHidden());
    EXPECT_EQ(metric_hint(panel), "Graphs appear here as each metric's scores arrive.");

    MetricPage named(*find_metric("butteraugli"));
    SeriesEntry entry;
    entry.result = run("crf24", std::vector<float>(10, 90)).result;
    entry.label = "crf24";
    named.set_curve(1, entry);
    EXPECT_TRUE(no_data_note(named).text().contains("Butteraugli"));
    for (bool visible : {true, false, true}) {
        named.set_metric_named(visible);
        EXPECT_EQ(no_data_note(named).isHidden(), !visible);
    }
}

TEST_F(GraphTest, DifferenceNeedsTwoVisibleLinesOnTheActivePage) {
    auto a = vmaf_result("a.mkv", {90, 80, 70, 60});
    add_frames(a, "xpsnr", {0, 1, 2, 3}, {INFINITY, INFINITY, 40, 41});
    ComparisonResult b;
    b.source = "source.mkv";
    b.distorted = "b.mkv";
    b.fps = 30;
    add_frames(b, "vmaf", {0, 1, 3}, {85, 82, 50});
    add_frames(b, "xpsnr", {0, 1, 3}, {INFINITY, 30, 39});
    panel.add_runs({{shared(a), "a", {}}, {shared(b), "b", {}}, run("c", {50, 50, 50, 50})});
    auto& vmaf = show();
    EXPECT_FALSE(difference.isEnabled());
    tick("c", false);
    EXPECT_TRUE(difference.isEnabled());
    EXPECT_FALSE(band_values(vmaf));
    difference.setChecked(true);
    const auto values = band_values(vmaf);
    ASSERT_TRUE(values && values->size() == 4);
    EXPECT_EQ(values->at(0), 5);
    EXPECT_EQ(values->at(1), -2);
    EXPECT_TRUE(std::isnan(values->at(2)));
    EXPECT_EQ(values->at(3), 10);
    tick("c", true);
    EXPECT_FALSE(difference.isEnabled());
    EXPECT_FALSE(band_values(vmaf));

    auto& xpsnr = show("xpsnr");  // Built after the toggle. Only a and b have XPSNR.
    EXPECT_TRUE(difference.isEnabled());
    const auto band = band_values(xpsnr);
    ASSERT_TRUE(band && band->size() == 4);
    EXPECT_EQ(band->at(0), 0);  // Both infinite.
    EXPECT_TRUE(std::isnan(band->at(1)));
    EXPECT_TRUE(std::isnan(band->at(2)));
    EXPECT_EQ(band->at(3), 2);
    difference.setChecked(false);
    EXPECT_FALSE(band_values(xpsnr));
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
    std::vector<std::string> rows() const {
        std::ifstream file(folder / suggested.toStdString());
        std::vector<std::string> result;
        for (std::string line; std::getline(file, line);) result.push_back(line);
        return result;
    }
    void save_difference() {
        exports.told.clear();
        export_difference(panel);
        test_session().writes().wait_until_idle();
        QCoreApplication::sendPostedEvents();
    }
};

TEST_F(GraphExportTest, DifferenceUsesTheTwoLinesOnScreenWhenSaveWasClicked) {
    ComparisonResult c;
    add_frames(c, "psnr", {0, 1, 2}, {40, 40, 40});
    panel.add_runs({{shared(vmaf_result("a.mkv", {90, 80, 70})), "a (saved)", {}},
                    {shared(vmaf_result("b.mkv", {85, 82, 60})), "b (saved)", {}}, {shared(c), "c", {}}});
    EXPECT_EQ(stats_menu(panel, "a (saved)"), statistics);
    difference.setChecked(true);
    EXPECT_EQ(stats_menu(panel, "a (saved)"), statistics + QStringList{"Difference as CSV..."});
    save_difference();
    EXPECT_EQ(suggested, "a_minus_b.csv");
    const auto csv = rows();
    ASSERT_EQ(csv.size(), 4U);
    EXPECT_TRUE(csv[0].starts_with("frame,time_s,vmaf,")) << csv[0];
    EXPECT_TRUE(csv[1].starts_with("0,0.000000,5.0,,")) << csv[1];
    EXPECT_TRUE(csv[2].starts_with("1,0.033333,-2.0,,")) << csv[2];
    EXPECT_TRUE(csv[3].starts_with("2,0.066667,10.0,,")) << csv[3];
    ASSERT_EQ(exports.told.size(), 1U);
    EXPECT_EQ(exports.told.front().files, QStringList{text_of(folder / "a_minus_b.csv")});

    difference.setChecked(false);
    EXPECT_EQ(stats_menu(panel, "a (saved)"), statistics);
    suggested.clear();
    export_difference(panel);
    EXPECT_TRUE(suggested.isEmpty());
    difference.setChecked(true);
    destination = text_of(folder / "gone.csv");
    during_save = [&] { panel.remove_runs({id_of(panel, "b (saved)")}); };
    save_difference();
    EXPECT_EQ(platform::read_file(folder / "gone.csv"), platform::read_file(folder / "a_minus_b.csv"));
}

TEST_F(GraphExportTest, FailedDifferenceExportReportsOnlyTheError) {
    panel.add_runs({run("a", {90}), run("b", {80})});
    difference.setChecked(true);
    destination = text_of(folder.write("file") / "a_minus_b.csv");
    save_difference();
    ASSERT_EQ(exports.told.size(), 1U);
    const auto& outcome = exports.told.front();
    EXPECT_TRUE(outcome.files.isEmpty());
    EXPECT_FALSE(outcome.error.isEmpty());
    EXPECT_TRUE(outcome.details.startsWith("Could not")) << outcome.details.toStdString();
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

TEST_F(GraphExportTest, StatisticsMenuOffersOnlyTheAvailableExports) {
    EXPECT_TRUE(stats_menu(panel, "nowhere").isEmpty());
    export_statistics(panel, false);
    EXPECT_TRUE(suggested.isEmpty());
    panel.add_runs({run("a", {90, 80}, "row-a"), run("b", {85, 75}, "loaded-b")});
    EXPECT_EQ(stats_menu(panel, "a"), statistics);
    export_statistics(panel, false);
    EXPECT_EQ(suggested, "source_vmaf_statistics.csv");
    const auto csv = rows();
    ASSERT_EQ(csv.size(), 3U);
    EXPECT_TRUE(csv[0].starts_with("Series,Mean,Median,StDev,Min,Max,")) << csv[0];
    EXPECT_TRUE(csv[1].starts_with("a,85.00,")) << csv[1];
    export_statistics(panel, true);
    const auto text = platform::read_file(folder / suggested.toStdString());
    ASSERT_TRUE(text);
    EXPECT_NE(text->find("\"metric\": \"vmaf\""), std::string::npos);
    EXPECT_NE(text->find("\"frames\": null"), std::string::npos);
    const auto data = Json::parse(*text);
    EXPECT_EQ(data.at("columns").at(0), "label");
    EXPECT_EQ(data.at("columns").at(1), "mean");
    EXPECT_EQ(data.at("columns").at(2), "median");
    EXPECT_EQ(data.at("rows").at(0).at(0), "a");
    EXPECT_EQ(data.at("rows").at(0).at(1), 85.0);

    host.items = {"results", "graphs", "weak_segments"};
    host.exportable = {"row-a"};
    EXPECT_EQ(stats_menu(panel, "a"),
              QStringList{"Export this video's results, graphs and weak segments..."} + statistics);
    EXPECT_EQ(stats_menu(panel, "b"), statistics);
    EXPECT_EQ(stats_menu(panel, "nowhere"), statistics);
    host.items = {"results", "frames"};
    EXPECT_EQ(stats_menu(panel, "a"),
              QStringList{"Export this video's results and per-frame scores..."} + statistics);
    host.items.clear();
    QStringList disabled;
    EXPECT_EQ(stats_menu(panel, "a", &disabled),
              QStringList{"Export: nothing is checked in Settings > Storage > Exports include"} + statistics);
    EXPECT_EQ(disabled.size(), 1);
}

TEST_F(GraphExportTest, StatisticsExcludeScoresThatArriveDuringSave) {
    panel.add_run(run("a", {90, 80}, "row-a"));
    during_save = [&] { panel.add_run(run("b", {20, 10}, "row-b")); };
    export_statistics(panel, false);
    EXPECT_EQ(panel.runs().size(), 2U);
    const auto csv = rows();
    ASSERT_EQ(csv.size(), 2U);
    EXPECT_TRUE(csv[0].starts_with("Series,"));
    EXPECT_TRUE(csv[1].starts_with("a,85.00,"));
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
    panel.add_run({shared(vmaf_result("a.mkv", std::vector<float>(10, 95))), "encode-a", {}});
    QString asked;
    std::optional<QString> title = QStringLiteral("VMAF v0.6.1 vs time");
    panel.dialogs.ask_text = [&](const QString&, const QString&, const QString& initial) {
        asked = initial;
        return title;
    };
    export_png(panel);
    EXPECT_EQ(asked, "VMAF v0.6.1 vs time");
    EXPECT_EQ(suggested, "encode-a_vmaf.png");
    const QString path = text_of(folder / suggested.toStdString());
    const QImage image(path);
    ASSERT_FALSE(image.isNull());
    EXPECT_TRUE(has_key(image, entries(panel).at(id_of(panel, "encode-a")).color.rgb()));
    title = QStringLiteral("x265 slow, CRF 20 against CRF 24");
    export_png(panel);
    EXPECT_NE(QImage(path), image);
    title = QStringLiteral(" ");
    EXPECT_EQ(ask_graph_title(panel.dialogs, {}, "own"), QStringLiteral("own"));
    title.reset();
    suggested.clear();
    export_png(panel);
    EXPECT_TRUE(suggested.isEmpty());

    title = QStringLiteral("VMAF v0.6.1 vs time");
    panel.add_run({shared(vmaf_result("b.mkv", std::vector<float>(10, 90))), "encode-b", {}});
    export_png(panel);
    EXPECT_EQ(suggested, "source_vmaf.png");
    destination = text_of(folder.write("file") / "graph.png");
    exports.told.clear();
    export_png(panel);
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
        runs.push_back({shared(vmaf_result(name + ".mkv", std::vector<float>(10, 90))), {}, {}});
    }
    colors.set_list(std::nullopt, paths);
    panel.add_runs(runs);
    const auto rows = export_table(panel).second;
    ASSERT_EQ(rows.size(), 11U);
    EXPECT_EQ(std::get<1>(rows[0]), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::solid}));
    EXPECT_EQ(std::get<1>(rows[10]), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::dashed}));
    colors.pick(paths[1], std::nullopt, LineDash::dotted);
    EXPECT_EQ(std::get<1>(export_table(panel).second[1]).dash, LineDash::dotted);
    EXPECT_EQ(drawn(show(), id_of(panel, "crf21")).dash, LineDash::dotted);
}

TEST_F(GraphTest, ExportBackgroundFollowsSettings) {
    panel.add_run(run("a", {90, 80}));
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
    const auto names = panel.runs();
    ASSERT_EQ(names.size(), 2U);
    ASSERT_LT(names[0].shown.size(), prefix.size());
    const QString says = QStringLiteral("Frame 0   Time: 0:00:00.00\n[%1]  frame      0   %3\n"
                                       "[%2]  frame      0   %4\nΔ (%1 − %2) = %5").arg(names[0].shown, names[1].shown);
    EXPECT_EQ(readout(vmaf), says.arg("VMAF v0.6.1=90.00", "VMAF v0.6.1=80.00", "+10.00"));
    readout_panel(vmaf).layout()->activate();
    EXPECT_LE(QFontMetrics(shown_font(vmaf)).horizontalAdvance(readout(vmaf).section('\n', -1)), readout_room(vmaf));
    auto& psnr = show("psnr");
    psnr.show_frame(0);
    EXPECT_EQ(readout(psnr), says.arg("PSNR=45.00", "PSNR=40.00", "+5.00"));
    panel.set_video_name_rule({.kind = VideoNameRule::Kind::full});
    EXPECT_EQ(stats.item(0, 0)->text(), prefix + "20");
}

TEST_F(GraphTest, HoverAndFrameReadoutsTrackVisibleLines) {
    panel.add_runs({run("a", std::vector<float>(10, 90)), run("b", std::vector<float>(10, 80)),
                    run("c", std::vector<float>(10, 70))});
    auto& vmaf = show();
    vmaf.chart().resize(800, 400);
    const auto check = [&](const QString& visible) {
        SCOPED_TRACE(visible.toStdString());
        const auto text = readout(vmaf);
        for (const auto label : QStringLiteral("abc")) {
            EXPECT_EQ(text.contains(QStringLiteral("[%1]").arg(label)), visible.contains(label)) << text.toStdString();
        }
        const auto bounds = QFontMetrics(shown_font(vmaf)).boundingRect(
            QRect(0, 0, 2000, 2000), Qt::AlignLeft | Qt::AlignTop, shown_readout(vmaf));
        EXPECT_LE(bounds.height() + 12, readout_height(vmaf));  // 6 px margins.
    };
    vmaf.on_hover(5 / 30.0, 1000.0);
    check("abc");
    struct Step { const char* toggle; const char* visible; };
    const Step toggles[] = {{"c", "ab"}, {"b", "a"}, {"c", "ac"}, {"b", "abc"}, {"a", "bc"}, {"c", "b"}};
    for (auto [label, visible] : toggles) {
        tick(label, QString(visible).contains(label));
        check(visible);
    }
    vmaf.show_frame(3);
    tick("a", true);
    EXPECT_TRUE(readout(vmaf).contains("Δ (a − b)"));
    tick("a", false);
    check("b");
    EXPECT_FALSE(readout(vmaf).contains("Δ"));
    for (int score : {60, 50}) {
        panel.add_run(run("d", std::vector<float>(10, static_cast<float>(score)), "row d"));
        EXPECT_TRUE(readout(vmaf).contains(QString::number(score, 'f', 2)));
    }
    EXPECT_FALSE(readout(vmaf).contains("60.00"));
}

TEST_F(GraphTest, OnlyThePlotReplacesInfiniteXpsnr) {
    auto result = vmaf_result("a.mkv", {90, 90, 90, 90});
    result.metric_results.add(FrameMetricResult{"xpsnr", {0, 1, 2, 3}, {0.0, 0.1, 0.2, 0.3},
                                                {110, INFINITY, NAN, INFINITY},
                                                current_ffmpeg_provenance("xpsnr", "9.0.1")});
    panel.add_run({shared(result), "a", {}});
    auto& metric = show("xpsnr");
    const int id = id_of(panel, "a");
    const auto plotted = drawn(metric, id).values;
    ASSERT_EQ(plotted.size(), 4U);
    EXPECT_EQ(plotted[0], 110);
    EXPECT_EQ(plotted[1], static_cast<float>(infinity_plot_db));
    EXPECT_TRUE(std::isnan(plotted[2]));
    EXPECT_EQ(plotted[3], plotted[1]);
    ASSERT_NE(metric.curve(id), nullptr);
    EXPECT_TRUE(std::isinf(metric.curve(id)->values[1]));
    EXPECT_TRUE(std::isinf(metric.curve(id)->stats.maximum));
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
    const auto times = drawn(show("cvvdp"), id_of(panel, "a")).times;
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
    EXPECT_EQ(entries(panel).size(), 3U);
    for (const auto* tip : {"Remove b from the graph", "Remove c from the graph"}) {
        ASSERT_GE(stats.rowCount(), 2);
        EXPECT_EQ(stats.item(1, remove)->toolTip(), tip);
        click(1);
    }
    ASSERT_EQ(entries(panel).size(), 1U);
    EXPECT_EQ(entries(panel).begin()->second.identity, "row a");
}

TEST_F(GraphTest, UpdatesKeepRowReadoutDifferenceAndExportOrder) {
    const auto a = run("a", {90, 90, 90, 90}, "row a");
    panel.add_runs({a, run("b", {80, 80, 80, 80}, "row b")});
    auto& vmaf = show();
    QSignalSpy changes(&panel, &GraphPanel::lines_changed);
    panel.add_run(a);
    panel.remove_by_identities({"missing"});
    EXPECT_EQ(changes.count(), 0);
    panel.add_run(run("a", {91, 91, 91, 91}, "row a"));
    EXPECT_EQ(changes.count(), 1);
    ASSERT_EQ(entries(panel).size(), 2U);
    EXPECT_EQ(stats.item(0, 1)->text(), "91.00");
    ASSERT_TRUE(vmaf.show_frame(1));
    const auto lines = readout(vmaf).split('\n');
    ASSERT_EQ(lines.size(), 4);
    EXPECT_EQ(lines[1].left(3), "[a]");
    EXPECT_EQ(lines[2].left(3), "[b]");
    EXPECT_EQ(lines[3], "Δ (a − b) = +11.00");
    QStringList labels;
    for (const auto& [label, look, cells] : export_table(panel).second) labels << label;
    EXPECT_EQ(labels, (QStringList{"a", "b"}));
    stats.selectAll();
    EXPECT_EQ(panel.selected_identities(), (std::vector<std::string>{"row a", "row b"}));
}

TEST_F(GraphTest, MissingScoresShowDashesAndStillExport) {
    for (const auto& [name, vmaf, psnr] : {std::tuple{"b", NAN, 44.0F}, std::tuple{"a", 90.0F, 40.0F}}) {
        auto result = vmaf_result(std::string(name) + ".mkv", std::vector<float>(10, vmaf));
        add_metric(result, "psnr", psnr);
        panel.add_run({shared(result), name, {}});
    }
    show("psnr");
    show();
    ASSERT_EQ(stats.item(0, 0)->text(), "b");
    for (int column = details_column(panel); column < stats.columnCount() - 1; ++column) {
        ASSERT_NE(stats.item(0, column), nullptr);
        EXPECT_EQ(stats.item(0, column)->text(), "—") << column;
    }
    const auto [headers, rows] = export_table(panel);
    ASSERT_EQ(rows.size(), 2U);
    for (const auto& [label, look, cells] : rows) EXPECT_EQ(cells.size() + 1, headers.size()) << label.toStdString();
    EXPECT_FALSE(panel.render_export_image().isNull());
}

TEST_F(GraphTest, HiddenPanelCatchesUpOnShow) {
    GraphPanel later(&colors, test_session().writes(), exports, host);
    const auto a = run("a", {90, 91, 92}, "a");
    auto b = vmaf_result("b.mkv", {80, 81, 82});
    add_frames(b, "psnr", {0, 1, 2}, {40, 41, 42});
    for (auto* target : {&panel, &later}) {
        SCOPED_TRACE(target->isVisible());
        target->add_runs({a, {shared(b), "b", "b"}, {shared(vmaf_result("a.mkv", {70, 71, 72})), "c", "c"}});
        target->set_order({"missing", "c", "c", "a"});
        // The path fallback picks c. Repeating its identity must not remove a at that same path.
        target->remove_by_identities({"old", "c", "c"}, {"a.mkv", "a.mkv", "a.mkv"});
        const auto kept = target->runs();
        ASSERT_EQ(kept.size(), 2U);
        EXPECT_EQ(kept.front().identity, "a");
        EXPECT_EQ(kept.back().identity, "b");
        target->add_run(run("c", {75, 76, 77}, "c"));
        target->remove_by_identities({"c"});
        target->set_order({"b", "a"});
        target->add_run(run("a", {60, 61, 62}, "a"));
        const auto ordered = target->runs();
        ASSERT_EQ(ordered.size(), 2U);
        EXPECT_EQ(ordered.front().identity, "b");
        EXPECT_EQ(ordered.back().identity, "a");
    }
    later.show();
    EXPECT_EQ(cell_texts(later), cell_texts(panel));
    ASSERT_EQ(shown_metrics(later), (std::vector<std::string>{"vmaf", "psnr"}));
    for (const auto* key : {"vmaf", "psnr"}) {
        EXPECT_EQ(line_values(page(later, key)), line_values(show(key))) << key;
    }
    auto lines = line_values(page(later, "vmaf"));
    std::ranges::sort(lines);
    EXPECT_EQ(lines, (std::vector<std::vector<float>>{{60, 61, 62}, {80, 81, 82}}));
}

TEST_F(GraphTest, FrameAndTimeControlsReachTheLongestLine) {
    panel.add_run(run("short", std::vector<float>(100, 90), "row short"));
    panel.add_run(run("long", std::vector<float>(200, 80), "row long"));
    auto& vmaf = show();
    type_time(*controls.time_edit, "0:00:05.000");
    EXPECT_EQ(frame_spin(panel).value(), 150);
    type_time(*controls.range_start_time, "0:00:04.000");
    type_time(*controls.range_end_time, "0:00:06.000");
    EXPECT_EQ(range_start_spin(panel).value(), 120);
    EXPECT_EQ(range_end_spin(panel).value(), 180);
    range(50, 150);
    expect_shading(vmaf.chart(), 49.5 / 30, 150.5 / 30);
    EXPECT_EQ(controls.range_end_time->text(), "0:00:05.000");
}

TEST_F(GraphTest, GoToTimeResolvesDisplayedMillisecondsAndMovesTheZoomedView) {
    EXPECT_EQ(FrameControls::parse_time("1:02.5"), 62.5);
    EXPECT_EQ(FrameControls::parse_time(" 0:01:02.500 "), 62.5);
    EXPECT_EQ(FrameControls::parse_time("62,25"), 62.25);
    EXPECT_EQ(FrameControls::parse_time("1:00:00"), 3600.0);
    for (const auto* bad : {"0.0405", "1:75", "1:60:00", ""}) EXPECT_FALSE(FrameControls::parse_time(bad)) << bad;
    EXPECT_EQ(FrameControls::time_text(80.0333333), "0:01:20.033");
    EXPECT_EQ(FrameControls::time_text(5576.279), "1:32:56.279");
    EXPECT_TRUE(controls.time_edit->isVisibleTo(&panel));
    EXPECT_TRUE(controls.range_start_time->isVisibleTo(&panel));
    panel.add_run(run("a", std::vector<float>(3000, 90), "row a"));
    auto& vmaf = show();
    zoom(vmaf, 10, 10);
    frame_spin(panel).setValue(2400);
    EXPECT_DOUBLE_EQ(in_view(vmaf).first, 75);
    EXPECT_DOUBLE_EQ(in_view(vmaf).second, 85);
    frame_spin(panel).setValue(0);
    type_time(*controls.time_edit, "1:20.017");
    EXPECT_EQ(frame_spin(panel).value(), 2400);
    type_time(*controls.time_edit, "0:01:20.033");
    EXPECT_EQ(frame_spin(panel).value(), 2401);
    frame_spin(panel).setValue(2700);
    EXPECT_EQ(controls.time_edit->text(), "0:01:30.000");
    type_time(*controls.time_edit, "nonsense");
    EXPECT_EQ(frame_spin(panel).value(), 2700);
}

TEST_F(GraphTest, TimesAndFramesRoundTripAndAnEmptyIntervalCanBeCleared) {
    panel.add_run(sample());
    auto& chart = show().chart();
    auto& start = *controls.range_start_time;
    auto& end = *controls.range_end_time;
    type_time(start, "0:00:00.100");
    EXPECT_FALSE(chart.highlight());
    type_time(end, "0.234");
    EXPECT_EQ(range_start_spin(panel).value(), 3);
    EXPECT_EQ(range_end_spin(panel).value(), 7);
    EXPECT_TRUE(stats_hint(panel).contains("frames 3 to 7"));
    expect_shading(chart, 2.5 / 30, 7.5 / 30);
    EXPECT_EQ(start.text(), "0:00:00.100");
    EXPECT_EQ(end.text(), "0:00:00.233");
    range(2, 4);
    EXPECT_EQ(start.text(), "0:00:00.067");
    EXPECT_EQ(end.text(), "0:00:00.133");
    type_time(start, "0:00:00.067");
    type_time(end, "0:00:00.133");
    EXPECT_EQ(range_start_spin(panel).value(), 2);
    EXPECT_EQ(range_end_spin(panel).value(), 4);
    controls.clear_range_button->click();
    type_time(start, "0:00:00.040");
    type_time(end, "0:00:00.060");
    EXPECT_FALSE(chart.highlight());
    EXPECT_EQ(range_start_spin(panel).value(), range_start_spin(panel).minimum());
    EXPECT_TRUE(controls.clear_range_button->isEnabled());
    controls.clear_range_button->click();
    EXPECT_TRUE(start.text().isEmpty());
    EXPECT_TRUE(end.text().isEmpty());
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
    const auto edit = [](QLineEdit* box, const QString& text) {
        box->setText(text);
        box->setModified(true);
        emit box->editingFinished();
    };
    const auto frames = [&](QLineEdit* box, const QString& text, int lo, int hi) {
        edit(box, text);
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
        edit(start, "20");
        EXPECT_EQ(boxes.selected_seconds(), std::make_pair(6.7, 20.0));
        edit(end, "30");
        EXPECT_EQ(boxes.selected_seconds(), std::make_pair(20.0, 30.0));
        boxes.set_range_in_seconds(false);
        QObject::disconnect(bounds);
    }
}

TEST_F(GraphTest, ARangeNamesAndFiltersTheTableUntilCleared) {
    panel.add_run(sample());
    panel.add_run({range_run("b.mkv", {50, 51, 52}), "b", {}});
    auto& chart = show().chart();
    auto& hint = stats_hint_label(panel);
    const auto plain = hint.styleSheet();
    const auto whole = cell_texts(panel);
    auto& start = *controls.range_start_spin;
    auto& end = *controls.range_end_spin;
    auto& clear = *controls.clear_range_button;
    EXPECT_EQ(stats.horizontalHeaderItem(0)->text(), "Series");
    start.stepUp();
    end.stepUp();
    EXPECT_EQ(stats.horizontalHeaderItem(0)->text(), "Series, frames 0 to 0");
    EXPECT_TRUE(hint.text().contains("frames 0 to 0"));
    EXPECT_NE(hint.styleSheet(), plain);
    EXPECT_TRUE(hint.styleSheet().contains("font-weight: 600"));
    clear.click();
    EXPECT_EQ(stats.horizontalHeaderItem(0)->text(), "Series");
    EXPECT_EQ(hint.styleSheet(), plain);

    start.setValue(7);
    EXPECT_FALSE(chart.highlight());
    EXPECT_EQ(cell_texts(panel), whole);
    EXPECT_TRUE(clear.isEnabled());
    end.setValue(3);
    EXPECT_TRUE(hint.text().contains("frames 3 to 7"));
    frame_spin(panel).setValue(1);
    EXPECT_EQ(start.value(), 7);
    EXPECT_TRUE(hint.text().contains("frames 3 to 7"));
    // VMAF 86, 88, 90, 70, 60. CVVDP has no partial score. b ends at frame 2.
    const auto rows = cell_texts(panel);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].mid(0, 7), (QStringList{"a", "78.80", "—", "86.00", "11.77", "60.00", "90.00"}));
    EXPECT_EQ(rows[1][1], "—");
    EXPECT_EQ(rows[1][details_column(panel)], "—");
    expect_shading(chart, 2.5 / 30, 7.5 / 30);
    clear.click();
    EXPECT_FALSE(chart.highlight());
    EXPECT_FALSE(clear.isEnabled());
    EXPECT_EQ(start.value(), start.minimum());
    EXPECT_EQ(end.value(), end.minimum());
    EXPECT_EQ(cell_texts(panel), whole);
}

TEST_F(GraphExportTest, CvvdpRangeUsesWholeSecondsButHasNoWholeVideoScore) {
    panel.add_run(sample());
    // Select 7 before changing pages. CVVDP's last second starts at 6.
    range(3, 7);
    auto& chart = show("cvvdp").chart();
    EXPECT_EQ(stats.item(0, details_column(panel))->text(), "8.500");
    EXPECT_TRUE(stats_hint(panel).contains("whole seconds"));
    expect_shading(chart, 0.1, 0.3);
    const auto table_rows = export_table(panel).second;
    ASSERT_EQ(table_rows.size(), 1U);
    EXPECT_EQ(std::get<2>(table_rows.front()).at(0), "—");
    export_statistics(panel, true);
    const auto data = Json::parse(std::ifstream(folder / suggested.toStdString()));
    EXPECT_EQ(data.at("frames"), (Json{{"first_frame", 3}, {"last_frame", 7}}));
    EXPECT_EQ(data.at("columns").at(1), "score");
    EXPECT_TRUE(data.at("rows").at(0).at(1).is_null());
    panel.remove_runs({id_of(panel, "a")});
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
    EXPECT_EQ(range_start_spin(panel).value(), 2);
    EXPECT_EQ(range_end_spin(panel).value(), 6);
    EXPECT_EQ(frame_spin(panel).value(), 0);
    EXPECT_TRUE(stats_hint(panel).contains("frames 2 to 6"));
    expect_shading(chart, 1.5 / 30, 6.5 / 30);
    zoom(vmaf, 0.1, 0.1);
    drag(0.12, 0.15, Qt::NoModifier);
    EXPECT_LT(in_view(vmaf).first, 0.1);
    EXPECT_EQ(range_end_spin(panel).value(), 6);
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
    EXPECT_EQ(graph_menu(panel, vmaf, at, menu).mid(0, 2),
              (QStringList{"Show frame in Video Compare > short: frame 2",
                           "Show frame in Video Compare > a: frame 5"}));
    std::vector<std::pair<std::string, int>> asked;
    QObject::connect(&panel, &GraphPanel::video_compare_requested,
                     [&](const std::string& id, int frame) { asked.emplace_back(id, frame); });
    ASSERT_FALSE(menu.actions().isEmpty());
    auto* videos = menu.actions().front()->menu();
    ASSERT_NE(videos, nullptr);
    ASSERT_FALSE(videos->actions().isEmpty());
    videos->actions().back()->trigger();
    EXPECT_EQ(asked, (std::vector<std::pair<std::string, int>>{{"id-a", 5}}));
    EXPECT_FALSE(graph_menu(panel, vmaf, {}, outside).join('\n').contains("Video Compare"));
    panel.remove_by_identities({"id-short"});
    chart.resize(800, 400);
    EXPECT_EQ(graph_menu(panel, vmaf, at, single).value(0), "Show frame 5 in Video Compare");
}

TEST_F(GraphTest, KeyboardMenuKeepsTheExactCursorFrameOnASubpixelTimeline) {
    std::vector<float> values(3000, 95);
    values[1503] = 30;
    panel.add_run(run("long", values));
    auto& vmaf = show();
    auto& chart = vmaf.chart();
    chart.resize(800, 400);
    const auto press = [&](int key, Qt::KeyboardModifiers modifiers = {}) {
        QKeyEvent event(QEvent::KeyPress, key, modifiers);
        QCoreApplication::sendEvent(&chart, &event);
    };
    for (int target : {1500, 1501, 777}) {
        SCOPED_TRACE(target);
        press(Qt::Key_Home);
        for (int step = 0; step < target / 10; ++step) press(Qt::Key_Right, Qt::ShiftModifier);
        for (int step = 0; step < target % 10; ++step) press(Qt::Key_Right);
        EXPECT_TRUE(readout(vmaf).contains(QRegularExpression(QStringLiteral("frame +%1 ").arg(target))));
        QString first;
        QObject lifetime;
        QTimer::singleShot(0, &lifetime, [&] {
            if (auto* menu = qobject_cast<QMenu*>(QApplication::activePopupWidget())) {
                if (!menu->actions().isEmpty()) first = menu->actions().front()->text();
                menu->close();
            }
        });
        const auto center = chart.rect().center();
        QContextMenuEvent event(QContextMenuEvent::Keyboard, center, chart.mapToGlobal(center));
        QCoreApplication::sendEvent(&chart, &event);
        EXPECT_EQ(first, QStringLiteral("Show frame %1 in Video Compare").arg(target));
    }
}

TEST_F(GraphTest, TheMetricBarIsAtTheTopAndFirstToTab) {
    panel.resize(1200, 800);
    auto* bar = panel.findChild<QWidget*>("graphMetricBar");
    ASSERT_NE(bar, nullptr);
    EXPECT_FALSE(bar->isVisible());
    panel.add_run(run("a", {90, 80}));
    QApplication::processEvents();
    EXPECT_TRUE(bar->isVisible());
    EXPECT_LT(bar->mapTo(&panel, QPoint()).y(), stats.mapTo(&panel, QPoint()).y());
    const auto stops = dev::tab_stops(&panel);
    ASSERT_GE(stops.size(), 3U);
    EXPECT_NE(qobject_cast<TabPills*>(stops[0]), nullptr);
    EXPECT_EQ(stops[1], &stats);
    EXPECT_EQ(stops[2]->accessibleName(), "Save graph");
}

TEST_F(GraphPanelTest, TabReachesBothChartsAndAddingAMetricPreservesKeyboardFocus) {
    keyboard::install();
    QWidget window;
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    GraphPanel panel(&colors, test_session().writes(), exports, host);
    (new QVBoxLayout(&window))->addWidget(&panel);
    window.resize(1200, 900);
    window.show();
    window.activateWindow();
    panel.add_run({shared(vmaf_result("a.mkv", {80, 81, 82, 83})), "a", {}});
    QApplication::processEvents();
    auto& vmaf = page(panel, "vmaf");
    auto* pills = panel.findChild<TabPills*>();
    ASSERT_NE(pills, nullptr);
    for (bool focusable : {true, false}) {
        if (!focusable) vmaf.chart().setFocusPolicy(Qt::NoFocus);
        pills->setFocus(Qt::TabFocusReason);
        QApplication::processEvents();
        ASSERT_EQ(QApplication::focusWidget(), pills);
        std::array<QWidget*, 5> stops{};
        for (auto& stop : stops) {
            ASSERT_NE(QApplication::focusWidget(), nullptr);
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
            QApplication::processEvents();
            stop = QApplication::focusWidget();
        }
        EXPECT_NE(stops[1], stops[2]) << "Tab stuck on Save graph";
        EXPECT_EQ(std::ranges::find(stops, &vmaf.chart()) != stops.end(), focusable);
    }
    vmaf.chart().setFocusPolicy(Qt::StrongFocus);
    vmaf.chart().setFocus(Qt::TabFocusReason);
    QApplication::processEvents();
    ASSERT_EQ(QApplication::focusWidget(), &vmaf.chart());
    ASSERT_TRUE(keyboard::focus_visible());
    auto result = vmaf_result("b.mkv", {70, 71, 72, 73});
    add_frames(result, "psnr", {0, 1, 2, 3}, {40, 41, 42, 43});
    panel.add_run({shared(result), "b", {}});
    QApplication::processEvents();
    EXPECT_EQ(QApplication::focusWidget(), &vmaf.chart());
    EXPECT_TRUE(keyboard::focus_visible());
    keyboard::set_focus_visible(false);
    EXPECT_EQ(&page(panel, "vmaf"), &vmaf);
    for (const auto* key : {"vmaf", "psnr"}) {
        SCOPED_TRACE(key);
        auto& chart = page(panel, key).chart();
        auto* before = chart.previousInFocusChain();
        while (before != &chart && (!(before->focusPolicy() & Qt::TabFocus) || !before->isVisible())) {
            before = before->previousInFocusChain();
        }
        const auto* button = qobject_cast<QAbstractButton*>(before);
        ASSERT_NE(button, nullptr);
        EXPECT_EQ(button->text(), "Save graph");
    }
}

TEST_F(GraphTest, FilmLengthNameDoesNotHideUnderTheScrollBar) {
    panel.resize(1280, 800);
    panel.add_run({shared(vmaf_result(test_names::text(test_names::film), std::vector<float>(10, 90))),
                   test_names::stem(test_names::film), "row film"});
    QCoreApplication::processEvents();
    ASSERT_EQ(stats.rowCount(), 1);
    EXPECT_TRUE(test_names::row_shown_whole(stats, 0));
}

TEST_F(GraphPanelTest, SwitchingMetricsPreservesLayoutWithAndWithoutHorizontalScrolling) {
    const std::string name = "Example Feature Title (2019) 2160p UHD x265 HEVC 10-bit CRF 19.5";
    auto result = *range_run(name + ".mkv", std::vector<float>(10, 93));
    for (const char* key : {"vmaf_neg", "vmaf_v1", "psnr", "ssim", "xpsnr", "ssimulacra2", "butteraugli"}) {
        add_frames(result, key, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, std::vector<float>(10, 0.9F));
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
    VideoColors colors;
    FakeExports exports;
    FakeGraphHost host;
    GraphPanel panel(&colors, test_session().writes(), exports, host);
    (new QVBoxLayout(&window))->addWidget(&panel);
    window.resize(1600, 900);
    window.show();
    panel.add_run({shared(result), QString::fromStdString(name), {}});
    const auto keys = shown_metrics(panel);
    ASSERT_EQ(keys.size(), 9U);
    auto& stats = table(panel);
    const auto settle = [] {
        for (int i = 0; i < 3; ++i) {
            QCoreApplication::sendPostedEvents(nullptr, QEvent::LayoutRequest);
            QCoreApplication::sendPostedEvents(nullptr, QEvent::MetaCall);
        }
    };
    std::set<int> lengths;
    for (const auto& key : keys) {
        page(panel, key);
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
            auto& shown = page(panel, key);
            auto& chart = shown.chart();
            const auto& hint = stats_hint_label(panel);
            const auto& note = metric_hint_label(panel);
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
            const auto text = metric_hint(panel);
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

}  // namespace
}  // namespace vml::app
