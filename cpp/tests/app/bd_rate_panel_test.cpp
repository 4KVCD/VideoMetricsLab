// The BD-rate tab (bd_rate_panel.h): its encodes from CSV files and scored
// videos, its table, chart and exports. The numbers themselves are the
// command line's, tested there (cli_test.cpp, bd_rate_test.cpp).
#include "bd_rate_panel.h"
#include "fake_hosts.h"

#include <QComboBox>
#include <QCoreApplication>
#include <QFile>
#include <QHeaderView>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QPushButton>
#include <QScrollBar>
#include <QTableWidget>
#include <QTemporaryDir>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "popup_panel.h"
#include "text_panel.h"
#include "rate_curve_chart.h"
#include "theme.h"
#include "vml/platform/system.h"

namespace vml::app {
namespace {

using ScoredRun = GraphPanel::Run;

ScoredRun scored(const std::string& name, long long kbps, const std::string& reference = "refs/clip.y4m") {
    auto result = std::make_shared<ComparisonResult>();
    result->source = reference;
    result->distorted = name + ".mkv";
    result->distorted_info.bit_rate = kbps * 1000;
    result->metric_results.add(FrameMetricResult{"vmaf", {0}, {0.0}, {90.0F}, {}});
    return {result, {}, name};
}

class BdPanelTest : public ::testing::Test {
protected:
    FakeExports exports;
    std::vector<ScoredRun> runs;
    BdRatePanel panel{[this] { return runs; }, exports};
    BdRatePanel::Side& anchor = panel.anchor;
    BdRatePanel::Side& test = panel.test;
    QStringList listed;

    void add(BdRatePanel::Side& side, std::vector<int> chosen) {
        panel.choose_videos = [this, chosen](QWidget*, const QStringList& items, const auto& accept) {
            listed = items;
            accept(chosen);
        };
        if (!panel.isVisible()) panel.show();
        panel.scored_videos_changed();
        side.add_videos_button->click();
    }
    void SetUp() override {
        panel.dialogs.inform = [](const QString&, const QString& message) { ADD_FAILURE() << message.toStdString(); };
    }
};

class BdImports : public BdPanelTest {
protected:
    QTemporaryDir folder;
    void load(BdRatePanel::Side& side, const QString& name, const QByteArray& text) {
        ASSERT_TRUE(folder.isValid());
        QFile file(folder.filePath(name));
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        ASSERT_EQ(file.write(text), text.size());
        file.close();
        panel.dialogs.open_file = [path = file.fileName()](const QString&, const QString& filter) {
            EXPECT_EQ(filter, "CSV or JSON file (*.csv *.json)");
            return path;
        };
        side.import_button->click();
    }
};

TEST_F(BdImports, TableChartAndExportsFollowTheSelection) {
    exports.failures_unexpected = true;
    load(anchor, "fast.csv", "sequence,kbps,vmaf,psnr\ns1,1000,30,30\ns1,2000,33,33\ns1,4000,36,36\ns1,8000,39,39\n"
                             "s2,1000,30,30\ns2,2000,33,33\ns2,4000,36,36\ns2,8000,39,39\n");
    load(test, "slow.csv", "sequence,kbps,vmaf,psnr\ns1,500,30,30\ns1,1000,33,33\ns1,2000,36,36\ns1,4000,39,39\n"
                           "s2,1000,30,30\ns2,2000,33,\ns2,4000,36,36\ns2,8000,39,39\n");
    ASSERT_TRUE(panel.report());
    ASSERT_EQ(panel.results->rowCount(), 4);
    EXPECT_EQ(panel.results->item(2, 1)->text(), QStringLiteral("\u221250.0%"));
    EXPECT_EQ(panel.results->item(2, 1)->foreground().color(), theme::color("good"));
    EXPECT_EQ(panel.results->item(1, 1)->text(), QStringLiteral("\u221225.0%"));
    EXPECT_TRUE(panel.results->isColumnHidden(2));  // No NEG on either side.
    EXPECT_EQ(panel.results->item(3, 4)->toolTip(), "not scored at every encode");
    ASSERT_TRUE(panel.chart->plot());
    EXPECT_EQ(panel.chart->shared_scores(), (std::pair{30.0, 39.0}));
    panel.results->setCurrentCell(3, 0);
    panel.metric_combo->setCurrentIndex(panel.metric_combo->findData("psnr"));
    test.name_edit->setText("slower");
    EXPECT_TRUE(panel.heading_label->text().startsWith("slower against fast."));
    ASSERT_TRUE(panel.chart->plot());
    EXPECT_EQ(panel.chart->plot()->label, "PSNR: n/a (not scored at every encode)");
    EXPECT_EQ(panel.chart->plot()->test.name, "slower");

    QString copied;
    panel.copy_text = [&](const QString& text) { copied = text; };
    panel.copy_button->click();
    auto visible = *panel.report();
    visible.metrics = {"vmaf", "psnr"};
    EXPECT_EQ(copied.toStdString(), bd_rate_table(visible, "fast", "slower"));
    // Save As writes to the chosen destination, independently of Quick Save.
    QFile chosen(folder.filePath("chosen.csv"));
    panel.dialogs.save_file = [path = chosen.fileName()](const QString&, const QString&, const QString&) { return path; };
    QMenu formats;
    panel.table_save->save_as(formats);
    ASSERT_EQ(formats.actions().size(), 2);
    EXPECT_EQ(formats.actions()[0]->text(), "Table as JSON...");
    EXPECT_EQ(formats.actions()[1]->text(), "Table as CSV...");
    formats.actions()[1]->trigger();
    ASSERT_TRUE(chosen.open(QIODevice::ReadOnly));
    EXPECT_EQ(chosen.readAll().toStdString(), bd_rate_csv(*panel.report()));
    exports.told.clear();
    exports.saves = {[this] { return folder.path(); }, [] { return std::vector<std::string>{"json", "csv"}; },
                     QuickSaveRunner{}};
    panel.table_save->refresh();
    panel.table_save->click();
    panel.chart_save->click();
    ASSERT_EQ(exports.told.size(), 2U);
    QFile json(folder.filePath("slower vs fast - BD-rate.json"));
    ASSERT_TRUE(json.open(QIODevice::ReadOnly));
    const auto doc = nlohmann::json::parse(json.readAll().toStdString());
    EXPECT_EQ(doc.at("format"), "bdrate-1");
    EXPECT_EQ(doc.at("test"), "slower");
    EXPECT_EQ(doc.at("anchor"), "fast");
    QFile csv(folder.filePath("slower vs fast - BD-rate.csv"));
    ASSERT_TRUE(csv.open(QIODevice::ReadOnly));
    EXPECT_EQ(csv.readAll().toStdString(), bd_rate_csv(*panel.report()));
    EXPECT_FALSE(QImage(folder.filePath("slower vs fast - BD-rate PSNR.png")).isNull());
    test.clear_button->click();
    EXPECT_FALSE(panel.report());
    EXPECT_FALSE(panel.chart->plot());
    EXPECT_TRUE(test.name_edit->text().isEmpty());
}

TEST_F(BdImports, FailedImportPreservesExistingEncodes) {
    load(anchor, "x264.json", R"({"format": 2, "videos": [
        {"reference": "Y:/clips/s1.y4m", "bit_rate": 1000000, "metrics": {"vmaf": {"score": 30}}},
        {"reference": "Y:/clips/s1.y4m", "bit_rate": 2000000, "metrics": {"vmaf": {"score": 33}}}]})");
    ASSERT_EQ(anchor.sources.size(), 1U);
    panel.import_file(anchor, folder.filePath("none.csv"));
    load(anchor, "bad.csv", "no,such,columns\n1,2,3\n");
    ASSERT_EQ(exports.failures.size(), 2U);
    EXPECT_EQ(exports.failures[0].first, "Not imported: none.csv");
    EXPECT_TRUE(exports.failures[0].second.startsWith("Could not read"));
    EXPECT_EQ(exports.failures[1].first, "Not imported: bad.csv");
    EXPECT_EQ(anchor.name_edit->text(), "x264");
    ASSERT_EQ(anchor.sources.size(), 1U);
    ASSERT_EQ(anchor.sources[0].table.encodes.size(), 2U);
    EXPECT_EQ(anchor.sources[0].table.encodes[1].kbps, 2000);
    ASSERT_EQ(anchor.sequences->rowCount(), 1);
    EXPECT_EQ(anchor.sequences->item(0, 0)->text(), "s1");
}

TEST_F(BdImports, MissingRatesLeavePointsWithoutInventingACurve) {
    load(anchor, "a.csv", "sequence,kbps,vmaf\ns1,1000,30\ns1,2000,33\ns1,0,36\ns1,8000,39\n");
    load(test, "b.csv", "sequence,kbps,vmaf\ns1,500,30\ns1,1000,33\ns1,2000,36\ns1,4000,39\n");
    ASSERT_TRUE(panel.chart->plot());
    EXPECT_FALSE(panel.results->isColumnHidden(1));
    EXPECT_EQ(panel.results->item(2, 1)->text(), "n/a");
    EXPECT_EQ(panel.chart->plot()->anchor.points.size(), 3U);
    EXPECT_TRUE(panel.chart->plot()->anchor.line.empty());
    EXPECT_FALSE(panel.chart->plot()->test.line.empty());
    EXPECT_FALSE(panel.chart->shared_scores());
    theme::ChartColours colours = theme::chart_colours(false);
    colours.background = QColor("#123456");
    panel.chart->resize(640, 300);
    EXPECT_EQ(panel.chart->render(colours).toImage().pixelColor(1, 1), colours.background);
    auto empty = *panel.chart->plot();
    empty.anchor = empty.test = {};
    panel.chart->set_plot(empty);
    const auto withheld = panel.chart->render(colours).toImage();
    empty.label.clear();
    panel.chart->set_plot(empty);
    EXPECT_NE(withheld, panel.chart->render(colours).toImage());
    test.clear_button->click();
    load(test, "c.csv", "sequence,kbps,vmaf\nt1,500,30\n");
    EXPECT_FALSE(panel.report());
    EXPECT_TRUE(panel.warnings().contains("s1: only in the anchor, left out"));
    EXPECT_TRUE(panel.warnings().contains("t1: only in the test, left out"));
}

TEST_F(BdPanelTest, RescoringFollowsOnlyAnUnambiguousReplacement) {
    runs = {scored("q27", 2000), scored("q32", 1000)};
    add(anchor, {0, 1});
    ASSERT_EQ(anchor.sources.size(), 2U);
    const auto first_rate = [&] { return anchor.sources.at(0).table.encodes.at(0).kbps; };
    EXPECT_EQ(first_rate(), 2000);
    runs[0] = scored("q27", 2500);
    panel.bring_videos_up_to_date();
    EXPECT_EQ(first_rate(), 2500);
    runs[0] = scored("q27", 3000);
    runs[0].identity = "second run";
    panel.bring_videos_up_to_date();
    EXPECT_EQ(first_rate(), 3000);
    add(anchor, {0});
    EXPECT_EQ(anchor.sources.size(), 2U);
    EXPECT_TRUE(anchor.note->text().isEmpty());

    runs = {scored("q27", 4000), scored("q27", 5000), scored("q32", 0)};
    runs[1].identity = "alternate";
    panel.bring_videos_up_to_date();
    ASSERT_EQ(anchor.sources.size(), 1U);
    EXPECT_EQ(first_rate(), 3000);  // Two replacements, neither uniquely matches.
    EXPECT_TRUE(anchor.note->toolTip().contains("q32"));
    EXPECT_TRUE(anchor.note->text().contains("bitrate is no longer known"));
    runs.clear();
    panel.bring_videos_up_to_date();
    EXPECT_EQ(first_rate(), 3000);  // Removing a session row keeps its last scores.
}

TEST_F(BdPanelTest, ASecondTakeOfTheSameFileBelongsOnTheOtherSide) {
    const auto own = scored("q27", 2000);
    auto twin = std::make_shared<ComparisonResult>(*own.result);
    twin->distorted = "q27 [without film grain].mkv";
    twin->distorted_info.path = "q27.mkv";
    twin->metric_results.add(FrameMetricResult{"vmaf", {0}, {0.0}, {80.0F}, {}});
    runs = {own, ScoredRun{twin, {}, "twin"}};
    add(test, {0, 1});
    ASSERT_EQ(test.sources.size(), 1U);
    EXPECT_EQ(test.sources[0].table.encodes.at(0).scores.at("vmaf"), 90.0);
    EXPECT_TRUE(test.note->text().contains("same file"));
    EXPECT_TRUE(test.note->toolTip().contains("without film grain"));
    add(anchor, {1});
    ASSERT_EQ(anchor.sources.size(), 1U);
    EXPECT_EQ(anchor.sources[0].table.encodes.at(0).scores.at("vmaf"), 80.0);
}

TEST_F(BdPanelTest, ARangeNeedsItsOwnRateAndRefusalsIdentifyTheVideo) {
    auto part = std::make_shared<ComparisonResult>(*scored("q32", 1000).result);
    part->distorted_info.bit_rate_whole_file = true;
    FrameMetricResult scores{"psnr", {0}, {0.0}, {40.0F}, {}};
    scores.provenance.parameters["range_frames"] = "[0,1]";
    part->metric_results.add(scores);
    auto resized = std::make_shared<ComparisonResult>(*scored("q37", 500).result);
    resized->resample_target = ResampleTarget{};
    runs = {ScoredRun{part, {}, "q32"}, ScoredRun{resized, {}, "q37"}, scored("q42", 0)};
    add(anchor, {0, 1, 2});
    EXPECT_TRUE(anchor.sources.empty());
    ASSERT_EQ(listed.size(), 3);
    EXPECT_TRUE(listed[0].contains("part of its length"));
    EXPECT_TRUE(listed[1].contains("resolution test"));
    EXPECT_TRUE(listed[2].contains("bitrate unknown"));
    for (const auto& name : {"q32", "q37", "q42"}) {
        EXPECT_TRUE(anchor.note->toolTip().contains(name));
    }
    auto measured = std::make_shared<ComparisonResult>(*part);
    measured->scored_bit_rate = 1500000;
    runs[0].result = measured;
    add(anchor, {0});
    ASSERT_EQ(anchor.sources.size(), 1U);
    EXPECT_EQ(anchor.sources[0].table.encodes.at(0).kbps, 1500);
    EXPECT_TRUE(panel.warnings().isEmpty());
    runs[0].result = part;
    panel.bring_videos_up_to_date();
    EXPECT_TRUE(anchor.sources.empty());
    EXPECT_TRUE(anchor.note->text().contains("part of its length"));
    EXPECT_TRUE(anchor.note->toolTip().contains("q32"));
}

TEST_F(BdPanelTest, WarningsIdentifyAmbiguousRatesAndReferences) {
    auto whole = std::make_shared<ComparisonResult>(*scored("a", 2000, "one/clip.y4m").result);
    whole->distorted_info.bit_rate_whole_file = true;
    runs = {ScoredRun{whole, {}, "a"}, scored("b", 1000, "two/clip.y4m")};
    add(anchor, {0});
    add(test, {1});
    const QString warning = "clip: its encodes have different references, " +
                            QString::fromStdString(platform::path_text(std::filesystem::path("one/clip.y4m"))) + ", " +
                            QString::fromStdString(platform::path_text(std::filesystem::path("two/clip.y4m")));
    panel.warnings_button->click();
    const auto* popup = panel.findChild<TextPanel*>();
    ASSERT_NE(popup, nullptr);
    EXPECT_TRUE(popup->isVisible());
    EXPECT_TRUE(popup->text().contains(warning));
    EXPECT_TRUE(panel.warnings().contains("a.mkv: its bitrate is the whole file's, soundtrack included"));
}

TEST_F(BdPanelTest, AddOnlyIncludesCheckedVideosAndRechecksAvailabilityWhenShown) {
    panel.resize(800, 600);
    panel.show();
    EXPECT_FALSE(anchor.add_videos_button->isEnabled());
    QCoreApplication::processEvents();
    EXPECT_TRUE(test.empty_note->isVisible());
    const std::string prefix(180, 'x');
    runs = {scored(prefix + "a", 2000), scored(prefix + "b", 1000)};
    panel.scored_videos_changed();
    anchor.add_videos_button->click();
    auto* popup = panel.findChild<PopupPanel*>("addScoredVideos");
    ASSERT_NE(popup, nullptr);
    auto* list = popup->findChild<QListWidget*>();
    ASSERT_NE(list, nullptr);
    ASSERT_EQ(list->count(), 2);
    EXPECT_NE(list->item(0)->text(), list->item(1)->text());
    EXPECT_FALSE(list->horizontalScrollBar()->isVisible());
    EXPECT_LE(list->visualItemRect(list->item(1)).bottom(), list->viewport()->rect().bottom());
    QPushButton* accept = nullptr;
    for (auto* button : popup->findChildren<QPushButton*>()) {
        if (button->text() == "Add") accept = button;
    }
    ASSERT_NE(accept, nullptr);
    EXPECT_FALSE(accept->isEnabled());
    list->item(1)->setCheckState(Qt::Checked);
    accept->click();
    ASSERT_EQ(anchor.sources.size(), 1U);
    EXPECT_EQ(anchor.sources[0].table.encodes.at(0).kbps, 1000);
    EXPECT_FALSE(anchor.empty_note->isVisible());
    anchor.clear_button->click();
    EXPECT_TRUE(anchor.empty_note->isVisible());
    panel.hide();
    runs.clear();
    panel.scored_videos_changed();
    panel.show();
    EXPECT_FALSE(test.add_videos_button->isEnabled());
}

TEST_F(BdPanelTest, TheEmptyTablesBarIsUnderItsHeader) {
    panel.resize(300, 600);
    panel.show();
    QCoreApplication::processEvents();
    const QScrollBar* bar = panel.results->horizontalScrollBar();
    ASSERT_TRUE(bar->isVisible());
    const QHeaderView* header = panel.results->horizontalHeader();
    EXPECT_LE(header->mapTo(panel.results, QPoint(0, header->height())).y(),
              bar->mapTo(panel.results, QPoint(0, 0)).y());
}

TEST(RateCurveChart, TheRateAxisAlwaysHasNumbers) {
    const double lo = std::log10(622.0);
    const double hi = std::log10(861.0);
    const double pad = (hi - lo) * 0.05;
    EXPECT_EQ(rate_ticks(lo - pad, hi + pad), (std::vector<double>{700, 800}));
    // Where 1, 2 and 5 times a power of ten give two or more, those alone.
    EXPECT_EQ(rate_ticks(std::log10(300.0), std::log10(3000.0)), (std::vector<double>{500, 1000, 2000}));
    // One of them inside: kept, with round rates around it.
    EXPECT_EQ(rate_ticks(std::log10(1700.0), std::log10(2550.0)), (std::vector<double>{1800, 2000, 2200, 2400}));
}

}  // namespace
}  // namespace vml::app
