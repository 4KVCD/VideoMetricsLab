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

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "popup_panel.h"
#include "rate_curve_chart.h"
#include "text_panel.h"
#include "test_names.h"
#include "theme.h"
#include "vml/platform/system.h"

namespace vml::app {
namespace {

// The Add videos panel answered at once, as `pick` picks.
BdRatePanel::ChooseVideos answer(std::function<std::vector<int>(const QStringList&)> pick) {
    return [pick = std::move(pick)](QWidget*, const QStringList& items,
                                    const std::function<void(const std::vector<int>&)>& add) { add(pick(items)); };
}

// A CSV file in `folder` with `text`; its path.
QString write_csv(const QTemporaryDir& folder, const QString& name, const QByteArray& text) {
    const QString path = folder.filePath(name);
    QFile file(path);
    EXPECT_TRUE(file.open(QIODevice::WriteOnly));
    file.write(text);
    return path;
}

// A scored comparison of a video at `bits_per_second` against `reference`.
GraphPanel::Run scored_run(const std::string& reference, long long bits_per_second, bool whole_file,
                           const std::string& identity) {
    auto result = std::make_shared<ComparisonResult>();
    result->source = reference;
    result->distorted = identity + ".mkv";
    result->distorted_info.bit_rate = bits_per_second;
    result->distorted_info.bit_rate_whole_file = whole_file;
    result->metric_results.add(FrameMetricResult{"vmaf", {0}, {0.0}, {90.0F}, {}});
    return {result, QString(), identity};
}

// The anchor's and the test's CSV files: s1's test at half the rate (-50 %),
// s2 the same but for a PSNR not scored (n/a); every other metric scored by
// neither, its column hidden; the table, its colours and tooltips, the chart of s1 (the
// first sequence), Copy as markdown and Export CSV as the command line's
// text; then scored videos added (one without a bitrate refused, one with
// a whole file's rate warned of), and Clear.
// VML Modern's roles: the options a toolbar, the results and the chart each
// a card, the heading the results' title, each side's Clear quiet.
TEST(BdRatePanel, ItsPartsHaveTheirRoles) {
    FakeExports exports;
    BdRatePanel panel([] { return std::vector<GraphPanel::Run>{}; }, exports);
    const auto role = [](const QWidget* widget) { return widget->property("vmlRole").toString(); };
    EXPECT_EQ(role(panel.group_combo->parentWidget()), "toolbar");
    EXPECT_EQ(role(panel.results->parentWidget()), "card");
    EXPECT_EQ(role(panel.heading_label->parentWidget()), "card");
    EXPECT_EQ(role(panel.chart->parentWidget()), "card");
    EXPECT_EQ(role(panel.anchor.clear_button), "quiet");
    EXPECT_EQ(role(panel.test.clear_button), "quiet");
    EXPECT_EQ(role(panel.heading_label), "title");
}

TEST(BdRatePanel, ShowsTheBdRatesOfTwoEncoders) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    std::vector<GraphPanel::Run> runs{scored_run("refs/baseball.y4m", 6551340, false, "q27"),
                                      scored_run("refs/baseball.y4m", 0, false, "q32"),
                                      scored_run("refs/baseball.y4m", 2000000, true, "q37")};
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    QStringList informed;
    panel.dialogs.inform = [&informed](const QString& title, const QString&) { informed.append(title); };
    exports.failures_unexpected = true;
    QString copied;
    panel.copy_text = [&copied](const QString& text) { copied = text; };
    EXPECT_FALSE(panel.report());
    EXPECT_FALSE(panel.copy_button->isEnabled());

    panel.import_file(panel.anchor, write_csv(folder, "fast.csv",
                                             "sequence,kbps,vmaf,psnr\ns1,1000,30,30\ns1,2000,33,33\ns1,4000,36,36\n"
                                             "s1,8000,39,39\ns2,1000,30,30\ns2,2000,33,33\ns2,4000,36,36\n"
                                             "s2,8000,39,39\n"));
    panel.import_file(panel.test, write_csv(folder, "slow.csv",
                                           "sequence,kbps,vmaf,psnr\ns1,500,30,30\ns1,1000,33,33\ns1,2000,36,36\n"
                                           "s1,4000,39,39\ns2,1000,30,30\ns2,2000,33,\ns2,4000,36,36\n"
                                           "s2,8000,39,39\n"));
    ASSERT_TRUE(panel.report());
    EXPECT_EQ(panel.anchor.name_edit->text(), "fast");
    EXPECT_EQ(panel.anchor.sequences->rowCount(), 2);
    EXPECT_EQ(panel.heading_label->text(),
              "slow against fast. Sequences in both: 2. Negative: less bitrate for the same score.");
    // A column per metric, only those with a BD-rate shown (VMAF, PSNR);
    // mean, median, s1, s2
    int shown_columns = 0;
    for (int column = 0; column < panel.results->columnCount(); ++column) {
        shown_columns += panel.results->isColumnHidden(column) ? 0 : 1;
    }
    ASSERT_EQ(shown_columns, 3);
    EXPECT_EQ(panel.results->horizontalHeaderItem(1)->text(), "VMAF v0.6.1");
    ASSERT_EQ(panel.results->rowCount(), 4);
    const QTableWidgetItem* s1_vmaf = panel.results->item(2, 1);
    EXPECT_EQ(panel.results->item(2, 0)->text(), "s1");
    EXPECT_EQ(s1_vmaf->text(), QString::fromUtf8("\xE2\x88\x92" "50.0%"));
    EXPECT_EQ(s1_vmaf->foreground().color(), theme::color("good"));
    EXPECT_EQ(panel.results->item(3, 4)->text(), "n/a");  // s2's PSNR
    EXPECT_EQ(panel.results->item(3, 4)->toolTip(), "not scored at every encode");
    EXPECT_TRUE(panel.results->isColumnHidden(2));  // VMAF NEG: scored by neither
    EXPECT_EQ(panel.results->item(1, 1)->text(), QString::fromUtf8("\xE2\x88\x92" "25.0%"));  // the median

    // The chart: s1, VMAF, the anchor's four encodes and the test's, the
    // scores both cover shaded
    ASSERT_TRUE(panel.chart->plot());
    EXPECT_EQ(panel.chart->plot()->anchor.points.size(), 4u);
    EXPECT_EQ(panel.chart->plot()->test.name, "slow");
    EXPECT_EQ(panel.chart->plot()->label, QString::fromUtf8("VMAF v0.6.1: \xE2\x88\x92" "50.0%"));
    EXPECT_EQ(panel.chart->shared_scores(), (std::pair{30.0, 39.0}));
    panel.results->setCurrentCell(3, 0);
    panel.metric_combo->setCurrentIndex(panel.metric_combo->findData("psnr"));
    EXPECT_EQ(panel.chart->plot()->label, "PSNR: n/a (not scored at every encode)");

    panel.test.name_edit->setText("slower");  // the heading, the legend and the copy follow
    EXPECT_TRUE(panel.heading_label->text().startsWith("slower against fast."));
    EXPECT_EQ(panel.chart->plot()->test.name, "slower");
    panel.copy_button->click();
    BdRateReport shown_report = *panel.report();  // the copy: the columns shown
    shown_report.metrics = {"vmaf", "psnr"};
    EXPECT_EQ(copied.toStdString(), bd_rate_table(shown_report, "fast", "slower"));
    const QString exported = folder.filePath("bd.csv");
    panel.dialogs.save_file = [&exported](const QString&, const QString&, const QString&) { return exported; };
    // The table card's save button: Save as... on a right-click, JSON first.
    QMenu items;
    panel.table_save->save_as(items);
    ASSERT_EQ(items.actions().size(), 2);
    EXPECT_EQ(items.actions()[0]->text().toStdString(), "Table as JSON...");
    EXPECT_EQ(items.actions()[1]->text().toStdString(), "Table as CSV...");
    items.actions()[1]->trigger();
    QFile file(exported);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    EXPECT_EQ(file.readAll().toStdString(), bd_rate_csv(*panel.report()));
    // At one click, in the export folder: the table as JSON (the command
    // line's bdrate --json, the encoders named) and CSV; the chart as PNG.
    // No background runner: the files are written at once.
    exports.saves = {[&folder] { return folder.path(); }, [] { return std::vector<std::string>{"json", "csv"}; },
                     QuickSaveRunner{}};
    exports.told.clear();  // the reports from here on
    const std::vector<ExportOutcome>& told = exports.told;
    panel.table_save->refresh();  // as the pointer coming to it does
    panel.table_save->click();
    panel.chart_save->click();
    ASSERT_EQ(told.size(), 2U);
    EXPECT_EQ(told[0].files.size(), 2) << told[0].error.toStdString();
    EXPECT_EQ(told[1].files.size(), 1) << told[1].error.toStdString();
    QFile json(folder.filePath("slower vs fast - BD-rate.json"));
    ASSERT_TRUE(json.open(QIODevice::ReadOnly));
    const auto document = nlohmann::json::parse(json.readAll().toStdString());
    EXPECT_EQ(document["format"], "bdrate-1");
    EXPECT_EQ(document["anchor"], "fast");
    EXPECT_EQ(document["test"], "slower");
    EXPECT_EQ(document["test_name"], "slower");
    EXPECT_TRUE(QFile::exists(folder.filePath("slower vs fast - BD-rate.csv")));
    EXPECT_TRUE(QFile::exists(folder.filePath("slower vs fast - BD-rate PSNR.png")));

    // Scored videos: the one without a bitrate refused, the whole file's
    // rate among the warnings
    panel.choose_videos = answer([](const QStringList& items) {
        EXPECT_EQ(items.size(), 3);
        EXPECT_EQ(items[0], "q27.mkv (reference baseball.y4m, 6551 kb/s)");
        return std::vector<int>{0, 1, 2};
    });
    panel.anchor.add_videos_button->click();
    EXPECT_TRUE(informed.isEmpty());  // said in the card, not a window
    EXPECT_EQ(panel.anchor.note->text(), "1 video not added: its bitrate is not known.");
    EXPECT_FALSE(panel.anchor.note->toolTip().isEmpty());  // its name
    EXPECT_TRUE(panel.test.note->text().isEmpty());
    EXPECT_EQ(panel.anchor.sources.size(), 3u);
    EXPECT_EQ(panel.anchor.sources.back().table.encodes.front().sequence, "baseball");
    EXPECT_EQ(panel.anchor.sources.back().table.encodes.front().kbps, 2000);
    EXPECT_TRUE(panel.warnings().contains("q37.mkv: its bitrate is the whole file's, soundtrack included"));
    EXPECT_TRUE(panel.warnings().contains("baseball: only in the anchor, left out"));
    ASSERT_TRUE(panel.report());  // its JSON warns of the whole file's rate too, as the command line's does
    EXPECT_NE(
        std::ranges::find(panel.report()->warnings, "q37.mkv: its bitrate is the whole file's, soundtrack included"),
        panel.report()->warnings.end());
    panel.anchor.add_videos_button->click();  // the same videos again: replaced, not added twice
    EXPECT_EQ(panel.anchor.sources.size(), 3u);
    // The warnings: a panel under their button, as Add/remove metrics'.
    panel.warnings_button->click();
    const auto* warnings = panel.findChild<TextPanel*>();
    ASSERT_NE(warnings, nullptr);
    EXPECT_TRUE(warnings->isVisible());
    EXPECT_TRUE(warnings->text().contains("baseball: only in the anchor, left out"));
    panel.findChild<TextPanel*>()->close();
    panel.anchor.clear_button->click();
    EXPECT_TRUE(panel.anchor.note->text().isEmpty());  // Clear takes the note with what it named

    panel.test.clear_button->click();
    EXPECT_FALSE(panel.report());
    EXPECT_EQ(panel.results->rowCount(), 0);
    EXPECT_FALSE(panel.chart->plot());
    EXPECT_TRUE(panel.test.name_edit->text().isEmpty());  // Clear forgot the name too
}

// With no BD-rate for any metric, the main metrics' columns stay, their n/a
// saying why, rather than a table of names alone.
TEST(BdRatePanel, WithNoBdRateAtAllTheMainColumnsStay) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    FakeExports exports;
    BdRatePanel panel([] { return std::vector<GraphPanel::Run>{}; }, exports);
    panel.import_file(panel.anchor,
                      write_csv(folder, "a.csv", "sequence,kbps,vmaf\ns1,1000,30\ns1,2000,33\ns1,4000,36\ns1,8000,\n"));
    panel.import_file(panel.test,
                      write_csv(folder, "b.csv", "sequence,kbps,vmaf\ns1,500,30\ns1,1000,33\ns1,2000,36\ns1,4000,39\n"));
    ASSERT_TRUE(panel.report());
    int shown_columns = 0;
    for (int column = 0; column < panel.results->columnCount(); ++column) {
        shown_columns += panel.results->isColumnHidden(column) ? 0 : 1;
    }
    EXPECT_EQ(shown_columns, 20);  // the names and the main metrics, the planes hidden
    EXPECT_EQ(panel.results->item(2, 1)->text(), "n/a");  // s1's VMAF
    EXPECT_EQ(panel.results->item(2, 1)->toolTip(), "not scored at every encode");
}

// A line scored again gives the tab its new scores; a line gone from the list
// keeps those it had; one that lost its bitrate leaves, and that is said.
TEST(BdRatePanel, ScoredVideosFollowTheirLines) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    std::vector<GraphPanel::Run> runs{scored_run("refs/clip.y4m", 2000000, false, "q27"),
                                      scored_run("refs/clip.y4m", 1000000, false, "q32")};
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    panel.choose_videos = answer([](const QStringList& items) {
        std::vector<int> all(static_cast<std::size_t>(items.size()));
        std::iota(all.begin(), all.end(), 0);
        return all;
    });
    QStringList informed;
    panel.dialogs.inform = [&informed](const QString& title, const QString&) { informed.append(title); };
    panel.anchor.add_videos_button->click();
    const auto rate_of = [&panel](const std::size_t source) {
        return panel.anchor.sources.at(source).table.encodes.front().kbps;
    };
    ASSERT_EQ(panel.anchor.sources.size(), 2u);
    EXPECT_EQ(rate_of(0), 2000);

    runs[0] = scored_run("refs/clip.y4m", 3000000, false, "q27");
    panel.bring_videos_up_to_date();
    EXPECT_EQ(rate_of(0), 3000);

    runs.erase(runs.begin());  // q27 no longer listed
    runs[0] = scored_run("refs/clip.y4m", 0, false, "q32");
    panel.bring_videos_up_to_date();
    ASSERT_EQ(panel.anchor.sources.size(), 1u);
    EXPECT_EQ(rate_of(0), 3000);
    EXPECT_TRUE(informed.isEmpty());
    EXPECT_EQ(panel.anchor.note->text(), "1 video taken out: its bitrate is no longer known.");
    EXPECT_TRUE(panel.anchor.note->toolTip().contains("q32"));
}

// A scored video left out says its true reason (issue KI-31): scored over a
// range, a resolution test, a bitrate not known, each in the command line's
// words; several reasons at once point to the tooltip, which has each with
// its videos. The Add videos list says the same in short.
TEST(BdRatePanel, SaysWhyEachVideoIsLeftOut) {
    for (const RateRefusal reason : {RateRefusal::range, RateRefusal::resolution_test, RateRefusal::no_bitrate}) {
        EXPECT_EQ(BdRatePanel::left_out_text(reason, 1, false).toStdString(),
                  "1 video not added: " + rate_refusal_reason(reason) + ".");
    }
    std::vector<GraphPanel::Run> runs{scored_run("refs/clip.y4m", 2000000, false, "q27"),
                                      scored_run("refs/clip.y4m", 1000000, false, "q32"),
                                      scored_run("refs/clip.y4m", 500000, false, "q37"),
                                      scored_run("refs/clip.y4m", 0, false, "q42")};
    // `run` scored over a range: a score of its range among its scores
    const auto of_a_range = [](const GraphPanel::Run& run) {
        auto result = std::make_shared<ComparisonResult>(*run.result);
        FrameMetricResult part{"psnr", {0}, {0.0}, {40.0F}, {}};
        part.provenance.parameters["range_frames"] = "[0,1]";
        result->metric_results.add(part);
        return GraphPanel::Run{result, run.label, run.identity};
    };
    runs[1] = of_a_range(runs[1]);
    runs[2] = of_a_range(runs[2]);
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    std::vector<int> chosen{1, 2};
    QStringList listed;
    panel.choose_videos = answer([&chosen, &listed](const QStringList& items) {
        listed = items;
        return chosen;
    });
    panel.anchor.add_videos_button->click();
    ASSERT_EQ(listed.size(), 4);
    EXPECT_EQ(listed[0], "q27.mkv (reference clip.y4m, 2000 kb/s)");
    EXPECT_EQ(listed[1], "q32.mkv (reference clip.y4m, scored over part of its length)");
    EXPECT_EQ(listed[3], "q42.mkv (reference clip.y4m, bitrate unknown)");
    EXPECT_TRUE(panel.anchor.sources.empty());
    EXPECT_EQ(panel.anchor.note->text(), "2 videos not added: they were scored over part of their length, and "
                                         "those parts' bitrates have not been read.");
    // The reason again (a narrow window cuts the line off), and their names
    EXPECT_EQ(panel.anchor.note->toolTip(), panel.anchor.note->text() + "\nq32.mkv\nq37.mkv");

    // Several reasons: the count, and each reason with its videos on asking.
    auto resized = std::make_shared<ComparisonResult>(*runs[2].result);
    resized->metric_results = runs[0].result->metric_results;  // of the whole video
    resized->resample_target = ResampleTarget{};
    runs[2].result = resized;
    chosen = {0, 1, 2, 3};
    panel.anchor.add_videos_button->click();
    EXPECT_EQ(listed[2], "q37.mkv (reference clip.y4m, resolution test)");
    EXPECT_EQ(panel.anchor.sources.size(), 1u);
    EXPECT_EQ(panel.anchor.note->text(), "3 videos not added; hover here for why.");
    EXPECT_EQ(panel.anchor.note->toolTip(),
              "1 video not added: it is a resolution test, the reference resized, with no bitrate of its own.\n"
              "q37.mkv\n\n"
              "1 video not added: it was scored over part of its length, and that part's bitrate has not been "
              "read.\nq32.mkv\n\n"
              "1 video not added: its bitrate is not known.\nq42.mkv");

    // An added video scored again over a range is taken out, saying so.
    runs[0] = of_a_range(runs[0]);
    panel.bring_videos_up_to_date();
    EXPECT_TRUE(panel.anchor.sources.empty());
    EXPECT_EQ(panel.anchor.note->text(), "1 video taken out: it is now scored over part of its length, and that "
                                         "part's bitrate has not been read.");
    EXPECT_EQ(panel.anchor.note->toolTip(), panel.anchor.note->text() + "\nq27.mkv");
}

// Scores of a part are rated by that part's own packets: no warning that the
// bitrate is the whole file's, though the file's is (RB82).
TEST(BdRatePanel, APartsOwnBitrateIsNotWarnedOf) {
    auto part = std::make_shared<ComparisonResult>(*scored_run("refs/clip.mkv", 2000000, true, "q27").result);
    part->metric_results = {};
    FrameMetricResult scores{"vmaf", {0}, {0.0}, {90.0F}, {}};
    scores.provenance.parameters["range_frames"] = "[0,1]";
    part->metric_results.add(scores);
    part->scored_bit_rate = 1500000;
    FakeExports exports;
    BdRatePanel panel([&part] { return std::vector<GraphPanel::Run>{{part, QString(), "q27"}}; }, exports);
    panel.choose_videos = answer([](const QStringList&) { return std::vector<int>{0}; });
    panel.anchor.add_videos_button->click();
    ASSERT_EQ(panel.anchor.sources.size(), 1u);
    EXPECT_EQ(panel.anchor.sources[0].table.encodes.front().kbps, 1500);
    EXPECT_TRUE(panel.warnings().isEmpty()) << panel.warnings().join('\n').toStdString();
}

// A file that won't import says so where the window says what an action did
// (the tab bar's indicator), the reason on asking: no window.
// A file scored another way (a film grain twin, a "Test both" companion, another display's CVVDP: a row whose
// made-up path decodes the file) is one take on a side: the second is not added, said, where both made two
// points at one bitrate and a wrong curve with no warning. The other take alone is added, and on the other side.
TEST(BdRatePanel, AFileIsOneTakeOnASide) {
    const GraphPanel::Run own = scored_run("refs/clip.y4m", 2000000, false, "q27");
    auto scored_without = std::make_shared<ComparisonResult>(*own.result);
    scored_without->distorted = "q27 [without film grain].mkv";
    scored_without->distorted_info.path = "q27.mkv";
    scored_without->metric_results.add(FrameMetricResult{"vmaf", {0}, {0.0}, {80.0F}, {}});
    const GraphPanel::Run twin{scored_without, QString(), "q27 twin"};
    std::vector<GraphPanel::Run> runs{own, twin, scored_run("refs/clip.y4m", 1000000, false, "q32")};
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    std::vector<int> chosen{0, 1, 2};
    panel.choose_videos = answer([&chosen](const QStringList&) { return chosen; });
    panel.test.add_videos_button->click();
    ASSERT_EQ(panel.test.sources.size(), 2U);  // q27 and q32
    EXPECT_EQ(panel.test.sources[0].table.encodes.front().scores.at("vmaf"), 90.0);
    EXPECT_EQ(panel.test.note->text(), "1 video not added: the same file is already on this side, scored another way.");
    EXPECT_EQ(panel.test.note->toolTip(), panel.test.note->text() + "\nq27 [without film grain].mkv");
    // Added again, a take replaces itself; the twin on the other side is the file's take there.
    chosen = {0};
    panel.test.add_videos_button->click();
    EXPECT_EQ(panel.test.sources.size(), 2U);
    EXPECT_TRUE(panel.test.note->text().isEmpty());
    chosen = {1};
    panel.anchor.add_videos_button->click();
    ASSERT_EQ(panel.anchor.sources.size(), 1U);
    EXPECT_EQ(panel.anchor.sources[0].table.encodes.front().scores.at("vmaf"), 80.0);
    // Cleared, the side takes the other take.
    panel.test.clear_button->click();
    panel.test.add_videos_button->click();
    EXPECT_EQ(panel.test.sources.size(), 1U);
}

TEST(BdRatePanel, AFileThatWontImportIsToldNotShownInAWindow) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    FakeExports exports;
    BdRatePanel panel([] { return std::vector<GraphPanel::Run>{}; }, exports);
    std::vector<std::pair<QString, QString>>& told = exports.failures;  // (line, details)
    panel.import_file(panel.anchor, folder.filePath("none.csv"));
    ASSERT_EQ(told.size(), 1U);
    EXPECT_EQ(told[0].first, "Not imported: none.csv");
    EXPECT_TRUE(told[0].second.startsWith("Could not read"));
    told.clear();
    panel.import_file(panel.anchor, write_csv(folder, "bad.csv", "no,such,columns\n1,2,3\n"));
    ASSERT_EQ(told.size(), 1U);
    EXPECT_EQ(told[0].first, "Not imported: bad.csv");
    EXPECT_TRUE(panel.anchor.sources.empty());
}

// #205: a video scored again gets a line of another identity; the side kept
// the old line's scores, as for a video taken out of the session, and Add
// videos then added the file a second time (two points at one bitrate). The
// video added follows the one new line of its file.
TEST(BdRatePanel, AVideoScoredAgainKeepsItsPlace) {
    const auto run_of = [](const std::string& identity, long long bits_per_second) {
        GraphPanel::Run run = scored_run("refs/clip.y4m", bits_per_second, false, identity);
        std::const_pointer_cast<ComparisonResult>(run.result)->distorted = "encodes/q27.mkv";
        return run;
    };
    std::vector<GraphPanel::Run> runs{run_of("run:1", 2000000)};
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    panel.choose_videos = answer([](const QStringList& items) {
        std::vector<int> all(static_cast<std::size_t>(items.size()));
        std::iota(all.begin(), all.end(), 0);
        return all;
    });
    panel.anchor.add_videos_button->click();
    ASSERT_EQ(panel.anchor.sources.size(), 1u);

    runs[0] = run_of("run:2", 3000000);  // scored again
    panel.bring_videos_up_to_date();
    ASSERT_EQ(panel.anchor.sources.size(), 1u);
    EXPECT_EQ(panel.anchor.sources.front().table.encodes.front().kbps, 3000);
    panel.anchor.add_videos_button->click();
    EXPECT_EQ(panel.anchor.sources.size(), 1u);

    // Two new lines of its file (scored again with other settings, as two
    // rows): which one it was is not known, and it stays as it was.
    runs = {run_of("run:3", 4000000), run_of("run:4", 5000000)};
    panel.bring_videos_up_to_date();
    ASSERT_EQ(panel.anchor.sources.size(), 1u);
    EXPECT_EQ(panel.anchor.sources.front().table.encodes.front().kbps, 3000);
}

// Sequences go by the reference's file name: two files of one name are said.
TEST(BdRatePanel, WarnsOfTwoReferencesOfOneName) {
    std::vector<GraphPanel::Run> runs{scored_run("one/clip.y4m", 2000000, false, "a"),
                                      scored_run("two/clip.y4m", 1000000, false, "b")};
    int asked = 0;
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    panel.choose_videos = answer([&asked](const QStringList&) { return std::vector<int>{asked++}; });
    panel.anchor.add_videos_button->click();
    panel.test.add_videos_button->click();
    const QString warning = "clip: its encodes have different references, " +
                            QString::fromStdString(platform::path_text(std::filesystem::path("one/clip.y4m"))) + ", " +
                            QString::fromStdString(platform::path_text(std::filesystem::path("two/clip.y4m")));
    EXPECT_TRUE(panel.warnings().contains(warning)) << panel.warnings().join('|').toStdString();
}

// The chart with encodes the BD-rate could not use: a rate of 0 is not
// drawn, and a side with an encode not drawn gets dots but no curve (nor a
// shaded range); it is painted all the same. Then no sequence in common:
// the warnings still name those left out.
TEST(BdRatePanel, DrawsOnlyWhatTheBdRateUsed) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    FakeExports exports;
    BdRatePanel panel([] { return std::vector<GraphPanel::Run>{}; }, exports);
    exports.failures_unexpected = true;
    panel.import_file(panel.anchor, write_csv(folder, "a.csv",
                                             "sequence,kbps,vmaf,psnr\ns1,1000,30,30\ns1,2000,33,\ns1,0,36,36\n"
                                             "s1,8000,39,39\n"));
    panel.import_file(panel.test, write_csv(folder, "b.csv",
                                           "sequence,kbps,vmaf,psnr\ns1,500,30,30\ns1,1000,33,33\ns1,2000,36,36\n"
                                           "s1,4000,39,39\n"));
    ASSERT_TRUE(panel.chart->plot());
    EXPECT_EQ(panel.chart->plot()->anchor.points.size(), 3u);  // not the rate of 0
    EXPECT_TRUE(panel.chart->plot()->anchor.line.empty());
    EXPECT_EQ(panel.chart->plot()->test.line.size(), 96u);
    EXPECT_FALSE(panel.chart->shared_scores());
    EXPECT_EQ(panel.chart->plot()->label, "VMAF v0.6.1: n/a (a rate not above 0, or a number not finite)");
    panel.chart->resize(640, 300);
    EXPECT_FALSE(panel.chart->grab().isNull());
    // Saved (Save chart, Chart as PNG...) as the other tabs' graphs are: in
    // Settings' Exported graphs colours, not the window's.
    theme::ChartColours exported = theme::chart_colours(false);
    exported.background = QColor("#123456");
    const QImage image = panel.chart->render(exported).toImage();
    EXPECT_EQ(image.pixelColor(1, 1), QColor("#123456"));
    panel.metric_combo->setCurrentIndex(panel.metric_combo->findData("xpsnr"));  // no encode has one
    EXPECT_TRUE(panel.chart->plot()->anchor.points.empty());
    EXPECT_FALSE(panel.chart->grab().isNull());

    panel.test.clear_button->click();
    panel.import_file(panel.test, write_csv(folder, "c.csv", "sequence,kbps,vmaf\nt1,500,30\n"));
    EXPECT_EQ(panel.test.name_edit->text(), "c");  // the new file's name, not the cleared one's
    EXPECT_FALSE(panel.report());
    EXPECT_EQ(panel.heading_label->text(), "the anchor and the test have no sequence in common");
    EXPECT_TRUE(panel.warnings().contains("s1: only in the anchor, left out"));
    EXPECT_TRUE(panel.warnings().contains("t1: only in the test, left out"));
}

// A side's encodes from a JSON file too: results as the command line's
// --json writes them, under the button's name for both.
TEST(BdRatePanel, ImportsEncodesFromJson) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    FakeExports exports;
    BdRatePanel panel([] { return std::vector<GraphPanel::Run>{}; }, exports);
    exports.failures_unexpected = true;
    EXPECT_EQ(panel.anchor.import_button->text().toStdString(), "Import CSV/JSON\xE2\x80\xA6");
    QString filter;
    panel.dialogs.open_file = [&filter](const QString&, const QString& asked) {
        filter = asked;
        return QString();
    };
    panel.anchor.import_button->click();
    EXPECT_EQ(filter.toStdString(), "CSV or JSON file (*.csv *.json)");
    panel.import_file(panel.anchor,
                      write_csv(folder, "x264.json",
                                R"({"format": 2, "videos": [
                                    {"reference": "Y:/clips/s1.y4m", "bit_rate": 1000000, "metrics": {"vmaf": {"score": 30}}},
                                    {"reference": "Y:/clips/s1.y4m", "bit_rate": 2000000, "metrics": {"vmaf": {"score": 33}}}]})"));
    EXPECT_EQ(panel.anchor.name_edit->text(), "x264");
    ASSERT_EQ(panel.anchor.sequences->rowCount(), 1);
    EXPECT_EQ(panel.anchor.sequences->item(0, 0)->text(), "s1");
}

// Add videos asks in a panel under the button, as Add/remove metrics does
// (issue #239), not a dialog: Add adds what is ticked; closed, it adds none.
TEST(BdRatePanel, AddVideosAsksInAPanelUnderTheButton) {
    // Two film-length names that differ only at their ends (test_names.h).
    std::vector<GraphPanel::Run> runs{
        scored_run("refs/clip.y4m", 2000000, false, test_names::stem(test_names::twins[0]).toStdString()),
        scored_run("refs/clip.y4m", 1000000, false, test_names::stem(test_names::twins[1]).toStdString())};
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    panel.anchor.add_videos_button->click();
    auto* asked = panel.window()->findChild<PopupPanel*>("addScoredVideos");
    ASSERT_NE(asked, nullptr);
    EXPECT_TRUE(asked->isVisible());
    auto* list = asked->findChild<QListWidget*>();
    ASSERT_EQ(list->count(), 2);
    EXPECT_NE(list->item(0)->text(), list->item(1)->text());
    QPushButton* add = nullptr;
    for (QPushButton* button : asked->findChildren<QPushButton*>()) {
        if (button->text() == "Add") {
            add = button;
        }
    }
    ASSERT_NE(add, nullptr);
    EXPECT_FALSE(add->isEnabled());  // nothing ticked
    list->item(1)->setCheckState(Qt::Checked);
    ASSERT_TRUE(add->isEnabled());
    add->click();
    ASSERT_EQ(panel.anchor.sources.size(), 1U);
    EXPECT_EQ(panel.anchor.sources[0].table.encodes.front().kbps, 1000);

    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);  // the first panel gone
    EXPECT_EQ(panel.window()->findChild<PopupPanel*>("addScoredVideos"), nullptr);
    panel.test.add_videos_button->click();
    auto* again = panel.window()->findChild<PopupPanel*>("addScoredVideos");
    ASSERT_NE(again, nullptr);
    again->close();  // Esc, or a click outside
    EXPECT_TRUE(panel.test.sources.empty());
}

// A video's line longer than the panel is cut in its middle, not scrolled: a
// scroll bar under the list, sized to its rows, covered the only video's row.
TEST(BdRatePanel, AddVideosShowsALongNamesRowWhole) {
    std::vector<GraphPanel::Run> runs{
        scored_run("refs/clip.y4m", 2000000, false, std::string(300, 'x'))};
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    panel.window()->resize(800, 600);
    panel.anchor.add_videos_button->click();
    auto* asked = panel.window()->findChild<PopupPanel*>("addScoredVideos");
    ASSERT_NE(asked, nullptr);
    auto* list = asked->findChild<QListWidget*>();
    ASSERT_EQ(list->count(), 1);
    EXPECT_FALSE(list->horizontalScrollBar()->isVisible());
    EXPECT_LE(list->visualItemRect(list->item(0)).bottom(), list->viewport()->rect().bottom());
    EXPECT_LE(asked->width(), 800);
    EXPECT_EQ(list->item(0)->toolTip(), list->item(0)->text());
    asked->close();
}

// Too narrow for its columns (the minimum size, 150 %, en-XL), the empty
// results table is made taller by its horizontal bar, drawn under the
// header rather than over it.
TEST(BdRatePanel, TheEmptyTablesBarIsUnderItsHeader) {
    FakeExports exports;
    BdRatePanel panel([] { return std::vector<GraphPanel::Run>{}; }, exports);
    panel.resize(300, 600);
    panel.show();
    QCoreApplication::processEvents();
    const QScrollBar* bar = panel.results->horizontalScrollBar();
    ASSERT_TRUE(bar->isVisible());
    const QHeaderView* header = panel.results->horizontalHeader();
    EXPECT_LE(header->mapTo(panel.results, QPoint(0, header->height())).y(),
              bar->mapTo(panel.results, QPoint(0, 0)).y());
}

// With nothing scored in the session, Add videos is greyed, its tooltip
// saying why, rather than a dialog at its press (issue #239); enabled once a
// video is scored while the tab is open, and greyed again when shown after
// the scores went.
TEST(BdRatePanel, AddVideosIsGreyedUntilAVideoIsScored) {
    std::vector<GraphPanel::Run> runs;
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    for (const BdRatePanel::Side* side : {&panel.anchor, &panel.test}) {
        EXPECT_FALSE(side->add_videos_button->isEnabled());
        EXPECT_EQ(side->add_videos_button->toolTip(), "Score videos on the Videos tab first.");
    }
    panel.anchor.add_videos_button->click();
    EXPECT_EQ(panel.window()->findChild<PopupPanel*>("addScoredVideos"), nullptr);

    panel.show();
    runs.push_back(scored_run("refs/clip.y4m", 2000000, false, "q27"));
    panel.scored_videos_changed();
    for (const BdRatePanel::Side* side : {&panel.anchor, &panel.test}) {
        EXPECT_TRUE(side->add_videos_button->isEnabled());
        EXPECT_TRUE(side->add_videos_button->toolTip().startsWith("Add videos scored in this session."));
    }

    // Hidden, the panel looks again when shown.
    panel.hide();
    runs.clear();
    panel.scored_videos_changed();
    EXPECT_TRUE(panel.anchor.add_videos_button->isEnabled());
    panel.show();
    EXPECT_FALSE(panel.anchor.add_videos_button->isEnabled());
    EXPECT_FALSE(panel.test.add_videos_button->isEnabled());
}

// Each side's empty sequences table says nothing is scored and how to fill
// it, centred in its rows' room; gone while the side has sequences, from a
// file or a scored video, and back after Clear.
TEST(BdRatePanel, AnEmptySideSaysNothingIsScoredYet) {
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    std::vector<GraphPanel::Run> runs{scored_run("refs/clip.y4m", 2000000, false, "q27")};
    FakeExports exports;
    BdRatePanel panel([&runs] { return runs; }, exports);
    panel.choose_videos = answer([](const QStringList&) { return std::vector<int>{0}; });
    panel.resize(1000, 900);
    panel.show();
    QCoreApplication::processEvents();
    for (const BdRatePanel::Side* side : {&panel.anchor, &panel.test}) {
        ASSERT_TRUE(side->empty_note->isVisible());
        QStringList texts;
        for (const QLabel* label : side->empty_note->findChildren<QLabel*>()) {
            texts.append(label->text());
        }
        EXPECT_EQ(texts, QStringList({"Nothing scored yet", "Score videos on the Videos tab and they can be added "
                                                            "here, or import a CSV or JSON file."}));
        // Whole within the table's rows' room, under its heading
        const QWidget* viewport = side->sequences->viewport();
        for (const QLabel* label : side->empty_note->findChildren<QLabel*>()) {
            const QRect shown(label->mapTo(viewport, QPoint(0, 0)), label->size());
            EXPECT_TRUE(viewport->rect().contains(shown)) << label->text().toStdString();
            EXPECT_GE(label->height(), label->heightForWidth(label->width()))
                << label->width() << " " << viewport->width() << "x" << viewport->height();
        }
    }

    panel.import_file(panel.anchor, write_csv(folder, "x264.csv", "sequence,kbps,vmaf\ns1,1000,30\ns1,2000,33\n"));
    EXPECT_FALSE(panel.anchor.empty_note->isVisible());
    EXPECT_TRUE(panel.test.empty_note->isVisible());
    panel.test.add_videos_button->click();
    EXPECT_FALSE(panel.test.empty_note->isVisible());
    panel.anchor.clear_button->click();
    EXPECT_TRUE(panel.anchor.empty_note->isVisible());
    EXPECT_FALSE(panel.test.empty_note->isVisible());
}

// The rate axis has numbers on it for encodes between two of its 1, 2 and 5
// times a power of ten: at 622 to 861 kb/s (padded as the chart pads them,
// 612 to 875) 500 and 1000 are outside, and it said only "kb/s (log scale)".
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
