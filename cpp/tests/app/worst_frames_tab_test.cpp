// Worst Frames, from the graph and lists to the stops handed to Video Compare.
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QHeaderView>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QSpinBox>
#include <QTabBar>
#include <QTableWidget>
#include <QToolButton>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "chart.h"
#include "dev_tools.h"
#include "fake_hosts.h"
#include "graph_legend.h"
#include "in_place_name.h"
#include "test_data.h"
#include "test_names.h"
#include "test_window.h"
#include "worst_frames_tab.h"

namespace vml::app {
namespace {

using Texts = std::vector<std::string>;
using Scores = std::vector<float>;

WeakFramesVideo video(std::string id, const std::string& name, const Scores& vmaf, const Scores& s2 = {}) {
    auto result = std::make_shared<ComparisonResult>(
        test::comparison("source.mkv", name + ".mkv", {test::scores("vmaf", vmaf)}));
    if (!s2.empty()) {
        result->metric_results.add(test::scores("ssimulacra2", s2));
    }
    return {std::move(id), QString::fromStdString(name), result};
}

Scores dips(int length, std::initializer_list<std::pair<int, float>> points) {
    Scores values(length, 95);
    for (auto [frame, score] : points) {
        values.at(frame) = score;
    }
    return values;
}

struct WorstFramesTabTest : testing::Test {
    Settings settings;
    FakeExports exports;
    QStringList suggested;
    Dialogs dialogs() {
        Dialogs choices;
        choices.save_file = [this](const QString&, const QString& name, const QString&) {
            suggested << name;
            return QString();
        };
        choices.ask_text = [](const QString&, const QString&, const QString& text) { return std::optional(text); };
        return choices;
    }
    WorstFramesTab tab{dialogs(), exports};
    QTableWidget& worst = *tab.worst_table();
    QTableWidget& weak = *tab.segments_table();
    QTableWidget& videos = *tab.videos_table();
    std::vector<SegmentProfile> saved;

    void SetUp() override {
        QObject::connect(&tab, &WorstFramesTab::rules_saved, [this](const std::string& name, const SegmentRules& rules) {
            saved.push_back({name, rules});
            store_segment_profile(settings, name, rules);
            hand_back();
        });
    }
    void hand_back() { tab.set_segment_profiles(segment_profiles(settings), segment_profile_in_use(settings).name); }
    void load(const Scores& values, Texts conditions = {}) {
        settings.weak_segment_conditions = std::move(conditions);
        hand_back();
        tab.set_videos({video("row:a", "a", values)});
    }
    void show() {
        tab.resize(1400, 900);
        tab.show();
        QApplication::processEvents();
    }
    void save_as(const QString& name, bool valid) {
        tab.save_new_button()->click();
        auto* field = tab.profile_name_field();
        ASSERT_TRUE(field->asking());
        field->line_edit()->setText(name);
        field->commit();
        EXPECT_EQ(field->problem_line()->text().isEmpty(), valid);
    }
    QString details() const { return tab.details()->text(); }
    bool dirty() const { return tab.save_button()->isEnabled(); }
    Texts conditions() const { return condition_texts(tab.rules().conditions); }
    QDoubleSpinBox* threshold() const { return tab.editor()->findChild<QDoubleSpinBox*>(); }
};

TEST_F(WorstFramesTabTest, RangeLimitsBothListsAndTheGraph) {
    load(dips(90, {{9, 60}, {10, 40}, {70, 50}}));
    EXPECT_EQ(tab.shown_metric(), find_metric("vmaf"));
    EXPECT_EQ(conditions(), Texts{"vmaf<85"});
    EXPECT_TRUE(tab.conditions_note()->text().startsWith("VMAF v0.6.1 < 85.00: 3 frames"));
    EXPECT_EQ(videos.item(0, 1)->text(), "2");
    EXPECT_EQ(videos.item(0, 2)->text(), "40.00");
    EXPECT_EQ(worst.item(0, 2)->text(), "40.00");
    EXPECT_EQ(tab.chart()->shaded().size(), 2U);
    EXPECT_GE(tab.chart()->minimumHeight(), WorstFramesTab::least_graph_height);
    for (int c = 0; c < weak.columnCount(); ++c) {
        EXPECT_NE(weak.horizontalHeaderItem(c)->text(), "Weak by");
    }
    tab.set_range(std::pair(50, 89));
    ASSERT_EQ(worst.rowCount(), 1);
    EXPECT_EQ(worst.item(0, 0)->text(), "70");
    EXPECT_EQ(tab.shown_list().range, std::pair(50, 89));
    EXPECT_EQ(tab.segments().size(), 1U);
    EXPECT_EQ(tab.chart()->shaded().size(), 1U);
    tab.set_range(std::nullopt);
    EXPECT_EQ(weak.rowCount(), 2);
    EXPECT_EQ(worst.rowCount(), 2);
}

TEST_F(WorstFramesTabTest, SortingPreservesGeometrySelectionAndTheOrderHandedToVideoCompare) {
    load(dips(150, {{9, 60}, {10, 40}, {70, 50}, {120, 45}}));
    show();
    ASSERT_TRUE(activate(&tab));
    using Kind = WorstFrameList::Kind;
    using Stop = std::tuple<long long, QString, long long, long long>;
    const std::vector<Stop> displayed{{120, "45.00", 0, 0}, {70, "50.00", 0, 0}, {10, "40.00", 0, 0}};
    const std::vector<Stop> chronological{{10, "40.00", 9, 10}, {70, "50.00", 70, 70}, {120, "45.00", 120, 120}};
    std::vector<int> targets;
    const auto opened = [&](int frame) { EXPECT_EQ(std::exchange(targets, {}), std::vector<int>{frame}); };
    Kind expected = Kind::worst;
    QObject::connect(&tab, &WorstFramesTab::open_requested,
                     [&](const std::string& id, int frame, const WorstFrameList& list) {
        EXPECT_EQ(id, "row:a");
        EXPECT_EQ(list.identity, id);
        EXPECT_EQ(list.key, "vmaf");
        std::vector<Stop> stops;
        for (const auto& s : list.stops) stops.emplace_back(s.frame, s.score, s.first, s.last);
        EXPECT_EQ(list.kind, expected);
        EXPECT_EQ(stops, expected == Kind::segments ? chronological : displayed);
        targets.push_back(frame);
    });
    for (auto* table : {&worst, &weak}) {
        const bool segments = table == &weak;
        SCOPED_TRACE(segments);
        expected = segments ? Kind::segments : Kind::worst;
        auto* header = table->horizontalHeader();
        EXPECT_EQ(header->sectionResizeMode(0), QHeaderView::Interactive);
        EXPECT_GE(header->sectionSize(0), table->fontMetrics().horizontalAdvance(table->horizontalHeaderItem(0)->text()));
        const auto edges = [&] {
            std::vector<std::pair<int, int>> positions;
            for (int i = 0; i < header->count(); ++i) {
                positions.emplace_back(header->sectionViewportPosition(i), header->sectionSize(i));
            }
            return positions;
        };
        const auto before = edges();
        const auto sort = [&](int column, int arrow) {
            emit header->sectionClicked(column);
            EXPECT_EQ(edges(), before) << column;
            EXPECT_TRUE(header->isSortIndicatorShown());
            EXPECT_EQ(header->sortIndicatorSection(), arrow);
        };
        const auto frames = [&] {
            QStringList starts;
            for (int row = 0; row < table->rowCount(); ++row) starts << table->item(row, 0)->text();
            return starts;
        };
        const auto original = frames();
        ASSERT_EQ(original, (segments ? QStringList{"9", "70", "120"} : QStringList{"10", "120", "70"}));
        for (int column = 1; column < header->count(); ++column) {
            for (int arrow : {column, column, -1}) sort(column, arrow);
            EXPECT_EQ(frames(), original) << column;
        }
        sort(0, 0);
        EXPECT_EQ(frames(), (QStringList{original.front(), "70", "120"}));
        table->selectRow(2);
        sort(0, 0);
        EXPECT_EQ(frames(), (QStringList{"120", "70", original.front()}));
        ASSERT_EQ(table->selectedItems().size(), table->columnCount());
        EXPECT_EQ(table->selectedItems().front()->row(), 0);
        table->setFocus(Qt::TabFocusReason);
        ASSERT_EQ(QApplication::focusWidget(), table);
        emit table->cellDoubleClicked(0, 0);
        opened(120);
        table->selectRow(2);  // Segment 9–10 opens at its worst frame, 10.
        QTest::keyClick(table, Qt::Key_Return);
        opened(10);
        emit table->cellDoubleClicked(2, 0);
        opened(10);
        table->selectRow(1);
        QTest::keyClick(table, Qt::Key_Enter, Qt::KeypadModifier);
        opened(70);
        table->clearSelection();
        QTest::keyClick(table, Qt::Key_Return);
        EXPECT_TRUE(targets.empty());
        sort(0, -1);
        EXPECT_EQ(frames(), original);
    }
}

TEST_F(WorstFramesTabTest, VideoCompareReturnsToTheRightRowAfterARefill) {
    const auto scores = dips(90, {{10, 40}, {50, 45}, {89, 50}});
    load(scores);
    ASSERT_EQ(worst.rowCount(), 3);
    const auto restore = [&](int dip, int segment) {
        tab.set_videos({video("row:a", "a", scores)});  // fresh result forces a rebuild
        const auto selected = [](QTableWidget& list) {
            return list.selectedItems().empty() ? -1 : list.selectedItems().first()->row();
        };
        EXPECT_EQ(selected(worst), dip);
        EXPECT_EQ(selected(weak), segment);
    };
    worst.selectRow(1);
    emit worst.cellDoubleClicked(1, 0);
    restore(1, -1);
    tab.keep_worst_frame("row:a", "vmaf", 89);
    EXPECT_EQ(worst.currentRow(), 2);
    restore(2, -1);
    tab.keep_worst_frame("row:b", "vmaf", 10);
    tab.keep_worst_frame("row:a", "psnr", 10);
    EXPECT_EQ(worst.currentRow(), 2);
    restore(2, -1);
    weak.selectRow(1);
    restore(-1, 1);
    tab.keep_worst_frame("row:a", "vmaf", 89, true);
    restore(-1, 2);
    EXPECT_TRUE(tab.chart()->highlight());
    weak.clearSelection();
    restore(-1, -1);
}

TEST_F(WorstFramesTabTest, DipCountsKeepOnlySelectionsStillListed) {
    Scores scores(400, 95);
    for (int n = 0; n < 12; ++n) scores[5 + n * 32] = static_cast<float>(30 + n);
    auto* count = tab.count_combo();
    auto* custom = tab.count_spin();
    std::vector<int> told;
    QObject::connect(&tab, &WorstFramesTab::count_changed, [&](int n) { told.push_back(n); });
    const auto expect = [&](int n, bool preset, std::vector<int> changes) {
        EXPECT_EQ(custom->isHidden(), preset);
        if (!preset) {
            EXPECT_EQ(count->currentText(), "Custom...");
            EXPECT_EQ(custom->value(), n);
        }
        EXPECT_EQ(worst.rowCount(), std::min(n, 12));
        EXPECT_EQ(told, changes);
    };
    load(scores);
    expect(10, true, {});
    tab.set_worst_count(3);
    expect(3, false, {});
    custom->setValue(5);
    expect(5, false, {5});
    count->setCurrentIndex(0);
    expect(10, true, {5, 10});
    count->setCurrentIndex(count->count() - 1);
    expect(10, false, {5, 10});
    tab.set_worst_count(5000);
    expect(most_worst_frames, false, {5, 10});
    for (bool from_settings : {false, true}) {
        const auto choose = [&](int index) {
            if (from_settings) tab.set_worst_count(worst_frame_counts[index]);
            else count->setCurrentIndex(index);
        };
        choose(1);
        ASSERT_EQ(worst.rowCount(), 12);
        worst.selectRow(11);
        EXPECT_TRUE(details().startsWith("Frame 357 "));
        choose(0);
        EXPECT_EQ(worst.rowCount(), 10);
        EXPECT_TRUE(worst.selectedItems().empty());
        EXPECT_TRUE(details().isEmpty());
    }
}

TEST_F(WorstFramesTabTest, HoverSnapsToADotAndLeavingRestoresTheSelection) {
    load(dips(90, {{10, 40}, {40, 80}, {70, 50}}));
    show();
    auto* chart = tab.chart();
    EXPECT_TRUE(details().isEmpty());
    emit chart->hovered(40.0 / 30, 80);
    EXPECT_TRUE(details().startsWith("Frame 40   0:00:01.333"));
    EXPECT_TRUE(details().contains("In weak segment 40 to 40"));
    EXPECT_TRUE(details().contains("Weak by VMAF v0.6.1 < 85.00"));
    EXPECT_FALSE(details().contains("Worst frame"));
    emit chart->hovered(68.0 / 30, 95);
    EXPECT_TRUE(details().startsWith("Frame 68 "));
    EXPECT_TRUE(details().contains("No condition holds"));
    emit chart->left();
    EXPECT_TRUE(details().isEmpty());
    worst.selectRow(0);
    EXPECT_TRUE(details().contains("Worst frame 1 of 2"));
    emit chart->hovered(69.9 / 30, 95);
    EXPECT_LE(std::abs(chart->pixel_for_time(69.9 / 30) - chart->pixel_for_time(70.0 / 30)), 6);
    EXPECT_TRUE(details().startsWith("Frame 70 "));
    EXPECT_TRUE(details().contains("Worst frame 2 of 2"));
    emit chart->left();
    EXPECT_TRUE(details().startsWith("Frame 10 "));
    weak.selectRow(1);
    EXPECT_TRUE(details().startsWith("Segment 40 to 40"));
    weak.clearSelection();
    worst.selectRow(0);
    tab.count_combo()->setCurrentIndex(1);
    EXPECT_TRUE(details().startsWith("Frame 10 "));
    tab.set_worst_count(50);
    EXPECT_TRUE(details().startsWith("Frame 10 "));
}

TEST_F(WorstFramesTabTest, ProfilesKeepHiddenConditionsButNeverSaveTheViewRange) {
    store_segment_profile(settings, "Strict", {{{"vmaf", '<', 92}}});
    settings.weak_segments_all = true;
    settings.weak_segment_merge_frames = 3;
    load(dips(90, {{20, 75}, {40, 60}}), {"ssimulacra2<60", "vmaf<70"});
    auto* profiles = tab.profile_combo();
    EXPECT_EQ(profiles->currentText(), "Default");
    EXPECT_EQ(conditions(), Texts{"vmaf<70"});
    EXPECT_TRUE(tab.rules().all);
    EXPECT_EQ(tab.rules().merge_frames, 3);
    EXPECT_EQ(weak.rowCount(), 1);
    EXPECT_FALSE(dirty());
    tab.set_range(std::pair(10, 60));
    threshold()->setValue(80);
    EXPECT_EQ(weak.rowCount(), 2);
    EXPECT_TRUE(saved.empty());
    ASSERT_TRUE(dirty());
    tab.save_button()->click();
    ASSERT_EQ(saved.size(), 1U);
    EXPECT_TRUE(saved.front().name.empty());
    EXPECT_TRUE(saved.front().rules.ranges.empty());
    EXPECT_EQ(condition_texts(saved.front().rules.conditions), (Texts{"vmaf<80", "ssimulacra2<60"}));
    EXPECT_FALSE(dirty());

    profiles->setCurrentText("Strict");
    EXPECT_EQ(conditions(), Texts{"vmaf<92"});
    EXPECT_FALSE(tab.rules().all);
    EXPECT_FALSE(dirty());
    save_as("Mine", true);
    ASSERT_EQ(saved.size(), 2U);
    EXPECT_EQ(saved.back().name, "Mine");
    EXPECT_EQ(profiles->currentText(), "Mine");
    EXPECT_EQ(condition_texts(segment_profile_named(settings, "Mine").value().rules.conditions), Texts{"vmaf<92"});
    save_as("strict", false);
    EXPECT_EQ(saved.size(), 2U);
}

TEST_F(WorstFramesTabTest, AProfileDeletedInSettingsIsNotResurrected) {
    store_segment_profile(settings, "Strict", {{{"vmaf", '<', 92}}});
    load({95, 60, 95}, {"vmaf<70"});
    tab.profile_combo()->setCurrentText("Strict");
    store_segment_profiles(settings, {segment_profiles(settings).front(), {"Film", {{{"vmaf", '<', 80}}}}});
    hand_back();
    EXPECT_EQ(tab.profile_combo()->findText("Strict"), -1);
    EXPECT_EQ(tab.profile_combo()->currentText(), "Default");
    EXPECT_EQ(conditions(), Texts{"vmaf<92"});
    save_as("film", false);
    EXPECT_EQ(condition_texts(segment_profile_named(settings, "Film").value().rules.conditions), Texts{"vmaf<80"});
    ASSERT_TRUE(dirty());
    tab.save_button()->click();
    EXPECT_FALSE(segment_profile_named(settings, "Strict"));
    EXPECT_EQ(settings.weak_segment_conditions, Texts{"vmaf<92"});
}

TEST_F(WorstFramesTabTest, PresetRetainsItsOwnHiddenRulesWhenSettingsChange) {
    auto scores = dips(90, {{50, 80}, {51, 80}});
    std::fill_n(scores.begin() + 20, 10, 80);
    load(scores, {"ssimulacra2<60", "vmaf<70"});
    EXPECT_TRUE(tab.segments().empty());
    EXPECT_FALSE(dirty());
    settings.weak_segment_conditions = {"vmaf<70"};
    hand_back();
    EXPECT_FALSE(dirty());
    for (auto* action : tab.preset_button()->menu()->actions()) {
        EXPECT_EQ(action->isEnabled(), action->text() != "HDR");
        if (action->text() == "Grainy film") action->trigger();
    }
    EXPECT_EQ(conditions(), Texts{"vmaf<85"});
    EXPECT_EQ(tab.rules().min_frames, 6);
    EXPECT_EQ(tab.rules().merge_frames, 12);
    ASSERT_EQ(tab.segments().size(), 1U);
    EXPECT_EQ(tab.segments().front().first_frame, 20);
    EXPECT_EQ(tab.segments().front().last_frame, 29);
    EXPECT_TRUE(tab.conditions_note()->text().contains("Dips shorter than 6 frames"));
    settings.weak_segment_conditions = {"vmaf<75"};
    hand_back();
    EXPECT_TRUE(saved.empty());
    ASSERT_TRUE(dirty());
    tab.save_button()->click();
    ASSERT_EQ(saved.size(), 1U);
    EXPECT_EQ(condition_texts(saved.front().rules.conditions), (Texts{"vmaf<85", "ssimulacra2<55"}));
    EXPECT_EQ(saved.front().rules.min_frames, 6);
    EXPECT_FALSE(dirty());
}

TEST_F(WorstFramesTabTest, SwitchingVideosRestoresHiddenConditionsAndPreferredMetricOnlyWhereAvailable) {
    settings.weak_segment_conditions = {"vmaf<90", "ssimulacra2<65"};
    hand_back();
    Texts chosen;
    QObject::connect(&tab, &WorstFramesTab::metric_chosen, [&](const std::string& key) { chosen.push_back(key); });
    Scores high(30, 95);
    tab.set_videos({video("a", "a", high), video("b", "b", high, dips(30, {{10, 50}}))});
    tab.prefer_metric("ssimulacra2");
    EXPECT_EQ(tab.shown_metric(), find_metric("vmaf"));
    EXPECT_EQ(conditions(), Texts{"vmaf<90"});
    videos.setCurrentCell(1, 0);
    EXPECT_EQ(tab.shown_metric(), find_metric("ssimulacra2"));
    EXPECT_TRUE(chosen.empty());
    EXPECT_EQ(conditions(), (Texts{"vmaf<90", "ssimulacra2<65"}));
    ASSERT_EQ(weak.rowCount(), 1);
    EXPECT_EQ(weak.horizontalHeaderItem(4)->text(), "Weak by");
    EXPECT_EQ(weak.item(0, 0)->text(), "10");
    EXPECT_FALSE(dirty());
    const QString previous = videos.item(1, 2)->text();
    tab.metric_bar()->setCurrentIndex(0);
    EXPECT_NE(videos.item(1, 2)->text(), previous);
    EXPECT_EQ(videos.item(1, 1)->text(), "1");
    EXPECT_EQ(weak.item(0, 0)->text(), "10");
    tab.prefer_metric("ssimulacra2");
    EXPECT_EQ(videos.item(1, 2)->text(), previous);
    EXPECT_EQ(tab.shown_metric(), find_metric("ssimulacra2"));
    EXPECT_EQ(chosen, Texts{"vmaf"});
    threshold()->setValue(threshold()->value() - 1);
    ASSERT_TRUE(dirty());
    tab.save_button()->click();
    ASSERT_EQ(saved.size(), 1U);
    EXPECT_EQ(saved.front().rules.conditions.size(), 2U);
}

TEST_F(WorstFramesTabTest, RescoringTracksTheChosenLineWithoutTakingItsSameFileSibling) {
    const auto a = video("1", "a", {95, 40, 95});
    const auto b = video("2", "b", {95, 50, 95});
    const auto updated = video("3", "b", {95, 55, 95});
    auto sibling = video("5", "b", {95, 70, 95});
    sibling.label = "b (display)";
    const auto expect = [&](std::vector<WeakFramesVideo> lines, const std::string& id, const QString& score) {
        tab.set_videos(std::move(lines));
        ASSERT_NE(tab.chosen_video(), nullptr);
        EXPECT_EQ(tab.chosen_video()->identity, id);
        EXPECT_EQ(worst.item(0, 2)->text(), score);
    };
    hand_back();
    tab.set_videos({a, b});
    videos.setCurrentCell(1, 0);
    ASSERT_EQ(tab.chosen_video()->identity, "2");
    expect({a}, "1", "40.00");
    expect({a, video("2", "b", {95, 55, 95})}, "2", "55.00");
    expect({a, video("3", "b", {95, 55, 95}, {80, 30, 80})}, "3", "55.00");
    EXPECT_EQ(videos.currentRow(), 1);
    EXPECT_EQ(tab.metric_bar()->count(), 2);
    tab.metric_bar()->setCurrentIndex(1);
    EXPECT_EQ(tab.shown_metric(), find_metric("ssimulacra2"));
    expect({a, updated}, "3", "55.00");
    EXPECT_EQ(tab.metric_bar()->count(), 1);
    EXPECT_EQ(tab.shown_metric(), find_metric("vmaf"));
    expect({a, updated, sibling}, "3", "55.00");
    expect({a, sibling}, "1", "40.00");
    expect({a, video("6", "b", {95, 65, 95}), sibling}, "6", "65.00");
    tab.set_videos({WeakFramesVideo{}, {"empty", "empty", std::make_shared<ComparisonResult>()}});
    EXPECT_EQ(tab.chosen_video(), nullptr);
    EXPECT_TRUE(tab.shown_list().stops.empty());
}

TEST_F(WorstFramesTabTest, GraphNamesAndSaveAsSuggestions) {
    auto film = video("a", test_names::stem(test_names::film).toStdString(), {95, 40, 95});
    hand_back();
    tab.resize(1280, 800);
    tab.show();
    tab.set_videos({film});
    QApplication::processEvents();
    EXPECT_TRUE(test_names::row_shown_whole(videos, 0));
    EXPECT_EQ(videos.item(0, 0)->toolTip(), film.label);
    film.shown = "…v1";
    auto b = video("b", "b", {95, 50, 95});
    tab.set_videos({film, b});
    EXPECT_EQ(videos.item(0, 0)->text(), film.shown);
    EXPECT_EQ(videos.item(0, 0)->toolTip(), film.label);
    EXPECT_EQ(videos.item(1, 0)->text(), "b");
    tab.set_videos({b});
    std::vector<std::pair<QString, QString>> actions;
    for (auto* save : tab.findChildren<SaveButton*>()) {
        QMenu menu;
        save->save_as(menu);
        for (auto* action : menu.actions()) {
            suggested.clear();
            action->trigger();
            ASSERT_EQ(suggested.size(), 1);
            actions.emplace_back(action->text(), suggested.front());
        }
    }
    std::sort(actions.begin(), actions.end());
    const std::vector<std::pair<QString, QString>> expected{
        {"Graph as PNG...", "b_vmaf.png"}, {"Weak segments as CSV...", "b.vmaf.segments.csv"},
        {"Weak segments as JSON...", "b.vmaf.segments.json"}, {"Worst frames as CSV...", "b.vmaf.worst.csv"},
        {"Worst frames as JSON...", "b.vmaf.worst.json"}};
    EXPECT_EQ(actions, expected);
}

// Count pixels for the plotted dots and occupied columns for a dashed swatch.
int coverage(const QImage& image, QColor wanted, bool columns = false) {
    int matches = 0;
    for (int x = 0; x < image.width(); ++x) {
        for (int y = 0; y < image.height(); ++y) {
            const QColor c = image.pixelColor(x, y);
            const int distance = std::abs(c.red() - wanted.red()) + std::abs(c.green() - wanted.green()) +
                                 std::abs(c.blue() - wanted.blue());
            if (distance < (columns ? 60 : 30)) {
                ++matches;
                if (columns) break;
            }
        }
    }
    return matches;
}

TEST_F(WorstFramesTabTest, GraphAndLegendTrackTheLineAndDistinguishThePickedDip) {
    hand_back();
    auto line = video("a", "a", dips(90, {{10, 40}, {70, 50}}));
    line.look.color = QColor(0, 200, 0);
    tab.set_videos({line});
    tab.chart()->resize(600, 300);
    const auto pixels = [&](QColor c) { return coverage(tab.chart()->render().toImage(), c); };
    EXPECT_GT(pixels(line.look.color), 100);
    const auto accent = theme::accent_shown();
    const int before = pixels(accent);
    worst.selectRow(0);
    EXPECT_GT(pixels(accent), before + 4);
    worst.clearSelection();
    EXPECT_EQ(pixels(accent), before);

    const QColor blue(0, 0, 230);
    line.look = {blue, LineDash::solid};
    tab.set_videos({line});
    EXPECT_GT(pixels(blue), 100);
    line.look.dash = LineDash::long_dash;
    tab.set_videos({line});
    EXPECT_FALSE(tab.legend_button()->icon().isNull());
    tab.legend_button()->click();
    auto* legend = tab.findChild<GraphLegend*>();
    ASSERT_NE(legend, nullptr);
    EXPECT_TRUE(legend->isVisible());
    const QStringList texts = legend->texts();
    ASSERT_EQ(texts.size(), 5);
    EXPECT_EQ(texts[0], "VMAF v0.6.1 of each frame of the video.");
    EXPECT_TRUE(texts[1].startsWith("Dot:"));
    const auto swatches = [](const GraphLegend& key) {
        QList<QImage> images;
        for (auto* label : key.findChildren<QLabel*>()) {
            if (!label->pixmap().isNull()) images << label->pixmap().toImage();
        }
        return images;
    };
    const auto samples = swatches(*legend);
    ASSERT_EQ(samples.size(), 5);
    const GraphLegend solid({"VMAF", false, false, {blue}, Qt::black, Qt::blue});
    const int dashed = coverage(samples[0], blue, true);
    EXPECT_GT(dashed, 0);
    EXPECT_LT(dashed, coverage(swatches(solid).front(), blue, true));
    const auto color = [](const QImage& sample, double x, double y) {
        const auto ratio = sample.devicePixelRatio();
        return sample.pixelColor(static_cast<int>(x * ratio), static_cast<int>(y * ratio)).name();
    };
    EXPECT_EQ(color(samples[1], 22, 4), theme::chart_colours().text.name());
    EXPECT_EQ(color(samples[4], 14.5, 8), accent.name());
    legend->close();
    const GraphLegend inverted({"Butteraugli", true, false, {}, Qt::black, Qt::blue});
    ASSERT_EQ(inverted.texts().size(), 6);
    EXPECT_TRUE(inverted.texts().back().startsWith("Lower is better for Butteraugli"));
    EXPECT_EQ(GraphLegend({"CVVDP", false, true, {}, Qt::black, Qt::blue}).texts().front(),
              "CVVDP of each second of the video.");
}

TEST_F(WorstFramesTabTest, TabFollowsTheEditorAndGraphInReadingOrder) {
    load(Scores(30, 95));
    show();
    ASSERT_TRUE(activate(&tab));
    tab.save_new_button()->setFocus(Qt::TabFocusReason);
    QStringList order;
    for (int i = 0; i < 5; ++i) {
        QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
        auto* focus = QApplication::focusWidget();
        ASSERT_NE(focus, nullptr);
        if (auto* combo = qobject_cast<QComboBox*>(focus)) {
            order << combo->currentText();
        } else if (auto* button = qobject_cast<QPushButton*>(focus)) {
            order << button->text();
        } else {
            order << QString::fromLatin1(focus->metaObject()->className());
        }
    }
    EXPECT_EQ(order, (QStringList{"VMAF v0.6.1", "is below", "QDoubleSpinBox", "Add condition", "any condition holds"}));
    tab.set_videos({video("b", "b", {95, 55, 95}, {80, 30, 80})});
    for (int metric : {1, 0}) {
        tab.metric_bar()->setCurrentIndex(metric);
        QApplication::processEvents();
        const auto stops = dev::tab_stops(&tab);
        const std::vector<QWidget*> card{tab.legend_button(), button_saying(&tab, "Save graph"), tab.chart(),
                                         tab.count_combo()};
        EXPECT_NE(std::ranges::search(stops, card).begin(), stops.end());
    }
}

}  // namespace
}  // namespace vml::app
