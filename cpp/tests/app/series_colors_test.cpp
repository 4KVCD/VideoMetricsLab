// The videos' looks on the graphs (series_colors.h): slots in the Videos
// list's order, kept while a video stays; the reference gray; dashes past
// the palette's colours; looks picked by hand kept by path, saved and read
// back; and the squares that key them.
#include "series_colors.h"

#include <QAction>
#include <QImage>
#include <QMenu>
#include <QSignalSpy>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace vml::app {
namespace {

using std::filesystem::path;

TEST(SeriesColors, SlotsFollowTheVideosListAndKeepWhileAVideoStays) {
    VideoColors colors;
    const path reference = "C:/clips/reference.mkv";
    const std::vector<path> tests{"C:/clips/crf20.mkv", "C:/clips/crf22.mkv", "C:/clips/crf24.mkv"};
    QSignalSpy changed(&colors, &VideoColors::looks_changed);
    colors.set_list(reference, tests);
    EXPECT_EQ(changed.count(), 1);
    // The reference gray, and the tests the palette's first colours in order,
    // whichever tab asks first.
    EXPECT_EQ(colors.look_for(tests[2]).color, QColor(series_palette[2]));
    EXPECT_EQ(colors.look_for(reference), (VideoLook{.color = QColor(reference_color), .dash = LineDash::solid}));
    EXPECT_EQ(colors.look_for(tests[0]).color, QColor(series_palette[0]));
    EXPECT_EQ(colors.look_for(tests[1]).color, QColor(series_palette[1]));
    // Reordered, each keeps its look; one removed frees its slot, which the
    // next new one takes; the others keep theirs.
    colors.set_list(reference, {tests[2], tests[0], tests[1]});
    EXPECT_EQ(colors.look_for(tests[2]).color, QColor(series_palette[2]));
    colors.set_list(reference, {tests[0], tests[2]});
    colors.set_list(reference, {tests[0], tests[2], "C:/clips/crf26.mkv"});
    EXPECT_EQ(colors.look_for("C:/clips/crf26.mkv").color, QColor(series_palette[1]));
    EXPECT_EQ(colors.look_for(tests[2]).color, QColor(series_palette[2]));
    // A video not in the list (a run file imported) takes the lowest free slot.
    EXPECT_EQ(colors.look_for("C:/elsewhere/old.mkv").color, QColor(series_palette[3]));
    // A new session gives the slots by the list's order, as this one did when
    // it began: tests[2], second in this list, is second there. Within a
    // session a video keeps its slot while it stays.
    VideoColors next;
    next.set_list(reference, {tests[0], tests[2], "C:/clips/crf26.mkv"});
    EXPECT_EQ(next.look_for(tests[2]).color, QColor(series_palette[1]));
}

TEST(SeriesColors, WhoAsksFirstDecidesNothingForTheList) {
    // A video asked for before the list has it (its saved scores found as it
    // was added), and outsiders (a bundle's saved results), take nothing
    // from the list's order.
    VideoColors colors;
    const path first = "C:/clips/a.mkv";
    const path second = "C:/clips/b.mkv";
    const path outsider = "C:/saved/old.mkv";
    EXPECT_EQ(colors.look_for(outsider).color, QColor(series_palette[0]));
    EXPECT_EQ(colors.look_for(second).color, QColor(series_palette[1]));  // asked first
    colors.set_list(std::nullopt, {first, second});
    EXPECT_EQ(colors.look_for(first).color, QColor(series_palette[0]));
    EXPECT_EQ(colors.look_for(second).color, QColor(series_palette[1]));
    EXPECT_EQ(colors.look_for(outsider).color, QColor(series_palette[2]));  // moved aside, next free
    // Many outsiders first: the list still starts at the first colour.
    VideoColors bundle;
    for (int index = 0; index < 12; ++index) {
        bundle.look_for("C:/saved/" + std::to_string(index) + ".mkv");
    }
    bundle.set_list(std::nullopt, {first});
    EXPECT_EQ(bundle.look_for(first), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::solid}));
}

TEST(SeriesColors, PastThePalettesColorsTheSameColorsDashedThenDotted) {
    EXPECT_EQ(slot_look(GraphPalette::standard, 9), (VideoLook{.color = QColor(series_palette[9]), .dash = LineDash::solid}));
    EXPECT_EQ(slot_look(GraphPalette::standard, 10), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::dashed}));
    EXPECT_EQ(slot_look(GraphPalette::standard, 20), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::dotted}));
    EXPECT_EQ(slot_look(GraphPalette::standard, 35).dash, LineDash::dash_dot);
    EXPECT_EQ(slot_look(GraphPalette::colorblind, 7), (VideoLook{.color = QColor(colorblind_palette[0]), .dash = LineDash::dashed}));
    // No gray among the tests' colours: it is the reference's.
    for (const char* color : series_palette) {
        EXPECT_NE(QColor(color), QColor(reference_color));
        EXPECT_GT(QColor(color).hsvSaturation(), 60) << color;
    }
    // A palette changed: every look follows.
    VideoColors colors;
    colors.set_list(std::nullopt, {"C:/a.mkv"});
    QSignalSpy changed(&colors, &VideoColors::looks_changed);
    colors.set_palette(GraphPalette::colorblind);
    EXPECT_EQ(changed.count(), 1);
    EXPECT_EQ(colors.look_for("C:/a.mkv").color, QColor(colorblind_palette[0]));
}

TEST(SeriesColors, APickedLookWinsIsSavedByPathAndCanBeForgotten) {
    VideoColors colors;
    const path video = "C:/clips/crf22.mkv";
    colors.set_list(std::nullopt, {"C:/clips/crf20.mkv", video});
    QSignalSpy picks(&colors, &VideoColors::picks_changed);
    colors.pick(video, std::nullopt, LineDash::dotted);  // the line only: its slot's colour stays
    EXPECT_EQ(colors.look_for(video), (VideoLook{.color = QColor(series_palette[1]), .dash = LineDash::dotted}));
    colors.pick(video, QColor("#123456"), std::nullopt);
    EXPECT_EQ(colors.look_for(video), (VideoLook{.color = QColor("#123456"), .dash = LineDash::dotted}));
    EXPECT_EQ(picks.count(), 2);
    // Saved and read back in another session, where it is first in the list.
    const std::string saved = colors.picked_json();
    const nlohmann::json list = nlohmann::json::parse(saved);
    ASSERT_EQ(list.size(), 1u);
    EXPECT_EQ(list[0]["dash"], "dotted");
    EXPECT_EQ(list[0]["color"], "#123456");
    VideoColors next;
    next.load_picked(saved);
    next.set_list(std::nullopt, {video});
    EXPECT_EQ(next.look_for(video), (VideoLook{.color = QColor("#123456"), .dash = LineDash::dotted}));
    next.forget_pick(video);
    EXPECT_EQ(next.look_for(video), (VideoLook{.color = QColor(series_palette[0]), .dash = LineDash::solid}));
    // Not a list, or items without a path: nothing picked, nothing thrown.
    next.load_picked("{\"x\": 1}");
    next.load_picked("[{\"color\": \"#ffffff\"}, 3, {\"path\": \"C:/b.mkv\", \"dash\": \"wavy\"}]");
    EXPECT_FALSE(next.picked("C:/b.mkv"));
    // At most most_picked: the oldest go.
    for (std::size_t index = 0; index <= VideoColors::most_picked; ++index) {
        colors.pick("C:/many/" + std::to_string(index) + ".mkv", std::nullopt, LineDash::dashed);
    }
    EXPECT_EQ(nlohmann::json::parse(colors.picked_json()).size(), VideoColors::most_picked);
    EXPECT_FALSE(colors.picked(video));  // the first picked, gone first
}

TEST(SeriesColors, TheSquaresMenuOffersTheLinesWithItsOwnTicked) {
    VideoColors colors;
    const path video = "C:/clips/crf20.mkv";
    colors.set_list(std::nullopt, {video});
    QMenu menu;
    colors.fill_menu(menu, video, nullptr);
    QAction* back = menu.findChild<QAction*>("lookBack");
    ASSERT_NE(back, nullptr);
    EXPECT_FALSE(back->isEnabled());  // nothing picked yet
    QAction* dotted = menu.findChild<QAction*>("dotted");
    QAction* solid = menu.findChild<QAction*>("solid");
    ASSERT_NE(dotted, nullptr);
    ASSERT_NE(solid, nullptr);
    EXPECT_TRUE(solid->isChecked());
    dotted->trigger();
    EXPECT_EQ(colors.look_for(video).dash, LineDash::dotted);
    QMenu again;
    colors.fill_menu(again, video, nullptr);
    EXPECT_TRUE(again.findChild<QAction*>("dotted")->isChecked());
    again.findChild<QAction*>("lookBack")->trigger();
    EXPECT_EQ(colors.look_for(video).dash, LineDash::solid);
}

TEST(SeriesColors, ADashedSquareShowsItsGaps) {
    const QImage solid = look_swatch({.color = QColor("#ff0000"), .dash = LineDash::solid}, 12).toImage();
    const QImage dashed = look_swatch({.color = QColor("#ff0000"), .dash = LineDash::dashed}, 12).toImage();
    int solid_red = 0;
    int dashed_red = 0;
    int dashed_row = 0;
    for (int x = 0; x < 12; ++x) {
        for (int y = 0; y < 12; ++y) {
            solid_red += solid.pixelColor(x, y).red() > 200 ? 1 : 0;
            dashed_red += dashed.pixelColor(x, y).red() > 200 && dashed.pixelColor(x, y).alpha() > 200 ? 1 : 0;
        }
        dashed_row += dashed.pixelColor(x, 6).alpha() > 200 ? 1 : 0;
    }
    EXPECT_EQ(solid_red, 144);
    EXPECT_GT(dashed_red, 0);
    EXPECT_LT(dashed_row, 12);  // a gap across its middle
    EXPECT_GT(dashed_row, 3);
}

}  // namespace
}  // namespace vml::app
