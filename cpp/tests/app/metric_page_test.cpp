// Readouts on one metric page. GraphPanelTest supplies the chart and label accessors.
#include "metric_page.h"

#include <QApplication>
#include <QLayout>
#include <QMouseEvent>
#include <QPalette>
#include <QSignalBlocker>

#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "graph_fixtures.h"
#include "theme.h"
#include "window_helpers.h"

namespace vml::app {

class MetricPageTest : public GraphPanelTest {
protected:
    struct Line {
        QString label;
        ComparisonResult result;
        QString shown{};  // its name as shortened, if it is
    };
    static std::unique_ptr<MetricPage> page_of(const std::string& metric, const std::vector<Line>& lines) {
        auto page = std::make_unique<MetricPage>(metric_definition(metric));
        page->show();
        int id = 0;
        for (const Line& line : lines) {
            SeriesEntry entry;
            entry.result = shared(line.result);
            entry.label = line.label;
            entry.shown = line.shown;
            page->set_curve(++id, entry);
        }
        page->chart().resize(800, 400);
        return page;
    }
    static Line with_metrics(const char* name, const std::vector<std::string>& metrics = {},
                             float primary = 80, float secondary = 20) {
        Line line{name, vmaf_result(std::string(name) + ".mkv", {90, primary})};
        for (const auto& key : metrics) add_frames(line.result, key, {0, 1}, {10, secondary});
        return line;
    }
    static auto pair_with(const std::vector<std::string>& metrics) {
        return page_of("vmaf", {with_metrics("a", metrics), with_metrics("b", metrics, 70, 30)});
    }
    static void point_at(MetricPage& page, QPoint at) {
        QMouseEvent move(QEvent::MouseMove, at, page.chart().mapToGlobal(at), Qt::NoButton, Qt::NoButton,
                         Qt::NoModifier);
        // Test immediate movement of the overlay with the text fixed. Hover reports are display-paced.
        const QSignalBlocker fixed(&page.chart());
        QApplication::sendEvent(&page.chart(), &move);
    }
};

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

TEST_F(MetricPageTest, DuplicateFramesPairByIndexOnlyOnMatchingFrameTimelines) {
    const std::vector<int> frames{0, 1, 1};
    const std::vector<int> different{1, 1, 1};
    const std::vector<float> values{10, 20, 30};
    MetricCurve curve;
    curve.frames = frames;
    curve.others.push_back({&metric_definition("psnr"), different, values});
    EXPECT_EQ(other_values(curve, 1, 2).at("psnr"), 10.0);
    curve.others.front().frames = frames;
    EXPECT_EQ(other_values(curve, 1, 2).at("psnr"), 30.0);
    curve.starts = {0, 1, 2};
    EXPECT_EQ(other_values(curve, 1, 2).at("psnr"), 20.0);
}

// Every line at the frame the pointer picked, as the Difference band pairs them, or at the one asked for.
TEST_F(MetricPageTest, TheReadoutSaysEachLinesScoresAtTheFrameRead) {
    struct Point {  // the pointer's, or (y infinite) the graph's key cursor's
        double time;
        double value;
        std::optional<int> cursor_frame{};
    };
    struct Row {
        const char* why;
        std::string metric;
        std::vector<Line> lines;
        std::variant<Point, int> read;  // int: Go to frame's
        std::string says;
        bool compact = false;
    };
    const auto vmaf = [](const char* name, const std::vector<float>& values) {
        return Line{name, vmaf_result(std::string(name) + ".mkv", values)};
    };
    // Frames 0 to 29 at `fps`, each scoring `value`, or its own number.
    const auto at_fps = [](const char* name, double fps, std::optional<float> value) {
        Line line{name, {}};
        line.result.fps = fps;
        std::vector<int> frames(30);
        std::vector<float> values(30, value.value_or(0));
        std::iota(frames.begin(), frames.end(), 0);
        if (!value) std::iota(values.begin(), values.end(), 0.0F);
        add_frames(line.result, "vmaf", frames, values, fps);
        return line;
    };
    const Line dip = vmaf("a", {95, 95, 95, 95, 95, 30, 95, 95, 95, 95});
    const Line brief = vmaf("short", {80, 80, 80});
    const Line gap = vmaf("c", {90, 90, 90, 90, nan, 90, 90, 90, 90, 90});
    const Line gap_too = vmaf("d", {90, 90, 90, 90, nan, 90, 90, 90, 90, 90});
    const Line gap_at_dip = vmaf("c", {90, 90, 90, 90, 90, nan, 90, 90, 90, 90});
    const Line seconds{"a", *range_run("a.mkv", {80, 82, 84, 86, 88, 90, 70, 60, 95, 99})};
    Line reached = seconds;  // its CVVDP run saved as reaching frame 10
    SequenceMetricResult cvvdp = *reached.result.metric_results.sequence("cvvdp");
    cvvdp.provenance.parameters["cvvdp_frames_reached"] = "10";
    reached.result.metric_results.add(std::move(cvvdp));
    Line identical{"a", {}};
    Line nearly{"b", {}};
    constexpr float same = std::numeric_limits<float>::infinity();
    add_frames(identical.result, "xpsnr", {0, 1}, {same, same});
    add_frames(nearly.result, "xpsnr", {0, 1}, {same, 40.0F});
    const auto frame_at = [](int frame) { return frame / 30.0; };

    const std::vector<Row> rows{
        {"At 0.8 s the 24 fps run's nearest frame is 19: paired by frame all the same", "vmaf",
         {at_fps("p25", 25, 90.0F), at_fps("p24", 24, std::nullopt)}, Point{0.8, 1000.0},
         "Time: 0:00:00.80\n"
         "[p25]  frame     20   t=0:00:00.80   VMAF v0.6.1=90.00\n"
         "[p24]  frame     20   t=0:00:00.83   VMAF v0.6.1=20.00\n"
         "Δ (p25 − p24) = +70.00"},
        {"A dip at a frame the shorter line lacks: no difference of two different frames", "vmaf", {brief, dip},
         Point{frame_at(5), 60.0, 5},  // Crosshair follows the dip even though the first series stops at frame 2.
         "Time: 0:00:00.07\n"
         "[short]  frame      2   t=0:00:00.07   VMAF v0.6.1=80.00\n"
         "[a]      frame      5   t=0:00:00.17   VMAF v0.6.1=30.00"},
        {"Three lines, one without a score there: no difference of the other two", "vmaf", {brief, dip, gap_at_dip},
         Point{frame_at(5), 60.0},
         "Time: 0:00:00.07\n"
         "[short]  frame      2   t=0:00:00.07   VMAF v0.6.1=80.00\n"
         "[a]      frame      5   t=0:00:00.17   VMAF v0.6.1=30.00\n"
         "[c]      frame      5   t=0:00:00.17   no VMAF v0.6.1"},
        {"The keys: the frame at their cursor, not a scored neighbour", "vmaf", {gap}, Point{frame_at(4), infinity},
         "Time: 0:00:00.13\n"
         "[c]  frame      4   t=0:00:00.13   no VMAF v0.6.1"},
        {"With no line scored there", "vmaf", {gap, gap_too}, Point{frame_at(4), infinity},
         "Time: 0:00:00.13\n"
         "[c]  frame      4   t=0:00:00.13   no VMAF v0.6.1\n"
         "[d]  frame      4   t=0:00:00.13   no VMAF v0.6.1"},
        {"Nor the dip beside it", "vmaf", {gap, gap_too, dip}, Point{frame_at(6), infinity},
         "Time: 0:00:00.20\n"
         "[c]  frame      6   t=0:00:00.20   VMAF v0.6.1=90.00\n"
         "[d]  frame      6   t=0:00:00.20   VMAF v0.6.1=90.00\n"
         "[a]  frame      6   t=0:00:00.20   VMAF v0.6.1=95.00"},
        {"CVVDP chart labels the start of the requested second", "cvvdp", {seconds}, 5,
         "Frame 5\n"
         "[a]  second from frame      3   t=0:00:00.10   CVVDP=9.000"},
        {"CVVDP: the score of the second the frame is in", "vmaf", {seconds}, 5,
         "Frame 5\n"
         "[a]  frame      5   t=0:00:00.17   VMAF v0.6.1=90.00   |  CVVDP=9.000"},
        {"In the last second, 6 to 8", "vmaf", {seconds}, 8,
         "Frame 8\n"
         "[a]  frame      8   t=0:00:00.27   VMAF v0.6.1=95.00   |  CVVDP=8.000"},
        {"Past it, none", "vmaf", {seconds}, 9,
         "Frame 9\n"
         "[a]  frame      9   t=0:00:00.30   VMAF v0.6.1=99.00   |"},
        {"The last second goes to where its run reached", "vmaf", {reached}, 9,
         "Frame 9\n"
         "[a]  frame      9   t=0:00:00.30   VMAF v0.6.1=99.00   |  CVVDP=8.000"},
        {"Identical frames in both: no difference", "xpsnr", {identical, nearly}, 0,
         "Frame 0\n"
         "[a]  frame      0   t=0:00:00.00   XPSNR=∞\n"
         "[b]  frame      0   t=0:00:00.00   XPSNR=∞\n"
         "Δ (a − b) = +0.00"},
        {"In one alone: none to give", "xpsnr", {identical, nearly}, 1,
         "Frame 1\n"
         "[a]  frame      1   t=0:00:00.03   XPSNR=∞\n"
         "[b]  frame      1   t=0:00:00.03   XPSNR=40.00"},
        {"The names as shown, in the difference too", "vmaf",
         {{"Show - S01E03 - CRF 20", dip.result, "Show…20"}, {"Show - S01E03 - CRF 22", gap.result, "Show…22"}}, 0,
         "Frame 0\n"
         "[Show…20]  frame      0   t=0:00:00.00   VMAF v0.6.1=95.00\n"
         "[Show…22]  frame      0   t=0:00:00.00   VMAF v0.6.1=90.00\n"
         "Δ (Show…20 − Show…22) = +5.00"},
        {"The time is the frame's the rows give, not the pointer's", "vmaf", {seconds}, Point{5.4 / 30, 1000.0},
         "Time: 0:00:00.17\n"
         "[a]  frame      5   t=0:00:00.17   VMAF v0.6.1=90.00   |  CVVDP=9.000"},
        {"Compact: that time once, and the metric shown alone", "vmaf", {seconds}, Point{5.4 / 30, 1000.0},
         "Time: 0:00:00.17\n"
         "[a]  frame      5   VMAF v0.6.1=90.00", true},
        {"Compact, Go to frame", "vmaf", {dip, gap}, 5,
         "Frame 5   Time: 0:00:00.17\n"
         "[a]  frame      5   VMAF v0.6.1=30.00\n"
         "[c]  frame      5   VMAF v0.6.1=90.00\n"
         "Δ (a − c) = -60.00", true},
    };
    for (const Row& row : rows) {
        SCOPED_TRACE(row.why);
        const auto page = page_of(row.metric, row.lines);
        page->set_readout_style({.compact = row.compact, .corner = ReadoutStyle::Corner::upper_left, .flip = false});
        if (const Point* point = std::get_if<Point>(&row.read)) {
            emit page->chart().hovered(point->time, point->value);
            if (point->cursor_frame) {
                EXPECT_EQ(cursor_x(*page), page->chart().pixel_for_time(frame_at(*point->cursor_frame)));
            }
        } else {
            EXPECT_TRUE(page->show_frame(std::get<int>(row.read)));
        }
        EXPECT_TRUE(page->readout_shown());
        EXPECT_EQ(readout(*page).toStdString(), row.says);
    }
}

TEST_F(MetricPageTest, TheReadoutKeepsToItsCornerAndOutOfThePointersWay) {
    using Corner = ReadoutStyle::Corner;
    EXPECT_EQ(readout_style("compact", "lower_right", true),
              (ReadoutStyle{.compact = true, .corner = Corner::lower_right, .flip = true}));
    EXPECT_EQ(readout_style("", "nowhere", false),
              (ReadoutStyle{.compact = false, .corner = Corner::upper_left, .flip = false}));  // unknown: the defaults

    const auto shown = pair_with({"psnr"});
    MetricPage& page = *shown;
    auto& panel = readout_panel(page);
    page.show_frame(1);
    const auto style = [&](Corner corner, bool flip, bool compact = true) {
        page.set_readout_style({.compact = compact, .corner = corner, .flip = flip});
        page.refresh_readout();
    };
    const QRect area = plot(page);
    for (const Corner corner : {Corner::upper_left, Corner::upper_right, Corner::lower_left, Corner::lower_right}) {
        SCOPED_TRACE(static_cast<int>(corner));
        style(corner, false);
        const QRect at = panel.geometry();
        const bool right = corner == Corner::upper_right || corner == Corner::lower_right;
        const bool lower = corner == Corner::lower_left || corner == Corner::lower_right;
        EXPECT_EQ(at.center().x() > area.center().x(), right);
        EXPECT_EQ(at.center().y() > area.center().y(), lower);
        EXPECT_TRUE(area.contains(at));
    }

    page.chart().resize(1600, 400);
    const QPoint middle = plot(page).center();
    const auto cross = [&](bool flip) {
        const QRect home = panel.geometry();
        SCOPED_TRACE(::testing::Message() << "flip " << flip << ", home " << home.x() << ", width " << home.width());
        point_at(page, home.center());
        const QRect moved = panel.geometry();
        EXPECT_EQ(moved.size(), home.size());
        EXPECT_EQ(moved.top(), home.top());
        if (flip) {
            EXPECT_TRUE(home.center().x() < middle.x() ? moved.center().x() > middle.x()
                                                      : moved.center().x() < middle.x());
        } else {
            EXPECT_EQ(moved, home);
        }
        point_at(page, middle);
        EXPECT_EQ(panel.geometry(), home);
    };
    style(Corner::upper_left, true);
    cross(true);
    // Fractional advances on macOS once made the panel a pixel wider on its way back.
    panel.setGeometry(panel.geometry().adjusted(0, 0, -1, 0));
    cross(true);
    for (bool flip : {true, false}) {
        style(Corner::lower_right, flip);
        cross(flip);
    }

    // When both positions overlap, move vertically instead.
    page.chart().resize(420, 400);
    style(Corner::upper_left, true, false);
    const QRect wide = panel.geometry();
    ASSERT_GT(2 * wide.width() + 24, plot(page).width());
    point_at(page, wide.center());
    EXPECT_EQ(panel.geometry().left(), wide.left());
    EXPECT_GT(panel.geometry().center().y(), plot(page).center().y());

    emit page.chart().left();
    EXPECT_TRUE(panel.isHidden());
    page.set_readout_style({.compact = false, .corner = Corner::lower_left, .flip = false});
    EXPECT_TRUE(panel.isHidden());
}

// The overlay lets wheel events through. Count the videos that cannot be reached by scrolling.
TEST_F(MetricPageTest, AReadoutTallerThanThePlotSaysWhatIsNotShown) {
    std::vector<Line> lines;
    constexpr int videos = 12;
    for (int i = 0; i < videos; ++i) lines.push_back(with_metrics(("v" + std::to_string(i)).c_str()));
    const auto page = page_of("vmaf", lines);
    page->chart().resize(800, 200);
    page->show_frame(1);
    for (int height : {200, 2000}) {
        SCOPED_TRACE(height);
        page->chart().resize(800, height);
        const auto rows = shown_readout(*page).split('\n');
        SCOPED_TRACE(rows.join('\n').toStdString());
        const int kept = static_cast<int>(rows.size()) - (height == 200 ? 2 : 1);
        EXPECT_GT(kept, 0);
        EXPECT_EQ(rows.front(), "Frame 1");
        for (int i = 0; i < kept; ++i) EXPECT_TRUE(rows[i + 1].startsWith(QStringLiteral("[v%1]").arg(i)));
        if (height == 200) {
            EXPECT_LT(kept, videos);
            const int hidden = videos - kept;
            EXPECT_EQ(rows.back(), hidden == 1 ? QStringLiteral("1 more video not shown")
                                               : QStringLiteral("%1 more videos not shown").arg(hidden));
        } else {
            EXPECT_EQ(kept, videos);
            EXPECT_EQ(shown_readout(*page), readout(*page));
        }
        EXPECT_TRUE(plot(*page).contains(readout_panel(*page).geometry()));
        EXPECT_LE(readout_height(*page) + 2, readout_panel(*page).height());
    }
}

// Show each video's primary score before spending height on secondary metrics.
TEST_F(MetricPageTest, AReadoutOnALowPlotShowsEachVideosScore) {
    const auto page = pair_with({"psnr", "ssim", "xpsnr", "ms_ssim", "psnr_hvs", "ciede2000",
                                 "ssimulacra2", "butteraugli"});
    give_room(*page, 68);
    auto& chart = page->chart();
    const int around = chart.height() - plot(*page).height() + 40;
    const int spacing = QFontMetrics(shown_font(*page)).lineSpacing();
    for (int lines : {5, 12, 20}) {
        SCOPED_TRACE(lines);
        chart.resize(chart.width(), around + lines * spacing);
        page->show_frame(1);
        const auto rows = shown_readout(*page).split('\n');
        SCOPED_TRACE(rows.join('\n').toStdString());
        EXPECT_EQ(rows.size(), 4);
        EXPECT_TRUE(rows.value(1).startsWith("[a]") && rows.value(1).contains("VMAF v0.6.1=80.00"));
        EXPECT_TRUE(rows.value(2).startsWith("[b]") && rows.value(2).contains("VMAF v0.6.1=70.00"));
        EXPECT_EQ(rows.value(3), QStringLiteral("Δ (a − b) = +10.00"));
        EXPECT_TRUE(readout_whole(*page));
    }
    chart.resize(chart.width(), around + 45 * spacing);
    EXPECT_GE(shown_readout(*page).count('\n'), 16) << shown_readout(*page).toStdString();
    EXPECT_LT(2 * readout_panel(*page).height(), plot(*page).height());
}

// Use character widths so the test also covers fonts with fractional advances (Menlo).
TEST_F(MetricPageTest, TheReadoutWrapsTheOtherMetricsInColumns) {
    const std::vector<std::string> others{"psnr",     "ssim",      "xpsnr",    "psnr_yuv", "ssim_yuv",    "ms_ssim",
                                          "psnr_hvs", "ciede2000", "vmaf_neg", "vmaf_v1",  "ssimulacra2", "butteraugli"};
    const auto page = pair_with(others);
    for (int characters : {100, 45}) {
        SCOPED_TRACE(characters);
        give_room(*page, characters);
        page->show_frame(1);
        const auto shown = shown_readout(*page);
        SCOPED_TRACE(shown.toStdString());
        for (const auto& row : shown.split('\n')) {
            // At 45 characters the name and frame alone can overrun the edge.
            if (characters == 45 && row.startsWith('[')) continue;
            EXPECT_LE(row.size(), characters) << row.toStdString();
        }
        // Both blocks must wrap in identical columns. Distinct scores catch copied rows.
        const auto a = shown.section("\n[b]", 0, 0).section('\n', 1);
        const auto b = shown.section("\n[b]", 1).section(QStringLiteral("\nΔ"), 0, 0);
        EXPECT_TRUE(a.startsWith("[a]") && a.contains('\n') && a.contains("VMAF v0.6.1=80.00"));
        for (const auto& key : others) {
            const auto field = " " + qt_text(metric_definition(key).label) + "=";
            EXPECT_EQ(a.count(field), 1) << key;
            EXPECT_TRUE(a.contains(field + "20.")) << key;
        }
        auto expected = a.mid(3);
        EXPECT_EQ(b, expected.replace("=80.", "=70.").replace("=20.", "=30."));
    }
}

// A negative SSIMULACRA2 score can exceed the nominal column width.
TEST_F(MetricPageTest, AScoreWiderThanItsColumnIsShownWhole) {
    const std::vector<std::string> others{"ssimulacra2", "psnr", "ssim", "ms_ssim", "xpsnr"};
    Line far_below = with_metrics("b", others);
    add_frames(far_below.result, "ssimulacra2", {0, 1}, {10.0F, -12345.67F});  // replaces its own
    const auto shown_page = page_of("vmaf", {with_metrics("a", others), far_below});
    MetricPage& page = *shown_page;
    for (const int text_size : {9, 16}) {
        QFont font = shown_font(page);
        font.setPointSize(text_size);
        page.findChild<ReadoutLabel*>()->setFont(font);
        SCOPED_TRACE(text_size);
        for (int characters : {68, 75, 90, 105, 160}) {
            SCOPED_TRACE(characters);
            give_room(page, characters);
            page.show_frame(1);
            SCOPED_TRACE(shown_readout(page).toStdString());
            EXPECT_TRUE(shown_readout(page).contains("SSIMULACRA2=-12345.67"));
            EXPECT_TRUE(readout_whole(page));
        }
    }
}

// Long labels once forced the whole tab beyond the window's width.
TEST_F(MetricPageTest, ALongReadoutDoesNotWidenThePage) {
    const QString name(400, QLatin1Char('W'));  // far wider than the hint the readout starts with
    const auto page = page_of("vmaf", {with_metrics(name.toStdString().c_str())});
    const auto least_width = [&page] {
        page->layout()->activate();
        return page->minimumSizeHint().width();
    };
    const int before = least_width();
    page->on_hover(0.0, 1000.0);
    ASSERT_TRUE(readout(*page).contains(name));
    const auto* label = page->findChild<ReadoutLabel*>();
    ASSERT_NE(label, nullptr);
    const int text_width = QFontMetrics(label->font()).horizontalAdvance(name);
    EXPECT_LT(label->minimumSizeHint().width(), text_width / 4);
    EXPECT_LT(least_width(), std::max(before, text_width / 4));
    // Its preferred width still fits the text, where there is room.
    EXPECT_GT(label->sizeHint().width(), text_width);
}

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
    int one_row = 0;
    while (one_row < 256 && shown(one_row, one_row).contains('\n')) ++one_row;
    ASSERT_LT(one_row, 256);
    ASSERT_GT(one_row, 9);
    EXPECT_EQ(shown(one_row - 1, one_row), shown(one_row, one_row));
    EXPECT_EQ(shown(one_row - 9, one_row - 1).count('\n'), 1);
    EXPECT_EQ(shown(one_row - 9, one_row - 1), shown(one_row - 9, one_row - 9));
}

TEST(ReadoutText, IsTheWindowsTheAccentsOrTheColourPicked) {
    using Kind = ReadoutText::Kind;
    EXPECT_EQ(readout_text_of("accent", "#123456").kind, Kind::accent);
    EXPECT_EQ(readout_text_of("custom", "#12ab34"), (ReadoutText{.kind = Kind::custom, .custom = QColor("#12ab34")}));
    for (const auto* invalid : {"", "red", "#12ab3"}) {
        EXPECT_EQ(readout_text_of("custom", invalid).kind, Kind::standard) << invalid;
    }
    EXPECT_EQ(readout_text_of("purple", "#12ab34").kind, Kind::standard);

    QPalette palette;
    palette.setColor(QPalette::WindowText, QColor("#010203"));
    set_readout_text({.kind = Kind::accent});
    EXPECT_EQ(readout_text_colour(palette), theme::accent_shown());
    set_readout_text({.kind = Kind::custom, .custom = QColor("#12ab34")});
    EXPECT_EQ(readout_text_colour(palette), QColor("#12ab34"));
    set_readout_text({});
    EXPECT_EQ(readout_text_colour(palette), QColor("#010203"));
}

}  // namespace
}  // namespace vml::app
