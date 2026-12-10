// One metric's page alone, no panel around it: what its readout says for the pointer, the graph's keys and Go to frame,
// where it stands over the graph, and how it fits its rows there (metric_page.h, floating_readout.h, readout_layout.h).
#include "metric_page.h"

#include <QApplication>
#include <QLayout>
#include <QMouseEvent>
#include <QPalette>

#include <limits>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "graph_fixtures.h"
#include "theme.h"
#include "window_helpers.h"

namespace vml::app {

// GraphPanelTest for what the fixture reads of a page.
class MetricPageTest : public GraphPanelTest {
protected:
    struct Line {
        QString label;
        ComparisonResult result;
        QString shown{};  // its name as shortened, if it is
    };
    // `metric`'s page with `lines`, its graph 800 by 400.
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
    // `name` with VMAF 80 at frame 1 and each of `metrics` beside it, 20 there.
    static Line with_metrics(const char* name, const std::vector<std::string>& metrics) {
        Line line{name, vmaf_result(std::string(name) + ".mkv", {90.0F, 80.0F})};
        for (const std::string& metric : metrics) {
            add_frames(line.result, metric, {0, 1}, {10.0F, 20.0F});
        }
        return line;
    }
    static void point_at(MetricPage& page, QPoint at) {
        QMouseEvent move(QEvent::MouseMove, at, page.chart().mapToGlobal(at), Qt::NoButton, Qt::NoButton,
                         Qt::NoModifier);
        QApplication::sendEvent(&page.chart(), &move);
    }
};

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

// Every line at the frame the pointer picked, as the Difference band pairs
// them (the Python app paired by time), or at the one asked for.
TEST_F(MetricPageTest, TheReadoutSaysEachLinesScoresAtTheFrameRead) {
    struct Point {  // the pointer's, or (y infinite) the graph's key cursor's
        double time;
        double value;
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
        std::vector<int> frames;
        std::vector<float> values;
        for (int frame = 0; frame < 30; ++frame) {
            frames.push_back(frame);
            values.push_back(value.value_or(static_cast<float>(frame)));
        }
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
         Point{frame_at(5), 60.0},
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
            page->on_hover(point->time, point->value);
        } else {
            page->show_frame(std::get<int>(row.read));
        }
        EXPECT_EQ(readout(*page).toStdString(), row.says);
    }
    // The crosshair on the dip picked, not on the first line's point.
    const auto page = page_of("vmaf", {brief, dip});
    page->on_hover(frame_at(5), 60.0);
    EXPECT_EQ(cursor_x(*page), page->chart().pixel_for_time(frame_at(5)));
}

// Settings > Appearance > Readout: the panel sits in the corner asked for; with flipping on, it moves to the other
// side while the pointer is over its own place, and back after. A readout not shown stays hidden when the style changes.
TEST_F(MetricPageTest, TheReadoutKeepsToItsCornerAndOutOfThePointersWay) {
    using Corner = ReadoutStyle::Corner;
    EXPECT_EQ(readout_style("compact", "lower_right", true),
              (ReadoutStyle{.compact = true, .corner = Corner::lower_right, .flip = true}));
    EXPECT_EQ(readout_style("", "nowhere", false),
              (ReadoutStyle{.compact = false, .corner = Corner::upper_left, .flip = false}));  // unknown: the defaults

    const auto shown = page_of("vmaf", {with_metrics("a", {"psnr"}), with_metrics("b", {"psnr"})});
    MetricPage& page = *shown;
    page.show_frame(1);
    const auto style = [&page](const ReadoutStyle& asked) {
        page.set_readout_style(asked);
        page.refresh_readout();
    };

    // Each corner, inside the plot by its margin.
    const QRect area = plot(page);
    for (const Corner corner : {Corner::upper_left, Corner::upper_right, Corner::lower_left, Corner::lower_right}) {
        style({.compact = true, .corner = corner, .flip = false});
        const QRect at = readout_panel(page).geometry();
        const bool right = corner == Corner::upper_right || corner == Corner::lower_right;
        const bool lower = corner == Corner::lower_left || corner == Corner::lower_right;
        EXPECT_EQ(at.center().x() > area.center().x(), right) << static_cast<int>(corner);
        EXPECT_EQ(at.center().y() > area.center().y(), lower) << static_cast<int>(corner);
        EXPECT_TRUE(area.contains(at)) << static_cast<int>(corner);
    }

    // Flipping: over its place, it goes to the other side, at the same
    // height; away from it, it comes back. On a chart wide enough for the
    // panel's two sides to leave a gap (the offscreen stand-in font is wide).
    page.chart().resize(1600, 400);
    const QPoint middle = plot(page).center();
    const QPoint away(middle.x(), plot(page).bottom() - 2);  // off its own place
    style({.compact = true, .corner = Corner::upper_left, .flip = true});
    const QRect home = readout_panel(page).geometry();
    point_at(page, home.center());
    EXPECT_GT(readout_panel(page).geometry().center().x(), middle.x());
    EXPECT_EQ(readout_panel(page).geometry().top(), home.top());
    point_at(page, away);
    EXPECT_EQ(readout_panel(page).geometry(), home);
    // A flip moves the panel and never resizes it: measured again, the same
    // text can come out a pixel apart (fractional advances, as on macOS), and
    // the panel came back a pixel off its home. A panel a pixel narrower than
    // its text measures stands in for that here.
    readout_panel(page).setGeometry(home.adjusted(0, 0, -1, 0));
    const QRect narrower = readout_panel(page).geometry();
    point_at(page, narrower.center());
    EXPECT_EQ(readout_panel(page).geometry().size(), narrower.size());
    point_at(page, away);
    EXPECT_EQ(readout_panel(page).geometry(), narrower);
    // From a lower corner: to the other side, at its own height. Off, it stays put.
    for (const bool flip : {true, false}) {
        style({.compact = true, .corner = Corner::lower_right, .flip = flip});
        const QRect lower = readout_panel(page).geometry();
        point_at(page, lower.center());
        EXPECT_EQ(readout_panel(page).geometry().center().x() < middle.x(), flip);
        EXPECT_EQ(readout_panel(page).geometry().bottom(), lower.bottom());
        point_at(page, middle);
        EXPECT_EQ(readout_panel(page).geometry(), lower);
    }

    // Every metric, on a plot too narrow for the panel's two sides to leave
    // a gap: flipped, it goes down instead, on its own side.
    page.chart().resize(420, 400);
    style({.compact = false, .corner = Corner::upper_left, .flip = true});
    const QRect wide = readout_panel(page).geometry();
    ASSERT_GT(2 * wide.width() + 24, plot(page).width());
    point_at(page, wide.center());
    EXPECT_EQ(readout_panel(page).geometry().left(), wide.left());
    EXPECT_GT(readout_panel(page).geometry().center().y(), plot(page).center().y());

    // The pointer gone, the readout hidden: a new style doesn't bring it back.
    emit page.chart().left();
    ASSERT_TRUE(readout_panel(page).isHidden());
    page.set_readout_style({.compact = false, .corner = Corner::lower_left, .flip = false});
    EXPECT_TRUE(readout_panel(page).isHidden());
}

// A readout taller than the plot: its panel takes no wheel turns (the
// pointer over it reads the chart), so its scroll area could never be
// scrolled and the videos past the bottom were out of reach. It shows the
// whole videos that fit and says how many more there are; on a plot tall
// enough, every video again.
TEST_F(MetricPageTest, AReadoutTallerThanThePlotSaysWhatIsNotShown) {
    std::vector<Line> lines;
    constexpr int videos = 12;
    for (int video = 0; video < videos; ++video) {
        lines.push_back(with_metrics(("v" + std::to_string(video)).c_str(), {}));
    }
    const auto shown_page = page_of("vmaf", lines);
    MetricPage& page = *shown_page;
    page.chart().resize(800, 200);
    page.show_frame(1);
    const auto rows_of_videos = [&page] {
        return static_cast<int>(shown_readout(page).count(QRegularExpression(QStringLiteral(R"((^|\n)\[v\d+\])"))));
    };
    const QString shown = shown_readout(page);
    const QRegularExpressionMatch cut =
        QRegularExpression(QStringLiteral(R"(\n(\d+) more videos? not shown$)")).match(shown);
    ASSERT_TRUE(cut.hasMatch()) << shown.toStdString();
    EXPECT_GT(rows_of_videos(), 0) << shown.toStdString();
    EXPECT_EQ(rows_of_videos() + cut.captured(1).toInt(), videos) << shown.toStdString();
    EXPECT_TRUE(shown.startsWith("Frame 1\n")) << shown.toStdString();
    // Within the plot, its text within it.
    EXPECT_TRUE(plot(page).contains(readout_panel(page).geometry()));
    EXPECT_LE(readout_height(page) + 2, readout_panel(page).height()) << shown.toStdString();
    // Room for them all: every video, and no note.
    page.chart().resize(800, 2000);
    EXPECT_EQ(shown_readout(page), readout(page));
    EXPECT_EQ(rows_of_videos(), videos);
    EXPECT_LE(readout_height(page) + 2, readout_panel(page).height());
}

// On a plot too low for every video with its other metrics, each video's
// first row is shown, with this graph's score: no video was, only how many
// there are, and with room for one whole video that one alone. So too where
// they fit, but over more than half of the graph; below that, all of them.
TEST_F(MetricPageTest, AReadoutOnALowPlotShowsEachVideosScore) {
    const std::vector<std::string> others{"psnr",     "ssim",      "xpsnr",       "ms_ssim",
                                          "psnr_hvs", "ciede2000", "ssimulacra2", "butteraugli"};
    const auto shown_page = page_of("vmaf", {with_metrics("a", others), with_metrics("b", others)});
    MetricPage& page = *shown_page;
    give_room(page, 68);  // a row for each of the other metrics
    ChartWidget& chart = page.chart();
    const int around = chart.height() - plot(page).height() + 40;  // the chart's axes, the readout's margins
    for (const int lines : {5, 12, 20}) {  // a whole video has 8 rows, both and the frame's 17
        chart.resize(chart.width(), around + lines * QFontMetrics(shown_font(page)).lineSpacing());
        page.show_frame(1);
        const QString shown = shown_readout(page);
        const QStringList rows = shown.split(QLatin1Char('\n'));
        ASSERT_GE(rows.size(), 3) << shown.toStdString();
        EXPECT_TRUE(rows[1].startsWith("[a]") && rows[1].contains("=80.00")) << shown.toStdString();
        EXPECT_TRUE(rows[2].startsWith("[b]") && rows[2].contains("=80.00")) << shown.toStdString();
        EXPECT_FALSE(shown.contains("not shown")) << shown.toStdString();
        EXPECT_EQ(rows.size(), shown.contains(QStringLiteral("Δ")) ? 4 : 3) << shown.toStdString();
        EXPECT_TRUE(readout_whole(page)) << shown.toStdString();
    }
    chart.resize(chart.width(), around + 45 * QFontMetrics(shown_font(page)).lineSpacing());
    EXPECT_GE(shown_readout(page).count(QLatin1Char('\n')), 16) << shown_readout(page).toStdString();
    EXPECT_LT(2 * readout_panel(page).height(), plot(page).height());
}

// The other metrics go on to more rows where they do not fit the page's
// width, the same columns on every video's rows: with Metric Graphs' 20-odd
// metrics, one row ran past the readout's right edge and was cut. The chart
// is sized in the readout font's characters: its width in pixels differs by
// platform, and the room was once counted in an advance rounded to whole
// pixels (macOS's Menlo, 7.22 px taken as 7, ran 20 px past the edge). On a
// chart narrower than the names and frame before the fields, the rows after
// the first start further left, still in the same columns.
TEST_F(MetricPageTest, TheReadoutWrapsTheOtherMetricsInColumns) {
    const std::vector<std::string> others{"psnr",     "ssim",      "xpsnr",    "psnr_yuv", "ssim_yuv",    "ms_ssim",
                                          "psnr_hvs", "ciede2000", "vmaf_neg", "vmaf_v1",  "ssimulacra2", "butteraugli"};
    const auto shown_page = page_of("vmaf", {with_metrics("a", others), with_metrics("b", others)});
    MetricPage& page = *shown_page;
    // 100 characters: the fields wrap after the names and frame (about 60);
    // 45: fewer than those, but more than the widest field.
    for (const int characters : {100, 45}) {
        const bool narrow = characters < 60;
        give_room(page, characters);
        page.show_frame(1);

        const QString shown = shown_readout(page);
        const QStringList rows = shown.split(QLatin1Char('\n'));
        EXPECT_GT(rows.size(), readout(page).count(QLatin1Char('\n')) + 1) << shown.toStdString();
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
                const QString field = " " + qt_text(metric_definition(key).label) + "=";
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
        // From 68: the first row, the name to the first other metric, is 64.
        for (const int characters : {68, 75, 90, 105, 160}) {
            give_room(page, characters);
            page.show_frame(1);
            EXPECT_TRUE(shown_readout(page).contains(QStringLiteral("=-12345.67"))) << shown_readout(page).toStdString();
            EXPECT_TRUE(readout_whole(page)) << text_size << " pt, " << characters << ":\n"
                                             << shown_readout(page).toStdString();
        }
    }
}

// A readout over a long-named video: its line is cut at the edge, not made
// the chart's least width. It was, which widened the tab past the window
// (the tab scrolled sideways) and left Worst frames' divider nowhere to go.
TEST_F(MetricPageTest, ALongReadoutDoesNotWidenThePage) {
    const QString name(400, QLatin1Char('W'));  // far wider than the hint the readout starts with
    const auto page = page_of("vmaf", {with_metrics(name.toStdString().c_str(), {})});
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

// Settings > Appearance > Readout's text colour: read from the settings (an
// unknown choice, or "custom" without a "#rrggbb", is the default), and the
// colour every readout's text is then drawn in: the window's text colour, the
// accent in use, or the colour picked.
TEST(ReadoutText, IsTheWindowsTheAccentsOrTheColourPicked) {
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

}  // namespace
}  // namespace vml::app
