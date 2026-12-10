// The graph's chart, held to the Python app's own (reference/chart.json,
// from its ChartWidget at 800x400; the time steps under a second and their
// labels were added since), and to what drawing must keep: a narrow dip in a
// long line, and one drawing per size the window settles on.
#include "chart.h"
#include "key_bindings.h"

#include <QColor>
#include <QCoreApplication>
#include <QContextMenuEvent>
#include <QImage>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QStringList>
#include <QTimer>
#include <QWheelEvent>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "reference.h"
#include "theme.h"

namespace vml::app {

// The chart's parts, for its tests: the one class ChartWidget lets in.
class ChartTest : public ::testing::Test {
protected:
    // The width the chart's kept pixmap was drawn at.
    static int drawn_width(const ChartWidget& chart) { return chart.cache_ ? chart.cache_->width() : 0; }
    // The window's size has settled: the wait for it is over.
    static void settle(ChartWidget& chart) { chart.resize_settle_->stop(); }
    static void zoom_to(ChartWidget& chart, double start, double span) { chart.view_ = ChartWidget::View{start, span}; }
    static std::optional<int> cursor(const ChartWidget& chart) { return chart.cursor_pixel(); }
    // The chart's lines alone, on white, where the chart draws them, as a
    // screen at `ratio` gets them.
    static QImage lines(const ChartWidget& chart, double ratio) {
        QImage image(static_cast<int>(std::ceil(chart.width() * ratio)),
                     static_cast<int>(std::ceil(chart.height() * ratio)), QImage::Format_RGB32);
        image.setDevicePixelRatio(ratio);
        image.fill(Qt::white);
        QPainter painter(&image);
        for (const ChartSeries* series : chart.visible_series()) {
            chart.draw_series(painter, chart.lines_rect(), *series, chart.y_range());
        }
        return image;
    }
};

namespace {

// A line whose arrays the series keeps alive.
ChartSeries line_of(std::vector<double> times, std::vector<float> values) {
    auto arrays = std::make_shared<std::pair<std::vector<double>, std::vector<float>>>(std::move(times),
                                                                                       std::move(values));
    return {arrays->first, arrays->second, arrays, QColor("#4C72B0"), true};
}

// Every frame's time at `per_second`, or the reference's own list.
std::vector<double> times_from(const nlohmann::json& data) {
    if (data.is_object()) {
        std::vector<double> times(data.at("count").get<std::size_t>());
        for (std::size_t i = 0; i < times.size(); ++i) {
            times[i] = static_cast<double>(i) / data.at("per_second").get<double>();
        }
        return times;
    }
    return test::reference_numbers(data);
}

std::vector<float> values_from(const nlohmann::json& data) {
    if (data.is_object()) {
        return std::vector<float>(data.at("count").get<std::size_t>(), data.at("value").get<float>());
    }
    return test::floats_from(data);
}

TEST_F(ChartTest, DrawsItsAxesAsItsReference) {
    const nlohmann::json reference = test::load_reference("chart.json");
    ASSERT_FALSE(reference.at("steps").empty());
    for (const nlohmann::json& step : reference.at("steps")) {
        const double span = *test::reference_number(step.at("span"));
        SCOPED_TRACE(span);
        EXPECT_TRUE(test::same_number(*test::reference_number(step.at("time")), nice_time_step(span)));
        EXPECT_TRUE(test::same_number(*test::reference_number(step.at("value")), nice_value_step(span)));
    }
    ASSERT_FALSE(reference.at("charts").empty());
    for (const nlohmann::json& item : reference.at("charts")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const nlohmann::json& fixed = item.at("fixed_y_max");
        ChartWidget chart(QStringLiteral("axis"), fixed.is_null() ? std::nullopt : std::optional(fixed.get<double>()),
                          item.at("inverted").get<bool>());
        chart.resize(800, 400);
        chart.set_series(1, line_of(times_from(item.at("times")), values_from(item.at("values"))));

        const QRect rect = chart.plot_rect();
        EXPECT_EQ((std::vector<int>{rect.left(), rect.top(), rect.width(), rect.height()}),
                  item.at("plot_rect").get<std::vector<int>>());
        const auto number = [](const nlohmann::json& text) { return *test::reference_number(text); };
        EXPECT_EQ(chart.y_range(), std::pair(number(item.at("y_range")[0]), number(item.at("y_range")[1])));
        EXPECT_EQ(chart.x_range(), std::pair(number(item.at("x_range")[0]), number(item.at("x_range")[1])));
        QStringList labels;
        for (const nlohmann::json& label : item.at("time_labels")) {
            labels.append(QString::fromStdString(label.get<std::string>()));
        }
        QStringList drawn;
        for (const auto& [px, label] : chart.time_ticks()) {
            drawn.append(label);
        }
        EXPECT_EQ(drawn, labels);
        std::vector<std::pair<int, QString>> ticks;
        for (const nlohmann::json& tick : item.at("value_ticks")) {
            ticks.emplace_back(tick[0].get<int>(), QString::fromStdString(tick[1].get<std::string>()));
        }
        EXPECT_EQ(chart.value_ticks(), ticks);
        for (const nlohmann::json& pair : item.at("pixels_for_times")) {
            EXPECT_EQ(chart.pixel_for_time(number(pair[0])), pair[1].get<int>());
        }
        for (const nlohmann::json& pair : item.at("times_at")) {
            EXPECT_TRUE(test::same_number(number(pair[1]), chart.time_at(pair[0].get<int>())));
        }
        for (const nlohmann::json& pair : item.at("values_at")) {
            EXPECT_TRUE(test::same_number(number(pair[1]), chart.value_at(pair[0].get<int>())));
        }
        EXPECT_TRUE(test::same_number(number(item.at("seconds_per_pixel")), chart.seconds_per_pixel()));
    }
}

// Shaded stretches that share pixel columns are drawn as one (weak
// segments by the thousand, a long video's): each column the same tint as a
// single stretch's, not darkened by each stretch laid over it (and not
// 200 ms a paint).
// Given another metric's scale, a chart holds nothing of the lines it drew:
// a video taken out of Worst Frames left its scores, its zoom or a drag.
TEST_F(ChartTest, AnotherScaleStartsAfresh) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_range_selection(true);
    ChartSeries line = line_of({0.0, 50.0, 100.0}, {90.0F, 80.0F, 95.0F});
    const std::weak_ptr<const void> scores = line.owner;
    chart.set_series(0, std::move(line));
    chart.set_shaded({{10.0, 20.0}});
    chart.set_cursor_time(50.0);
    zoom_to(chart, 10.0, 50.0);
    const QPointF at = chart.plot_rect().center();
    QMouseEvent press(QEvent::MouseButtonPress, at, at, Qt::LeftButton, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(&chart, &press);

    chart.set_scale(QStringLiteral("Butteraugli (lower is better)"), std::nullopt, true);
    EXPECT_FALSE(chart.has_data());
    EXPECT_TRUE(scores.expired());
    EXPECT_TRUE(chart.shaded().empty());
    chart.set_series(0, line_of({0.0, 200.0}, {1.0F, 3.0F}));
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 200.0));
    EXPECT_FALSE(cursor(chart));
    EXPECT_GT(chart.value_at(chart.plot_rect().bottom()), chart.value_at(chart.plot_rect().top()));  // worst lowest
    int dragged = 0;
    QObject::connect(&chart, &ChartWidget::range_dragged, [&dragged] { ++dragged; });
    QMouseEvent release(QEvent::MouseButtonRelease, at, at, Qt::LeftButton, Qt::NoButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(&chart, &release);
    EXPECT_EQ(dragged, 0);
}

TEST_F(ChartTest, ManyShadedStretchesTintAsOne) {
    std::vector<double> times(1001);
    std::vector<float> values(1001, 95.0F);
    for (std::size_t i = 0; i < times.size(); ++i) {
        times[i] = static_cast<double>(i) / 10.0;  // 0 to 100 s
    }
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of(std::move(times), std::move(values)));
    std::vector<std::pair<double, double>> shaded{{10.0, 20.0}};
    for (int i = 0; i < 2000; ++i) {  // 50 to 70 s in 2000 stretches of 0.01 s
        shaded.emplace_back(50.0 + i * 0.01, 50.0 + (i + 1) * 0.01);
    }
    chart.set_shaded(std::move(shaded));
    const QImage image = chart.render().toImage();
    const QRect rect = chart.plot_rect();
    const int row = rect.bottom() - rect.height() / 4;  // under the line, over the shading
    const auto column = [&rect](double seconds) { return rect.left() + static_cast<int>(seconds / 100.0 * rect.width()); };
    const QColor single = image.pixelColor(column(15.0), row);
    const QColor many = image.pixelColor(column(60.0), row);
    EXPECT_NE(single, image.pixelColor(column(35.0), row));  // shaded at all
    EXPECT_EQ(many, single);
}

// The value axis's ends are the frame's rows, with no empty stretch past the
// best score: a VMAF line at 100 is drawn on the frame's top row, over it, not
// on the row above it (the user's report), and an inverted unbounded axis
// (CAMBI) ends at its best score, 0, labelled on that row.
TEST_F(ChartTest, TheAxisEndsAreTheFramesRows) {
    std::vector<double> times(1001);
    std::vector<float> values(1001, 100.0F);
    for (std::size_t i = 0; i < times.size(); ++i) {
        times[i] = static_cast<double>(i) / 10.0;  // 0 to 100 s
        values[i] = i < 500 ? 70.0F + static_cast<float>(i % 7) : 100.0F;
    }
    ChartWidget vmaf(QStringLiteral("VMAF"), 100.0);
    vmaf.resize(800, 400);
    vmaf.set_series(0, line_of(times, values));
    const QImage image = vmaf.render().toImage();
    const QRect rect = vmaf.lines_rect();
    const int x = rect.left() + rect.width() * 3 / 4;  // where the line is at 100
    EXPECT_EQ(image.pixelColor(x, rect.top()), QColor("#4C72B0"));
    EXPECT_NE(image.pixelColor(x, rect.top() - 1), QColor("#4C72B0"));
    ASSERT_FALSE(vmaf.value_ticks().empty());
    EXPECT_EQ(vmaf.value_ticks().back(), std::pair(rect.top(), QStringLiteral("100")));

    for (float& value : values) {
        value = (100.0F - value) / 6.0F;  // 0 to 5, lower is better
    }
    ChartWidget cambi(QStringLiteral("CAMBI"), std::nullopt, true);
    cambi.resize(800, 400);
    cambi.set_series(0, line_of(times, values));
    EXPECT_EQ(cambi.y_range(), std::pair(0.0, 5.0));
    ASSERT_FALSE(cambi.value_ticks().empty());
    EXPECT_EQ(cambi.value_ticks().front(), std::pair(cambi.lines_rect().top(), QStringLiteral("0")));
}

// A short chart labels fewer values, a line and a half of text apart at the
// least: Worst Frames' graph at the window's least size, about 70 pixels of
// plot, labelled 95 to 100 in steps of 1, the labels crowding. A tall one
// keeps its eight or so.
TEST_F(ChartTest, AShortChartLabelsFewerValues) {
    std::vector<double> times(100);
    std::vector<float> values(100);
    for (std::size_t i = 0; i < times.size(); ++i) {
        times[i] = static_cast<double>(i) / 24.0;
        values[i] = 95.0F + static_cast<float>(i % 6);  // 95 to 100
    }
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.set_series(0, line_of(times, values));
    chart.resize(600, 110);
    const auto ticks = chart.value_ticks();
    ASSERT_GE(ticks.size(), 2U);
    for (std::size_t i = 1; i < ticks.size(); ++i) {
        EXPECT_GE(std::abs(ticks[i].first - ticks[i - 1].first), chart.fontMetrics().height());
    }
    chart.resize(600, 500);
    EXPECT_EQ(chart.value_ticks().size(), 6U);  // 95 to 100 in steps of 1
}

// With a value margin (the Bitrate Viewer's), the lowest and highest points
// are drawn inside the frame, not on its bottom and top rows: the lowest
// second was drawn on the bottom edge. The axis never goes below 0 for
// values that cannot be negative.
TEST_F(ChartTest, AValueMarginKeepsTheLowestAndHighestPointsOffTheFrame) {
    const std::vector<double> times{0.0, 1.0, 2.0, 3.0};
    ChartWidget chart(QStringLiteral("kb/s"));
    chart.resize(800, 400);
    chart.set_value_margin(0.05);
    chart.set_series(0, line_of(times, {1588.0F, 588.0F, 1200.0F, 900.0F}));
    EXPECT_EQ(chart.y_range(), std::pair(538.0, 1638.0));
    const QImage image = lines(chart, 1.0);
    const QRect rect = chart.lines_rect();
    for (int x = rect.left(); x <= rect.right(); ++x) {
        ASSERT_NE(image.pixelColor(x, rect.bottom()), QColor("#4C72B0")) << x;
        ASSERT_NE(image.pixelColor(x, rect.top()), QColor("#4C72B0")) << x;
    }

    chart.set_series(0, line_of(times, {1010.0F, 10.0F, 500.0F, 700.0F}));
    EXPECT_EQ(chart.y_range(), std::pair(0.0, 1060.0));
}

// A dot on a marked point among unmarked ones (Worst Frames' worst frame of
// a dip) is drawn however far out the graph is: the dots were thinned to one
// a few pixels, the point kept the column's largest, a neighbour above the
// dip whose missing mark drew nothing, or a shallower dip beside the deepest
// (the user's 2-hour film: its worst frame had no dot). Few marked points
// are all drawn; the Bitrate Viewer's, every frame marked, are still thinned.
TEST_F(ChartTest, AMarkedDipKeepsItsDotAmongUnmarkedPoints) {
    std::vector<double> times(1001);
    std::vector<float> values(1001, 95.0F);
    for (std::size_t i = 0; i < times.size(); ++i) {
        times[i] = static_cast<double>(i) / 10.0;  // 0 to 100 s, 10 frames a second
    }
    constexpr std::size_t dip = 437;
    values[dip] = 40.0F;
    values[dip + 2] = 60.0F;  // a shallower dip in the same few pixels, marked too
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);  // over a frame a pixel: several frames to each dot's room
    ChartSeries series = line_of(std::move(times), std::move(values));
    std::vector<std::uint8_t> marks(1001, 0);
    marks[dip] = 1;
    marks[dip + 2] = 1;
    const std::vector<QColor> colours{QColor(), QColor(255, 0, 0)};
    series.marks = marks;
    series.mark_colors = colours;
    chart.set_series(0, series);
    const QImage image = chart.render().toImage();
    const QRect rect = chart.plot_rect();
    const auto [bottom, top] = chart.y_range();
    const int x = rect.left() + static_cast<int>(43.7 / 100.0 * rect.width());
    const int y = rect.bottom() - static_cast<int>((40.0 - bottom) / (top - bottom) * rect.height());
    int red = 0;
    for (int dx = -4; dx <= 4; ++dx) {
        for (int dy = -4; dy <= 4; ++dy) {
            const QColor colour = image.pixelColor(x + dx, y + dy);
            red += colour.red() > 200 && colour.green() < 80 && colour.blue() < 80 ? 1 : 0;
        }
    }
    EXPECT_GT(red, 0) << "no dot on the dip";
}

TEST_F(ChartTest, ANarrowDipSurvivesAndASettledSizeIsDrawnOnce) {
    // A 3-frame dip in 200,000 frames: drawn as one min/max stroke per pixel
    // column, it is still there, not averaged away or skipped. It is off its
    // column's first frame, which merely picking a frame per column would
    // keep, and off the axis's bottom, where the frame's own line is: the
    // first frame scores 0.
    constexpr std::size_t count = 200'000;
    constexpr std::size_t dip = 123'457;
    std::vector<double> times(count);
    std::vector<float> values(count, 95.0F);
    for (std::size_t i = 0; i < count; ++i) {
        times[i] = static_cast<double>(i) / 30.0;
    }
    values[0] = 0.0F;
    values[dip] = values[dip + 1] = values[dip + 2] = 10.0F;
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of(std::move(times), std::move(values)));
    const QImage image = chart.render().toImage();
    const QRect rect = chart.plot_rect();
    ASSERT_EQ(chart.y_range(), std::pair(0.0, 100.0));
    // The dip's pixel column, and its row, between the 95s and the bottom.
    const int dip_x = rect.left() + static_cast<int>(dip * rect.width() / count);
    const int dip_row = rect.bottom() - static_cast<int>(0.10 * rect.height());
    bool inked = false;
    for (int x = dip_x - 1; x <= dip_x + 1; ++x) {
        for (int y = dip_row - 1; y <= dip_row + 1; ++y) {
            inked = inked || image.pixelColor(x, y).value() < 200;
        }
    }
    EXPECT_TRUE(inked);

    // Resized again and again (the window dragged by an edge), it is drawn
    // once, at the size it settles on; meanwhile it is shown stretched.
    chart.show();
    chart.grab();
    ASSERT_EQ(drawn_width(chart), 800);
    for (int width = 810; width < 850; width += 10) {
        chart.resize(width, 400);
        chart.grab();
        EXPECT_EQ(drawn_width(chart), 800) << "drawn again at " << width;
    }
    settle(chart);
    chart.grab();
    EXPECT_EQ(drawn_width(chart), 840);
    // Resized hidden (the window, on another tab): drawn afresh when shown,
    // not stretched from the old size.
    chart.hide();
    chart.resize(900, 400);
    chart.show();
    chart.grab();
    EXPECT_EQ(drawn_width(chart), 900);
}

// Drags the mouse across a widget from `from` to `to`, holding `modifiers`.
void drag(QWidget& widget, QPointF from, QPointF to, Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
    QMouseEvent press(QEvent::MouseButtonPress, from, from, Qt::LeftButton, Qt::LeftButton, modifiers);
    QMouseEvent move(QEvent::MouseMove, to, to, Qt::NoButton, Qt::LeftButton, modifiers);
    QMouseEvent release(QEvent::MouseButtonRelease, to, to, Qt::LeftButton, Qt::NoButton, modifiers);
    QCoreApplication::sendEvent(&widget, &press);
    QCoreApplication::sendEvent(&widget, &move);
    QCoreApplication::sendEvent(&widget, &release);
}

// Drags the chart `dx` pixels to the left, as the mouse does.
void drag_left(ChartWidget& chart, int dx) {
    const QPointF from = chart.plot_rect().center();
    drag(chart, from, from - QPointF(dx, 0));
}

// The screen's pixel columns inside the plot, away from its edges (where
// lines come into view and leave it).
std::pair<int, int> inner_columns(const QRect& plot, double ratio) {
    constexpr int edge = 3;
    return {static_cast<int>(std::ceil(plot.left() * ratio)) + edge,
            static_cast<int>(std::floor((plot.right() + 1) * ratio)) - edge};
}

// Whether, within `columns`, `after` is `before` moved `shift` pixels to the
// left.
bool moved_left(const QImage& before, const QImage& after, std::pair<int, int> columns, int shift) {
    const int old_start = columns.first + std::max(0, shift);
    const int new_start = columns.first + std::max(0, -shift);
    const int width = columns.second - columns.first - std::abs(shift);
    for (int y = 0; y < before.height(); ++y) {
        const auto* old_row = reinterpret_cast<const QRgb*>(before.constScanLine(y));
        const auto* new_row = reinterpret_cast<const QRgb*>(after.constScanLine(y));
        if (std::memcmp(old_row + old_start, new_row + new_start, sizeof(QRgb) * width) != 0) {
            return false;
        }
    }
    return true;
}

// The middle of the inked pixels within two rows of `row`, or -1.
double ink_middle(const QImage& image, int row) {
    int first = -1;
    int last = -1;
    for (int y = std::max(0, row - 2); y <= std::min(image.height() - 1, row + 2); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            if (image.pixel(x, y) != qRgb(255, 255, 255)) {
                first = first < 0 ? x : std::min(first, x);
                last = std::max(last, x);
            }
        }
    }
    return first < 0 ? -1.0 : (first + last + 1) / 2.0;
}

TEST_F(ChartTest, DraggingMovesTheLinesWithoutChangingThem) {
    // Dragged left and right, the lines move as they are: the frames a
    // pixel column sums up, and where a point falls within a pixel, do not
    // depend on where the view starts. Zoomed to many frames a column, to
    // about as many frames as a line is drawn point by point, and to few;
    // on a screen at 100%, 125% and 175% (where a pixel of the mouse is 1.75
    // of the screen's). A line with a gap; one low frame, at the axis's
    // bottom, and one at VMAF's 100, drawn on the row above the plot, each
    // within a pixel or two of where its time is.
    constexpr int count = 20'000;
    constexpr int low_frame = 3000;   // 125 s: in every view below
    constexpr int high_frame = 3050;  // 127 s
    std::vector<double> times(count);
    std::vector<float> values(count);
    unsigned noise = 12345;
    for (int i = 0; i < count; ++i) {
        times[i] = i / 24.0;
        noise = noise * 1103515245U + 12345U;
        values[i] = static_cast<float>(70.0 + 20.0 * std::sin(i * 0.05) + (noise >> 16) % 17 - 8.0);
    }
    values[low_frame] = 20.0F;  // the others are 42 to 98
    values[high_frame] = 100.0F;
    for (int i = 3100; i < 3105; ++i) {
        values[i] = std::numeric_limits<float>::quiet_NaN();
    }
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of(std::move(times), std::move(values)));
    const QRect plot = chart.plot_rect();
    ASSERT_EQ(chart.y_range(), std::pair(20.0, 100.0));
    for (const double frames_in_view : {3000.0, 2.0 * plot.width() - 1, 300.0}) {
        for (const double ratio : {1.0, 1.25, 1.75}) {
            const std::pair<int, int> columns = inner_columns(plot, ratio);
            const std::string where = std::to_string(frames_in_view) + " frames in view at " + std::to_string(ratio);
            const auto expect_frame_at = [&](const QImage& image, int frame, double row) {
                const auto [x0, x1] = chart.x_range();
                const double x = (plot.left() + (frame / 24.0 - x0) / (x1 - x0) * plot.width()) * ratio;
                EXPECT_NEAR(ink_middle(image, static_cast<int>(row * ratio)), x, 2.0) << where << ", frame " << frame;
            };
            zoom_to(chart, 120.123457, frames_in_view / 24.0);
            QImage before = lines(chart, ratio);
            for (const int dx : {1, 3, 10, -7}) {
                drag_left(chart, dx);
                const QImage after = lines(chart, ratio);
                // The drawing moves by the whole screen pixels the drag's
                // 1.75-pixel steps add up to: down or up.
                const auto shift_down = static_cast<int>(std::floor(dx * ratio));
                const auto shift_up = static_cast<int>(std::ceil(dx * ratio));
                EXPECT_TRUE(moved_left(before, after, columns, shift_down) ||
                            moved_left(before, after, columns, shift_up))
                    << where << ", dragged " << dx;
                expect_frame_at(after, low_frame, plot.bottom());
                expect_frame_at(after, high_frame, plot.top());
                before = after;
            }
        }
    }
}

// A band (Metric Graphs' difference of two lines) takes the bottom of the
// plotting area, under the lines, with a value axis of its own: from 0 or its
// lowest value to 0 or its highest, so that its zero line is always in it.
TEST_F(ChartTest, AZoomedViewMovesToATimeOutOfView) {
    // Go to frame (issue #16): a time out of a zoomed view is brought to its
    // middle, at the same zoom, no further than the data's ends; one in view,
    // or with all of the data shown, moves nothing.
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0.0, 50.0, 100.0}, {90.0F, 80.0F, 95.0F}));
    zoom_to(chart, 10.0, 10.0);
    chart.bring_into_view(80.0);
    EXPECT_EQ(chart.x_range(), std::pair(75.0, 85.0));
    chart.bring_into_view(85.0);  // on its edge: in view
    EXPECT_EQ(chart.x_range(), std::pair(75.0, 85.0));
    chart.bring_into_view(99.0);
    EXPECT_EQ(chart.x_range(), std::pair(90.0, 100.0));
    chart.bring_into_view(1.0);
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 10.0));
    chart.reset_view();
    chart.bring_into_view(60.0);
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 100.0));
}

// The wheel zooms in no further than 0.05 s, where the time axis still has
// labels; a run shorter than that does not zoom at all.
TEST_F(ChartTest, TheWheelZoomsInNoFurtherThanTheTimeAxisLabels) {
    const auto wheel_in = [](ChartWidget& chart, int notches) {
        for (int i = 0; i < notches; ++i) {
            QWheelEvent event(QPointF(400, 200), QPointF(400, 200), QPoint(), QPoint(0, 120), Qt::NoButton,
                              Qt::NoModifier, Qt::NoScrollPhase, false);
            QCoreApplication::sendEvent(&chart, &event);
        }
    };
    std::vector<double> times(600);
    for (std::size_t i = 0; i < times.size(); ++i) {
        times[i] = static_cast<double>(i) / 60.0;
    }
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of(times, std::vector<float>(times.size(), 90.0F)));
    wheel_in(chart, 60);
    const auto [x0, x1] = chart.x_range();
    EXPECT_NEAR(x1 - x0, 0.05, 1e-9);
    EXPECT_GE(chart.time_ticks().size(), 5U);

    ChartWidget short_run(QStringLiteral("VMAF"), 100.0);
    short_run.resize(800, 400);
    short_run.set_series(0, line_of({0.0, 0.02, 0.04}, {90.0F, 80.0F, 95.0F}));
    wheel_in(short_run, 5);
    EXPECT_EQ(short_run.x_range(), short_run.data_x_range());
}

// The crosshair (the pointer's, or Go to frame's) stays on its time when the
// chart is resized or zoomed afterwards, and is not drawn out of view.
TEST_F(ChartTest, TheCrosshairStaysOnItsTime) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(640, 400);
    chart.set_series(0, line_of({0.0, 50.0, 100.0}, {90.0F, 80.0F, 95.0F}));
    chart.set_cursor_time(40.0);
    const std::optional<int> narrow = cursor(chart);
    ASSERT_TRUE(narrow);
    chart.resize(1280, 400);
    EXPECT_EQ(cursor(chart), chart.pixel_for_time(40.0));
    EXPECT_GT(*cursor(chart), *narrow);
    zoom_to(chart, 60.0, 10.0);
    EXPECT_FALSE(cursor(chart));
    chart.set_cursor_time(std::nullopt);
    chart.reset_view();
    EXPECT_FALSE(cursor(chart));
}

TEST_F(ChartTest, DrawsABandUnderTheLinesOnItsOwnScale) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0.0, 1.0, 2.0}, {90.0F, 80.0F, 95.0F}));
    const QRect plot = chart.plot_rect();
    const std::pair<double, double> lines_range = chart.y_range();
    const auto band_of = [](std::vector<float> values) {
        return ChartBand{line_of({0.0, 1.0, 2.0}, std::move(values)), QStringLiteral("a − b"), 0.01};
    };
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();

    // Across 0, a frame missing in one line (NaN): the ticks label "0", not
    // the 5.55e-17 the steps add up to.
    chart.set_band(band_of({-0.0015F, 0.001F, nan}));
    ASSERT_TRUE(chart.band_rect());
    const QRect band = *chart.band_rect();
    const QRect lines = chart.lines_rect();
    EXPECT_EQ(band.bottom(), plot.bottom());
    EXPECT_EQ(lines.top(), plot.top());
    EXPECT_LT(lines.bottom(), band.top());
    EXPECT_NEAR(band.height(), plot.height() * 0.3, 1.0);
    const auto [lo, hi] = chart.band_range();
    EXPECT_LT(lo, -0.0015);
    EXPECT_GT(hi, 0.001);
    QStringList band_labels;
    // (A range's top tick is drawn on the row above its rectangle.)
    for (const auto& [row, label] : chart.band_ticks()) {
        EXPECT_GE(row, band.top() - 1);
        EXPECT_LE(row, band.bottom());
        band_labels.append(label);
    }
    EXPECT_TRUE(band_labels.contains(QStringLiteral("0"))) << band_labels.join(' ').toStdString();
    for (const auto& [row, label] : chart.value_ticks()) {
        EXPECT_GE(row, lines.top() - 1);
        EXPECT_LE(row, lines.bottom());
    }
    EXPECT_EQ(chart.y_range(), lines_range);  // the lines' axis is their own
    // The pointer over the band: every point is at or below it.
    EXPECT_EQ(chart.value_at(band.center().y()), std::numeric_limits<double>::infinity());

    // Of one sign: from 0 to its highest, with 5 % room each side.
    chart.set_band(band_of({0.5F, 1.0F, 0.75F}));
    EXPECT_DOUBLE_EQ(chart.band_range().first, -0.05);
    EXPECT_DOUBLE_EQ(chart.band_range().second, 1.05);
    // All 0: a unit of the scores' precision either side.
    chart.set_band(band_of({0.0F, 0.0F, 0.0F}));
    EXPECT_EQ(chart.band_range(), std::pair(-0.01, 0.01));
    // No frame in common: no band, and the lines take the plotting area again.
    chart.set_band(band_of({nan, nan, nan}));
    EXPECT_FALSE(chart.has_band());
    EXPECT_EQ(chart.lines_rect(), plot);

    // Too short a chart for the band's ticks: the lines keep all of it.
    chart.set_band(band_of({0.5F, 1.0F, 0.75F}));
    chart.resize(800, 140);
    EXPECT_FALSE(chart.band_rect());
    EXPECT_EQ(chart.lines_rect(), chart.plot_rect());
    chart.clear();
    EXPECT_FALSE(chart.has_band());
}

TEST_F(ChartTest, ShadesAHighlightedTimeRangeUnderTheLines) {
    // Metric Graphs' frame range (issue #17): the columns from its start to
    // its end are shaded across the plot, the others left as they were.
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0.0, 1.0, 2.0, 3.0, 4.0}, {90.0F, 80.0F, 95.0F, 85.0F, 90.0F}));
    const QImage plain = chart.render().toImage();
    chart.set_highlight(std::pair(1.0, 2.5));
    const QImage shaded = chart.render().toImage();
    ASSERT_EQ(plain.size(), shaded.size());
    const int left = chart.pixel_for_time(1.0);
    const int right = chart.pixel_for_time(2.5);
    for (int x = 0; x < plain.width(); ++x) {
        int changed = 0;
        for (int y = 0; y < plain.height(); ++y) {
            changed += plain.pixel(x, y) != shaded.pixel(x, y) ? 1 : 0;
        }
        if (x >= left && x <= right) {
            // All of the plot's height but for where a line or the frame is.
            EXPECT_GT(changed, chart.plot_rect().height() / 2) << "column " << x;
        } else {
            EXPECT_EQ(changed, 0) << "column " << x;
        }
    }
}

// A range of one frame of a two-hour run was a column a pixel wide, hidden
// by the lines: set by two clicks of the range boxes' arrows, it went unseen,
// and the table's statistics, of that frame alone, were taken for the whole
// video's. It is shaded shade_least_width columns wide, at its frame.
TEST_F(ChartTest, ARangeOfOneFrameIsShadedWideEnoughToSee) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0.0, 3600.0, 7800.0}, {90.0F, 80.0F, 95.0F}));
    const QImage plain = chart.render().toImage();
    const double frame = 1.0 / 24;
    for (const double start : {0.0, 3600.0}) {
        chart.set_highlight(std::pair(start, start + frame));
        const QImage shaded = chart.render().toImage();
        std::vector<int> columns;
        for (int x = 0; x < plain.width(); ++x) {
            int changed = 0;
            for (int y = 0; y < plain.height(); ++y) {
                changed += plain.pixel(x, y) != shaded.pixel(x, y) ? 1 : 0;
            }
            if (changed > chart.plot_rect().height() / 2) {
                columns.push_back(x);
            }
        }
        // Next to each other, at the frame (inside the plot's frame line at
        // the run's first frame).
        ASSERT_EQ(std::ssize(columns), ChartWidget::shade_least_width) << "from " << start;
        EXPECT_EQ(columns.back() - columns.front(), ChartWidget::shade_least_width - 1) << "from " << start;
        EXPECT_GE(chart.pixel_for_time(start), columns.front() - 1) << "from " << start;
        EXPECT_LE(chart.pixel_for_time(start), columns.back()) << "from " << start;
    }
}

TEST_F(ChartTest, AShiftDragSelectsATimeRangeWhereItIsOnAndPansWhereNot) {
    // Metric Graphs' pages select frames with Shift+drag; a plain drag
    // pans there still, and other charts (the Bitrate tab's) pan either way.
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0.0, 50.0, 100.0}, {90.0F, 80.0F, 95.0F}));
    std::vector<std::tuple<double, double, bool>> dragged;
    QObject::connect(&chart, &ChartWidget::range_dragged,
                     [&dragged](double start, double now, bool finished) { dragged.emplace_back(start, now, finished); });
    const QRect plot = chart.plot_rect();
    const QPointF from(chart.pixel_for_time(20.0), plot.center().y());
    const QPointF to(chart.pixel_for_time(60.0), plot.center().y());

    // Off: Shift+drag pans.
    zoom_to(chart, 10.0, 50.0);
    drag(chart, from, to, Qt::ShiftModifier);
    EXPECT_TRUE(dragged.empty());
    EXPECT_LT(chart.x_range().first, 10.0);

    // On: the times under the press and the pointer, the view as it was;
    // past the plot's edge, held to the data's end.
    chart.set_range_selection(true);
    chart.reset_view();
    const QPointF start(chart.pixel_for_time(20.0), plot.center().y());
    const QPointF end(chart.pixel_for_time(60.0), plot.center().y());
    drag(chart, start, end, Qt::ShiftModifier);
    ASSERT_EQ(dragged.size(), 3u);  // press, move, release
    EXPECT_NEAR(std::get<0>(dragged[0]), 20.0, chart.seconds_per_pixel());
    EXPECT_EQ(std::get<1>(dragged[0]), std::get<0>(dragged[0]));
    EXPECT_NEAR(std::get<1>(dragged[1]), 60.0, chart.seconds_per_pixel());
    EXPECT_FALSE(std::get<2>(dragged[1]));
    EXPECT_TRUE(std::get<2>(dragged[2]));
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 100.0));
    dragged.clear();
    drag(chart, start, QPointF(plot.right() + 50, plot.center().y()), Qt::ShiftModifier);
    ASSERT_FALSE(dragged.empty());
    EXPECT_EQ(std::get<1>(dragged.back()), 100.0);

    // A plain drag still pans.
    dragged.clear();
    zoom_to(chart, 10.0, 50.0);
    drag(chart, from, to);
    EXPECT_TRUE(dragged.empty());
    EXPECT_LT(chart.x_range().first, 10.0);

    // A Shift+drag whose release went elsewhere ends at the first move seen
    // with the button up; the moves after it change nothing.
    chart.reset_view();
    dragged.clear();
    QMouseEvent press(QEvent::MouseButtonPress, start, start, Qt::LeftButton, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(&chart, &press);
    for (const QPointF at : {end, from}) {
        QMouseEvent move(QEvent::MouseMove, at, at, Qt::NoButton, Qt::NoButton, Qt::NoModifier);
        QCoreApplication::sendEvent(&chart, &move);
    }
    ASSERT_EQ(dragged.size(), 2u);  // press, the drag's end
    EXPECT_NEAR(std::get<1>(dragged[1]), 60.0, chart.seconds_per_pixel());
    EXPECT_TRUE(std::get<2>(dragged[1]));
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 100.0));
}

// Settings' Exported graphs: the light colours unless "dark" or "window" is
// asked for; a chosen background and text take the place of the palette's,
// with the axes between the two and the grid the text, faint.
TEST(ExportChartColours, ThePaletteAskedForWithTheColoursChosen) {
    const auto same = [](const theme::ChartColours& a, const theme::ChartColours& b) {
        return a.background == b.background && a.text == b.text && a.axis == b.axis && a.grid == b.grid &&
               a.highlight == b.highlight && a.difference == b.difference;
    };
    EXPECT_TRUE(same(theme::export_chart_colours("light", "", ""), theme::chart_colours(false)));
    EXPECT_TRUE(same(theme::export_chart_colours("", "", ""), theme::chart_colours(false)));
    EXPECT_TRUE(same(theme::export_chart_colours("not a palette", "", ""), theme::chart_colours(false)));
    EXPECT_TRUE(same(theme::export_chart_colours("dark", "", ""), theme::chart_colours(true)));
    EXPECT_TRUE(same(theme::export_chart_colours("window", "", ""), theme::chart_colours()));

    const theme::ChartColours chosen = theme::export_chart_colours("dark", "#102030", "#f0e0d0");
    EXPECT_EQ(chosen.background, QColor(0x10, 0x20, 0x30));
    EXPECT_EQ(chosen.text, QColor(0xf0, 0xe0, 0xd0));
    EXPECT_GT(chosen.axis.red(), 0x10);  // part way from the background to the text
    EXPECT_LT(chosen.axis.red(), 0xf0);
    EXPECT_EQ(chosen.grid.rgb(), chosen.text.rgb());
    EXPECT_EQ(chosen.grid.alpha(), 40);
    EXPECT_EQ(chosen.highlight, theme::chart_colours(true).highlight);  // the palette's own
    // A colour that is not one is not chosen.
    EXPECT_TRUE(same(theme::export_chart_colours("dark", "not a colour", ""), theme::chart_colours(true)));
}

// The keys' menu opens in the plot, at a frame there is: after the mouse
// panned the cursor out of view, after a shorter video came in, after its
// line was hidden; and with no cursor after the graph was emptied.
TEST_F(ChartTest, TheKeysMenuOpensInViewAtAFrameThereIs) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    std::vector<double> times;
    for (int frame = 0; frame < 100; ++frame) {
        times.push_back(frame / 25.0);
    }
    const std::vector<double> shorter(times.begin(), times.begin() + 50);
    chart.set_series(0, line_of(times, std::vector<float>(times.size(), 90.0F)));
    std::optional<QPoint> menu;
    QObject::connect(&chart, &QWidget::customContextMenuRequested, [&](const QPoint& at) { menu = at; });
    double read = -1;  // the frame's time the readout is given
    QObject::connect(&chart, &ChartWidget::hovered, [&read](double t, double) { read = t; });
    const auto press = [&chart](int key) {
        QKeyEvent event(QEvent::KeyPress, key, Qt::NoModifier);
        QCoreApplication::sendEvent(&chart, &event);
    };
    const auto open_menu = [&] {
        menu.reset();
        QContextMenuEvent event(QContextMenuEvent::Keyboard, chart.rect().center(),
                                chart.mapToGlobal(chart.rect().center()));
        QCoreApplication::sendEvent(&chart, &event);
        return menu.has_value() && chart.plot_rect().contains(*menu);
    };
    // The menu at a frame's pixel, inside the plot (the last frame's is one
    // past its right edge).
    const auto pixel_of = [&chart](double t) {
        return std::clamp(chart.pixel_for_time(t), chart.plot_rect().left(), chart.plot_rect().right());
    };
    press(Qt::Key_End);
    press(Qt::Key_Plus);
    chart.bring_into_view(times[5]);  // as a pan with the mouse
    ASSERT_TRUE(open_menu());
    EXPECT_EQ(menu->x(), pixel_of(times[99]));
    EXPECT_EQ(read, times[99]);
    // A shorter video: its last frame.
    chart.set_series(0, line_of(shorter, std::vector<float>(shorter.size(), 90.0F)));
    ASSERT_TRUE(open_menu());
    EXPECT_EQ(menu->x(), pixel_of(shorter.back()));
    EXPECT_EQ(read, shorter.back());
    // The longer line hidden, the shorter one left.
    chart.set_series(0, line_of(times, std::vector<float>(times.size(), 90.0F)));
    chart.set_series(1, line_of(shorter, std::vector<float>(shorter.size(), 80.0F)));
    press(Qt::Key_End);
    chart.set_series_visible(0, false);
    ASSERT_TRUE(open_menu());
    EXPECT_EQ(menu->x(), pixel_of(shorter.back()));
    EXPECT_EQ(read, shorter.back());
    // Emptied, then new lines: no cursor kept, so the view's middle (between
    // frames 49 and 50: the later).
    chart.clear();
    chart.set_series(0, line_of(times, std::vector<float>(times.size(), 90.0F)));
    ASSERT_TRUE(open_menu());
    EXPECT_EQ(menu->x(), pixel_of(times[50]));
    EXPECT_EQ(read, times[50]);
}

// The lines changed under the keys' cursor (a shorter video's): the readout
// names the frame the cursor snapped to, not until the next key the one it
// was at, and goes with the cursor. Not read out again while it isn't shown.
TEST_F(ChartTest, TheReadoutFollowsTheKeysCursorWhenTheLinesChange) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    std::vector<double> times;
    for (int frame = 0; frame < 100; ++frame) {
        times.push_back(frame / 25.0);
    }
    const std::vector<double> shorter(times.begin(), times.begin() + 50);
    chart.set_series(0, line_of(times, std::vector<float>(times.size(), 90.0F)));
    std::optional<double> read;
    int lefts = 0;
    QObject::connect(&chart, &ChartWidget::hovered, [&read](double t, double) { read = t; });
    QObject::connect(&chart, &ChartWidget::left, [&lefts] { ++lefts; });
    QKeyEvent end(QEvent::KeyPress, Qt::Key_End, Qt::NoModifier);
    QCoreApplication::sendEvent(&chart, &end);
    ASSERT_EQ(read, times.back());
    chart.set_series(0, line_of(shorter, std::vector<float>(shorter.size(), 90.0F)));
    QCoreApplication::processEvents();
    EXPECT_EQ(read, shorter.back());
    chart.clear();
    QCoreApplication::processEvents();
    EXPECT_EQ(lefts, 1);
    // The readout hidden (the pointer left): a change shows none.
    chart.set_series(0, line_of(times, std::vector<float>(times.size(), 90.0F)));
    QCoreApplication::sendEvent(&chart, &end);
    QEvent leave(QEvent::Leave);
    QCoreApplication::sendEvent(&chart, &leave);
    read.reset();
    chart.set_series(0, line_of(shorter, std::vector<float>(shorter.size(), 90.0F)));
    QCoreApplication::processEvents();
    EXPECT_FALSE(read.has_value());
}

// The keys (with the focus): Left and Right step the cursor through the
// first line's points, read out as the pointer would be at a height every
// point is at or below (the frame itself, not a dip near it); Shift steps
// ten; Home and End go to the ends; + zooms around the cursor and 0 shows
// all of it again; the menu key opens the right-click menu at the cursor;
// Esc takes the cursor away (#260's keyboard path to Show frame).
TEST_F(ChartTest, TheKeysStepZoomAndOpenTheMenuAtTheCursor) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    std::vector<double> times;
    std::vector<float> values;
    for (int frame = 0; frame < 100; ++frame) {
        times.push_back(frame / 25.0);
        values.push_back(frame == 50 ? 40.0F : 90.0F);
    }
    chart.set_series(0, line_of(times, values));
    std::vector<double> read;
    double height = 0;
    QObject::connect(&chart, &ChartWidget::hovered, [&](double t, double y) {
        read.push_back(t);
        height = y;
    });
    std::optional<QPoint> menu;
    QObject::connect(&chart, &QWidget::customContextMenuRequested, [&](const QPoint& at) { menu = at; });
    bool left = false;
    QObject::connect(&chart, &ChartWidget::left, [&] { left = true; });
    const auto press = [&chart](int key, Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
        QKeyEvent event(QEvent::KeyPress, key, modifiers);
        QCoreApplication::sendEvent(&chart, &event);
    };
    EXPECT_NE(chart.focusPolicy() & Qt::TabFocus, 0);
    press(Qt::Key_Home);
    press(Qt::Key_Right);
    press(Qt::Key_Right, Qt::ShiftModifier);
    press(Qt::Key_End);
    press(Qt::Key_Left);
    EXPECT_EQ(read, (std::vector<double>{times[0], times[1], times[11], times[99], times[98]}));
    EXPECT_EQ(height, std::numeric_limits<double>::infinity());
    press(Qt::Key_Plus);
    const auto [lo, hi] = chart.x_range();
    EXPECT_LT(hi - lo, times.back() - times.front());
    EXPECT_LE(lo, times[98]);
    EXPECT_GE(hi, times[98]);
    press(Qt::Key_0);
    EXPECT_EQ(chart.x_range(), std::pair(times.front(), times.back()));
    // The menu key and Shift+F10, as Windows sends them: a context menu
    // event at the chart's middle.
    QContextMenuEvent keyboard_menu(QContextMenuEvent::Keyboard, chart.rect().center(), chart.mapToGlobal(chart.rect().center()));
    QCoreApplication::sendEvent(&chart, &keyboard_menu);
    ASSERT_TRUE(menu.has_value());
    EXPECT_EQ(menu->x(), chart.pixel_for_time(times[98]));
    EXPECT_TRUE(chart.plot_rect().contains(*menu));
    press(Qt::Key_Escape);
    EXPECT_TRUE(left);
    // A key changed in Settings > Shortcuts (key_bindings.h): the new one
    // steps, the old one no longer; + typed with Shift zooms too.
    use_bindings({{"graph_next_frame", {QKeySequence(Qt::Key_L)}}}, {});
    read.clear();
    press(Qt::Key_Home);
    press(Qt::Key_Right);
    press(Qt::Key_L);
    EXPECT_EQ(read, (std::vector<double>{times[0], times[1]}));
    use_bindings({}, {});
    press(Qt::Key_Plus, Qt::ShiftModifier);
    EXPECT_LT(chart.x_range().second - chart.x_range().first, times.back() - times.front());
}

// A dashed line is drawn dashed both frame by frame and in min/max columns:
// Qt starts a pen's dashes again at each of drawLines' segments, which are a
// frame or a column long, and drew it solid. And the width set for every
// chart is the lines' (Settings > Appearance > Graphs' Line width).
TEST_F(ChartTest, ADashedLineHasGapsHowEverItIsDrawn) {
    for (const std::size_t count : {std::size_t{601}, std::size_t{60001}}) {  // point by point; columns
        SCOPED_TRACE(count);
        std::vector<double> times(count);
        for (std::size_t i = 0; i < count; ++i) {
            times[i] = static_cast<double>(i) * 100.0 / static_cast<double>(count - 1);
        }
        ChartWidget chart(QStringLiteral("VMAF"), 100.0);
        chart.resize(800, 400);
        ChartSeries series = line_of(std::move(times), std::vector<float>(count, 50.0F));
        series.color = QColor(255, 0, 0);
        // The red pixels along the line's row, and how many runs they make.
        const auto runs = [&chart] {
            const QImage image = lines(chart, 1.0);
            const QRect rect = chart.plot_rect();
            // The line's row: the first with a red pixel anywhere across (a
            // dotted line has gaps at any one column).
            int row = -1;
            for (int y = rect.top(); y <= rect.bottom() && row < 0; ++y) {
                for (int x = rect.left(); x <= rect.right() && row < 0; ++x) {
                    if (image.pixelColor(x, y).red() > 150 && image.pixelColor(x, y).green() < 120) {
                        row = y + 1;  // within the line's rows, as wide as it is
                    }
                }
            }
            int count_runs = 0;
            bool in_run = false;
            for (int x = rect.left() + 2; x < rect.right() - 2; ++x) {
                // Any of the line's rows: a gap is a column with none of them red.
                bool red = false;
                for (int dy = -1; dy <= 1 && row >= 0; ++dy) {
                    const QColor colour = image.pixelColor(x, row + dy);
                    red = red || (colour.red() > 150 && colour.green() < 120);
                }
                count_runs += red && !in_run ? 1 : 0;
                in_run = red;
            }
            return count_runs;
        };
        chart.set_series(0, series);
        EXPECT_EQ(runs(), 1);  // solid
        chart.set_series_look(0, {.color = QColor(255, 0, 0), .dash = LineDash::dashed});
        EXPECT_GT(runs(), 40);  // a dash about every 10 pixels across 760
        chart.set_series_look(0, {.color = QColor(255, 0, 0), .dash = LineDash::dotted});
        EXPECT_GT(runs(), 80);  // about every 7 pixels
    }

    // Thick: the line covers more rows than thin.
    std::vector<double> times{0.0, 1.0, 2.0};
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(400, 300);
    ChartSeries series = line_of(std::move(times), std::vector<float>(3, 50.0F));
    series.color = QColor(255, 0, 0);
    chart.set_series(0, series);
    const auto rows_red = [&chart] {
        const QImage image = lines(chart, 1.0);
        const int x = chart.plot_rect().center().x();
        int red = 0;
        for (int y = 0; y < image.height(); ++y) {
            red += image.pixelColor(x, y).red() > 150 && image.pixelColor(x, y).green() < 160 ? 1 : 0;
        }
        return red;
    };
    const int thin = rows_red();
    set_chart_line_width(line_width_named("thick"));
    const int thick = rows_red();
    set_chart_line_width(line_width_named("thin"));  // as every other test draws
    EXPECT_GT(thick, thin);
    EXPECT_EQ(line_width_named("thin"), 1.0);
    EXPECT_EQ(line_width_named("nonsense"), 1.0);
}

}  // namespace
}  // namespace vml::app
