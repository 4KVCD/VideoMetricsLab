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

#include <algorithm>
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

class ChartTest : public ::testing::Test {
protected:
    static int drawn_width(const ChartWidget& chart) { return chart.cache_ ? chart.cache_->width() : 0; }
    static void settle(ChartWidget& chart) { chart.resize_settle_->stop(); }
    static void zoom_to(ChartWidget& chart, double start, double span) { chart.view_ = ChartWidget::View{start, span}; }
    static std::optional<int> cursor(const ChartWidget& chart) { return chart.cursor_pixel(); }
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

ChartSeries line_of(std::vector<double> times, std::vector<float> values) {
    auto arrays = std::make_shared<std::pair<std::vector<double>, std::vector<float>>>(std::move(times),
                                                                                       std::move(values));
    return {arrays->first, arrays->second, arrays, QColor("#4C72B0"), true};
}

std::vector<double> frame_times(std::size_t count, double fps) {
    std::vector<double> times(count);
    for (std::size_t i = 0; i < count; ++i) times[i] = static_cast<double>(i) / fps;
    return times;
}

std::vector<double> times_from(const nlohmann::json& data) {
    if (data.is_object()) {
        return frame_times(data.at("count").get<std::size_t>(), data.at("per_second").get<double>());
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

TEST_F(ChartTest, AxisEndpointsAndTickSpacing) {
    ChartWidget chart("VMAF", 100.0);
    std::vector<float> values(1001, 100);
    values.front() = 95;
    chart.set_series(0, line_of(frame_times(values.size(), 10), values));
    chart.resize(600, 110);
    const auto ticks = chart.value_ticks();
    ASSERT_GE(ticks.size(), 2U);
    for (std::size_t i = 1; i < ticks.size(); ++i) {
        EXPECT_GE(std::abs(ticks[i].first - ticks[i - 1].first), chart.fontMetrics().height());
    }
    chart.resize(600, 500);
    ASSERT_EQ(chart.value_ticks().size(), 6U);
    const auto rect = chart.lines_rect();
    EXPECT_EQ(chart.value_ticks().back(), std::pair(rect.top(), QStringLiteral("100")));
    const auto image = chart.render().toImage();
    const int x = rect.left() + rect.width() * 3 / 4;
    EXPECT_EQ(image.pixelColor(x, rect.top()), QColor("#4C72B0"));
    EXPECT_NE(image.pixelColor(x, rect.top() - 1), QColor("#4C72B0"));

    chart.set_scale("CAMBI", std::nullopt, true);
    chart.set_series(0, line_of({0, 1, 2}, {5, 0, 0}));
    ASSERT_FALSE(chart.value_ticks().empty());
    EXPECT_EQ(chart.value_ticks().front(), std::pair(chart.lines_rect().top(), QStringLiteral("0")));
}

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

TEST_F(ChartTest, AShortDipAndItsMarkSurviveColumnReduction) {
    constexpr std::size_t count = 20'001, dip = 12'347;
    std::vector<float> values(count, 95);
    values.front() = 0;
    values[dip] = 10;
    values[dip + 2] = 60;  // A nearby marked frame must not hide the deeper dip.
    auto series = line_of(frame_times(count, 30), std::move(values));
    ChartWidget chart("VMAF", 100.0);
    chart.resize(800, 400);
    chart.set_series(0, series);
    const auto rect = chart.plot_rect();
    const int x = rect.left() + static_cast<int>(dip * rect.width() / count);
    const int y = rect.bottom() - rect.height() / 10;
    const auto has_colour = [&](const QImage& image, auto matches) {
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                if (matches(image.pixelColor(x + dx, y + dy))) return true;
            }
        }
        return false;
    };
    EXPECT_TRUE(has_colour(lines(chart, 1), [](QColor c) { return c.value() < 200; }));
    std::vector<std::uint8_t> marks(count);
    marks[dip] = marks[dip + 2] = 1;
    const std::vector<QColor> colours{QColor(), QColor(255, 0, 0)};
    series.marks = marks;
    series.mark_colors = colours;
    chart.set_series(0, series);
    EXPECT_TRUE(has_colour(chart.render().toImage(), [](QColor c) { return c.red() > 200 && c.green() < 80; }));
}

TEST_F(ChartTest, ResizeReusesTheDrawingUntilSettled) {
    ChartWidget chart("VMAF", 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0, 1}, {90, 95}));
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
    chart.hide();
    chart.resize(900, 400);
    chart.show();
    chart.grab();
    EXPECT_EQ(drawn_width(chart), 900);
}

TEST_F(ChartTest, RangeHighlightsClipToThePlotAndStayVisibleAtBothEdges) {
    ChartWidget chart("VMAF", 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0, 3600, 7800}, {90, 80, 95}));
    const auto plot = chart.plot_rect();
    const QImage plain = chart.render().toImage();
    const auto check = [&](double start, double end, int first, int last) {
        SCOPED_TRACE(start);
        chart.set_highlight(std::pair(start, end));
        const QImage image = chart.render().toImage();
        ASSERT_EQ(image.size(), plain.size());
        for (int x = 0; x < image.width(); ++x) {
            int changed = 0;
            for (int y = 0; y < image.height(); ++y) changed += plain.pixel(x, y) != image.pixel(x, y);
            if (x >= first && x <= last) {
                ASSERT_GT(changed, plot.height() / 2) << x;
            } else {
                ASSERT_EQ(changed, 0) << x;
            }
        }
    };
    check(1800, 3600, chart.pixel_for_time(1800), chart.pixel_for_time(3600));
    constexpr int width = ChartWidget::shade_least_width;
    constexpr double frame = 1.0 / 24;
    const int middle = chart.pixel_for_time(3600);
    check(3600, 3600 + frame, middle - width / 2, middle - width / 2 + width - 1);
    check(0, frame, plot.left() + 1, plot.left() + width);
    // The last visible column precedes the timestamp at the end of the axis.
    check(chart.time_at(plot.right()), 7900, plot.right() - width, plot.right() - 1);
    check(8000, 8100, 0, -1);
    check(-200, -100, 0, -1);
}

TEST_F(ChartTest, OverlappingShadesTintOnce) {
    ChartWidget chart("VMAF", 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0, 100}, {95, 95}));
    const auto plain = chart.render().toImage();
    chart.set_shaded({{10, 20}, {50, 70}});
    const auto single = chart.render().toImage();
    ASSERT_NE(single, plain);
    chart.set_shaded({{50, 70}, {10, 20}, {55, 65}});
    EXPECT_EQ(chart.render().toImage(), single);
}

void drag(QWidget& widget, QPointF from, QPointF to, Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
    QMouseEvent press(QEvent::MouseButtonPress, from, from, Qt::LeftButton, Qt::LeftButton, modifiers);
    QMouseEvent move(QEvent::MouseMove, to, to, Qt::NoButton, Qt::LeftButton, modifiers);
    QMouseEvent release(QEvent::MouseButtonRelease, to, to, Qt::LeftButton, Qt::NoButton, modifiers);
    QCoreApplication::sendEvent(&widget, &press);
    QCoreApplication::sendEvent(&widget, &move);
    QCoreApplication::sendEvent(&widget, &release);
}

void drag_left(ChartWidget& chart, int dx) {
    const QPointF from = chart.plot_rect().center();
    drag(chart, from, from - QPointF(dx, 0));
}

std::pair<int, int> inner_columns(const QRect& plot, double ratio) {
    constexpr int edge = 3;
    return {static_cast<int>(std::ceil(plot.left() * ratio)) + edge,
            static_cast<int>(std::floor((plot.right() + 1) * ratio)) - edge};
}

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

TEST_F(ChartTest, PanningOnlyTranslatesTheLines) {
    std::vector<float> values(6000);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i % 89);
    values[3100] = std::numeric_limits<float>::quiet_NaN();
    ChartWidget chart("VMAF", 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of(frame_times(6000, 24), std::move(values)));
    const auto plot = chart.plot_rect();
    for (double count : {3000.0, 2.0 * plot.width() - 1, 300.0}) {
        for (double ratio : {1.0, 1.25, 1.75}) {
            SCOPED_TRACE(count);
            SCOPED_TRACE(ratio);
            zoom_to(chart, 120.123457, count / 24.0);
            auto before = lines(chart, ratio);
            const auto columns = inner_columns(plot, ratio);
            for (int dx : {3, -7}) {
                drag_left(chart, dx);
                auto after = lines(chart, ratio);
                EXPECT_TRUE(moved_left(before, after, columns, static_cast<int>(std::floor(dx * ratio))) ||
                            moved_left(before, after, columns, static_cast<int>(std::ceil(dx * ratio))));
                before = std::move(after);
            }
        }
    }
}

TEST_F(ChartTest, AZoomedViewMovesToATimeOutOfView) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0.0, 50.0, 100.0}, {90.0F, 80.0F, 95.0F}));
    chart.set_cursor_time(80);
    zoom_to(chart, 10, 10);
    EXPECT_FALSE(cursor(chart));
    chart.bring_into_view(80.0);
    EXPECT_EQ(chart.x_range(), std::pair(75.0, 85.0));
    chart.resize(1280, 400);
    EXPECT_EQ(cursor(chart), chart.pixel_for_time(80));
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

TEST_F(ChartTest, TheWheelZoomsInNoFurtherThanTheTimeAxisLabels) {
    const auto wheel_in = [](ChartWidget& chart, int notches) {
        for (int i = 0; i < notches; ++i) {
            QWheelEvent event(QPointF(400, 200), QPointF(400, 200), QPoint(), QPoint(0, 120), Qt::NoButton,
                              Qt::NoModifier, Qt::NoScrollPhase, false);
            QCoreApplication::sendEvent(&chart, &event);
        }
    };
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of(frame_times(600, 60), std::vector<float>(600, 90)));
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

    chart.set_band(band_of({-0.0015F, 0.001F, nan}));
    ASSERT_TRUE(chart.band_rect());
    const QRect band = *chart.band_rect();
    const QRect lines = chart.lines_rect();
    EXPECT_LT(lines.bottom(), band.top());
    const auto [lo, hi] = chart.band_range();
    EXPECT_LT(lo, -0.0015);
    EXPECT_GT(hi, 0.001);
    EXPECT_TRUE(std::ranges::any_of(chart.band_ticks(), [](const auto& tick) { return tick.second == "0"; }));
    EXPECT_EQ(chart.y_range(), lines_range);  // the lines' axis is their own
    EXPECT_EQ(chart.value_at(band.center().y()), std::numeric_limits<double>::infinity());

    chart.set_band(band_of({0.5F, 1.0F, 0.75F}));
    EXPECT_DOUBLE_EQ(chart.band_range().first, -0.05);
    EXPECT_DOUBLE_EQ(chart.band_range().second, 1.05);
    chart.set_band(band_of({0.0F, 0.0F, 0.0F}));
    EXPECT_EQ(chart.band_range(), std::pair(-0.01, 0.01));
    chart.set_band(band_of({nan, nan, nan}));
    EXPECT_FALSE(chart.has_band());
    EXPECT_EQ(chart.lines_rect(), plot);

    chart.set_band(band_of({0.5F, 1.0F, 0.75F}));
    chart.resize(800, 140);
    EXPECT_FALSE(chart.band_rect());
    EXPECT_EQ(chart.lines_rect(), chart.plot_rect());
}

TEST_F(ChartTest, AShiftDragSelectsATimeRangeWhereItIsOnAndPansWhereNot) {
    ChartWidget chart(QStringLiteral("VMAF"), 100.0);
    chart.resize(800, 400);
    chart.set_series(0, line_of({0.0, 50.0, 100.0}, {90.0F, 80.0F, 95.0F}));
    std::vector<std::tuple<double, double, bool>> dragged;
    QObject::connect(&chart, &ChartWidget::range_dragged,
                     [&dragged](double start, double now, bool finished) { dragged.emplace_back(start, now, finished); });
    const QRect plot = chart.plot_rect();
    const QPointF from(chart.pixel_for_time(20.0), plot.center().y());
    const QPointF to(chart.pixel_for_time(60.0), plot.center().y());

    zoom_to(chart, 10.0, 50.0);
    drag(chart, from, to, Qt::ShiftModifier);
    EXPECT_TRUE(dragged.empty());
    EXPECT_LT(chart.x_range().first, 10.0);

    chart.set_range_selection(true);
    chart.reset_view();
    drag(chart, from, to, Qt::ShiftModifier);
    ASSERT_EQ(dragged.size(), 3u);  // press, move, release
    EXPECT_NEAR(std::get<0>(dragged[0]), 20.0, chart.seconds_per_pixel());
    EXPECT_EQ(std::get<1>(dragged[0]), std::get<0>(dragged[0]));
    EXPECT_NEAR(std::get<1>(dragged[1]), 60.0, chart.seconds_per_pixel());
    EXPECT_FALSE(std::get<2>(dragged[1]));
    EXPECT_TRUE(std::get<2>(dragged[2]));
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 100.0));
    dragged.clear();
    drag(chart, from, QPointF(plot.right() + 50, plot.center().y()), Qt::ShiftModifier);
    ASSERT_FALSE(dragged.empty());
    EXPECT_EQ(std::get<1>(dragged.back()), 100.0);

    dragged.clear();
    zoom_to(chart, 10.0, 50.0);
    drag(chart, from, to);
    EXPECT_TRUE(dragged.empty());
    EXPECT_LT(chart.x_range().first, 10.0);

    chart.reset_view();
    dragged.clear();
    QMouseEvent press(QEvent::MouseButtonPress, from, from, Qt::LeftButton, Qt::LeftButton, Qt::ShiftModifier);
    QCoreApplication::sendEvent(&chart, &press);
    for (const QPointF at : {to, from}) {
        QMouseEvent move(QEvent::MouseMove, at, at, Qt::NoButton, Qt::NoButton, Qt::NoModifier);
        QCoreApplication::sendEvent(&chart, &move);
    }
    ASSERT_EQ(dragged.size(), 2u);  // press, the drag's end
    EXPECT_NEAR(std::get<1>(dragged[1]), 60.0, chart.seconds_per_pixel());
    EXPECT_TRUE(std::get<2>(dragged[1]));
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 100.0));
}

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
    EXPECT_TRUE(same(theme::export_chart_colours("dark", "not a colour", ""), theme::chart_colours(true)));
}

class ChartKeys : public ChartTest {
protected:
    std::vector<double> read;
    double height = 0;
    int lefts = 0;
    std::optional<QPoint> menu;
    ChartWidget chart{"VMAF", 100.0};
    void set_line(int id, std::size_t count) {
        chart.set_series(id, line_of(frame_times(count, 25), std::vector<float>(count, 90)));
    }
    void SetUp() override {
        chart.resize(800, 400);
        set_line(0, 100);
        QObject::connect(&chart, &ChartWidget::hovered, [this](double t, double y) {
            read.push_back(t);
            height = y;
        });
        QObject::connect(&chart, &ChartWidget::left, [this] { ++lefts; });
        QObject::connect(&chart, &QWidget::customContextMenuRequested, [this](QPoint at) { menu = at; });
    }
    void press(int key, Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
        QKeyEvent event(QEvent::KeyPress, key, modifiers);
        QCoreApplication::sendEvent(&chart, &event);
    }
    void expect_menu_at(int frame) {
        menu.reset();
        read.clear();
        const auto at = chart.rect().center();
        QContextMenuEvent event(QContextMenuEvent::Keyboard, at, chart.mapToGlobal(at));
        QCoreApplication::sendEvent(&chart, &event);
        ASSERT_TRUE(menu);
        const auto plot = chart.plot_rect();
        EXPECT_TRUE(plot.contains(*menu));
        EXPECT_EQ(menu->x(), std::clamp(chart.pixel_for_time(frame / 25.0), plot.left(), plot.right()));
        EXPECT_EQ(read, std::vector<double>{frame / 25.0});
    }
};

TEST_F(ChartKeys, ReadoutFollowsTheVisibleLineBeforeTheMenuOpens) {
    press(Qt::Key_End);
    press(Qt::Key_Plus);
    chart.bring_into_view(0.2);  // Mouse pan away from the cursor.
    expect_menu_at(99);
    set_line(0, 50);
    QCoreApplication::processEvents();
    ASSERT_FALSE(read.empty());
    EXPECT_EQ(read.back(), 49 / 25.0);
    expect_menu_at(49);
    set_line(0, 100);
    set_line(1, 50);
    press(Qt::Key_End);
    chart.set_series_visible(0, false);
    QCoreApplication::processEvents();
    ASSERT_FALSE(read.empty());
    EXPECT_EQ(read.back(), 49 / 25.0);
    expect_menu_at(49);
    chart.clear();
    QCoreApplication::processEvents();
    EXPECT_EQ(lefts, 1);
    set_line(0, 100);
    expect_menu_at(50);  // With no cursor, the later of two middle frames wins.
    press(Qt::Key_End);
    QEvent leave(QEvent::Leave);
    QCoreApplication::sendEvent(&chart, &leave);
    read.clear();
    set_line(0, 50);
    QCoreApplication::processEvents();
    EXPECT_TRUE(read.empty());
}

TEST_F(ChartKeys, StepZoomAndRebind) {
    press(Qt::Key_Home);
    press(Qt::Key_Right);
    press(Qt::Key_Right, Qt::ShiftModifier);
    press(Qt::Key_End);
    press(Qt::Key_Left);
    EXPECT_EQ(read, (std::vector<double>{0, 0.04, 0.44, 3.96, 3.92}));
    EXPECT_EQ(height, std::numeric_limits<double>::infinity());
    press(Qt::Key_Plus);
    const auto [lo, hi] = chart.x_range();
    EXPECT_GT(lo, 0);
    EXPECT_LE(lo, 3.92);
    EXPECT_GE(hi, 3.92);
    press(Qt::Key_0);
    EXPECT_EQ(chart.x_range(), std::pair(0.0, 3.96));
    expect_menu_at(98);
    press(Qt::Key_Escape);
    EXPECT_EQ(lefts, 1);
    use_bindings({{"graph_next_frame", {QKeySequence(Qt::Key_L)}}}, {});
    read.clear();
    press(Qt::Key_Home);
    press(Qt::Key_Right);
    press(Qt::Key_L);
    use_bindings({}, {});
    EXPECT_EQ(read, (std::vector<double>{0, 0.04}));
    press(Qt::Key_Plus, Qt::ShiftModifier);
    EXPECT_LT(chart.x_range().second - chart.x_range().first, 3.96);
}

TEST_F(ChartTest, DashesSurvivePointAndColumnDrawing) {
    ChartWidget chart("VMAF", 100.0);
    chart.resize(800, 400);
    for (std::size_t count : {601U, 60001U}) {
        auto series = line_of(frame_times(count, 30), std::vector<float>(count, 50));
        series.color = QColor(Qt::red);
        chart.set_series(0, series);
        const auto runs = [&] {
            const QImage image = lines(chart, 1);
            int total = 0;
            bool previous = false;
            for (int x = 0; x < image.width(); ++x) {
                bool ink = false;
                for (int y = 0; y < image.height() && !ink; ++y) ink = qGreen(image.pixel(x, y)) < 120;
                if (ink && !previous) ++total;
                previous = ink;
            }
            return total;
        };
        EXPECT_EQ(runs(), 1);
        const auto thickness = [&] {
            const auto image = lines(chart, 1);
            int rows = 0;
            for (int y = 0; y < image.height(); ++y) rows += qGreen(image.pixel(image.width() / 2, y)) < 245;
            return rows;
        };
        const auto before = chart_line_width();
        const int thin = thickness();
        set_chart_line_width(line_width_named("thick"));
        const int thick = thickness();
        set_chart_line_width(before);
        EXPECT_GT(thick, thin);
        EXPECT_EQ(line_width_named("nonsense"), line_width_named("thin"));
        chart.set_series_look(0, {.color = QColor(Qt::red), .dash = LineDash::dashed});
        EXPECT_GT(runs(), 40);
        chart.set_series_look(0, {.color = QColor(Qt::red), .dash = LineDash::dotted});
        EXPECT_GT(runs(), 80);
    }
}

}  // namespace
}  // namespace vml::app
