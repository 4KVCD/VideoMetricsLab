// Bitrate Viewer. Most cases deliver the worker's replies directly. Only the
// launch, saved-data and failed-lookup checks need the background queue.
#include "bitrate_panel.h"

#include <QCheckBox>
#include <QFile>
#include <QImage>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>
#include <QItemSelectionModel>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QProgressBar>
#include <QPushButton>
#include <QRadioButton>
#include <QSpinBox>
#include <QTest>

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "chart.h"
#include "fake_hosts.h"
#include "frame_controls.h"
#include "frame_types.h"
#include "quick_save.h"
#include "series_colors.h"
#include "test_scopes.h"
#include "test_session.h"
#include "vml/analysis_request.h"
#include "vml/file_fingerprint.h"
#include "vml/platform/system.h"

namespace vml::app {
namespace {

using Path = std::filesystem::path;
using Types = std::vector<std::uint8_t>;
enum Column { col_use, col_file, col_media, col_duration, col_frames, col_average, col_minimum, col_maximum, col_status };

QString file_text(const Path& path) { return QString::fromStdString(platform::path_text(path)); }

VideoInfo video(const Path& path, int width = 1920) {
    VideoInfo info;
    info.path = path;
    info.width = width;
    info.height = 1080;
    info.codec_name = "h264";
    info.pix_fmt = "yuv420p";
    return info;
}

BitrateData packets(const Path& path, std::vector<long long> sizes = {1000, 500, 2000, 500},
                    double period = 0.5, double start = 0, std::size_t gop = 2) {
    std::vector<double> times;
    std::vector<bool> keys;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        times.push_back(start + static_cast<double>(i) * period);
        keys.push_back(i % gop == 0);
    }
    return bitrate_data(path, times, std::vector<double>(times.size(), period), std::move(sizes), keys);
}

void type_time(QLineEdit* box, const QString& text, bool press_enter = true) {
    box->setText(text);
    box->setModified(true);
    if (press_enter) emit box->returnPressed();
    emit box->editingFinished();
}

}  // namespace

TEST(BitrateLaunch, AFailedStartCanBeRetriedAndStopped) {
    test::Folder folder;
    VideoColors colors;
    FakeExports exports;
    FakeBitrateHost host;
    TaskPool pool(1, 1, [](std::function<void()>) -> std::thread {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "no worker");
    });
    BitratePanel panel(&colors, pool, exports, host);
    panel.add_files({folder / "first.mkv", folder / "second.mkv"});
    ASSERT_EQ(panel.table->rowCount(), 2);
    auto& calculate = *panel.analyze_button;
    calculate.click();
    EXPECT_TRUE(panel.busy());
    QCoreApplication::processEvents();
    EXPECT_FALSE(panel.busy());
    EXPECT_TRUE(calculate.isEnabled());
    EXPECT_EQ(calculate.text(), "Calculate bitrate");
    for (int row : {0, 1}) {
        auto* status = panel.table->item(row, col_status);
        ASSERT_NE(status, nullptr);
        EXPECT_EQ(status->text(), "Failed");
        EXPECT_TRUE(status->toolTip().contains("no worker"));
    }

    calculate.click();
    EXPECT_TRUE(panel.busy());
    calculate.click();
    QCoreApplication::processEvents();
    EXPECT_FALSE(panel.busy());
    EXPECT_TRUE(calculate.isEnabled());
    EXPECT_EQ(calculate.text(), "Calculate bitrate");
    for (int row : {0, 1}) EXPECT_EQ(panel.table->item(row, col_status)->text(), "Stopped");
}

class BitratePanelTest : public ::testing::Test {
protected:
    const test::Folder folder;
    const Path first = folder / "first.mkv", second = folder / "second.mkv";
    const Path encode = folder / "encode.mkv", broken = folder / "broken.mkv";
    VideoColors colors;
    FakeExports exports;
    FakeBitrateHost host;
    BitratePanel panel{&colors, test_session().work(), exports, host};
    FrameControls& controls = *panel.frame_controls;
    ChartWidget& chart = *panel.chart;
    QTableWidget& table = *panel.table;

    void SetUp() override { host.ffprobe_path = platform::path_text(folder / "no-such-ffprobe"); }

    void analyzed(BitrateData data, Types types = {}) {
        auto info = video(data.path);
        info.fps = 1.0 / data.durations.front();
        info.duration = data.duration();
        info.nb_frames = data.frame_count();
        panel.on_analyzed({file_text(info.path), info, std::make_shared<const BitrateData>(std::move(data)),
                           types.empty() ? nullptr : std::make_shared<const Types>(std::move(types)), file_identity(info.path)});
    }

    void load(const std::vector<Path>& paths) {
        panel.add_files(paths);
        for (const auto& path : paths) analyzed(packets(path));
    }

    // Hold the queue while injecting a scan. Finishing it may start a real task.
    void start_scan() {
        std::vector<QString> keys;
        for (const auto& item : panel.entries_) keys.push_back(item.first);
        panel.queue_.started(keys, {}, {});
    }
    void end_scan() {
        ASSERT_FALSE(panel.busy());
        panel.on_scan_finished();
    }
    void failed(const Path& path, const QString& reason) { panel.on_failed(file_text(path), reason); }
    void started(const Path& path) { panel.on_file_started(file_text(path)); }
    void progress(const Path& path) { panel.on_progress(file_text(path), 500, 1000); }
    bool finished() { return QTest::qWaitFor([this] { return !panel.busy(); }); }

    BitrateEntry& entry(std::size_t row) { return panel.entries_.at(row).second; }
    QStringList rates(int row) const {
        return {cell(row, col_average), cell(row, col_minimum), cell(row, col_maximum)};
    }
    static auto ordered(const BitratePanel::DrawFiles& files, const std::vector<Path>& paths) {
        return BitratePanel::ordered_files(files, paths);
    }
    static QString exported_name(const BitratePanel::Entries& entries, int i) {
        return std::get<0>(BitratePanel::export_table(entries, false).second.at(i));
    }
    const ChartSeries& line(std::size_t row) { return chart.series_.at(entry(row).series); }
    void zoom() { chart.view_ = ChartWidget::View{0.5, 1.0}; }
    QString cell(int row, int column) const { return table.item(row, column)->text(); }
    QString hover(double time) {
        panel.on_hovered(time);
        return panel.hover_label->text();
    }
    std::vector<float> differences() const {
        const auto values = chart.band_.value().series.values;
        return {values.begin(), values.end()};
    }
    QString band_label() const { return chart.band_.value().label; }
    QString title() const { return panel.export_title(); }
    ExportTable legend() const { return panel.export_table(panel.entries_, panel.range_chosen()); }
};

TEST_F(BitratePanelTest, ReadingAndSavingTheSelectedGraph) {
    panel.add_files({encode, folder / "." / "encode.mkv"});
    ASSERT_EQ(table.rowCount(), 1);
    EXPECT_EQ(cell(0, col_file), "encode.mkv");
    EXPECT_EQ(cell(0, col_status), "Ready to analyze");
    EXPECT_EQ(table.editTriggers(), QAbstractItemView::NoEditTriggers);
    EXPECT_TRUE(panel.analyze_button->isEnabled());
    EXPECT_EQ(panel.analyze_button->text(), "Calculate bitrate");
    QMenu menu;
    auto& save = *panel.graph_save;
    save.refresh();
    EXPECT_FALSE(save.isEnabled());
    save.save_as(menu);
    EXPECT_TRUE(menu.isEmpty());
    EXPECT_TRUE(chart.parentWidget()->isAncestorOf(&save));

    analyzed(packets(encode));
    EXPECT_TRUE(chart.has_data());
    EXPECT_TRUE(save.isEnabled());
    EXPECT_EQ(cell(0, col_status), "Complete");
    const auto figures = QStringList{cell(0, col_duration), cell(0, col_frames)} + rates(0);
    EXPECT_EQ(figures, (QStringList{"0:00:02.00", "4", "16 kb/s", "12 kb/s", "20 kb/s"}));
    EXPECT_EQ(chart.y_axis_label(), "Video bitrate (kb/s)");
    panel.frame_radio->click();
    EXPECT_EQ(chart.y_axis_label(), "Frame size (kbit)");
    EXPECT_EQ(hover(0.6), "Time: 0:00:00.600   Frame 1\nencode.mkv: 4.00 kbit");
    panel.gop_radio->click();
    EXPECT_EQ(chart.y_axis_label(), "GOP bitrate (kb/s)");
    EXPECT_EQ(hover(1.2), "Time: 0:00:01.200   Frame 2\nencode.mkv: 20.00 kb/s");

    const auto png = file_text(folder / "plot.png");
    panel.dialogs.save_file = [png](const QString&, const QString& name, const QString&) {
        EXPECT_EQ(name, "encode_bitrate.png");
        return png;
    };
    panel.dialogs.ask_text = [](const QString&, const QString&, const QString& text) { return std::optional(text); };
    save.save_as(menu);
    QStringList actions;
    for (const auto* action : menu.actions()) actions << action->text();
    ASSERT_EQ(actions, (QStringList{"Graph as PNG...", "Bitrate data as JSON...", "Bitrate data as CSV..."}));
    menu.actions().front()->trigger();
    EXPECT_FALSE(QImage(png).isNull());

    // Quick save writes only the PNG, even when both data formats are ticked (#261).
    const auto out = folder / "out";
    exports.saves = {[out] { return file_text(out); }, [] { return std::vector<std::string>{"json", "csv"}; }, {}};
    exports.told.clear();
    for (const auto* name : {"encode_bitrate.png", "encode_bitrate_2.png"}) {
        save.click();
        EXPECT_TRUE(std::filesystem::exists(out / name)) << name;
    }
    ASSERT_EQ(exports.told.size(), 2U);
    for (const auto& outcome : exports.told) EXPECT_EQ(outcome.files.size(), 1);
    EXPECT_FALSE(std::filesystem::exists(out / "encode_bitrate.json"));
    EXPECT_FALSE(std::filesystem::exists(out / "encode_bitrate_frames.csv"));
    table.item(0, col_use)->setCheckState(Qt::Unchecked);
    EXPECT_FALSE(chart.has_data());
    EXPECT_FALSE(save.isEnabled());
}

TEST_F(BitratePanelTest, TimeRangesAndHoverFollowEachLinesRateAndStart) {
    const auto late = folder / "late.mkv";
    panel.add_files({first, late});
    analyzed(packets(first));
    analyzed(packets(late, {500, 500, 500, 500}, 0.25, 10));
    EXPECT_EQ(hover(0.9), "Time: 0:00:00.900   Frame 1, 3\nfirst.mkv: 12.00 kb/s\nlate.mkv: 16.00 kb/s");
    panel.frame_radio->click();
    EXPECT_EQ(hover(0.9), "Time: 0:00:00.900   Frame 2, 3\nfirst.mkv: 16.00 kbit\nlate.mkv: 4.00 kbit");
    panel.adjust_start_checkbox->setChecked(false);
    EXPECT_EQ(hover(10.3), "Time: 0:00:10.300   Frame 3, 1\nfirst.mkv: 4.00 kbit\nlate.mkv: 4.00 kbit");
    panel.second_radio->click();
    EXPECT_EQ(hover(10.6), "Time: 0:00:10.600   Frame 3, 2\nfirst.mkv: 20.00 kb/s\nlate.mkv: 16.00 kb/s");

    panel.adjust_start_checkbox->setChecked(true);
    analyzed(packets(late, std::vector<long long>(8, 500), 0.25, 0, 4));
    EXPECT_TRUE(controls.range_in_seconds());
    EXPECT_FALSE(controls.range_start_spin->isEnabled());
    EXPECT_TRUE(controls.range_start_spin->toolTip().contains("different frame rates"));
    type_time(controls.range_start_time, "0.5", false);
    type_time(controls.range_end_time, "1", false);
    EXPECT_FALSE(controls.selected_frames());
    EXPECT_EQ(controls.selected_seconds(), std::make_pair(0.5, 1.0));
    EXPECT_EQ(cell(0, col_average), "20 kb/s");  // frames 1–2
    EXPECT_EQ(cell(1, col_average), "16 kb/s");  // frames 2–4
    EXPECT_EQ(panel.range_label->text(), "Statistics for 0:00:00.500 to 0:00:01.000 (matching each video's frames).");
    EXPECT_EQ(chart.highlight(), std::make_pair(0.5, 1.0));
    controls.clear_range_button->click();
    EXPECT_FALSE(controls.selected_seconds());
    EXPECT_FALSE(chart.highlight());
    EXPECT_TRUE(panel.range_label->text().isEmpty());
}

TEST_F(BitratePanelTest, NavigationAndRangeStatisticsUseTheLongestVideoInEitherOrder) {
    const auto shorter = folder / "short.mkv";
    const QString available = "first.mkv: 20.00 kb/s", absent = "short.mkv  frame      3   not in this run";
    std::vector<Path> order{first, shorter};
    for (int longer_row : {0, 1}) {
        SCOPED_TRACE(longer_row);
        if (longer_row == 1) std::swap(order[0], order[1]);
        panel.add_files(order);
        for (const auto& path : order) analyzed(path == first ? packets(first) : packets(shorter, {1000, 1000}));
        controls.range_start_spin->setValue(1);
        controls.range_end_spin->setValue(2);
        EXPECT_EQ(rates(longer_row), (QStringList{"20 kb/s", "20 kb/s", "20 kb/s"}));
        EXPECT_EQ(cell(1 - longer_row, col_average), "16 kb/s");
        EXPECT_EQ(panel.range_label->text(), "Statistics of frames 1 to 2.");
        EXPECT_EQ(chart.highlight(), std::make_pair(0.5, 1.5));
        controls.clear_range_button->click();
        EXPECT_EQ(rates(longer_row), (QStringList{"16 kb/s", "12 kb/s", "20 kb/s"}));
        EXPECT_TRUE(panel.range_label->text().isEmpty());
        EXPECT_FALSE(chart.highlight());

        controls.frame_spin->setValue(3);
        const auto values = longer_row ? QStringList{absent, available} : QStringList{available, absent};
        EXPECT_EQ(panel.hover_label->text(), "Time: 0:00:01.500   Frame 3\n" + values.join('\n'));
        EXPECT_FALSE(controls.time_edit->isHidden());
        EXPECT_FALSE(controls.range_start_time->isHidden());
        EXPECT_EQ(controls.time_edit->text(), "0:00:01.500");
        controls.frame_spin->setValue(0);
        struct Jump { const char* time; int frame; };
        const Jump jumps[] = {{"0:00:01.500", 3}, {"0:00:01.200", 2}, {"0:00:09", 3}, {"0:00:00.999", 1}};
        for (auto [time, frame] : jumps) {
            type_time(controls.time_edit, time);
            EXPECT_EQ(controls.frame_spin->value(), frame) << time;
        }
        EXPECT_TRUE(panel.hover_label->text().startsWith("Time: 0:00:00.500   Frame 1"));
        type_time(controls.range_start_time, "0.5");
        type_time(controls.range_end_time, "0:00:01.500");
        EXPECT_EQ(controls.selected_frames(), std::make_pair(1, 3));
        EXPECT_EQ(panel.range_label->text(), "Statistics of frames 1 to 3.");
        controls.range_start_spin->setValue(2);
        EXPECT_EQ(controls.range_start_time->text(), "0:00:01.000");
        controls.clear_range_button->click();
        type_time(controls.range_start_time, "0:00:01");
        type_time(controls.range_end_time, "0:00:01.500");
        EXPECT_EQ(controls.selected_frames(), std::make_pair(2, 3));
        type_time(controls.range_start_time, "0:00:00.500");
        EXPECT_EQ(controls.selected_frames(), std::make_pair(1, 3));
        EXPECT_EQ(chart.highlight(), std::make_pair(0.5, 2.0));
        panel.follow_videos({}, true);
        EXPECT_FALSE(controls.selected_frames());
    }
}

TEST_F(BitratePanelTest, FrameTypesAndTheDifferenceFollowTheVisibleLines) {
    const auto third = folder / "third.mkv";
    panel.add_files({first, second, third});
    analyzed(packets(first), {frame_type_i, frame_type_b, frame_type_i, frame_type_unknown});
    auto& types = *panel.frame_types_box;
    EXPECT_FALSE(types.isEnabled());
    EXPECT_EQ(hover(0.6), "Time: 0:00:00.600   Frame 1\nfirst.mkv: 12.00 kb/s");
    panel.frame_radio->click();
    EXPECT_TRUE(types.isEnabled());
    EXPECT_TRUE(line(0).marks.empty());
    EXPECT_EQ(hover(0.6), "Time: 0:00:00.600   Frame 1\nfirst.mkv: 4.00 kbit (B)");
    EXPECT_EQ(hover(1.6), "Time: 0:00:01.600   Frame 3\nfirst.mkv: 4.00 kbit");
    types.click();
    EXPECT_EQ(line(0).marks.size(), 4u);
    EXPECT_FALSE(panel.frame_types_legend->isHidden());
    panel.second_radio->click();
    EXPECT_FALSE(types.isEnabled());
    EXPECT_TRUE(line(0).marks.empty());
    EXPECT_TRUE(panel.frame_types_legend->isHidden());

    analyzed(packets(second, {500, 500, 500, 500}));
    auto& difference = *panel.difference_box;
    EXPECT_TRUE(difference.isEnabled());
    EXPECT_FALSE(chart.has_band());
    difference.setChecked(true);
    ASSERT_TRUE(chart.has_band());
    EXPECT_EQ(differences(), (std::vector<float>{4, 4, 12, 12}));
    EXPECT_EQ(band_label(), "first.mkv − second.mkv");
    EXPECT_EQ(hover(1.2), "Time: 0:00:01.200   Frame 2\nfirst.mkv: 20.00 kb/s\nsecond.mkv: 8.00 kb/s\n"
                          "Δ (first.mkv − second.mkv) = 12.00 kb/s");
    panel.frame_radio->click();
    EXPECT_EQ(differences(), (std::vector<float>{4, 0, 12, 0}));

    // A third line hides the band. With only the last two, the unit changes to Mb/s.
    analyzed(packets(third, std::vector<long long>(4, 200'000), 0.5, 10));
    EXPECT_FALSE(difference.isEnabled());
    EXPECT_FALSE(chart.has_band());
    table.item(0, col_use)->setCheckState(Qt::Unchecked);
    panel.second_radio->click();
    ASSERT_TRUE(chart.has_band());
    EXPECT_EQ(chart.y_axis_label(), "Video bitrate (Mb/s)");
    const auto mega = differences();
    ASSERT_EQ(mega.size(), 4U);
    for (float value : mega) EXPECT_FLOAT_EQ(value, -3.192F);
    panel.adjust_start_checkbox->setChecked(false);  // no overlap at the original times
    EXPECT_TRUE(difference.isEnabled());
    EXPECT_FALSE(chart.has_band());
}

TEST_F(BitratePanelTest, ChangingColoursAndLinesKeepsTheZoomUntilTheViewChanges) {
    const auto other = colors.for_path(second);  // seen first in Metric Graphs
    load({first, second});
    EXPECT_EQ(entry(1).look.color, other);
    EXPECT_EQ(entry(0).look.color, colors.for_path(first));
    EXPECT_NE(entry(0).look.color, other);
    EXPECT_EQ(line(1).color, other);

    const QColor chosen("#123456");
    const auto zoomed = std::make_pair(0.5, 1.5);
    zoom();
    colors.pick(first, chosen, std::nullopt);
    EXPECT_EQ(entry(0).look.color, chosen);
    EXPECT_EQ(line(0).color, chosen);
    EXPECT_EQ(line(1).color, other);
    auto* use = table.item(0, col_use);
    EXPECT_EQ(use->data(Qt::DecorationRole).value<QPixmap>().toImage().pixelColor(0, 0), chosen);
    EXPECT_EQ(chart.x_range(), zoomed);
    for (const auto state : {Qt::Unchecked, Qt::Checked}) {
        use->setCheckState(state);
        EXPECT_EQ(chart.x_range(), zoomed);
    }
    analyzed(packets(second));
    EXPECT_EQ(chart.x_range(), zoomed);
    table.selectRow(0);
    panel.remove_button->click();
    ASSERT_EQ(table.rowCount(), 1);
    EXPECT_EQ(chart.x_range(), zoomed);
    panel.frame_radio->click();
    EXPECT_NE(chart.x_range(), zoomed);
}

TEST_F(BitratePanelTest, ImageLegendUsesTheVisibleRangeAndExportColours) {
    const auto source = folder / "source.mkv";
    load({source, encode});
    entry(0).reference = true;
    EXPECT_EQ(title(), "Video bitrate vs time — Second based");
    const auto [headers, rows] = legend();
    EXPECT_EQ(headers, (std::vector<QString>{"Series", "Duration", "Frames", "Average", "Minimum", "Maximum"}));
    ASSERT_EQ(rows.size(), 2u);
    EXPECT_EQ(std::get<0>(rows[0]), "source.mkv (the reference)");
    const auto& [label, look, cells] = rows[1];
    EXPECT_EQ(label, "encode.mkv");
    EXPECT_EQ(look.color, entry(1).look.color);
    EXPECT_EQ(cells, (std::vector<QString>{"0:00:02.00", "4", "16 kb/s", "12 kb/s", "20 kb/s"}));
    EXPECT_GT(panel.render_export_image().height(), chart.render().height());
    exports.colours = theme::export_chart_colours("light", "#203040", "#e0e0e0");
    EXPECT_EQ(panel.render_export_image().toImage().pixelColor(1, 1), QColor("#203040"));
    EXPECT_EQ(chart.render(exports.colours).toImage().pixelColor(1, 1), QColor("#203040"));

    panel.gop_radio->click();
    controls.range_start_spin->setValue(1);
    controls.range_end_spin->setValue(2);
    table.item(0, col_use)->setCheckState(Qt::Unchecked);
    EXPECT_EQ(title(), "Video bitrate vs time — GOP based — frames 1 to 2");
    const auto selected = legend().second;
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(std::get<0>(selected[0]), "encode.mkv");
    EXPECT_EQ(std::get<2>(selected[0]).at(2), "20 kb/s");
}

TEST_F(BitratePanelTest, DecliningRereadKeepsThePlotAndDataExportRetainsTheClickedSeries) {
    host.ffprobe_path.clear();
    const Path path = "alley.mp4";
    panel.add_files({path});
    analyzed(packets(path, {500, 400, 700, 600}));
    const auto before = panel.data_of(path);
    ASSERT_TRUE(before);
    int prompts = 0;
    panel.dialogs.ask_no_default = [&](const QString&, const QString&) { ++prompts; return false; };
    panel.analyze_button->click();
    EXPECT_EQ(prompts, 1);
    EXPECT_EQ(panel.data_of(path), before);
    EXPECT_FALSE(panel.busy());
    panel.frame_radio->click();
    panel.chart->range_dragged(1.5, .5, true);
    EXPECT_EQ(panel.frame_controls->selected_frames(), std::make_pair(1, 3));

    QTemporaryDir destination;
    ASSERT_TRUE(destination.isValid());
    panel.adjust_start_checkbox->setChecked(true);
    bool remove = false;
    panel.dialogs.choose_folder = [&](const QString&, const QString&) {
        if (remove) {
            panel.adjust_start_checkbox->setChecked(false);
            panel.table->selectRow(0);
            panel.remove_button->click();
        }
        return destination.path();
    };
    QMenu menu;
    panel.graph_save->save_as(menu);
    ASSERT_EQ(menu.actions().size(), 3);
    menu.actions()[2]->trigger();
    for (const auto* part : {"frames", "seconds", "gops"}) {
        QFile file(destination.filePath(QString("alley_bitrate_%1.csv").arg(part)));
        ASSERT_TRUE(file.open(QIODevice::ReadOnly));
        EXPECT_GT(file.readAll().count('\n'), 1);
    }
    remove = true;
    menu.actions()[1]->trigger();
    EXPECT_EQ(panel.table->rowCount(), 0);
    QFile file(destination.filePath("alley_bitrate.json"));
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    const auto json = QJsonDocument::fromJson(file.readAll()).object();
    EXPECT_EQ(json.value("path").toString(), "alley.mp4");
    EXPECT_TRUE(json.value("adjust_start").toBool());
    EXPECT_EQ(json.value("fps").toDouble(), 2.);
}

TEST_F(BitratePanelTest, ExportsKeepOldAndNewVersionsOfOneFileDistinct) {
    load({first, encode, second});
    SavedBitrate saved;
    saved.info.path = encode;
    saved.data = packets(encode, {7000, 3000});
    std::vector<Path> paths{first, encode, second, encode};
    auto entries = ordered(panel.files_to_draw(paths, {{encode, saved}, {second, std::nullopt}}), paths);
    const auto row = [&](int i) -> const BitrateEntry& { return entries.at(i).second; };
    const auto name = [&](int i) { return exported_name(entries, i); };
    ASSERT_EQ(entries.size(), 2);
    EXPECT_TRUE(row(0).reference);
    EXPECT_EQ(row(0).data, entry(0).data);
    EXPECT_EQ(name(1), "encode.mkv");
    EXPECT_FALSE(row(1).reference);
    ASSERT_TRUE(row(1).data);
    EXPECT_EQ(row(1).data->sizes, saved.data.sizes);
    entries = ordered(panel.files_to_draw(paths, {{first, std::nullopt}}), paths);
    ASSERT_EQ(entries.size(), 2);
    EXPECT_FALSE(row(0).reference);
    EXPECT_EQ(row(0).data, entry(1).data);

    auto key = encode;
    key += "|older";
    paths = {first, encode, key};
    const auto files = panel.files_to_draw(paths, {{key, saved}});
    entries = ordered(files, paths);
    ASSERT_EQ(entries.size(), 3);
    EXPECT_EQ(name(1), "encode.mkv");
    EXPECT_EQ(name(2), "encode.mkv (2)");
    EXPECT_EQ(row(2).path, encode);
    ASSERT_TRUE(row(2).data);
    EXPECT_EQ(row(2).data->sizes, saved.data.sizes);
    EXPECT_EQ(row(2).look.color, colors.for_path(key));
    EXPECT_NE(row(2).look.color, row(1).look.color);
    entries = ordered(files, {first, key});
    ASSERT_EQ(entries.size(), 2);
    EXPECT_EQ(name(1), "encode.mkv");
}

TEST_F(BitratePanelTest, FailuresStayWithTheirFilesAfterProgressAndRemoval) {
    panel.add_files({broken, first, second});
    start_scan();
    failed(broken, "no video");
    EXPECT_EQ(cell(0, col_status), "Failed");
    EXPECT_EQ(table.item(0, col_status)->toolTip(), "no video");
    EXPECT_EQ(panel.status_label->text(), "Could not analyze broken.mkv: no video");
    started(first);
    EXPECT_TRUE(panel.status_label->text().startsWith("Analyzing first.mkv"));
    progress(first);
    EXPECT_EQ(cell(1, col_status), "500 packets");
    EXPECT_EQ(panel.progress->value(), 50);
    analyzed(packets(first));
    analyzed(packets(second));
    end_scan();
    EXPECT_EQ(panel.status_label->text(), "Could not analyze broken.mkv: no video");

    table.selectRow(0);
    table.selectionModel()->select(table.model()->index(2, 0), QItemSelectionModel::Select | QItemSelectionModel::Rows);
    panel.remove_button->click();
    ASSERT_EQ(table.rowCount(), 1);
    failed(broken, "Late answer");
    EXPECT_EQ(cell(0, col_file), "first.mkv");
    EXPECT_TRUE(table.item(0, col_status)->toolTip().isEmpty());
    failed(first, "New failure");
    EXPECT_EQ(table.item(0, col_status)->toolTip(), "New failure");
    EXPECT_FALSE(entry(0).data);
    EXPECT_TRUE(cell(0, col_average).isEmpty());
    EXPECT_FALSE(chart.has_data());
}

TEST_F(BitratePanelTest, ReplacingAFileInvalidatesItsLineAndQueuesOnlyFinishedReads) {
    EXPECT_TRUE(panel.wants_reading(encode));
    folder.write("encode.mkv", "first");
    panel.add_files({encode, second, broken});
    EXPECT_TRUE(panel.wants_reading(encode));
    analyzed(packets(encode));
    failed(broken, "unreadable");
    panel.add_files({encode}, true);
    EXPECT_FALSE(panel.busy());
    EXPECT_TRUE(entry(0).data);
    EXPECT_FALSE(panel.wants_reading(encode));
    EXPECT_FALSE(panel.wants_reading(broken));

    start_scan();
    analyzed(packets(encode));
    folder.write("encode.mkv", "new size");
    EXPECT_EQ(panel.state_of(encode), BitrateState::complete);
    EXPECT_TRUE(panel.wants_reading(encode));
    panel.add_files({encode, second}, true);
    EXPECT_FALSE(entry(0).data);
    EXPECT_EQ(panel.state_of(encode), BitrateState::queued);
    EXPECT_EQ(panel.state_of(second), BitrateState::ready);
    EXPECT_FALSE(chart.has_data());
    panel.cancel();
    end_scan();
    EXPECT_EQ(panel.state_of(encode), BitrateState::stopped);
    EXPECT_TRUE(panel.wants_reading(encode));

    // #205. The graph exporter supplies metadata for the replacement.
    analyzed(packets(encode));
    folder.write("encode.mkv", "third");
    start_scan();
    panel.add_and_analyze(encode, {video(encode)});
    EXPECT_FALSE(entry(0).data);
}

TEST_F(BitratePanelTest, QueuedSavedDataLoadsWithoutLosingThePreviousScansFailure) {
    const auto path = folder.write("saved.mkv", "an encode");
    host.store = folder / "saved";
    auto info = video(path);
    info.fps = info.duration = 2;
    const auto content = sampled_file_hash(path);
    ASSERT_TRUE(content);
    save_bitrate(host.store, *content, {info, packets(path), Types(4, frame_type_i)});

    panel.add_files({broken});
    start_scan();
    failed(broken, "no video");
    panel.add_and_analyze(path, {info});
    EXPECT_EQ(panel.state_of(path), BitrateState::queued);
    end_scan();  // starts a real lookup, which must finish itself
    ASSERT_TRUE(panel.busy());
    ASSERT_TRUE(finished());
    ASSERT_EQ(table.rowCount(), 2);
    EXPECT_EQ(entry(1).state, BitrateState::complete) << entry(1).error.toStdString();
    EXPECT_TRUE(entry(1).data);
    ASSERT_TRUE(entry(1).frame_types);
    EXPECT_EQ(*entry(1).frame_types, Types(4, frame_type_i));
    EXPECT_EQ(cell(1, col_average), "16 kb/s");
    EXPECT_EQ(panel.status_label->text(), "Could not analyze broken.mkv: no video");
}

TEST_F(BitratePanelTest, RepeatedLookupsKeepTheLineUntilANewFileHasBeenTried) {
    for (const auto* name : {"first.mkv", "second.mkv", "encode.mkv"}) folder.write(name, "an encode");
    load({first, second, encode});
    const std::weak_ptr<const void> original = line(0).owner;
    ASSERT_FALSE(original.expired());
    panel.add_and_analyze(first, {video(first), video(second)});
    panel.add_and_analyze(first, {video(first)});
    panel.add_files({encode}, true);
    EXPECT_FALSE(original.expired());
    EXPECT_FALSE(panel.busy());

    panel.add_and_analyze(first, {video(first)});
    // Both routes fail. Without metadata the probe fails, and with it the
    // worker must fail reading packets without publishing a stale graph.
    const auto invalid = folder.write("invalid.mkv", "no video");
    panel.add_and_analyze(first, {video(invalid)});
    panel.add_files({broken}, true);
    ASSERT_EQ(table.rowCount(), 5);
    EXPECT_FALSE(original.expired());
    ASSERT_TRUE(finished());
    EXPECT_EQ(panel.state_of(broken), BitrateState::failed);
    EXPECT_EQ(panel.state_of(invalid), BitrateState::failed);
    EXPECT_FALSE(entry(3).error.isEmpty());
    EXPECT_FALSE(entry(3).data);
    EXPECT_TRUE(original.expired());
}

TEST_F(BitratePanelTest, FollowingVideosKeepsManualFilesAndReusesOnlyUnchangedLines) {
    const auto empty_status = panel.status_label->text();
    const auto source = folder.write("source.mkv", "reference");
    for (const auto* name : {"first.mkv", "second.mkv", "encode.mkv"}) folder.write(name, "an encode");
    start_scan();  // the worker's replies below are injected synchronously
    const auto latest = video(source);
    panel.add_and_analyze(source, {video(source, 640), video(first), latest});
    ASSERT_EQ(table.rowCount(), 2);
    EXPECT_EQ(entry(0).path, source);
    EXPECT_TRUE(entry(0).reference);
    ASSERT_TRUE(entry(0).info);
    EXPECT_EQ(entry(0).info->width, 1920);
    EXPECT_EQ(entry(1).path, first);
    const auto alias = video(folder / "." / "source.mkv", 1280);
    panel.add_and_analyze(source, {video(source, 640), alias, latest});
    ASSERT_EQ(table.rowCount(), 2);
    EXPECT_EQ(entry(0).path, source);
    ASSERT_TRUE(entry(0).info);
    EXPECT_EQ(entry(0).info->width, 1280);
    panel.add_and_analyze(source, {video(source), video(second)});
    panel.add_files({encode});
    for (const auto& path : {source, first, second, encode}) analyzed(packets(path));
    ASSERT_EQ(table.rowCount(), 4);
    const auto color = line(2).color;
    const auto data = entry(2).data;
    ASSERT_TRUE(data);
    panel.follow_videos({source, first});
    ASSERT_EQ(table.rowCount(), 3);
    EXPECT_EQ(entry(0).path, source);
    EXPECT_TRUE(entry(0).reference);
    EXPECT_EQ(entry(1).path, first);
    EXPECT_EQ(entry(2).path, encode);
    panel.add_and_analyze(source, {video(second)});
    ASSERT_EQ(table.rowCount(), 4);
    EXPECT_TRUE(entry(0).reference);
    EXPECT_EQ(entry(3).path, second);
    EXPECT_EQ(entry(3).data, data);
    EXPECT_EQ(entry(3).state, BitrateState::complete);
    EXPECT_FALSE(entry(3).reference);
    EXPECT_EQ(line(3).color, color);

    panel.follow_videos({source});
    folder.write("second.mkv", "replaced");
    panel.add_and_analyze(source, {video(source), video(second)});
    ASSERT_EQ(table.rowCount(), 3);
    EXPECT_FALSE(entry(2).data);
    const QString complete = "Bitrate analysis complete. Values contain the first video stream only.";
    panel.status_label->set_text(complete);
    panel.follow_videos({});
    ASSERT_EQ(table.rowCount(), 1);
    EXPECT_EQ(entry(0).path, encode);
    EXPECT_EQ(panel.status_label->full_text(), complete);
    panel.follow_videos({}, true);
    EXPECT_EQ(table.rowCount(), 0);
    EXPECT_EQ(panel.status_label->full_text(), empty_status);
    panel.add_files({first});
    ASSERT_EQ(table.rowCount(), 1);
    EXPECT_FALSE(entry(0).data);
}

}  // namespace vml::app
