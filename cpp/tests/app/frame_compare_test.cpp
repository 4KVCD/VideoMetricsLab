// Video Compare's still frames (frame_compare_panel.h), and real frames of real clips through the panel.
#include "frame_compare_panel.h"

#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QCoreApplication>
#include <QDoubleSpinBox>
#include <QFont>
#include <QFontDatabase>
#include <QFontMetrics>
#include <QGuiApplication>
#include <QIcon>
#include <QImage>
#include <QLabel>
#include <QLayout>
#include <QLineEdit>
#include <QMenu>
#include <QPalette>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSignalSpy>
#include <QSlider>
#include <QSpinBox>
#include <QStackedWidget>
#include <QStyle>
#include <QStyleHints>
#include <QStyleOptionSlider>
#include <QTabBar>
#include <QTest>
#include <QToolButton>
#include <QVBoxLayout>
#include <QWheelEvent>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#endif

#include "fake_hosts.h"
#include "i18n.h"
#include "key_bindings.h"
#include "keyboard.h"
#include "stills_at_times_dialog.h"
#include "test_names.h"
#include "test_session.h"
#include "test_scopes.h"
#include "text_panel.h"
#include "video_compare_view.h"
#include "vml/platform/system.h"
#include "vml/settings.h"
#include "widgets.h"

namespace vml::app {

namespace {

// A decoder that gives no frames and ends at once: playback with FFmpeg,
// without FFmpeg.
class IdleDecoder : public PlaybackDecoder {
public:
    explicit IdleDecoder(QObject* parent) : PlaybackDecoder(parent) {}
    ~IdleDecoder() override { wait(); }
    void cancel() override {}
    std::vector<PlaybackFrame> drain_through(long long /*frame*/) override { return {}; }
    void recycle(FramePixels /*pixels*/) override {}
    std::optional<long long> latest_frame_number() const override { return std::nullopt; }

protected:
    void run() override {}
};

}  // namespace

// The panel's parts, for its tests.
class FramePanelTest : public ::testing::Test {
protected:
    // The panel's playback view, made now, its decoders stand-ins and no FFmpeg asked about its files.
    static VideoCompareView& idle_view(FrameComparePanel& panel) {
        VideoCompareView& view = panel.ensure_video_view();
        view.make_decoder = [](const FrameComparison&, FrameSide, long long, const PreviewColorSettings&,
                               std::optional<Size>, QObject* parent) -> PlaybackDecoder* {
            return new IdleDecoder(parent);
        };
        view.ask_repeats = [](const std::string&, const std::filesystem::path&) { return false; };
        return view;
    }
    static bool showing_source(const FrameComparePanel& panel) { return panel.showing_source_; }
    static Zoom& zoom(FrameComparePanel& panel) { return panel.zoom_; }
    static void cache_frame(FrameComparePanel& panel, FrameSide side, const QImage& image) {
        panel.on_frame_ready(panel.generation_, static_cast<int>(side), image);
    }
    static bool idle(const FrameComparePanel& panel) { return !panel.busy(); }
    // The display's HDR state as the panel would find it, and the colour
    // status it then shows.
    static QString colour_status(FrameComparePanel& panel, const platform::DisplayHdrInfo& display) {
        panel.display_hdr_ = display;
        panel.update_color_status();
        return panel.color_status_label->full_text();
    }
    // The status line's playback part for the view's `status`.
    static QString playback_status(FrameComparePanel& panel, const PlaybackStatus& status) {
        panel.on_video_status_changed(status);
        return panel.concise_playback_status();
    }
    // Playback come to `frame` of a pair at 24 frames a second, shown in the seek widgets.
    static void played_to(FrameComparePanel& panel, long long frame) {
        panel.on_video_position_changed(static_cast<int>(frame * 1000 / 24));
        panel.show_video_position();
    }
    // Space, or a click on the video, which play a pair that can play.
    static void press_play(FrameComparePanel& panel) { panel.on_play_clicked(); }
    // The status line's playback part now.
    static QString playback_status(const FrameComparePanel& panel) { return panel.concise_playback_status(); }
    static const QImage* current_image(const FrameComparePanel& panel) { return panel.current_image(); }
    static QWidget* shown_page(const FrameComparePanel& panel) { return panel.content_stack_->currentWidget(); }
    // The sides whose current frame is kept, as they are now made.
    static std::vector<std::string> kept(const FrameComparePanel& panel) {
        std::vector<std::string> sides;
        for (const FrameSide side : {FrameSide::source, FrameSide::distorted}) {
            const auto key = panel.cache_key(side);
            if (std::any_of(panel.cache_.begin(), panel.cache_.end(),
                            [&key](const auto& item) { return key && item.first == *key; })) {
                sides.push_back(side == FrameSide::source ? "source" : "distorted");
            }
        }
        return sides;
    }
    // The black bars of a pair's two files, found.
    static void crops_found(FrameComparePanel& panel, const FrameComparisonEntry& pair, const DetectedCrops& crops) {
        panel.on_auto_crop_ready(panel.pair_key(pair), pair.comparison.source_info,
                                 pair.comparison.distorted_info, crops);
    }
    // A black-bar detection of `pair` under way, as ensure_auto_crop starts
    // one (the test's files are not there to detect from): its token.
    static CancelToken detecting(FrameComparePanel& panel, const FrameComparisonEntry& pair) {
        CancelToken cancel;
        panel.crop_detections_.insert_or_assign(panel.pair_key(pair), FrameComparePanel::CropDetection{cancel, 0});
        return cancel;
    }
    static bool under_way(const FrameComparePanel& panel, const FrameComparisonEntry& pair) {
        return panel.crop_detections_.contains(panel.pair_key(pair));
    }
};

namespace {

// The width a layout gives `widget`: its size hint, widened to its minimum
// width. (A check box's minimumSizeHint follows its text, whatever its
// minimum width.)
int laid_out_width(QWidget* widget) {
    return QWidgetItem(widget).sizeHint().width();
}

// A font whose digits differ in width, as macOS's system font's do ("1"
// narrower than "0"), or "" where none is found. Qt's offscreen platform
// draws every character of Windows' fonts the same width, so it is loaded
// from its file, and taken out again when this goes: an application font
// stays for every later test in the program otherwise.
struct UnevenDigitsFont {
    UnevenDigitsFont() {
        for (const char* file : {"C:/Windows/Fonts/georgia.ttf", "/System/Library/Fonts/Supplemental/Georgia.ttf"}) {
            id = QFontDatabase::addApplicationFont(QString::fromUtf8(file));
            if (id >= 0) {
                family = QFontDatabase::applicationFontFamilies(id).value(0);
                return;
            }
        }
    }
    ~UnevenDigitsFont() {
        if (id >= 0) {
            QFontDatabase::removeApplicationFont(id);
        }
    }
    UnevenDigitsFont(const UnevenDigitsFont&) = delete;
    UnevenDigitsFont& operator=(const UnevenDigitsFont&) = delete;
    int id = -1;
    QString family;
};

VideoInfo video(const std::string& name, int width, int height, long long frames) {
    VideoInfo info;
    info.path = name;
    info.width = width;
    info.height = height;
    info.fps = 24.0;
    info.duration = 5.0;
    info.nb_frames = frames;
    info.codec_name = "h264";
    info.pix_fmt = "yuv420p";
    return info;
}

// A scored pair of `count` frames: VMAF `score` at the first, each frame's
// own after it (frame 24 scores `score` + 0.24).
FrameComparisonEntry scored(const std::string& name, double score = 90.0, long long count = 120) {
    auto result = std::make_shared<ComparisonResult>();
    result->source_info = video("source.mkv", 1920, 1080, count);
    result->distorted_info = video(name + ".mkv", 1920, 1080, count);
    result->fps = 24.0;
    result->compared_frame_count = count;
    FrameMetricResult vmaf;
    vmaf.key = "vmaf";
    for (int frame = 0; frame < count; ++frame) {
        vmaf.frame.push_back(frame);
        vmaf.time.push_back(frame / 24.0);
        vmaf.values.push_back(static_cast<float>(score + frame / 100.0));
    }
    result->metric_results.add(std::move(vmaf));
    return {"run:" + name, QString::fromStdString(name), FrameComparison::from_result(*result), result,
            "row:" + name};
}

// A scored pair of 120 frames with two metrics: VMAF 90 but for 40 at frame
// 30, PSNR 45 but for 20 at frame 90.
FrameComparisonEntry two_metrics() {
    auto result = std::make_shared<ComparisonResult>();
    result->source_info = video("source.mkv", 1920, 1080, 120);
    result->distorted_info = video("first.mkv", 1920, 1080, 120);
    result->fps = 24.0;
    result->compared_frame_count = 120;
    for (const auto& [key, usual, dip, at] :
         {std::tuple{"vmaf", 90.0F, 40.0F, 30}, std::tuple{"psnr", 45.0F, 20.0F, 90}}) {
        FrameMetricResult scores;
        scores.key = key;
        for (int frame = 0; frame < 120; ++frame) {
            scores.frame.push_back(frame);
            scores.time.push_back(frame / 24.0);
            scores.values.push_back(frame == at ? dip : usual);
        }
        result->metric_results.add(std::move(scores));
    }
    return {"run:first", "first", FrameComparison::from_result(*result), result, "row:first"};
}

// A pair of files that exist (so it plays), both tagged with `transfer` and
// `primaries`.
FrameComparisonEntry tagged(const test::Folder& folder, const std::string& transfer, const std::string& primaries) {
    FrameComparison comparison;
    comparison.source_info = video(platform::path_text(folder / "source.mkv"), 3840, 2160, 120);
    comparison.distorted_info = video(platform::path_text(folder / "hdr.mkv"), 3840, 2160, 120);
    for (VideoInfo* info : {&comparison.source_info, &comparison.distorted_info}) {
        std::ofstream(info->path).put('\0');
        info->pix_fmt = "yuv420p10le";
        info->color_transfer = transfer;
        info->color_primaries = primaries;
    }
    comparison.fps = 24.0;
    comparison.frame_count = 120;
    return {"row:hdr", QStringLiteral("hdr"), comparison, nullptr, "row:hdr"};
}

// A pair of `count` frames that plays: its two files there (empty: nothing reads them here).
FrameComparisonEntry playable(const test::Folder& folder, const std::string& name, long long count = 120) {
    FrameComparison comparison;
    comparison.source_info = video(platform::path_text(folder / "source.mkv"), 1920, 1080, count);
    comparison.distorted_info = video(platform::path_text(folder / (name + ".mkv")), 1920, 1080, count);
    for (const VideoInfo* info : {&comparison.source_info, &comparison.distorted_info}) {
        std::ofstream(info->path).put('\0');
    }
    comparison.fps = 24.0;
    comparison.frame_count = count;
    return {"row:" + name, QString::fromStdString(name), comparison, nullptr, "row:" + name};
}

// A pair that has only been read: no run, no scores.
FrameComparisonEntry unscored(const std::string& name, long long count = 120) {
    FrameComparison comparison;
    comparison.source_info = video("source.mkv", 1920, 1080, count);
    comparison.distorted_info = video(name + ".mkv", 1280, 720, count);
    comparison.fps = 24.0;
    comparison.frame_count = count;
    return {"row:" + name, QString::fromStdString(name), comparison, nullptr, "row:" + name};
}

// A tab with its stand-in for the window, used as the tab itself.
struct Rig {
    Rig(std::string ffmpeg, PreviewColorMode mode) {
        host.ffmpeg_path = std::move(ffmpeg);
        panel = std::make_unique<FrameComparePanel>(mode, 3, test_session().work(), host);
    }
    FrameComparePanel* operator->() const { return panel.get(); }
    FrameComparePanel& operator*() const { return *panel; }
    FrameComparePanel* get() const { return panel.get(); }

    FakeFrameCompareHost host;
    std::unique_ptr<FrameComparePanel> panel;
};

Rig make_panel(std::string ffmpeg = "ffmpeg", PreviewColorMode mode = PreviewColorMode::display_aware) {
    return Rig(std::move(ffmpeg), mode);
}

TEST(FrameCompare, TimestampsAreReadInEveryFormTheUserMayType) {
    EXPECT_EQ(parse_timestamp("12.5"), 12.5);
    EXPECT_EQ(parse_timestamp("1:02.5"), 62.5);
    EXPECT_EQ(parse_timestamp("2:03:04.25"), 7384.25);
    for (const char* text : {"", "1:60", "1:60:00", "nope", "-1", "nan", "inf", "1.5:02", "1:2:3:4"}) {
        EXPECT_THROW(parse_timestamp(text), std::invalid_argument) << text;
    }
}

// Issue #24's loop: its first frame never before the video's, and playback
// past its end goes back to that first frame; near the video's end, the
// loop ends a frame before the last, where playback would stop.
TEST(FrameCompare, TheLoopGoesBackToItsStartPastItsEnd) {
    EXPECT_EQ(loop_start(48, 0.5, 24.0), 36);
    EXPECT_EQ(loop_start(5, 1.0, 24.0), 0);
    EXPECT_EQ(loop_restart(60, 48, 0.5, 0.5, 24.0, 119), std::nullopt);
    EXPECT_EQ(loop_restart(61, 48, 0.5, 0.5, 24.0, 119), 36);
    EXPECT_EQ(loop_restart(118, 118, 1.0, 1.0, 24.0, 119), std::nullopt);
    EXPECT_EQ(loop_restart(119, 118, 1.0, 1.0, 24.0, 119), 94);
    EXPECT_EQ(loop_restart(61, 48, 0.5, 0.5, 0.0, 119), std::nullopt);  // no frame rate: no loop
}

}  // namespace

// The pairs are listed, on the frames they all have; a frame shown is in
// every seek widget, with its score; a switch to another test video keeps
// the frame and wraps around, and stays when that video's scores go; an
// unscored pair is shown, and says so.
TEST_F(FramePanelTest, ThePairsAreListedOnTheirCommonFramesAndStepTogether) {
    const auto panel = make_panel();
    panel->set_runs({scored("first", 90.0, 120), scored("second", 80.0, 90)});
    EXPECT_EQ(panel->video_combo->count(), 2);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "first");
    EXPECT_EQ(panel->frame_spin->maximum(), 89);
    EXPECT_EQ(panel->timeline->maximum(), 89);
    EXPECT_TRUE(panel->showing_label->text().contains("TEST 1 of 2")) << panel->showing_label->text().toStdString();

    panel->set_frame(24);
    EXPECT_EQ(panel->frame_spin->value(), 24);
    EXPECT_EQ(panel->timeline->value(), 24);
    EXPECT_EQ(panel->timestamp_edit->text().toStdString(), "0:00:01.000");
    EXPECT_TRUE(panel->detail_label->full_text().contains("Frame 24"));
    EXPECT_TRUE(panel->detail_label->full_text().contains("VMAF v0.6.1 90.24"))
        << panel->detail_label->full_text().toStdString();

    panel->set_frame(48);
    panel->cycle_distorted(-1);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "second");
    EXPECT_EQ(panel->frame_spin->value(), 48);
    EXPECT_TRUE(panel->showing_label->text().contains("TEST 2 of 2"));
    EXPECT_TRUE(panel->detail_label->full_text().contains("VMAF v0.6.1 80.48"));
    // The video watched stays chosen when its scores go (Recalculate), as
    // when they come: its entry's identity changes, its row does not.
    panel->set_runs({scored("first", 90.0, 120), unscored("second", 90)});
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "second");

    panel->timestamp_edit->setText("0:00:02.5");
    emit panel->timestamp_edit->editingFinished();
    EXPECT_EQ(panel->frame_spin->value(), 60);
    panel->timestamp_edit->setText("1e300");  // past the end: the last frame
    emit panel->timestamp_edit->editingFinished();
    EXPECT_EQ(panel->frame_spin->value(), 89);

    panel->set_runs({unscored("encode")});
    EXPECT_EQ(panel->video_combo->count(), 1);
    EXPECT_TRUE(panel->frame_spin->isEnabled());
    EXPECT_EQ(panel->frame_spin->maximum(), 119);
    EXPECT_TRUE(panel->detail_label->full_text().contains("No scores loaded"));
    EXPECT_FALSE(panel->detail_label->full_text().contains("VMAF"));
}

// A frame or time being typed is not written over by playback, which moved the seek boxes every tenth of a
// second: Enter could not go to it while playing. Enter goes there, also to the number the box held when the
// typing began; then the boxes follow playback again.
TEST_F(FramePanelTest, AFrameBeingTypedIsNotWrittenOverByPlayback) {
    const auto panel = make_panel("ffmpeg", PreviewColorMode::unmanaged);
    idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({playable(folder, "first")});
    panel->resize(1400, 900);
    panel->show();
    panel->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(panel.get()));
    QSpinBox* frame_box = panel->frame_spin;
    played_to(*panel, 10);
    ASSERT_EQ(frame_box->value(), 10);

    frame_box->setFocus(Qt::TabFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), frame_box);
    QTest::keyClick(frame_box, Qt::Key_A, Qt::ControlModifier);
    played_to(*panel, 11);  // a frame played between the selection and the digits: the selection stays
    QTest::keyClicks(frame_box, "70");
    played_to(*panel, 12);
    EXPECT_EQ(frame_box->text().toStdString(), "70");
    EXPECT_EQ(panel->timeline->value(), 12);
    QTest::keyClick(frame_box, Qt::Key_Return);
    EXPECT_EQ(frame_box->value(), 70);
    EXPECT_EQ(panel->timeline->value(), 70);
    // A modifier or lock key alone changes nothing in the box: it still
    // follows (Windows' SendKeys presses Num Lock around what it types).
    QTest::keyClick(frame_box, Qt::Key_NumLock);
    QTest::keyClick(frame_box, Qt::Key_Shift);
    played_to(*panel, 72);
    EXPECT_EQ(frame_box->text().toStdString(), "72");
    QTest::keyClick(frame_box, Qt::Key_A, Qt::ControlModifier);
    QTest::keyClicks(frame_box, "72");
    played_to(*panel, 80);
    QTest::keyClick(frame_box, Qt::Key_Return);
    EXPECT_EQ(panel->timeline->value(), 72);

    QLineEdit* time_box = panel->timestamp_edit;
    time_box->setFocus(Qt::TabFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), time_box);
    QTest::keyClick(time_box, Qt::Key_A, Qt::ControlModifier);
    played_to(*panel, 85);
    QTest::keyClicks(time_box, "0:03");
    played_to(*panel, 90);
    EXPECT_EQ(time_box->text().toStdString(), "0:03");
    QTest::keyClick(time_box, Qt::Key_Return);
    EXPECT_EQ(frame_box->value(), 72);
    EXPECT_EQ(time_box->text().toStdString(), "0:00:03.000");
    QTest::keyClick(time_box, Qt::Key_NumLock);
    played_to(*panel, 96);
    EXPECT_EQ(time_box->text().toStdString(), "0:00:04.000");
    panel->cancel();
}

// Issue #200: the Test video drop-down lists the whole names, and the title
// over the video shows the whole name where it fits; where it does not, the
// shortened one (Settings > Window > Video names), cut in the middle where
// that does not fit either. Neither sets the window's minimum width.
TEST_F(FramePanelTest, WholeNamesWhereTheyFit) {
    const auto panel = make_panel();
    // Two film-length names that differ only in their last character (test_names.h).
    std::string shared = test_names::stem(test_names::twins[0]).toStdString();
    shared.resize(shared.size() - 2);  // "... - Encode by Arden "
    panel->set_runs({scored(shared + "v1"), scored(shared + "v2")});
    EXPECT_EQ(panel->video_combo->itemText(0).toStdString(), shared + "v1");
    EXPECT_EQ(panel->video_combo->itemText(1).toStdString(), shared + "v2");
    const int short_names = [] {
        const auto named = make_panel();
        named->set_runs({scored("a"), scored("b")});
        return named->minimumSizeHint().width();
    }();
    EXPECT_EQ(panel->minimumSizeHint().width(), short_names);

    panel->resize(1800, 900);
    panel->show();
    panel->layout()->activate();
    QCoreApplication::processEvents();
    const QString whole = QString::fromUtf8("TEST 1 of 2 \xE2\x80\x94 ") + QString::fromStdString(shared + "v1");
    EXPECT_EQ(panel->showing_label->text(), whole);
    EXPECT_TRUE(panel->showing_label->toolTip().isEmpty());

    const QFontMetrics metrics = panel->showing_label->fontMetrics();
    const QString shortened = QString::fromUtf8("TEST 1 of 2 \xE2\x80\x94 \xE2\x80\xA6" "Arden v1");
    panel->showing_label->resize(metrics.horizontalAdvance(shortened) + 40, panel->showing_label->height());
    EXPECT_EQ(panel->showing_label->text(), shortened);
    EXPECT_EQ(panel->showing_label->toolTip(), whole);  // the whole name, on hover
    panel->showing_label->resize(metrics.horizontalAdvance(shortened) / 2, panel->showing_label->height());
    EXPECT_TRUE(panel->showing_label->text().contains(QChar(0x2026)));
    EXPECT_TRUE(panel->showing_label->text().startsWith("TEST")) << panel->showing_label->text().toStdString();
    EXPECT_TRUE(panel->showing_label->text().endsWith("v1")) << panel->showing_label->text().toStdString();
}

// The rows under the playback controls (the worst frames' when shown, and
// the loop's) are centred, as the rows above and below them are.
TEST_F(FramePanelTest, TheLoopRowIsCentred) {
    const auto panel = make_panel();
    panel->set_runs({scored("first"), scored("second")});
    panel->resize(1400, 900);
    panel->show();
    const auto centre_offset = [&panel](QWidget* first, QWidget* last) {
        panel->layout()->activate();
        QCoreApplication::processEvents();
        const int left = first->mapTo(panel.get(), QPoint(0, 0)).x();
        const int right = last->mapTo(panel.get(), QPoint(last->width(), 0)).x();
        return std::abs((left + right) / 2 - panel->width() / 2);
    };
    EXPECT_LE(centre_offset(panel->loop_checkbox, panel->loop_range_label), 2);
    ASSERT_EQ(panel->open_at("run:first", 10), FrameComparePanel::OpenAt::shown);
    panel->set_worst_list({"run:first", "vmaf", "VMAF", 2, std::nullopt, {{10, "40.00"}, {70, "50.00"}}}, 0);
    // The worst frames' line, and the loop's under it, each centred.
    EXPECT_LE(centre_offset(panel->worst_frames_choice, panel->next_worst_button), 2);
    EXPECT_LE(centre_offset(panel->loop_checkbox, panel->loop_range_label), 2);
    EXPECT_LT(panel->next_worst_button->mapTo(panel.get(), QPoint(0, 0)).y(),
              panel->loop_checkbox->mapTo(panel.get(), QPoint(0, 0)).y());
    panel->cycle_distorted(1);  // another scored video: its own worst frames' line, the loop's centred still
    EXPECT_LE(centre_offset(panel->loop_checkbox, panel->loop_range_label), 2);
}

// Issue #24: the Worst Frames tab's Worst frames list is stepped through
// while its video is shown; another scored video steps through its own, made
// here, worst first, not yet on one of them. Export frame as PNG without an
// export folder says where to choose one.
TEST_F(FramePanelTest, TheWorstFramesListIsSteppedThroughOnItsVideo) {
    const auto panel = make_panel();
    panel->set_runs({scored("first"), scored("second")});
    ASSERT_EQ(panel->open_at("run:first", 10), FrameComparePanel::OpenAt::shown);
    panel->set_worst_list({"run:first", "vmaf", "VMAF", 2, std::nullopt, {{10, "40.00"}, {70, "50.00"}}}, 0);
    EXPECT_TRUE(panel->worst_label->isVisibleTo(panel.get()));
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Worst 1 of 2: VMAF 40.00");
    EXPECT_FALSE(panel->previous_worst_button->isEnabled());
    EXPECT_TRUE(panel->next_worst_button->isEnabled());

    panel->next_worst_button->click();
    EXPECT_EQ(panel->frame_spin->value(), 70);
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Worst 2 of 2: VMAF 50.00");
    EXPECT_TRUE(panel->previous_worst_button->isEnabled());
    EXPECT_FALSE(panel->next_worst_button->isEnabled());

    panel->cycle_distorted(1);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "second");
    EXPECT_TRUE(panel->worst_label->isVisibleTo(panel.get()));
    // Its scores rising, one dip: "1 worst frame: VMAF v0.6.1".
    EXPECT_TRUE(panel->worst_label->text().startsWith("1 worst frame: VMAF"))
        << panel->worst_label->text().toStdString();
    EXPECT_FALSE(panel->previous_worst_button->isEnabled());
    EXPECT_TRUE(panel->next_worst_button->isEnabled());
    panel->set_frame(50);
    panel->next_worst_button->click();  // its worst: its first frame, its scores rising
    EXPECT_EQ(panel->frame_spin->value(), 0);
    EXPECT_TRUE(panel->worst_label->text().startsWith("Worst 1 of ")) << panel->worst_label->text().toStdString();
    panel->cycle_distorted(-1);  // back to the list handed over, where it was left
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Worst 2 of 2: VMAF 50.00");

    QString failure;
    QObject::connect(panel.get(), &FrameComparePanel::still_failed, [&failure](const QString& error) { failure = error; });
    panel->save_still_button->click();  // the frame pair's; no export folder is set
    EXPECT_EQ(failure.toStdString(), "No export folder: choose one in Settings.");
    EXPECT_TRUE(idle(*panel));
}

// The pair's metrics as pills over Previous / Next worst, for any scored
// pair: the one chosen is the one stepped through (its worst frames, worst
// first), marked on the timeline and first and bold in the frame's line. A
// choice is said (metric_chosen), to keep the other tabs in step; one made
// there (prefer_metric) is not said back. An unscored pair has neither.
TEST_F(FramePanelTest, ThePillsChooseTheMetricSteppedMarkedAndShownFirst) {
    const FrameComparisonEntry first = two_metrics();
    const auto panel = make_panel();
    QSignalSpy chosen(panel.get(), &FrameComparePanel::metric_chosen);
    panel->set_runs({first, unscored("second")});
    ASSERT_EQ(panel->open_at("run:first", 60), FrameComparePanel::OpenAt::shown);  // not a worst frame
    EXPECT_TRUE(panel->metric_row_->isVisibleTo(panel.get()));
    ASSERT_EQ(panel->metric_pills_->pills().size(), 2U);
    ASSERT_FALSE(panel->timeline->marks().empty());
    EXPECT_EQ(panel->timeline->marks().front(), 30);  // VMAF's, the first metric
    EXPECT_TRUE(panel->detail_label->text().contains("<b>VMAF")) << panel->detail_label->text().toStdString();
    panel->next_worst_button->click();
    EXPECT_EQ(panel->frame_spin->value(), 30);

    panel->metric_pills_->pills()[1]->click();  // PSNR
    ASSERT_EQ(chosen.count(), 1);
    EXPECT_EQ(chosen.front().front().value<std::string>(), "psnr");
    EXPECT_EQ(panel->timeline->marks().front(), 90);
    EXPECT_FALSE(panel->previous_worst_button->isEnabled());  // not yet on one of PSNR's
    const QString line = panel->detail_label->text();
    EXPECT_LT(line.indexOf("<b>PSNR"), line.indexOf("VMAF")) << line.toStdString();
    panel->next_worst_button->click();
    EXPECT_EQ(panel->frame_spin->value(), 90);

    panel->prefer_metric("vmaf");  // from another tab: not said back
    EXPECT_EQ(chosen.count(), 1);
    EXPECT_EQ(panel->timeline->marks().front(), 30);
    panel->set_worst_count(1);
    EXPECT_EQ(panel->timeline->marks(), std::vector<int>{30});
    // Ctrl+PgDn and Ctrl+PgUp (the window's) step the pills, as Metric Graphs' metrics.
    panel->show();
    QTabBar* stepped = ctrl_page_tabs_in(panel.get());
    ASSERT_EQ(stepped, panel->metric_bar_);
    step_tab(stepped, 1);
    ASSERT_EQ(chosen.count(), 2);
    EXPECT_EQ(chosen.back().front().value<std::string>(), "psnr");

    panel->cycle_distorted(1);  // unscored
    EXPECT_FALSE(panel->metric_row_->isVisibleTo(panel.get()));
    EXPECT_FALSE(panel->worst_row_->isVisibleTo(panel.get()));
    EXPECT_TRUE(panel->timeline->marks().empty());
    EXPECT_EQ(ctrl_page_tabs_in(panel.get()), nullptr);
    panel->cancel();
}

// Weak segments (the toggle, or its key, W unless changed): Previous / Next
// worst step through the segments in time order, each at its worst frame by
// the metric in the pills, the segments found by the profile's rules where
// none were handed over. The timeline marks those frames.
TEST_F(FramePanelTest, WeakSegmentsAreSteppedAtTheirWorstFrameByThePillsMetric) {
    const auto panel = make_panel();
    panel->set_segment_rules(SegmentRules{{{"psnr", '<', 46.0}}});  // every frame weak: one segment
    panel->set_runs({two_metrics()});
    panel->show();
    ASSERT_EQ(panel->open_at("run:first", 60), FrameComparePanel::OpenAt::shown);
    panel->viewer->setFocus();
    QTest::keyClick(panel->viewer, Qt::Key_W);
    ASSERT_TRUE(panel->segments_stepped());
    EXPECT_TRUE(panel->weak_segments_choice->isChecked());
    EXPECT_EQ(panel->worst_label->text().toStdString(), "1 weak segment");
    EXPECT_EQ(panel->timeline->marks(), std::vector<int>{30});  // VMAF's worst in it
    panel->next_worst_button->click();
    EXPECT_EQ(panel->frame_spin->value(), 30);
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Segment 1 of 1: frames 0\xE2\x80\x93" "119");
    panel->metric_pills_->pills()[1]->click();  // PSNR: its worst in the segment
    EXPECT_EQ(panel->timeline->marks(), std::vector<int>{90});
    panel->worst_frames_choice->click();
    EXPECT_FALSE(panel->segments_stepped());
    EXPECT_TRUE(panel->worst_label->text().contains("worst frame")) << panel->worst_label->text().toStdString();
    panel->cancel();
}

// The list follows the pair's scores: new scores under the same identity (a
// run's next piece, saved scores read) make it again, and a list handed over
// from the old scores is dropped. Stops past the tab's last frame (its
// shortest pair's) are left out, not marked at the end. A hand-over shows its
// metric without changing the one preferred for other pairs, and a drop-down
// with the focus keeps the kind's key (W), a letter it finds an item by.
TEST_F(FramePanelTest, TheWorstListFollowsNewScoresTheTabsEndAndThePreference) {
    const auto panel = make_panel();
    panel->prefer_metric("vmaf");
    panel->set_runs({two_metrics(), scored("second", 90.0, 120)});
    ASSERT_EQ(panel->open_at("run:first", 60), FrameComparePanel::OpenAt::shown);
    ASSERT_EQ(panel->timeline->marks().front(), 30);
    // The same identity, VMAF's dip moved to frame 50.
    FrameComparisonEntry rescored = two_metrics();
    auto moved = std::make_shared<ComparisonResult>(*rescored.scores);
    FrameMetricResult vmaf = *moved->metric_results.frame("vmaf");
    vmaf.values[30] = 90.0F;
    vmaf.values[50] = 40.0F;
    moved->metric_results.add(std::move(vmaf));
    rescored.scores = moved;
    panel->set_runs({rescored, scored("second", 90.0, 120)});
    EXPECT_EQ(panel->timeline->marks().front(), 50);

    // A hand-over of PSNR's list: shown on its pair, VMAF still preferred elsewhere.
    panel->set_worst_list({"run:first", "psnr", "PSNR", 2, std::nullopt, {{90, "20.00"}, {10, "45.00"}}}, 0);
    EXPECT_EQ(panel->timeline->marks().front(), 90);
    panel->cycle_distorted(1);
    EXPECT_TRUE(panel->worst_label->text().contains("VMAF")) << panel->worst_label->text().toStdString();
    panel->cycle_distorted(-1);
    EXPECT_EQ(panel->timeline->marks().front(), 90);  // the hand-over's, still
    // New scores for its pair: the hand-over, found in the old ones, is dropped.
    panel->set_runs({two_metrics(), scored("second", 90.0, 120)});
    EXPECT_EQ(panel->timeline->marks().front(), 30);  // VMAF's own list again

    // A shorter pair: the tab's frames end at its 60th; PSNR's worst (90) is past it.
    panel->set_runs({two_metrics(), scored("second", 90.0, 60)});
    panel->metric_pills_->pills()[1]->click();
    for (const int mark : panel->timeline->marks()) {
        EXPECT_LE(mark, panel->last_frame());
    }

    // W with the focus on the test video's drop-down: the drop-down's.
    panel->show();
    panel->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(panel.get()));
    panel->video_combo->setFocus();
    ASSERT_EQ(QApplication::focusWidget(), panel->video_combo);
    QTest::keyClick(panel->video_combo, Qt::Key_W);
    EXPECT_FALSE(panel->segments_stepped());
    panel->cancel();
}

// Weak segments stay where they were when the metric changes (the same
// segments, landed on by another metric's worst frame); a list of segments
// handed over is stepped through, said as a segment's (to keep Worst Frames'
// row), and the frame line's parts keep their three spaces in rich text.
TEST_F(FramePanelTest, WeakSegmentsKeepTheirPlaceAndAHandOverIsStepped) {
    const auto panel = make_panel();
    // Two segments: VMAF's dip at 30, PSNR's at 90.
    panel->set_segment_rules(SegmentRules{{{"vmaf", '<', 50.0}, {"psnr", '<', 30.0}}});
    panel->set_runs({two_metrics()});
    ASSERT_EQ(panel->open_at("run:first", 60), FrameComparePanel::OpenAt::shown);
    panel->set_segments_stepped(true);
    panel->next_worst_button->click();
    panel->next_worst_button->click();
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Segment 2 of 2: frames 90\xE2\x80\x93" "90");
    panel->metric_pills_->pills()[1]->click();  // PSNR
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Segment 2 of 2: frames 90\xE2\x80\x93" "90");
    EXPECT_FALSE(panel->next_worst_button->isEnabled());

    WorstFrameList handed{"run:first", "vmaf", "VMAF", 2, std::nullopt, {{30, "40.00", 30, 30}, {90, "90.00", 90, 90}}};
    handed.kind = WorstFrameList::Kind::segments;
    panel->set_worst_list(handed, 0);
    QSignalSpy shown(panel.get(), &FrameComparePanel::worst_stop_shown);
    panel->next_worst_button->click();
    ASSERT_EQ(shown.count(), 1);
    EXPECT_EQ(shown.front().at(2).toInt(), 90);
    EXPECT_TRUE(shown.front().at(3).toBool());  // a segment's
    EXPECT_TRUE(panel->detail_label->full_text().contains(QString::fromUtf8("   \xC2\xB7   ")))
        << panel->detail_label->full_text().toStdString();
}

// The stops are those before the tab's end as it is now: a shorter video added while the pair's scores stay
// takes those past it out (Next worst named them without going there), and removed again gives them back; the
// place is kept by its stop. So too a list made here, and weak segments.
TEST_F(FramePanelTest, TheWorstListFollowsTheTabsEnd) {
    const FrameComparisonEntry first = two_metrics();  // 120 frames, VMAF's dip at 30, PSNR's at 90
    const FrameComparisonEntry shorter = scored("short", 90.0, 60);
    const auto panel = make_panel();
    const auto said = [&panel] { return panel->worst_label->text().toStdString(); };
    panel->set_segment_rules(SegmentRules{{{"vmaf", '<', 50.0}, {"psnr", '<', 30.0}}});
    panel->set_runs({first});
    ASSERT_EQ(panel->open_at("run:first", 30), FrameComparePanel::OpenAt::shown);
    panel->set_worst_list({"run:first", "vmaf", "VMAF", 3, std::nullopt, {{100, "30.00"}, {30, "40.00"}, {80, "50.00"}}},
                          1);
    ASSERT_EQ(said(), "Worst 2 of 3: VMAF 40.00");
    panel->set_runs({first, shorter});
    EXPECT_EQ(said(), "Worst 1 of 1: VMAF 40.00");
    EXPECT_EQ(panel->timeline->marks(), std::vector<int>{30});
    panel->next_worst_button->click();
    EXPECT_EQ(said(), "Worst 1 of 1: VMAF 40.00");
    EXPECT_EQ(panel->frame_spin->value(), 30);
    panel->set_runs({first});
    EXPECT_EQ(said(), "Worst 2 of 3: VMAF 40.00");

    panel->metric_pills_->pills()[1]->click();  // PSNR: a list made here
    ASSERT_EQ(panel->timeline->marks().front(), 90);
    panel->set_runs({first, shorter});
    ASSERT_FALSE(panel->timeline->marks().empty());
    EXPECT_LT(panel->timeline->marks().front(), 60);
    panel->set_runs({first});
    EXPECT_EQ(panel->timeline->marks().front(), 90);

    panel->set_segments_stepped(true);
    panel->next_worst_button->click();
    ASSERT_EQ(said(), "Segment 1 of 2: frames 30\xE2\x80\x93" "30");
    panel->set_runs({first, shorter});
    EXPECT_EQ(said(), "Segment 1 of 1: frames 30\xE2\x80\x93" "30");
    panel->set_runs({first});
    EXPECT_EQ(said(), "Segment 1 of 2: frames 30\xE2\x80\x93" "30");

    // Shown, the rows whose files are gone (here all) no longer end it, but for the one shown.
    panel->set_runs({first, shorter});
    ASSERT_EQ(said(), "Segment 1 of 1: frames 30\xE2\x80\x93" "30");
    panel->show();
    EXPECT_EQ(said(), "Segment 1 of 2: frames 30\xE2\x80\x93" "30");
    panel->cancel();
}

// A list handed over whose stops are all past the tab's end gives way to the worst frames before it, and goes on
// where it was left once they are in it again. With none before the end either, the row says so, not that there are
// no scores or segments.
TEST_F(FramePanelTest, AListWhollyPastTheTabsEndGivesWayToTheFramesBeforeIt) {
    const FrameComparisonEntry first = two_metrics();  // 120 frames, VMAF's dip at 30, PSNR's at 90
    const FrameComparisonEntry shorter = scored("short", 90.0, 60);
    const auto panel = make_panel();
    const auto said = [&panel] { return panel->worst_label->text().toStdString(); };
    const std::string none = "None before the shortest video's end";
    panel->set_segment_rules(SegmentRules{{{"psnr", '<', 30.0}}});
    panel->set_runs({first});
    WorstFrameList handed{"run:first", "vmaf", "VMAF", 1, std::nullopt, {{100, "30.00"}, {110, "40.00"}}};
    panel->set_worst_list(handed, 1);
    panel->set_runs({first, shorter});
    EXPECT_EQ(said(), "1 worst frame: VMAF v0.6.1");
    panel->next_worst_button->click();
    EXPECT_EQ(said(), "Worst 1 of 1: VMAF v0.6.1 40.00");
    EXPECT_EQ(panel->frame_spin->value(), 30);
    panel->set_runs({first});
    EXPECT_EQ(said(), "Worst 2 of 2: VMAF 40.00");  // frame 110's

    handed.range = std::pair{95, 119};
    panel->set_worst_list(handed, 0);
    panel->set_runs({first, shorter});
    EXPECT_EQ(said(), none);
    EXPECT_FALSE(panel->next_worst_button->isEnabled());
    panel->set_segments_stepped(true);  // PSNR's at 90
    EXPECT_EQ(said(), none);
    panel->set_runs({first});
    EXPECT_EQ(said(), "1 weak segment");
    panel->set_segment_rules(SegmentRules{{{"psnr", '<', 1.0}}});
    EXPECT_EQ(said(), "No weak segments by the rules");
}

// Previous / Next worst in a list handed over keep its place by the stop, not by its index: the list stepped
// through has the stops past the tab's last frame dropped, so an index into it named another stop of the list
// handed over once it was made again from it (another test video and back): "Worst 1 of 2" for frame 50.
TEST_F(FramePanelTest, AHandedListKeepsItsPlaceWhereStopsPastTheEndWereDropped) {
    const auto panel = make_panel();
    panel->set_runs({scored("first"), scored("second", 90.0, 60)});  // the tab's frames end at 59
    ASSERT_EQ(panel->open_at("run:first", 10), FrameComparePanel::OpenAt::shown);
    // Worst first: frame 100 is past the tab's end.
    panel->set_worst_list({"run:first", "vmaf", "VMAF", 3, std::nullopt, {{100, "30.00"}, {10, "40.00"}, {50, "50.00"}}},
                          1);
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Worst 1 of 2: VMAF 40.00");
    panel->next_worst_button->click();
    ASSERT_EQ(panel->frame_spin->value(), 50);
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Worst 2 of 2: VMAF 50.00");
    panel->cycle_distorted(1);
    panel->cycle_distorted(-1);  // back to the list handed over, where it was left
    EXPECT_EQ(panel->frame_spin->value(), 50);
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Worst 2 of 2: VMAF 50.00");
}

// The tab's last frame is playback's: the shortest of the pairs that play, and of the pair shown. A row that
// can't play (its file gone; a resolution test) ended the tab at its own length while another pair played on
// past it, the frame box, time and scores held at that end. Shown, it ends the tab at its length.
TEST_F(FramePanelTest, TheTabsLastFrameIsThePlayablePairsAndTheShownPairs) {
    const auto panel = make_panel("ffmpeg", PreviewColorMode::unmanaged);
    idle_view(*panel);
    const test::Folder folder;
    FrameComparisonEntry gone = playable(folder, "gone", 60);
    std::filesystem::remove(gone.comparison.distorted_info.path);
    FrameComparisonEntry resized = playable(folder, "resized", 80);
    resized.comparison.resample_target = ResampleTarget{1280, "720p"};
    panel->resize(1400, 900);
    panel->show();
    panel->set_runs({playable(folder, "first"), gone, resized, playable(folder, "second")});
    EXPECT_EQ(panel->last_frame(), 119);
    panel->cycle_distorted(1);  // the missing file's row, shown
    EXPECT_EQ(panel->last_frame(), 59);
    panel->cycle_distorted(1);  // the resolution test's
    EXPECT_EQ(panel->last_frame(), 79);
    panel->cycle_distorted(1);
    EXPECT_EQ(panel->last_frame(), 119);
    EXPECT_EQ(panel->open_at("row:first", 100), FrameComparePanel::OpenAt::shown);
    EXPECT_EQ(panel->open_at("row:gone", 100), FrameComparePanel::OpenAt::past_end);
    panel->cancel();
}

// A test video picked with the mouse from its drop-down gives the focus back to the tab's controls, as a click
// on the timeline does: left on the drop-down, S picked the next entry starting with "s" (another test video)
// instead of showing the source. So does its list closed with Esc. A keyboard user who tabbed to the drop-down
// keeps the focus there.
TEST_F(FramePanelTest, AMousePickInADropDownGivesTheKeysBackToTheTab) {
    keyboard::install();
    const auto panel = make_panel("ffmpeg", PreviewColorMode::unmanaged);
    idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({playable(folder, "first"), playable(folder, "second"), playable(folder, "svt")});
    panel->resize(1400, 900);
    panel->show();
    panel->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(panel.get()));
    QComboBox* combo = panel->video_combo;

    // The keyboard: tabbed to, an arrow picks; the focus stays. (First: on macOS's offscreen platform no window
    // is active after a drop-down's list closes, and the focus is shown only in the active window.)
    combo->setFocus(Qt::TabFocusReason);
    QApplication::processEvents();
    ASSERT_TRUE(keyboard::focus_visible());
    QTest::keyClick(combo, Qt::Key_Down);
    QApplication::processEvents();
    EXPECT_EQ(combo->currentText().toStdString(), "second");
    EXPECT_EQ(QApplication::focusWidget(), combo);
    keyboard::set_focus_visible(false);

    // The mouse: the list opened by a click, an entry clicked. (The list ignores a release within a
    // double-click's time of opening: none here.)
    QStyleHints* hints = QGuiApplication::styleHints();
    const int double_click = hints->mouseDoubleClickInterval();
    hints->setMouseDoubleClickInterval(0);
    QTest::mouseClick(combo, Qt::LeftButton);
    QAbstractItemView* list = combo->view();
    ASSERT_TRUE(list->isVisible());
    QApplication::processEvents();
    const QPoint first = list->visualRect(list->model()->index(0, 0)).center();
    QTest::mousePress(list->viewport(), Qt::LeftButton, Qt::NoModifier, first);
    QTest::mouseRelease(list->viewport(), Qt::LeftButton, Qt::NoModifier, first);
    hints->setMouseDoubleClickInterval(double_click);
    QApplication::processEvents();
    ASSERT_EQ(combo->currentText().toStdString(), "first");
    EXPECT_FALSE(list->isVisible());
#ifdef __APPLE__
    // macOS's offscreen platform leaves no window active once the list has closed: the panel's own focus.
    QWidget* focus = panel->window()->focusWidget();
#else
    QWidget* focus = QApplication::focusWidget();
#endif
    EXPECT_EQ(focus, panel->play_button);
    ASSERT_NE(focus, nullptr);
    QTest::keyPress(focus, Qt::Key_S);
    EXPECT_TRUE(showing_source(*panel));
    EXPECT_EQ(combo->currentText().toStdString(), "first");
    QTest::keyRelease(focus, Qt::Key_S);
    EXPECT_FALSE(showing_source(*panel));

    // The list opened by a click and closed with Esc, nothing picked: the focus goes back as well. It stayed on
    // the drop-down.
    QTest::mouseClick(combo, Qt::LeftButton);
    ASSERT_TRUE(list->isVisible());
    QApplication::processEvents();
    QTest::keyClick(list, Qt::Key_Escape);
    QApplication::processEvents();
    EXPECT_FALSE(list->isVisible());
    EXPECT_EQ(combo->currentText().toStdString(), "first");
#ifdef __APPLE__
    focus = panel->window()->focusWidget();
#else
    focus = QApplication::focusWidget();
#endif
    EXPECT_EQ(focus, panel->play_button);
    panel->cancel();
}

// Previous worst and Next worst have keys (Page Up and Page Down unless
// changed), named in their tooltips, and can be given to a mouse gesture,
// though none is by default. Each steps as its button does, only on the
// list's video, and once for a held key; the test video's drop-down with
// the focus doesn't keep the key.
TEST_F(FramePanelTest, TheWorstFramesAreSteppedThroughByKeysAndAMouseChoice) {
    const auto panel = make_panel();
    panel->set_runs({scored("first"), scored("second")});
    panel->show();
    ASSERT_EQ(panel->open_at("run:first", 10), FrameComparePanel::OpenAt::shown);
    panel->set_worst_list({"run:first", "vmaf", "VMAF", 3, std::nullopt, {{10, "40.00"}, {40, "45.00"}, {70, "50.00"}}},
                          0);
    panel->viewer->setFocus();
    QTest::keyClick(panel->viewer, Qt::Key_PageDown);
    EXPECT_EQ(panel->frame_spin->value(), 40);
    QKeyEvent held(QEvent::KeyPress, Qt::Key_PageDown, Qt::NoModifier, QString(), true);
    QApplication::sendEvent(panel->viewer, &held);
    EXPECT_EQ(panel->frame_spin->value(), 40);
    QKeyEvent repeated(QEvent::KeyPress, Qt::Key_Period, Qt::NoModifier, QStringLiteral("."), true);
    QApplication::sendEvent(panel->viewer, &repeated);
    EXPECT_EQ(panel->frame_spin->value(), 41);  // the next frame: a held key repeats it
    // With the focus on the test video's drop-down, the key steps the list,
    // not the drop-down to the other video.
    panel->activateWindow();  // else nothing has the focus offscreen
    ASSERT_TRUE(QTest::qWaitForWindowActive(panel.get()));
    panel->video_combo->setFocus();
    ASSERT_EQ(QApplication::focusWidget(), panel->video_combo);
    QTest::keyClick(panel->video_combo, Qt::Key_PageUp);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "first");
    EXPECT_EQ(panel->frame_spin->value(), 10);
    EXPECT_EQ(panel->worst_label->text().toStdString(), "Worst 1 of 3: VMAF 40.00");
    panel->viewer->setFocus();
    const QString page_down = QKeySequence(Qt::Key_PageDown).toString(QKeySequence::NativeText);
    EXPECT_TRUE(panel->next_worst_button->toolTip().endsWith("Shortcut: " + page_down))
        << panel->next_worst_button->toolTip().toStdString();
    EXPECT_TRUE(panel->next_worst_button->toolTip().startsWith("Steps through the worst frame"));

    for (const MouseGesture& gesture : mouse_gestures()) {
        EXPECT_NE(std::string_view(gesture.default_action), "previous_worst") << gesture.id;
        EXPECT_NE(std::string_view(gesture.default_action), "next_worst") << gesture.id;
    }
    ASSERT_EQ(parse_mouse_bindings(R"({"forward": "next_worst", "back": "previous_worst"})").size(), 2U);
    use_bindings({}, parse_mouse_bindings(R"({"forward": "next_worst", "back": "previous_worst"})"));
    const auto press = [&panel](Qt::MouseButton button) {
        const QPointF at = panel->viewer->rect().center();
        QMouseEvent event(QEvent::MouseButtonPress, at, panel->viewer->mapToGlobal(at), button, button,
                          Qt::NoModifier);
        QApplication::sendEvent(panel->viewer, &event);
    };
    press(Qt::ForwardButton);
    press(Qt::ForwardButton);
    EXPECT_EQ(panel->frame_spin->value(), 70);
    press(Qt::BackButton);
    EXPECT_EQ(panel->frame_spin->value(), 40);
    // On another scored video, its own worst frames: no going back to the
    // list's video.
    panel->cycle_distorted(1);
    press(Qt::ForwardButton);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "second");
    EXPECT_EQ(panel->frame_spin->value(), 0);  // its worst
    // An unscored one has none: the keys and gestures do nothing there.
    panel->set_runs({scored("first"), unscored("second")});  // "second" still shown
    ASSERT_EQ(panel->video_combo->currentText().toStdString(), "second");
    panel->set_frame(5);
    press(Qt::ForwardButton);
    QTest::keyClick(panel->viewer, Qt::Key_PageDown);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "second");
    EXPECT_EQ(panel->frame_spin->value(), 5);
    use_bindings({}, {});
    panel->cancel();
}

// Loop stays as it was left: the window gives it back (set_loop_on, without
// saying it changed), and a tick or untick is said, to save. It was
// forgotten at every start, though its seconds were kept.
TEST_F(FramePanelTest, LoopIsKeptAsItWasLeft) {
    const auto panel = make_panel();
    std::vector<bool> said;
    QObject::connect(panel.get(), &FrameComparePanel::loop_changed, [&said](bool on) { said.push_back(on); });
    panel->set_loop_on(true);
    EXPECT_TRUE(panel->loop_checkbox->isChecked());
    EXPECT_TRUE(said.empty());
    panel->loop_checkbox->setChecked(false);
    panel->loop_checkbox->setChecked(true);
    EXPECT_EQ(said, (std::vector<bool>{false, true}));

    // Saved with the settings, and read back.
    const test::Folder folder;
    Settings settings;
    settings.compare_loop = true;
    ASSERT_EQ(settings.save_to(folder / "settings.json"), std::nullopt);
    EXPECT_TRUE(Settings::load_from(folder / "settings.json").compare_loop);
    EXPECT_FALSE(Settings{}.compare_loop);  // off until ticked
}

// Loop ticked at the video's last frame, shown: playback stopped there
// plays the loop again (restart_loop_at_end), and its jump back, played with
// FFmpeg as here, says at once that playback is stopped, which called it
// again, and again, until the stack ran out (the window closed). Now the
// loop starts again once.
TEST_F(FramePanelTest, LoopingAtTheLastFrameStartsTheLoopOnce) {
    // Played with FFmpeg (the unmanaged preview), its decoders stand-ins.
    const auto panel = make_panel("ffmpeg", PreviewColorMode::unmanaged);
    idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});  // a pair that plays, frames 0 to 119
    panel->set_loop_seconds(1.0, 1.0);
    panel->set_loop_on(true);
    panel->set_frame(119);
    panel->resize(1400, 900);
    panel->show();  // stopped at the last frame: the loop plays again, once
    QCoreApplication::processEvents();
    EXPECT_TRUE(panel->loop_checkbox->isChecked());
    EXPECT_TRUE(panel->video_view->playback_requested());  // the loop playing
}

#ifdef __APPLE__
// Hiding the app (Cmd+H) pauses playback, also at the last frame with Loop
// ticked, where a stop plays the loop again; Play plays on.
TEST_F(FramePanelTest, HidingTheAppPausesPlayback) {
    const auto panel = make_panel("ffmpeg", PreviewColorMode::unmanaged);
    idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});
    panel->set_loop_on(true);
    panel->set_frame(119);
    panel->resize(1400, 900);
    panel->show();
    QCoreApplication::processEvents();
    ASSERT_TRUE(panel->video_view->playback_requested());
    panel->set_frame(119);
    CFNotificationCenterPostNotification(CFNotificationCenterGetLocalCenter(),
                                         CFSTR("NSApplicationDidHideNotification"), nullptr, nullptr, true);
    EXPECT_FALSE(panel->video_view->playback_requested());
    panel->play_button->click();
    EXPECT_TRUE(panel->video_view->playback_requested());
}
#endif

// The loop's seconds are to the millisecond, and beside each its frames at
// the pair's frame rate: either sets the other, and the seconds are saved.
TEST_F(FramePanelTest, TheLoopIsSetInSecondsOrFrames) {
    const auto panel = make_panel();
    panel->set_loop_seconds(1.0, 0.5);
    EXPECT_FALSE(panel->loop_before_frames_spin->isEnabled());  // no pair: no frame rate
    EXPECT_EQ(panel->loop_before_spin->decimals(), 3);
    EXPECT_DOUBLE_EQ(panel->loop_before_spin->singleStep(), 0.1);

    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});  // 24 fps
    EXPECT_EQ(panel->loop_before_frames_spin->value(), 24);
    EXPECT_EQ(panel->loop_after_frames_spin->value(), 12);
    EXPECT_EQ(panel->loop_before_frames_spin->isEnabled(), panel->loop_before_spin->isEnabled());

    QSignalSpy saved(panel.get(), &FrameComparePanel::loop_seconds_changed);
    panel->loop_before_frames_spin->setValue(30);
    EXPECT_DOUBLE_EQ(panel->loop_before_spin->value(), 1.25);
    ASSERT_EQ(saved.count(), 1);
    EXPECT_DOUBLE_EQ(saved.at(0).at(0).toDouble(), 1.25);
    EXPECT_DOUBLE_EQ(saved.at(0).at(1).toDouble(), 0.5);
    panel->loop_after_frames_spin->setValue(1);
    EXPECT_DOUBLE_EQ(panel->loop_after_spin->value(), 0.042);  // 1/24 s, to the millisecond
    EXPECT_EQ(loop_start(48, panel->loop_after_spin->value(), 24.0), 47);  // still the one frame
    panel->loop_after_spin->setValue(0.125);
    EXPECT_EQ(panel->loop_after_frames_spin->value(), 3);
}

// Advanced info is a panel, not a tooltip: opened on its button, its text
// selectable, Copy putting all of it on the clipboard, and kept up to date
// while it is open (playback's status changes as it plays).
TEST_F(FramePanelTest, AdvancedInfoIsAPanelToSelectAndCopy) {
    const auto panel = make_panel();
    panel->set_runs({scored("encode")});
    playback::Native status;
    status.presenter = "Direct3D 11";
    status.test.emplace().decoder = "libvvdec";
    EXPECT_EQ(playback_status(*panel, status).toStdString(), "Paused \xC2\xB7 Test: CPU decode");
    panel->advanced_info_button->click();  // opened on its press
    auto* info = panel->findChild<TextPanel*>();
    ASSERT_NE(info, nullptr);
    EXPECT_TRUE(info->isVisible());
    EXPECT_EQ(info->text(), panel->advanced_info_text());
    EXPECT_TRUE(info->text().contains("Direct3D 11\n")) << info->text().toStdString();  // a line each
    const auto* text = info->findChild<QLabel*>(QStringLiteral("panelText"));
    ASSERT_NE(text, nullptr);
    EXPECT_TRUE(text->textInteractionFlags().testFlag(Qt::TextSelectableByMouse));
    EXPECT_TRUE(text->textInteractionFlags().testFlag(Qt::TextSelectableByKeyboard));

    status.playing = true;
    status.test->pixel_format = QStringLiteral("P416_16LE");
    playback_status(*panel, status);  // changed while open
    EXPECT_TRUE(info->text().contains("P416_16LE"));
    EXPECT_TRUE(info->text().startsWith("Playing\n")) << info->text().toStdString();
    const QString kept = QApplication::clipboard()->text();  // the developer's, put back after
    info->copy_button()->click();
    const QString copied = QApplication::clipboard()->text();
    QApplication::clipboard()->setText(kept);
    EXPECT_EQ(copied, info->text());
    info->close();
}

// Issue #204: without a soundtrack, the status line says so, and why, while
// Audio is ticked (it said so only in Advanced info, and the log not at all);
// a missing soundtrack is not an error of the pictures', which would show
// the whole status.
TEST_F(FramePanelTest, NoSoundIsSaidWithWhyWhileAudioIsTicked) {
    const auto panel = make_panel();
    panel->set_runs({scored("encode")});
    playback::Native silent;
    silent.no_sound = {playback::NoSound::Kind::other,
                       "the reference's audio could not be read: Invalid data found when processing input"};
    panel->audio_checkbox->setChecked(true);
    EXPECT_EQ(playback_status(*panel, silent).toStdString(),
              "Paused \xC2\xB7 No sound: the reference's audio could not be read: Invalid data found when processing "
              "input");
    // Advanced info has every part, the reason among them.
    EXPECT_TRUE(panel->advanced_info_text().contains("the reference's audio could not be read"))
        << panel->advanced_info_text().toStdString();
    panel->audio_checkbox->setChecked(false);
    EXPECT_EQ(playback_status(*panel, silent).toStdString(), "Paused");
    panel->audio_checkbox->setChecked(true);
    playback::Native heard;
    heard.playing = true;
    EXPECT_EQ(playback_status(*panel, heard).toStdString(), "Playing");
}

// What FFmpeg says of a file is shown as it said it, the word "distorted" in its path too: the status's own
// "distorted" was replaced by "test" in all of it, and the path shown was no file's.
TEST_F(FramePanelTest, AFailedVideosPathIsShownAsItIs) {
    const auto panel = make_panel();
    panel->set_runs({scored("encode")});
    const std::string shown = "Selected video failed: Error opening input file C:/clips/distorted/encode.mkv.";
    const playback::Failed failed{std::nullopt, "Error opening input file C:/clips/distorted/encode.mkv."};
    EXPECT_EQ(playback_status(*panel, failed).toStdString(), shown);
    EXPECT_EQ(panel->advanced_info_text().toStdString(), shown);
}

// Why the pair shown can't be played (its file gone, Space pressed) goes with that pair: it stayed beside the
// next one, in the frame line and in Advanced info, until Play.
TEST_F(FramePanelTest, WhyOneVideoCannotPlayIsNotSaidOfAnother) {
    const auto panel = make_panel("no-ffmpeg-here", PreviewColorMode::unmanaged);  // FFmpeg playback
    VideoCompareView& view = idle_view(*panel);
    const test::Folder folder;
    const FrameComparisonEntry gone = playable(folder, "gone");
    std::filesystem::remove(gone.comparison.distorted_info.path);
    panel->set_runs({playable(folder, "there"), gone, unscored("gone too")});
    panel->show();
    QCoreApplication::processEvents();
    view.set_playing(false);  // paused, as leaving it pauses it: its status is the same when it is back
    const QString line = playback_status(*panel);
    const QString details = panel->advanced_info_text();
    for (const int steps : {1, 2}) {  // back to the pair that plays; on to another that can't
        SCOPED_TRACE(steps);
        panel->cycle_distorted(1);
        press_play(*panel);
        EXPECT_TRUE(panel->advanced_info_text().contains("Video file is missing"))
            << panel->advanced_info_text().toStdString();
        panel->cycle_distorted(steps == 1 ? -1 : 1);
        EXPECT_EQ(panel->advanced_info_text().toStdString(), details.toStdString());
        EXPECT_EQ(playback_status(*panel).toStdString(), line.toStdString());
    }
    panel->cancel();
}

// Another test video that can't be played is named by its number in the tab, with the rows that don't play (a
// resolution test) counted, and also once scores came for it, which give its entry another identity. A row gone
// meanwhile is not named.
TEST_F(FramePanelTest, AFailedVideoIsNamedByItsNumberInTheTab) {
    const auto panel = make_panel("no-ffmpeg-here", PreviewColorMode::unmanaged);  // FFmpeg playback
    VideoCompareView& view = idle_view(*panel);
    const test::Folder folder;
    FrameComparisonEntry resolution = playable(folder, "resolution");
    resolution.comparison.resample_target.emplace();
    const FrameComparisonEntry shown = playable(folder, "shown");
    FrameComparisonEntry failing = playable(folder, "failing");
    panel->set_runs({shown, resolution, failing});
    panel->show();
    QCoreApplication::processEvents();

    failing.identity = "run:failing";
    panel->set_runs({shown, resolution, failing});  // scored; what plays goes on
    emit view.status_changed(playback::Failed{2, "device lost"});  // the second of the two that play
    EXPECT_EQ(playback_status(*panel).toStdString(), "Video 3 could not play: device lost");

    panel->set_runs({shown, resolution});
    emit view.status_changed(playback::Idle{});
    emit view.status_changed(playback::Failed{2, "device lost"});
    EXPECT_EQ(playback_status(*panel).toStdString(), "Paused");
    panel->cancel();
}

// Play and Pause keep the status's details in the frame line: with FFmpeg
// playback it read a bare "Playing" once Play was pressed, the "No sound"
// shown before it gone until the status changed.
TEST_F(FramePanelTest, PlayAndPauseKeepTheStatusDetailsInTheFrameLine) {
    const auto panel = make_panel("no-ffmpeg-here", PreviewColorMode::unmanaged);  // FFmpeg playback
    VideoCompareView& view = idle_view(*panel);
    const test::Folder folder;
    FrameComparisonEntry silent = tagged(folder, "bt709", "bt709");
    silent.comparison.source_info.has_audio = false;
    panel->set_runs({silent});
    panel->audio_checkbox->setChecked(true);
    panel->show();  // played once shown
    QCoreApplication::processEvents();
    ASSERT_EQ(shown_page(*panel), &view);
    const std::string no_sound = " \xC2\xB7 No audio track";  // the reason in full in Advanced info
    for (const bool playing : {true, false, true}) {
        view.set_playing(playing);
        ASSERT_EQ(view.playback_requested(), playing);
        EXPECT_EQ(playback_status(*panel).toStdString(), (playing ? "Playing" : "Paused") + no_sound);
        EXPECT_TRUE(panel->detail_label->full_text().contains(playback_status(*panel)))
            << panel->detail_label->full_text().toStdString();
    }
    panel->cancel();
}

// Issue #201: the loop's row says what it loops, as a sentence: the frame
// it loops around, each side's seconds and frames, and the frames it plays,
// which the timeline shades while Loop is ticked. Unticked, the row stays,
// greyed. Export frame as PNG is with the frame controls, not in this row.
TEST_F(FramePanelTest, TheLoopRowSaysWhatItLoops) {
    // Played with FFmpeg (the Unmanaged preview), its decoders stand-ins:
    // the row alone is looked at.
    const auto panel = make_panel("no-ffmpeg-here", PreviewColorMode::unmanaged);
    idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});  // a pair that plays, 24 fps, frames 0 to 119
    panel->set_loop_seconds(1.0, 1.0);
    panel->set_frame(10);
    EXPECT_EQ(panel->loop_checkbox->text().toStdString(), "Loop around frame 10:");
    const std::string dash = "\xE2\x80\x93";
    EXPECT_EQ(panel->loop_range_label->text().toStdString(), "(looping frames 0" + dash + "34)");  // cut short at 0
    EXPECT_TRUE(panel->loop_before_spin->toolTip().contains("before frame 10 "));
    EXPECT_FALSE(panel->loop_before_spin->isEnabled());  // unticked: greyed, no band
    EXPECT_FALSE(panel->timeline->band());
    panel->loop_checkbox->setChecked(true);
    EXPECT_TRUE(panel->loop_before_spin->isEnabled());
    EXPECT_TRUE(panel->loop_after_frames_spin->isEnabled());
    EXPECT_EQ(panel->timeline->band(), (std::optional<std::pair<int, int>>{{0, 34}}));
    const int box_width = laid_out_width(panel->loop_checkbox);
    const int range_width = laid_out_width(panel->loop_range_label);
    panel->set_frame(60);  // another frame gone to: the loop around it
    // The row keeps its width, so the centred row doesn't move.
    EXPECT_EQ(laid_out_width(panel->loop_checkbox), box_width);
    EXPECT_EQ(laid_out_width(panel->loop_range_label), range_width);
    EXPECT_EQ(panel->loop_checkbox->text().toStdString(), "Loop around frame 60:");
    EXPECT_EQ(panel->loop_range_label->text().toStdString(), "(looping frames 36" + dash + "84)");
    EXPECT_EQ(panel->timeline->band(), (std::optional<std::pair<int, int>>{{36, 84}}));
    EXPECT_EQ(loop_frames(60, 1.0, 1.0, 24.0, 119), (std::pair<long long, long long>{36, 84}));
    // The videos shorter now (runs replaced): the loop's centre comes down
    // with the frame, so the row names no frame past the end.
    FrameComparisonEntry shorter = tagged(folder, "bt709", "bt709");
    shorter.comparison.frame_count = 50;
    panel->set_runs({shorter});
    EXPECT_EQ(panel->loop_checkbox->text().toStdString(), "Loop around frame 49:");
    EXPECT_EQ(panel->loop_range_label->text().toStdString(), "(looping frames 25" + dash + "48)");
    // At the end: a frame before the last, where playback stops.
    EXPECT_EQ(loop_frames(119, 1.0, 1.0, 24.0, 119), (std::pair<long long, long long>{95, 118}));
    // A band is drawn at least a few pixels wide: a frame of a long video's.
    BandSlider slider(Qt::Horizontal);
    slider.setRange(0, 172'000);
    slider.resize(800, 24);
    slider.set_band(std::pair(86'000, 86'001));
    EXPECT_GE(slider.band_rect().width(), BandSlider::min_band_px);
    slider.set_band(std::nullopt);
    EXPECT_TRUE(slider.band_rect().isEmpty());
    // The frame pair's save button at the top card's right end, after Advanced info.
    EXPECT_EQ(panel->save_still_button->parentWidget(), panel->advanced_info_button->parentWidget());
}

// #216: in a font whose digits differ in width, as macOS's, the loop's row
// still keeps its width at every frame. It was sized for the last frame's
// number, the largest but not the widest: "108" is wider than "119", so at
// frame 108 the tick box grew and the centred row moved.
TEST_F(FramePanelTest, TheLoopRowKeepsItsWidthInAFontWithUnevenDigits) {
    const UnevenDigitsFont uneven;
    const QString& family = uneven.family;
    if (family.isEmpty()) {
        GTEST_SKIP() << "no font with digits of different widths found";
    }
    const auto panel = make_panel("no-ffmpeg-here", PreviewColorMode::unmanaged);
    idle_view(*panel);
    // Unhinted, as macOS draws text: the digits' advances are fractions of
    // a pixel, so a width summed from separately rounded measurements comes
    // out a pixel apart from one frame to the next.
    QFont font(family);
    font.setPixelSize(13);
    font.setHintingPreference(QFont::PreferNoHinting);
    panel->setFont(font);
    const QFontMetrics metrics(panel->loop_checkbox->font());
    ASSERT_GT(metrics.horizontalAdvance("108"), metrics.horizontalAdvance("119"));  // the case to catch
    const QFontMetricsF exact(panel->loop_checkbox->font());
    EXPECT_NE(exact.horizontalAdvance("1"), std::round(exact.horizontalAdvance("1")));  // fractional, as on a Mac
    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});  // 24 fps, frames 0 to 119
    panel->set_frame(10);
    const int box_width = laid_out_width(panel->loop_checkbox);
    const int range_width = laid_out_width(panel->loop_range_label);
    for (const int frame : {60, 108, 119, 0, 88}) {
        panel->set_frame(frame);
        EXPECT_EQ(laid_out_width(panel->loop_checkbox), box_width) << "frame " << frame;
        EXPECT_EQ(laid_out_width(panel->loop_range_label), range_width) << "frame " << frame;
    }
}

// Played by FFmpeg on the CPU, in SDR, after another way of decoding failed
// (a PC with no usable GPU), the status line says only that it plays: FFmpeg's
// error and the rest are Advanced info's. Taken for an error, they filled
// two or three lines. And it is said in the window's language.
TEST_F(FramePanelTest, AWayThatFailedBeforeTheOnePlayingIsNotShownAsAnError) {
    const auto panel = make_panel();
    panel->set_runs({scored("encode")});
    playback::Ffmpeg played;
    played.test = playback::FfmpegDecoding{
        PlaybackProcessing::cpu, "[Vulkan @ 000001f0e85327c0] Instance creation failure: VK_ERROR_INCOMPATIBLE_DRIVER"};
    played.instead_of_native = true;
    EXPECT_EQ(playback_status(*panel, played).toStdString(), "Paused");
    EXPECT_TRUE(panel->advanced_info_text().contains("retry: [Vulkan @ 000001f0e85327c0] Instance creation failure"))
        << panel->advanced_info_text().toStdString();
    struct InEnglishAfter {
        ~InEnglishAfter() { set_language("en"); }
    } english;
    ASSERT_EQ(set_language("de").toStdString(), "de");
    EXPECT_EQ(playback_status(*panel, played).toStdString(), "Pausiert");
}

// Holding S shows the source, letting go the test video again.
TEST_F(FramePanelTest, HoldingSShowsTheSource) {
    const auto panel = make_panel();
    panel->set_runs({scored("encode")});
    panel->show();
    panel->viewer->setFocus();
    QTest::keyPress(panel->viewer, Qt::Key_S);
    EXPECT_TRUE(showing_source(*panel));
    EXPECT_TRUE(panel->showing_label->text().startsWith("SOURCE")) << panel->showing_label->text().toStdString();
    QTest::keyRelease(panel->viewer, Qt::Key_S);
    EXPECT_FALSE(showing_source(*panel));
    EXPECT_TRUE(panel->showing_label->text().startsWith("TEST"));
    // A part of the panel hiding while it is held (a frame's text as the frame
    // arrives) leaves it held; let go with Shift down, it ends all the same.
    QTest::keyPress(panel->viewer, Qt::Key_S);
    panel->video_combo->hide();
    EXPECT_TRUE(showing_source(*panel));
    QTest::keyRelease(panel->viewer, Qt::Key_S, Qt::ShiftModifier);
    EXPECT_FALSE(showing_source(*panel));
    // Shift let go too: QTest keeps the application's modifiers as its key
    // events left them, and a Shift still down makes the next test's
    // selectRow() a Shift-click (SavedResultsPanel's selection came back
    // empty after this test).
    QTest::keyRelease(panel->viewer, Qt::Key_Shift);
    EXPECT_EQ(QGuiApplication::keyboardModifiers(), Qt::NoModifier);
    panel->cancel();
}

// Arriving at Video Compare (Worst Frames' double-click, Metric Graphs'
// "Show frame in Video Compare", Ctrl+4, a click on its tab) puts the focus
// on its controls, at Play, where S shows the source. Qt gave the page back
// the focus it had when it was left: the video, once clicked. The tab bar
// keeps the focus its arrows moved.
TEST_F(FramePanelTest, ArrivingFocusesTheControlsNotTheVideo) {
    auto rig = make_panel();  // made before the window, which deletes the tab
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* tabs = new QuietTabWidget;
    layout->addWidget(tabs);
    auto* list = new QLineEdit;  // Worst Frames' list, in its place
    tabs->addTab(list, "Worst Frames");
    FrameComparePanel* panel = rig.panel.release();
    VideoCompareView& view = idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});  // a pair that plays
    tabs->addTab(panel, "Video Compare");
    window.resize(1400, 900);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    const auto arrive = [&] {
        QCoreApplication::processEvents();
        return QApplication::focusWidget();
    };

    // The video clicked, then Worst Frames by its key (Ctrl+3), and a row of
    // it double-clicked.
    tabs->setCurrentIndex(1);
    arrive();
    ASSERT_EQ(shown_page(*panel), &view);
    view.setFocus(Qt::MouseFocusReason);
    tabs->setCurrentIndex(0);
    list->setFocus(Qt::MouseFocusReason);
    ASSERT_EQ(panel->open_at("row:hdr", 30), FrameComparePanel::OpenAt::shown);
    tabs->setCurrentIndex(1);
    EXPECT_EQ(arrive(), panel->play_button);
    QTest::keyPress(QApplication::focusWidget(), Qt::Key_S);
    EXPECT_TRUE(showing_source(*panel));
    QTest::keyRelease(QApplication::focusWidget(), Qt::Key_S);
    EXPECT_FALSE(showing_source(*panel));

    // A click on the tab, which leaves nothing focused on other pages.
    QTest::mouseClick(tabs->tabBar(), Qt::LeftButton, {}, tabs->tabBar()->tabRect(0).center());
    QTest::mouseClick(tabs->tabBar(), Qt::LeftButton, {}, tabs->tabBar()->tabRect(1).center());
    EXPECT_EQ(arrive(), panel->play_button);

    // The arrows on the tab bar: it keeps the focus, for the next tab.
    tabs->setCurrentIndex(0);
    tabs->tabBar()->setFocus(Qt::TabFocusReason);
    QTest::keyClick(tabs->tabBar(), Qt::Key_Right);
    EXPECT_EQ(tabs->currentIndex(), 1);
    EXPECT_EQ(arrive(), tabs->tabBar());
    panel->cancel();
}

// The mouse's gestures (Settings > Shortcuts, their defaults) on the playing
// video: a click given the source shows it, the wheel steps a frame. On FFmpeg's
// surface, and on native playback's, made as each pair plays natively, after
// the panel looked at the view's children: on that one none did anything.
TEST_F(FramePanelTest, TheMouseGesturesWorkOnEitherPlaybacksVideo) {
    const auto panel = make_panel();
    VideoCompareView& view = idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});  // a pair that plays
    panel->resize(1400, 900);
    panel->show();
    QCoreApplication::processEvents();
    ASSERT_EQ(shown_page(*panel), &view);
    // The click given the source (it has nothing by default) and nothing on
    // the double-click, so that it acts at once rather than once a
    // double-click can no longer follow; the rest the defaults.
    use_bindings({}, {{"click", "show_source"}, {"double_click", ""}});
    const auto check = [&](QWidget* surface, const char* name) {
        SCOPED_TRACE(name);
        ASSERT_NE(surface, nullptr);
        QTest::mouseClick(surface, Qt::LeftButton, Qt::NoModifier, surface->rect().center());
        EXPECT_TRUE(showing_source(*panel));
        QTest::mouseClick(surface, Qt::LeftButton, Qt::NoModifier, surface->rect().center());
        EXPECT_FALSE(showing_source(*panel));
        const int frame = panel->frame_spin->value();
        const QPointF at = surface->rect().center();
        QWheelEvent down(at, surface->mapToGlobal(at), QPoint(), QPoint(0, -120), Qt::NoButton, Qt::NoModifier,
                         Qt::NoScrollPhase, false);
        QApplication::sendEvent(surface, &down);
        EXPECT_EQ(panel->frame_spin->value(), frame + 1);
    };
    QWidget* software = nullptr;
    for (auto* surface : view.findChildren<StreamSurface*>()) {
        software = surface->isVisible() ? surface : software;
    }
    check(software, "FFmpeg's surface");
#ifdef VML_NATIVE_PLAYBACK
    // Made by the native pool as it starts (native_pool.cpp), over the view.
    auto* native = new PairedFrameWidget(&view);
    native->setGeometry(view.rect());
    native->show();
    native->raise();
    check(native, "native playback's surface");
#endif
    use_bindings({}, {});
    panel->cancel();
}

// With the default gestures (click: nothing, double-click: 100%), a click or
// a double-click on the playing video leaves it playing: Play/Pause is Space
// and the Pause button's, not the mouse's. A click given the source shows it
// at once, and a double-click hides it again before it zooms.
TEST_F(FramePanelTest, AClickLeavesPlaybackAloneAndADoubleClickUndoesTheSource) {
    const auto panel = make_panel();
    VideoCompareView& view = idle_view(*panel);
    const test::Folder folder;
    panel->set_runs({tagged(folder, "bt709", "bt709")});  // a pair that plays
    panel->resize(1400, 900);
    panel->show();
    QCoreApplication::processEvents();
    ASSERT_EQ(shown_page(*panel), &view);
    QWidget* surface = nullptr;
    for (auto* shown : view.findChildren<StreamSurface*>()) {
        surface = shown->isVisible() ? shown : surface;
    }
    ASSERT_NE(surface, nullptr);
    const QPointF at = surface->rect().center();
    const auto send = [&](QEvent::Type type, Qt::MouseButtons buttons) {
        QMouseEvent event(type, at, surface->mapToGlobal(at), Qt::LeftButton, buttons, Qt::NoModifier);
        QApplication::sendEvent(surface, &event);
    };
    const auto click = [&] {
        send(QEvent::MouseButtonPress, Qt::LeftButton);
        send(QEvent::MouseButtonRelease, Qt::NoButton);
    };
    const auto double_click = [&] {
        click();
        send(QEvent::MouseButtonDblClick, Qt::LeftButton);
        send(QEvent::MouseButtonRelease, Qt::NoButton);
    };

    panel->play_button->click();
    ASSERT_TRUE(view.playback_requested());
    click();
    EXPECT_TRUE(view.playback_requested());
    double_click();
    EXPECT_TRUE(view.playback_requested());
    EXPECT_EQ(zoom(*panel).factor, 1.0);

    use_bindings({}, {{"click", "show_source"}});
    click();
    EXPECT_TRUE(showing_source(*panel));  // no event loop run: not the timer's
    click();
    EXPECT_FALSE(showing_source(*panel));
    double_click();
    EXPECT_FALSE(showing_source(*panel));
    EXPECT_FALSE(zoom(*panel).factor);  // back to fitted
    EXPECT_TRUE(view.playback_requested());

    // The click given Play/Pause (so the double-click nothing): it pauses
    // on the release, at once (no event loop run: not the timer's), and a
    // drag (panning a zoomed frame) leaves the video playing.
    use_bindings({}, {{"click", "play_pause"}, {"double_click", ""}});
    send(QEvent::MouseButtonPress, Qt::LeftButton);
    EXPECT_TRUE(view.playback_requested());  // not on the press
    send(QEvent::MouseButtonRelease, Qt::NoButton);
    EXPECT_FALSE(view.playback_requested());
    click();
    EXPECT_TRUE(view.playback_requested());
    send(QEvent::MouseButtonPress, Qt::LeftButton);
    const QPointF moved = at + QPointF(QApplication::startDragDistance() + 1, 0);
    QMouseEvent dropped(QEvent::MouseButtonRelease, moved, surface->mapToGlobal(moved), Qt::LeftButton, Qt::NoButton,
                        Qt::NoModifier);
    QApplication::sendEvent(surface, &dropped);
    EXPECT_TRUE(view.playback_requested());
    // Two quick clicks as Windows sends them (the second press comes as a
    // double-click only): each one toggles.
    click();
    EXPECT_FALSE(view.playback_requested());
    send(QEvent::MouseButtonDblClick, Qt::LeftButton);
    EXPECT_FALSE(view.playback_requested());  // not on the press
    send(QEvent::MouseButtonRelease, Qt::NoButton);
    EXPECT_TRUE(view.playback_requested());
    use_bindings({}, {});
    panel->cancel();
}

// A click on the timeline leaves the arrow keys switching the test video:
// it takes no focus from the mouse, and the focus in the frame box (whose
// arrows would move its cursor) goes to the controls.
TEST_F(FramePanelTest, AClickOnTheTimelineLeavesTheArrowsSwitchingTheVideo) {
    const auto panel = make_panel();
    panel->set_runs({scored("first"), scored("second")});
    panel->resize(1400, 900);
    panel->show();
    panel->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(panel->window()));
    ASSERT_EQ(panel->open_at("run:first", 0), FrameComparePanel::OpenAt::shown);
    QSlider* timeline = panel->timeline;
    const auto press_the_handle = [&] {
        QStyleOptionSlider option;
        option.initFrom(timeline);
        option.orientation = timeline->orientation();
        option.minimum = timeline->minimum();
        option.maximum = timeline->maximum();
        option.sliderPosition = timeline->sliderPosition();
        option.sliderValue = timeline->value();
        option.subControls = QStyle::SC_All;
        const QRect handle =
            timeline->style()->subControlRect(QStyle::CC_Slider, &option, QStyle::SC_SliderHandle, timeline);
        QTest::mouseClick(timeline, Qt::LeftButton, Qt::NoModifier, handle.center());
    };
    for (QWidget* focus : {static_cast<QWidget*>(panel->viewer), static_cast<QWidget*>(panel->frame_spin)}) {
        SCOPED_TRACE(focus == panel->frame_spin ? "the frame box" : "the video");
        panel->video_combo->setCurrentIndex(0);
        focus->setFocus(Qt::MouseFocusReason);
        ASSERT_EQ(QApplication::focusWidget(), focus);
        press_the_handle();
        QWidget* now = QApplication::focusWidget();
        EXPECT_NE(now, timeline);
        EXPECT_NE(now, panel->frame_spin);
        ASSERT_NE(now, nullptr);
        QTest::keyClick(now, Qt::Key_Right);
        EXPECT_EQ(panel->video_combo->currentText().toStdString(), "second");
    }
    panel->cancel();
}

// The metric pills keep the arrows they step through the metrics with, as the
// window's tab bar does: Right on them switched the test video.
TEST_F(FramePanelTest, TheArrowsOnThePillsStepTheMetricNotTheVideo) {
    const auto panel = make_panel();
    QSignalSpy chosen(panel.get(), &FrameComparePanel::metric_chosen);
    panel->set_runs({two_metrics(), unscored("second")});
    panel->resize(1400, 900);
    panel->show();
    panel->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(panel->window()));
    ASSERT_EQ(panel->open_at("run:first", 60), FrameComparePanel::OpenAt::shown);
    panel->metric_pills_->setFocus(Qt::TabFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), panel->metric_pills_);
    QTest::keyClick(panel->metric_pills_, Qt::Key_Right);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "first");
    ASSERT_EQ(chosen.count(), 1);
    EXPECT_EQ(chosen.front().front().value<std::string>(), "psnr");
    panel->cancel();
}

// Keys typed in another window of the app's (a menu, a panel, a dialog that
// was there when the tab was first shown) are that window's: Right in the
// title bar's Theme menu switched the test video instead of opening Light look.
// Hold to see the source's release still counts there.
TEST_F(FramePanelTest, KeysInTheWindowsMenusAreNotTheTabs) {
    const auto panel = make_panel();
    auto* menu = new QMenu(panel.get());  // a popup of the window's, before the tab is shown
    menu->addAction(QStringLiteral("Light"));
    panel->set_runs({scored("first"), scored("second")});
    panel->resize(1400, 900);
    panel->show();
    panel->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(panel->window()));
    ASSERT_EQ(panel->open_at("run:first", 0), FrameComparePanel::OpenAt::shown);
    QTest::keyClick(menu, Qt::Key_Right);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "first");
    // S held in the window and let go over a popup opened meanwhile, which
    // takes the release and deactivates nothing: the showing still ends.
    // Over one made after the tab was first shown too (a drop-down's list),
    // whose letters the held key's repeats are not.
    auto* later = new QMenu(panel.get());
    QAction* s_item = later->addAction(QStringLiteral("&Swap"));
    bool swapped = false;
    QObject::connect(s_item, &QAction::triggered, [&swapped] { swapped = true; });
    for (QMenu* popup : {menu, later}) {
        QTest::keyPress(panel->viewer, Qt::Key_S);
        ASSERT_TRUE(showing_source(*panel));
        QKeyEvent repeat(QEvent::KeyPress, Qt::Key_S, Qt::NoModifier, QStringLiteral("s"), true);
        QApplication::sendEvent(popup, &repeat);
        QTest::keyRelease(popup, Qt::Key_S);
        EXPECT_FALSE(showing_source(*panel)) << (popup == menu ? "made before" : "made after");
    }
    EXPECT_FALSE(swapped);
    // In the window itself the key is still the tab's.
    QTest::keyClick(panel->viewer, Qt::Key_Right);
    EXPECT_EQ(panel->video_combo->currentText().toStdString(), "second");
    panel->cancel();
}

// The Audio tooltip names Hold to see the source by the key in use (it named
// S, the default, whatever the key), and by its name with no key.
TEST_F(FramePanelTest, TheAudioTooltipNamesTheSourcesKeyInUse) {
    const auto panel = make_panel();
    const auto tip = [&panel] { return panel->audio_checkbox->toolTip(); };
    EXPECT_TRUE(tip().contains("across S and")) << tip().toStdString();
    use_bindings({{"show_source", {QKeySequence(Qt::Key_K)}}}, {});
    EXPECT_TRUE(tip().contains("across K and")) << tip().toStdString();
    use_bindings({{"show_source", {}}}, {});
    EXPECT_TRUE(tip().contains("across \"" + action_text("show_source") + "\" and")) << tip().toStdString();
    use_bindings({}, {});
    panel->cancel();
}

// Display-aware playback says how the display shows HDR: on macOS whether it
// is an HDR or an SDR display, never Windows' HDR setting or D3D11; on Windows
// as before.
TEST_F(FramePanelTest, TheColourStatusNamesTheSystemsHdr) {
    const test::Folder folder;
    const auto panel = make_panel();
    const auto status = [&](const std::string& transfer, const std::string& primaries,
                            const platform::DisplayHdrInfo& display) {
        panel->set_runs({tagged(folder, transfer, primaries)});
        return colour_status(*panel, display).toStdString();
    };
#ifdef __APPLE__
    const platform::DisplayHdrInfo xdr = platform::display_hdr_from_edr(16.0, "Built-in Retina Display");
    const platform::DisplayHdrInfo sdr = platform::display_hdr_from_edr(1.0, "GP01");
    const std::vector<std::pair<std::string, std::string>> shown{
        {status("smpte2084", "bt2020", xdr),
         "Video playback \xC2\xB7 HDR10 / PQ \xC2\xB7 HDR display \xC2\xB7 native 10-bit Metal presentation \xC2\xB7 "
         "tone mapping off"},
        {status("arib-std-b67", "bt2020", xdr),
         "Video playback \xC2\xB7 HLG \xC2\xB7 HDR display \xC2\xB7 native 10-bit Metal presentation \xC2\xB7 tone "
         "mapping off"},
        {status("bt709", "bt2020", xdr),
         "Video playback \xC2\xB7 BT.2020 wide-gamut input \xC2\xB7 HDR display \xC2\xB7 native 10-bit Metal "
         "presentation"},
        {status("smpte2084", "bt2020", sdr),
         "Video playback \xC2\xB7 HDR10 / PQ \xC2\xB7 HDR \xE2\x86\x92 SDR preview \xC2\xB7 SDR display"},
    };
    for (const auto& [text, expected] : shown) {
        EXPECT_EQ(text, expected);
        EXPECT_EQ(text.find("Windows"), std::string::npos) << text;
        EXPECT_EQ(text.find("D3D11"), std::string::npos) << text;
    }
    EXPECT_EQ(panel->color_mode_combo->toolTip().toStdString().find("Windows"), std::string::npos);
#else
    platform::DisplayHdrInfo on;
    on.hdr_enabled = true;
    platform::DisplayHdrInfo off;
    off.hdr_enabled = false;
    EXPECT_EQ(status("smpte2084", "bt2020", on),
              "Video playback \xC2\xB7 HDR10 / PQ \xC2\xB7 Windows HDR on \xC2\xB7 native 10-bit D3D11 presentation "
              "\xC2\xB7 tone mapping off");
    EXPECT_EQ(status("bt709", "bt2020", on),
              "Video playback \xC2\xB7 BT.2020 wide-gamut input \xC2\xB7 Windows HDR on \xC2\xB7 native 10-bit D3D11 "
              "presentation");
    EXPECT_EQ(status("smpte2084", "bt2020", off),
              "Video playback \xC2\xB7 HDR10 / PQ \xC2\xB7 HDR \xE2\x86\x92 SDR preview \xC2\xB7 Windows HDR off");
#endif
    EXPECT_EQ(status("smpte2084", "bt2020", platform::DisplayHdrInfo{}),
              "Video playback \xC2\xB7 HDR10 / PQ \xC2\xB7 HDR \xE2\x86\x92 SDR preview \xC2\xB7 display HDR state "
              "unavailable");
    panel->cancel();
}

// Fitted by default; a zoom chosen. A drop-down only, which took typing (text
// typed over "Fit to window"): every zoom the zoom keys step to is an entry.
TEST_F(FramePanelTest, TheZoomFitsByDefaultAndIsChosenFromEveryZoomThereIs) {
    const auto panel = make_panel();
    EXPECT_FALSE(zoom(*panel).factor);
    EXPECT_EQ(panel->zoom_combo->currentText().toStdString(), "Fit to window");
    EXPECT_FALSE(panel->zoom_combo->isEditable());
    ASSERT_EQ(panel->zoom_combo->count(), static_cast<int>(zoom_steps.size()) + 1);
    for (std::size_t step = 0; step < zoom_steps.size(); ++step) {
        EXPECT_EQ(panel->zoom_combo->itemData(static_cast<int>(step) + 1).toDouble(), zoom_steps[step]);
    }
    const int index = panel->zoom_combo->findData(1.0);
    panel->zoom_combo->setCurrentIndex(index);
    emit panel->zoom_combo->activated(index);
    EXPECT_EQ(zoom(*panel).factor, 1.0);
    EXPECT_EQ(panel->zoom_combo->currentText().toStdString(), "100%");
    EXPECT_EQ(percent_text(0.125).toStdString(), "12.5%");
}

// A frame larger than the view is dragged; a fitted one is not.
TEST_F(FramePanelTest, AZoomedStillFrameIsDraggedAndAFittedOneIsNot) {
    Zoom zoom;
    FrameView viewer(zoom);
    viewer.resize(400, 200);
    viewer.show();
    QImage image(800, 400, QImage::Format_RGB32);
    image.fill(0);
    viewer.set_image(image);
    const double ratio = viewer.devicePixelRatioF();
    const auto drag = [&viewer](QPoint from, QPoint to) {
        QTest::mousePress(&viewer, Qt::LeftButton, Qt::NoModifier, from);
        QTest::mouseMove(&viewer, to);
        QTest::mouseRelease(&viewer, Qt::LeftButton, Qt::NoModifier, to);
    };
    drag({200, 100}, {150, 100});
    EXPECT_EQ(zoom.centre, (std::pair<double, double>{0.5, 0.5}));  // fitted: nothing to move
    zoom.factor = 1.0;
    viewer.zoom_changed();
    EXPECT_EQ(viewer.cursor().shape(), Qt::OpenHandCursor);
    drag({200, 100}, {150, 100});
    EXPECT_NEAR(zoom.centre.first, 0.5 + 50 * ratio / 800, 1e-9);
}

// With nothing to compare, Video Compare's screen is the theme's, not a black
// slab in a light window; around a frame, and while one loads, it is pure
// black, as a film's bars are (video_surround.h), not dark gray.
TEST_F(FramePanelTest, TheScreenIsTheThemesWhenEmptyAndBlackAroundAFrame) {
    Zoom zoom;
    FrameView viewer(zoom);
    QPalette light = viewer.palette();
    light.setColor(QPalette::Window, QColor("#f3f3f3"));
    viewer.setPalette(light);
    viewer.resize(400, 200);
    viewer.show();
    const auto corner = [&viewer] { return viewer.grab().toImage().pixelColor(1, 1); };

    viewer.show_empty("Select a source video and add a test video to compare their frames.");
    EXPECT_EQ(corner(), QColor("#f3f3f3"));
    viewer.set_message("Loading test frame 12\xE2\x80\xA6", false);  // a frame loading: the video's screen
    EXPECT_EQ(corner(), QColor(0, 0, 0));
    viewer.show_empty("again");
    QImage frame(100, 100, QImage::Format_RGB32);  // fitted, with room either side of it
    frame.fill(QColor("#808080"));
    viewer.set_image(frame);
    EXPECT_EQ(corner(), QColor(0, 0, 0));
}

// A pair keeps its identity while its frames change: its black bars found, its scaling edited, another reference
// chosen. The frames kept from before were shown again (the uncropped one extracted while the bars were looked for
// stayed on screen, while the line no longer said anything was pending): they must be extracted again. A side whose
// frame is the same is kept.
TEST_F(FramePanelTest, AFrameKeptIsNotShownOnceWhatItIsMadeFromChanges) {
    using Sides = std::vector<std::string>;
    const auto with_frames_kept = [](const FrameComparisonEntry& entry) {
        auto panel = make_panel();
        panel->set_runs({entry});
        QImage image(1280, 720, QImage::Format_RGB32);
        image.fill(Qt::red);
        cache_frame(*panel, FrameSide::source, image);
        cache_frame(*panel, FrameSide::distorted, image);
        EXPECT_EQ(kept(*panel), (Sides{"source", "distorted"}));
        return panel;
    };
    // The 1080p source scaled down to the 720p encode's size, which is not
    // scaled.
    const FrameComparisonEntry pair = unscored("encode");
    {
        SCOPED_TRACE("black bars found");
        FrameComparisonEntry entry = pair;
        entry.comparison.auto_crop_pending = true;
        const auto panel = with_frames_kept(entry);
        crops_found(*panel, entry, {CropBox{1920, 816, 0, 132}, CropBox{1280, 544, 0, 88}});
        EXPECT_FALSE(panel->current_entry()->comparison.auto_crop_pending);
        EXPECT_EQ(kept(*panel), Sides{});
        EXPECT_EQ(current_image(*panel), nullptr) << "the uncropped frame stands for the cropped one";
    }
    {
        SCOPED_TRACE("scaling edited");
        const auto panel = with_frames_kept(pair);
        FrameComparisonEntry edited = pair;
        edited.comparison.scale_algorithm = "bilinear";
        panel->set_runs({edited});
        EXPECT_EQ(kept(*panel), Sides{"distorted"});
    }
    {
        SCOPED_TRACE("another reference");
        const auto panel = with_frames_kept(pair);
        FrameComparisonEntry other = pair;
        other.comparison.source_info.path = "another source.mkv";
        panel->set_runs({other});
        EXPECT_EQ(kept(*panel), Sides{"distorted"});
    }
}

// A pair keeps its identity when another reference is chosen. The bars found against the old one were kept for it (a 4K
// reference's 3360x1600 crop applied to a 1080p one, which FFmpeg refuses): they must be looked for again. The pair's
// own files again, and they are known.
TEST_F(FramePanelTest, TheBlackBarsFoundAgainstOneReferenceAreNotUsedWithAnother) {
    const auto panel = make_panel();
    FrameComparisonEntry pair = unscored("encode");
    pair.comparison.auto_crop_pending = true;
    panel->set_runs({pair});
    const DetectedCrops found{CropBox{1920, 816, 0, 132}, CropBox{1280, 544, 0, 88}};
    crops_found(*panel, pair, found);
    const auto crops = [&panel] {
        const FrameComparison& shown = panel->current_entry()->comparison;
        return std::pair(shown.source_crop, shown.distorted_crop);
    };
    EXPECT_EQ(crops(), std::pair(found.source, found.distorted));

    FrameComparisonEntry other = pair;
    other.comparison.source_info.path = "another source.mkv";
    panel->set_runs({other});
    EXPECT_TRUE(panel->current_entry()->comparison.auto_crop_pending);
    EXPECT_EQ(crops(), (std::pair<std::optional<CropBox>, std::optional<CropBox>>{}));

    panel->set_runs({pair});
    EXPECT_EQ(crops(), std::pair(found.source, found.distorted));
}

// Another pair shown cancels the black-bar detection of the pair left: each
// read both videos, and stepping through pairs left one per pair passed,
// which past the pool's limit held up the saved scores' lookups. The pair
// shown keeps its own.
TEST_F(FramePanelTest, ABlackBarDetectionEndsWhenItsPairIsNoLongerShown) {
    const auto panel = make_panel();
    FrameComparisonEntry first = unscored("first");
    FrameComparisonEntry second = unscored("second");
    first.comparison.auto_crop_pending = true;
    second.comparison.auto_crop_pending = true;
    panel->set_runs({first, second});
    const CancelToken left = detecting(*panel, first);
    panel->cycle_distorted(1);
    ASSERT_EQ(panel->video_combo->currentText().toStdString(), "second");
    EXPECT_TRUE(left.cancelled());
    EXPECT_FALSE(under_way(*panel, first)) << "shown again, it detects anew";

    const CancelToken shown = detecting(*panel, second);
    panel->set_frame(24);
    EXPECT_FALSE(shown.cancelled());
    EXPECT_TRUE(under_way(*panel, second));
}

// ---------------------------------------------------------------------------
// Found by an independent review of step 2 (2026-12-01).

// A frame kept is keyed by the pair, the reference's frame number and what the
// picture is made from, but not by the leads: after the row's lead changes
// (lined up by content while the tab is open, or Options > Lead edited), the
// test video's picture kept for frame N is another frame of it, and must not
// be shown again.
TEST_F(FramePanelTest, Review2AFrameKeptIsNotShownOnceTheLeadChanges) {
    using Sides = std::vector<std::string>;
    const FrameComparisonEntry pair = unscored("encode");
    auto panel = make_panel();
    panel->set_runs({pair});
    QImage image(1280, 720, QImage::Format_RGB32);
    image.fill(Qt::red);
    cache_frame(*panel, FrameSide::source, image);
    cache_frame(*panel, FrameSide::distorted, image);
    ASSERT_EQ(kept(*panel), (Sides{"source", "distorted"}));
    FrameComparisonEntry lined_up = pair;
    lined_up.comparison.leads.test = 36;  // the same pair, now with a test lead
    panel->set_runs({lined_up});
    EXPECT_EQ(kept(*panel), Sides{"source"})
        << "the test video's frame 0 is still shown for the reference's frame 0, which is now its frame 36";
}

// A result scored with a reference lead of 48: its frames are the reference's
// 48 to 167 (120 pairs). The panel's last frame must be 167.
TEST_F(FramePanelTest, Review2AScoredPairWithAReferenceLeadReachesItsLastFrame) {
    auto result = std::make_shared<ComparisonResult>();
    result->source_info = video("source.mkv", 1920, 1080, 168);
    result->distorted_info = video("early.mkv", 1920, 1080, 120);
    result->fps = 24.0;
    result->compared_frame_count = 120;
    result->leads.source = 48;
    FrameMetricResult vmaf;
    vmaf.key = "vmaf";
    for (int frame = 48; frame < 168; ++frame) {
        vmaf.frame.push_back(frame);
        vmaf.time.push_back(frame / 24.0);
        vmaf.values.push_back(90.0F);
    }
    result->metric_results.add(std::move(vmaf));
    const auto panel = make_panel();
    panel->set_runs({{"run:early", QStringLiteral("early"), FrameComparison::from_result(*result), result,
                      "row:early"}});
    EXPECT_EQ(panel->frame_spin->maximum(), 167) << "the last 48 scored frames cannot be reached";
    panel->set_frame(167);
    EXPECT_EQ(panel->frame_spin->value(), 167);
}


// Play / Pause: its text in the button's own font (Segoe UI Symbol, which
// has no bold, chipped the triangle in VML Modern's semibold primary button)
// and its symbol drawn beside it, in the text's colour; another symbol for
// each state, greyed when it is disabled.
TEST(FrameCompare, PlayPauseDrawsItsSymbolInTheButtonsFont) {
    PlayPauseButton button;
    QFont semibold = button.font();
    semibold.setWeight(QFont::DemiBold);
    button.setFont(semibold);
    EXPECT_EQ(button.text(), "Play");
    EXPECT_NE(button.font().family(), "Segoe UI Symbol");
    EXPECT_EQ(button.font().weight(), QFont::DemiBold);
    ASSERT_FALSE(button.icon().isNull());
    const QSize size = button.iconSize();
    EXPECT_GE(size.height(), 8);
    const QImage play = button.icon().pixmap(size).toImage();
    button.set_playing(true);
    EXPECT_EQ(button.text(), "Pause");
    EXPECT_TRUE(button.playing());
    const QImage pause = button.icon().pixmap(size).toImage();
    EXPECT_NE(play, pause);
    // The colour of the text, at the middle of the first bar.
    const QColor text = button.palette().color(QPalette::Active, QPalette::ButtonText);
    const QColor drawn = pause.pixelColor(pause.width() * 25 / 100, pause.height() / 2);
    EXPECT_EQ(drawn.rgb(), text.rgb());
    const QImage disabled = button.icon().pixmap(size, QIcon::Disabled).toImage();
    EXPECT_EQ(disabled.pixelColor(disabled.width() * 25 / 100, disabled.height() / 2).rgb(),
              button.palette().color(QPalette::Disabled, QPalette::ButtonText).rgb());
}

// Frame pairs at times...: the times are read as the Timestamp box reads
// them, a time given twice is saved once, and one that is not a time, or is
// past the frames compared, is named and nothing is saved. Saving runs in
// the background, its Close a Stop meanwhile; a pair that can't be made
// stops it, named by its place in the list.
TEST_F(FramePanelTest, FramePairsAtTimesAreCheckedThenSaved) {
    auto panel = make_panel();
    panel->set_runs({unscored("first")});  // 120 frames at 24 fps: 5 s
    ASSERT_NE(panel->current_entry(), nullptr);
    StillsAtTimesDialog dialog(*panel, panel.host);
    dialog.times()->setPlainText(QStringLiteral("1, 0:02.5\n1"));
    const std::optional<std::vector<StillPair>> pairs = dialog.pairs();
    ASSERT_TRUE(pairs);
    ASSERT_EQ(pairs->size(), 2U);
    EXPECT_EQ((*pairs)[0].pair_frame, 24);
    EXPECT_EQ((*pairs)[1].pair_frame, 60);
    dialog.times()->setPlainText(QStringLiteral("1, 1:60"));
    EXPECT_FALSE(dialog.pairs());
    EXPECT_TRUE(dialog.status()->text().contains("1:60")) << dialog.status()->text().toStdString();
    EXPECT_TRUE(dialog.status()->text().contains("Seconds must be below 60"));
    dialog.times()->setPlainText(QStringLiteral("6"));
    EXPECT_FALSE(dialog.pairs());
    EXPECT_TRUE(dialog.status()->text().contains("past the end")) << dialog.status()->text().toStdString();

    // The videos aren't there: the first pair fails, and says so.
    const test::Folder folder;
    dialog.folder()->setText(QString::fromStdString(platform::path_text(folder.path())));
    dialog.times()->setPlainText(QStringLiteral("1, 2"));
    QSignalSpy failed(panel.get(), &FrameComparePanel::still_failed);
    QSignalSpy finished(panel.get(), &FrameComparePanel::stills_finished);
    dialog.save();
    EXPECT_FALSE(dialog.save_button()->isEnabled());
    EXPECT_EQ(dialog.close_button()->text().toStdString(), "Stop");
    // Its end, not only the failure: the saving's thread says the failure, then ends, and the dialog is
    // usable again only at its end (stills_finished), which may come a moment after the failure is shown.
    ASSERT_TRUE(QTest::qWaitFor([&finished] { return finished.count() == 1; }, 5000));
    ASSERT_EQ(failed.count(), 1);
    EXPECT_TRUE(failed.front().front().toString().startsWith("Pair 1 of 2: "))
        << failed.front().front().toString().toStdString();
    EXPECT_EQ(dialog.close_button()->text().toStdString(), "Close");
    EXPECT_EQ(dialog.status()->text(), failed.front().front().toString());
    EXPECT_TRUE(QTest::qWaitFor([&panel] { return idle(*panel); }, 5000));

    // Stopped at once, perhaps before it started: whether it failed or never ran, the dialog is usable again
    // (left saving, its Close would only ever stop, and it could not be closed).
    dialog.save();
    dialog.reject();  // Stop
    ASSERT_TRUE(QTest::qWaitFor([&panel] { return idle(*panel); }, 5000));
    QCoreApplication::processEvents();
    EXPECT_TRUE(dialog.save_button()->isEnabled());
    EXPECT_EQ(dialog.close_button()->text().toStdString(), "Close");
}

// Frame pairs at times' Load from file: a UTF-16 file is not read, said
// until a file is; a BOM file's times follow those in the box. The status
// line's room is kept, so its line coming or going moves nothing.
TEST_F(FramePanelTest, FramePairsAtTimesLoadsAFileWithoutMovingAnything) {
    auto panel = make_panel();
    panel->set_runs({unscored("first")});
    StillsAtTimesDialog dialog(*panel, panel.host);
    dialog.resize(900, dialog.sizeHint().height());
    dialog.show();
    QCoreApplication::processEvents();
    auto* load = dialog.findChild<QPushButton*>(QStringLiteral("stillsLoad"));
    auto* size = dialog.findChild<QComboBox*>(QStringLiteral("stillsSize"));
    ASSERT_NE(load, nullptr);
    ASSERT_NE(size, nullptr);
    const auto places = [&] {
        return std::vector<QRect>{load->geometry(), size->geometry(), dialog.folder()->geometry(),
                                  dialog.times()->geometry()};
    };
    const std::vector<QRect> before = places();

    const test::Folder folder;
    std::ofstream(folder.path() / "u16.txt", std::ios::binary).write("\xFF\xFE" "1\0", 4);
    std::ofstream(folder.path() / "bom.txt", std::ios::binary) << "\xEF\xBB\xBF" "1.5\n";
    dialog.times()->setPlainText(QStringLiteral("1"));
    panel.host.times_file = QString::fromStdString(platform::path_text(folder.path() / "u16.txt"));
    load->click();
    QCoreApplication::processEvents();
    EXPECT_TRUE(dialog.status()->text().startsWith("Could not read")) << dialog.status()->text().toStdString();
    EXPECT_EQ(dialog.times()->toPlainText(), QStringLiteral("1"));
    EXPECT_EQ(places(), before);

    panel.host.times_file = QString::fromStdString(platform::path_text(folder.path() / "bom.txt"));
    load->click();
    QCoreApplication::processEvents();
    EXPECT_TRUE(dialog.status()->text().isEmpty()) << dialog.status()->text().toStdString();
    EXPECT_EQ(places(), before);
    const std::optional<std::vector<StillPair>> pairs = dialog.pairs();
    ASSERT_TRUE(pairs);
    EXPECT_EQ(pairs->size(), 2U);
}

}  // namespace vml::app
