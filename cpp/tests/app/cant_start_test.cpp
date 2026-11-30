// "Can't start yet" (issue #239): a click that can't do what it asks is
// answered where it was made, by a callout over the control clicked with the
// fix, the control that needs attention edged in the accent. No dialog: the
// harness (main.cpp) fails a test in which one opens.
#include <QApplication>
#include <QComboBox>
#include <QLineEdit>
#include <QPushButton>
#include <QSignalSpy>
#include <QTableWidget>
#include <QTest>
#include <QVBoxLayout>

#include <gtest/gtest.h>

#include "callout.h"
#include "main_window.h"
#include "options_panel.h"
#include "test_session.h"
#include "vml/metrics.h"
#include "widgets.h"

namespace vml::app {

namespace {

// Lets a callout that has closed go (deleteLater), and what it queued run.
void settle() {
    QApplication::processEvents();
    QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    QApplication::processEvents();
}

// Whether `mark`, an accent edge, lies around `widget` (in the window).
bool edges(QWidget* mark, QWidget* widget) {
    const QRect around(widget->mapTo(widget->window(), QPoint(0, 0)), widget->size());
    return mark->isVisible() && mark->geometry().contains(around) &&
           around.adjusted(-4, -4, 4, 4).contains(mark->geometry());
}

}  // namespace

// The callout alone: over its anchor with its two lines and its button
// focused; its button closes it and then does its fix; Esc and a press
// elsewhere close it; the anchor and the controls named are edged while it
// is open, and only then.
TEST(Callout, SaysWhyOverTheAnchorAndClosesOnItsButtonEscOrAClickElsewhere) {
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* field = new QLineEdit;
    layout->addWidget(field);
    layout->addStretch(1);
    auto* anchor = new QPushButton("Calculate metrics");
    layout->addWidget(anchor);
    window.resize(600, 400);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));

    int fixed = 0;
    Callout* callout = Callout::open(anchor, "Choose a reference video first", "Each test video is scored against it.",
                                     Callout::Action{"Browse...", [&fixed] { ++fixed; }}, {{field}});
    ASSERT_TRUE(callout->isVisible());
    EXPECT_EQ(Callout::current(), callout);
    EXPECT_EQ(callout->title(), "Choose a reference video first");
    EXPECT_EQ(callout->text(), "Each test video is scored against it.");
    EXPECT_EQ(callout->accessibleName(), callout->title());  // said to a screen reader
    // Over the anchor, the arrow's tip just above it.
    const int anchor_top = anchor->mapToGlobal(QPoint(0, 0)).y();
    EXPECT_LT(callout->geometry().center().y(), anchor_top);
    EXPECT_GE(callout->geometry().bottom(), anchor_top);  // its shadow's room, below the arrow's tip
    EXPECT_LE(callout->geometry().bottom(), anchor_top + 12);
    EXPECT_EQ(QApplication::focusWidget(), callout->action_button());
    const std::vector<QWidget*> marks = callout->outlines();
    ASSERT_EQ(marks.size(), 2U);
    EXPECT_TRUE(edges(marks[0], anchor));
    EXPECT_TRUE(edges(marks[1], field));

    // Its button: closed, the marks gone, then the fix done.
    callout->action_button()->click();
    EXPECT_EQ(fixed, 0);  // not under the popup
    settle();
    EXPECT_EQ(fixed, 1);
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_EQ(window.findChildren<QWidget*>(Qt::FindDirectChildrenOnly).size(), 2);  // the field and the anchor

    // Esc, with no button: nothing done.
    callout = Callout::open(anchor, "No smaller size to test", "Text.");
    EXPECT_EQ(callout->action_button(), nullptr);
    QTest::keyClick(callout, Qt::Key_Escape);
    settle();
    EXPECT_EQ(Callout::current(), nullptr);

    // A press outside it.
    callout = Callout::open(anchor, "Title", "Text.");
    QTest::mouseClick(callout, Qt::LeftButton, {}, QPoint(-30, -30));
    settle();
    EXPECT_EQ(Callout::current(), nullptr);
    EXPECT_EQ(fixed, 1);

    // A new one closes the last.
    Callout* first = Callout::open(anchor, "First", "Text.");
    QPointer<Callout> held(first);
    // A file name of 120 characters with no space in the title: wrapped
    // inside it, not widening it.
    const int width = first->width();
    Callout* second = Callout::open(anchor, QString(120, QLatin1Char('x')) + " has no metrics chosen", "Text.");
    settle();
    EXPECT_EQ(held, nullptr);
    EXPECT_EQ(Callout::current(), second);
    EXPECT_EQ(second->width(), width);
    EXPECT_EQ(second->title(), QString(120, QLatin1Char('x')) + " has no metrics chosen");  // as said, unbroken
    second->close();
    settle();
}

// The window, with no file read: its reference and rows set as reading them
// would set them.
class CantStartTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        window_ = new MainWindow(Settings::load(), test_session());
        window_->resize(1400, 1000);
        window_->show();
        QApplication::processEvents();
    }
    static void TearDownTestSuite() {
        delete window_;
        window_ = nullptr;
    }
    void SetUp() override {
        window_->activateWindow();
        ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
        window_->tabs_->setCurrentIndex(tab_videos);
        dialogs_ = window_->dialogs_;
    }
    void TearDown() override {
        if (Callout* open = Callout::current()) {
            open->close();
        }
        if (QWidget* popup = QApplication::activePopupWidget()) {
            popup->close();
        }
        settle();
        window_->remove_all_rows();
        window_->rows_.clear_reference();
        window_->dialogs_ = dialogs_;
    }

    static void set_reference(int width, int height) {
        VideoInfo info;
        info.path = "C:/clips/reference.mkv";
        info.width = width;
        info.height = height;
        info.fps = 30;
        info.codec_name = "h264";
        window_->rows_.set_reference(info);
    }
    // A test video's row, as it is once read.
    static int add_row(const char* path) {
        const int row = window_->add_table_row(path);
        VideoInfo info = *window_->rows_.reference();
        info.path = path;
        window_->set_row_info(row, info);
        return row;
    }
    static void check(int row, bool checked) {
        window_->distorted_table_->item(row, col_check)->setCheckState(checked ? Qt::Checked : Qt::Unchecked);
    }
    static bool checked(int row) {
        return window_->distorted_table_->item(row, col_check)->checkState() == Qt::Checked;
    }
    // Every metric of the row unticked.
    static void untick_all(int row) {
        RowData& data = *window_->rows_[static_cast<std::size_t>(row)];
        for (const MetricDefinition& metric : metrics()) {
            if (metric.ffmpeg_binding) {
                data.options.set_metric_enabled(metric.key, false);
            }
        }
        data.extra_metric_keys.clear();
    }
    // Where row `row`'s tick box is, in the table's viewport.
    static QRect cell(int row) {
        return window_->distorted_table_->visualRect(window_->distorted_table_->model()->index(row, col_check));
    }
    static QPushButton* run_button() { return window_->run_button_; }
    static void add_resolution_test() { window_->on_add_resample_test(); }
    static QPushButton* resolution_test_button() { return window_->add_resample_button_; }
    static QPushButton* add_files_button() { return window_->add_files_button_; }
    static QPushButton* metrics_button() { return window_->metrics_button_; }
    static QWidget* reference_box() { return window_->source_edit_; }
    static QWidget* table() { return window_->distorted_table_->viewport(); }
    static QComboBox* scale_combo() { return window_->options_panel_->scale_direction_combo; }
    static void test_both() { window_->add_opposite_scale_direction_rows({}); }
    static Dialogs& dialogs() { return window_->dialogs_; }
    static void show_tab(int tab) { window_->tabs_->setCurrentIndex(tab); }
    static int shown_tab() { return window_->tabs_->currentIndex(); }

    static MainWindow* window_;
    Dialogs dialogs_;  // the window's own, given back after each test
};

MainWindow* CantStartTest::window_ = nullptr;

// No reference: Calculate metrics, Add resolution test and Test both each
// say so over themselves, with Browse..., the Reference box edged.
TEST_F(CantStartTest, NoReferenceIsSaidWhereItWasClickedWithBrowse) {
    int browsed = 0;
    dialogs().open_file_at = [&browsed](const QString&, const QString&, const QString&) {
        ++browsed;
        return QString();  // Cancel
    };
    for (const auto& [anchor, click] : std::vector<std::pair<QWidget*, std::function<void()>>>{
             {run_button(), [] { run_button()->click(); }},
             {resolution_test_button(), [] { add_resolution_test(); }},
             {scale_combo(), [] {
                  test_both();
                  QApplication::processEvents();  // said once the drop-down's list has closed
              }}}) {
        click();
        Callout* callout = Callout::current();
        ASSERT_NE(callout, nullptr) << anchor->objectName().toStdString();
        EXPECT_EQ(callout->title(), "Choose a reference video first");
        EXPECT_EQ(callout->text(), "Each test video is scored against it.");
        ASSERT_NE(callout->action_button(), nullptr);
        EXPECT_EQ(callout->action_button()->text(), "Browse...");
        const std::vector<QWidget*> marks = callout->outlines();
        ASSERT_EQ(marks.size(), 2U);
        EXPECT_EQ(edges(marks[0], anchor), anchor->isVisible());
        EXPECT_TRUE(edges(marks[1], reference_box()));
        callout->action_button()->click();
        settle();
    }
    EXPECT_EQ(browsed, 3);  // the reference's file dialog, each time
}

// No row checked: Check all ticks them, the tick boxes edged. No row at all:
// Add files, edged.
TEST_F(CantStartTest, NoVideoCheckedOffersCheckAll) {
    set_reference(640, 360);
    run_button()->click();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "Add a test video first");
    ASSERT_EQ(callout->outlines().size(), 2U);
    EXPECT_TRUE(edges(callout->outlines()[1], add_files_button()));
    callout->close();
    settle();

    add_row("C:/clips/crf20.mkv");
    add_row("C:/clips/crf22.mkv");
    check(0, false);
    check(1, false);
    run_button()->click();
    callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "No test video is checked");
    EXPECT_EQ(callout->text(), "Check the videos to calculate, in the first column.");
    const std::vector<QWidget*> marks = callout->outlines();
    ASSERT_EQ(marks.size(), 2U);
    // The first column's two cells, inside the table.
    const QRect boxes(table()->mapTo(window_, QPoint(0, 0)), table()->size());
    EXPECT_TRUE(boxes.contains(marks[1]->geometry()));
    EXPECT_LT(marks[1]->width(), boxes.width() / 4);
    EXPECT_GT(marks[1]->height(), marks[1]->width());
    callout->action_button()->click();
    settle();
    EXPECT_TRUE(checked(0));
    EXPECT_TRUE(checked(1));
}

// A checked video with no metric to calculate: named, with Add/remove
// metrics, its row edged.
TEST_F(CantStartTest, AVideoWithoutMetricsIsNamedWithAddRemoveMetrics) {
    set_reference(640, 360);
    add_row("C:/clips/crf20.mkv");
    add_row("C:/clips/crf22.mkv");
    untick_all(1);
    run_button()->click();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "crf22 has no metrics chosen");
    EXPECT_EQ(callout->text(), "Choose its metrics, or uncheck it to calculate the others.");
    const std::vector<QWidget*> marks = callout->outlines();
    ASSERT_EQ(marks.size(), 2U);
    const QRect second_row = cell(1);
    const QPoint row_at = table()->mapTo(window_, QPoint(0, second_row.top()));
    EXPECT_EQ(marks[1]->geometry().top(), row_at.y());
    EXPECT_EQ(marks[1]->width(), table()->width());
    // The fix presses Add/remove metrics, which opens its panel on the press
    // (PopupPanel::open_on_press). (Offscreen, the window taking the focus
    // back from the closed callout then closes the panel too.)
    QSignalSpy pressed(metrics_button(), &QPushButton::pressed);
    callout->action_button()->click();
    EXPECT_EQ(pressed.count(), 0);  // not under the callout
    settle();
    EXPECT_EQ(pressed.count(), 1);
}

// A reference no smaller size can be made of: said over Add resolution
// test, with nothing to offer.
TEST_F(CantStartTest, NoSmallerSizeIsSaidOverAddResolutionTest) {
    set_reference(16, 16);
    add_resolution_test();
    Callout* callout = Callout::current();
    ASSERT_NE(callout, nullptr);
    EXPECT_EQ(callout->title(), "No smaller size to test");
    EXPECT_EQ(callout->text(), "This reference is already as small as the smallest resolution test (16 pixels wide).");
    EXPECT_EQ(callout->action_button(), nullptr);
    ASSERT_EQ(callout->outlines().size(), 1U);
    EXPECT_TRUE(edges(callout->outlines()[0], resolution_test_button()));
}

// Calculate metrics' key from another tab: the answer is said on the Videos
// tab, where the button and the Reference box are.
TEST_F(CantStartTest, FromAnotherTabTheVideosTabIsShown) {
    show_tab(tab_graph);
    run_button()->click();  // as the shortcut does
    ASSERT_NE(Callout::current(), nullptr);
    EXPECT_EQ(shown_tab(), tab_videos);
    EXPECT_TRUE(run_button()->isVisible());
}

}  // namespace vml::app
