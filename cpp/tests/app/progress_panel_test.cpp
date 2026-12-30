// The progress button's panel (progress_panel.h), in place of a QToolTip
// that cut off its text's last character, timed out, and closed as a
// one-video run ended: sized to each text, open through every update and
// the run's end until the pointer leaves, Esc or a press elsewhere.
#include "progress_panel.h"
#include "theme.h"
#include "title_bar.h"

#include <QApplication>
#include <QHelpEvent>
#include <QPushButton>
#include <QScreen>
#include <QShortcut>
#include <QScrollArea>
#include <QScrollBar>
#include <QTest>
#include <QToolTip>
#include <QVBoxLayout>

#include <gtest/gtest.h>

namespace vml::app {
namespace {

// Lines as the run's details have them: kept whole, the name in bold.
QString details(const QString& name, const QString& line) {
    return QStringLiteral("<p style=\"white-space:pre; margin-bottom:0\"><b>%1</b></p>"
                          "<p style=\"margin:0 0 0 16px; white-space:pre;\">%2</p>")
        .arg(name.toHtmlEscaped(), line.toHtmlEscaped());
}

// A window with the title buttons and another button, shown.
struct Window {
    QWidget window;
    TitleButtons* buttons = new TitleButtons;
    QPushButton* other = new QPushButton("Other");
    Window() {
        auto* layout = new QVBoxLayout(&window);
        layout->addWidget(buttons);
        layout->addWidget(other);
        window.show();
    }
    ProgressPanel& panel() const { return *buttons->progress_panel(); }
    // The room the text has: the panel less its frame and padding.
    int text_width() const { return panel().width() - 2 * (panel().frameWidth() + theme::scaled(10)); }
};

// Each text, a film's name and its progress line, is the panel's whole
// width at once: never the last character cut off, never the size of the
// text before (wider or narrower), whether it came while open or before.
TEST(ProgressPanel, SizedToEachText) {
    Window window;
    ProgressPanel& panel = window.panel();
    const QString name = "Some Film Title (2019) 1080p BluRay x265 10bit";
    const QString line = "CPU metrics 1–3 of 3: VMAF v0.6.1, PSNR, SSIM  ·  43 %";
    panel.set_text(details(name, line));
    panel.open();
    ASSERT_TRUE(panel.isVisible());
    QFont bold = panel.font();
    bold.setBold(true);
    EXPECT_GE(window.text_width(), QFontMetrics(bold).horizontalAdvance(name));
    EXPECT_GE(window.text_width(), 16 + panel.fontMetrics().horizontalAdvance(line));
    const QSize running = panel.size();

    panel.set_text(details("Done in 0:12:41.", ""));  // shorter: narrower at once
    EXPECT_LT(panel.width(), running.width());
    EXPECT_LT(panel.height(), running.height() + 1);
    const QString longer = name + " - Director's Cut";
    panel.set_text(details(longer, line));  // longer: wider at once
    EXPECT_GE(window.text_width(), QFontMetrics(bold).horizontalAdvance(longer));
    EXPECT_GT(panel.width(), running.width());

    // A line wider than the screen: as wide as the screen, not wider.
    panel.set_text(details(longer.repeated(4), line));
    EXPECT_LE(panel.width(), panel.screen()->availableGeometry().width());

    // A paragraph that wraps (a failure's reason) wraps at about 80
    // characters, not one line as wide as the screen.
    panel.set_text("<p>" + QString("word ").repeated(200) + "</p>");
    const int padding = 2 * (panel.frameWidth() + theme::scaled(10));
    EXPECT_LE(panel.width(), panel.fontMetrics().averageCharWidth() * 80 + padding);
    EXPECT_GT(panel.height(), 5 * panel.fontMetrics().lineSpacing());
}

TEST(ProgressPanel, LongFailureListsStayOnScreenAndScrollToTheLastVideo) {
    Window window;
    auto& panel = window.panel();
    auto* button = window.buttons->progress_button();
    const auto room = window.window.screen()->availableGeometry();
    window.window.move(room.center() - window.window.rect().center());
    window.window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window.window));
    window.other->setFocus();
    const QString failures = details("Failed video", "Could not open video.").repeated(50) +
                             details(QString(800, 'W'), "Last failure");
    panel.set_text(failures);
    button->setFocus(Qt::TabFocusReason);
    QApplication::processEvents();
    ASSERT_TRUE(panel.isVisible());
    ASSERT_TRUE(button->hasFocus());
    EXPECT_TRUE(room.contains(panel.frameGeometry()));
    EXPECT_TRUE(button->accessibleDescription().endsWith("Last failure"));
    auto* area = panel.findChild<QScrollArea*>();
    ASSERT_NE(area, nullptr);
    auto* vertical = area->verticalScrollBar();
    auto* horizontal = area->horizontalScrollBar();
    ASSERT_GT(vertical->maximum(), 0);
    ASSERT_GT(horizontal->maximum(), 0);

    QTest::keyClick(button, Qt::Key_PageDown);
    ASSERT_GT(vertical->value(), 0);
    const int offset = vertical->value();
    panel.set_text(failures + details("Another video", "New failure"));
    EXPECT_EQ(vertical->value(), offset);
    QTest::keyClick(button, Qt::Key_PageUp);
    EXPECT_EQ(vertical->value(), 0);
    QTest::keyClick(button, Qt::Key_Right);
    EXPECT_GT(horizontal->value(), 0);
    QTest::keyClick(button, Qt::Key_Left);
    EXPECT_EQ(horizontal->value(), 0);

    vertical->setValue(vertical->maximum());
    EXPECT_EQ(area->widget()->geometry().bottom(), area->viewport()->rect().bottom());
    panel.hide();
    panel.open();
    EXPECT_EQ(vertical->value(), 0);
    vertical->setValue(vertical->maximum());
    panel.set_text(details("Done", "All scored"));
    QApplication::processEvents();
    EXPECT_EQ(vertical->maximum(), 0);
    EXPECT_EQ(horizontal->maximum(), 0);
    EXPECT_TRUE(area->viewport()->rect().contains(area->widget()->geometry()));
    EXPECT_TRUE(button->hasFocus());
}

// Opened as Qt would open the button's tooltip, never Qt's tooltip: it asks
// for the details first. It stays open through every update, the run's end
// (Done) included, and a click on the button (which opens the Videos tab).
// Esc and a press elsewhere close it.
TEST(ProgressPanel, OpenThroughTheRunAndItsEnd) {
    Window window;
    ProgressPanel& panel = window.panel();
    QWidget* button = window.buttons->progress_button();
    int asked = 0;
    QObject::connect(window.buttons, &TitleButtons::progress_panel_opening, [&] {
        ++asked;
        window.buttons->set_progress({"1 of 1 · 99 %", 0.99, details("A film", "99 %"), "1 of 1, 99 %", {}});
    });
    QHelpEvent hover(QEvent::ToolTip, QPoint(4, 4), button->mapToGlobal(QPoint(4, 4)));
    QApplication::sendEvent(button, &hover);
    EXPECT_EQ(asked, 1);
    ASSERT_TRUE(panel.isVisible());
    EXPECT_FALSE(QToolTip::isVisible());
    EXPECT_EQ(panel.accessibleName(), button->accessibleName());
    EXPECT_TRUE(panel.accessibleDescription().contains("99 %"));

    for (int second = 0; second < 30; ++second) {
        window.buttons->set_progress(
            {"1 of 1 · 100 %", 1.0, details("A film", QString("Counting… %1 s").arg(second)), "1 of 1, 100 %", {}});
    }
    window.buttons->set_progress({"Done · 1 of 1", 1.0, details("Done in 0:00:42.", "1 of 1 scored"), "Done", {}});
    EXPECT_TRUE(panel.isVisible());
    EXPECT_TRUE(panel.text().contains("Done in 0:00:42."));
    EXPECT_TRUE(button->accessibleDescription().contains("Done in 0:00:42."));

    QTest::mouseClick(button, Qt::LeftButton);
    EXPECT_TRUE(panel.isVisible());
    QTest::keyClick(window.other, Qt::Key_Escape);
    EXPECT_FALSE(panel.isVisible());

    panel.open();
    ASSERT_TRUE(panel.isVisible());
    QTest::mousePress(window.other, Qt::LeftButton);
    EXPECT_FALSE(panel.isVisible());
    QTest::mouseRelease(window.other, Qt::LeftButton);

    // Reached by Tab: open while the button has the focus, closed as it leaves.
    window.window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window.window));
    window.other->setFocus(Qt::TabFocusReason);
    QShortcut escape(QKeySequence(Qt::Key_Escape), &window.window);
    int escaped = 0;
    QObject::connect(&escape, &QShortcut::activated, [&] { ++escaped; });

    // Tab onto the button while the pointer's panel is still open.
    QApplication::sendEvent(button, &hover);
    ASSERT_TRUE(panel.isVisible());
    const int before = asked;
    button->setFocus(Qt::TabFocusReason);
    ASSERT_TRUE(button->hasFocus());
    EXPECT_EQ(asked - before, 1);
    QTest::keyClick(button, Qt::Key_Escape);
    EXPECT_FALSE(panel.isVisible());
    EXPECT_EQ(escaped, 0);
    QTest::keyClick(button, Qt::Key_Escape);
    EXPECT_EQ(escaped, 1);

    window.other->setFocus(Qt::TabFocusReason);
    button->setFocus(Qt::TabFocusReason);
    EXPECT_TRUE(panel.isVisible());
    window.other->setFocus(Qt::TabFocusReason);
    EXPECT_FALSE(panel.isVisible());
}

}  // namespace
}  // namespace vml::app
