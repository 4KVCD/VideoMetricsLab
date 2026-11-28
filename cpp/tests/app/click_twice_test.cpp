// Remove all and Start over are clicked twice in place of a window asking
// (click_twice.h): the second click confirms, however soon (a double-click's), and
// arming another button or letting go starts again.
#include <gtest/gtest.h>

#include <QApplication>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>

#include "click_twice.h"
#include "theme.h"

namespace vml::app {
namespace {

// However soon it comes: a second click within the double-click time was
// ignored, the button left armed until a third (the user, 2026-11-25).
TEST(ClickTwice, TheSecondClickConfirms) {
    ClickTwice guard(nullptr);
    QPushButton remove("Remove all");
    remove.setProperty("vmlRole", "quiet");
    int changes = 0;
    QObject::connect(&guard, &ClickTwice::changed, [&changes] { ++changes; });

    EXPECT_FALSE(guard.click(&remove, "Click Remove all again"));  // armed
    EXPECT_EQ(guard.armed(), &remove);
    EXPECT_EQ(guard.line(), "Click Remove all again");
    EXPECT_EQ(remove.property("vmlRole").toString(), "danger");

    EXPECT_TRUE(guard.click(&remove, "Click Remove all again"));
    EXPECT_EQ(guard.armed(), nullptr);
    EXPECT_TRUE(guard.line().isEmpty());
    EXPECT_EQ(remove.property("vmlRole").toString(), "quiet");  // its own role back
    EXPECT_EQ(changes, 2);                                       // armed, let go
}

TEST(ClickTwice, ArmingAnotherOrLettingGoStartsAgain) {
    ClickTwice guard(nullptr);
    QPushButton remove("Remove all");
    QPushButton start_over("Start over");

    guard.click(&remove, "remove");
    EXPECT_FALSE(guard.click(&start_over, "start over"));  // the other's first click arms it instead
    EXPECT_EQ(guard.armed(), &start_over);
    EXPECT_EQ(guard.line(), "start over");
    EXPECT_FALSE(guard.click(&remove, "remove"));  // armed again, not confirmed

    guard.disarm();  // another decision (a run starting, another button)
    EXPECT_FALSE(guard.click(&remove, "remove"));
}

// The armed line's red follows a switch between light and dark while it
// shows: its colour is a template theme::refresh fills again, not the old
// theme's colour baked in (#269's review).
TEST(ClickTwice, TheLineFollowsTheTheme) {
    ClickTwice guard(nullptr);
    QPushButton remove("Delete");
    QLabel line;
    guard.show_line_in(&line);
    guard.click(&remove, "Click Delete again");
    const QString armed = line.styleSheet();
    ASSERT_TRUE(armed.contains(theme::color("failed").name())) << armed.toStdString();
    line.setStyleSheet("color: #010203;");  // as a sheet left from the other theme
    theme::refresh();
    EXPECT_EQ(line.styleSheet(), armed);
    ClickTwice::style_as_armed(&line, false);
    theme::refresh();
    EXPECT_TRUE(line.styleSheet().isEmpty());
}

// The line beside a button (Delete profile's, Delete preset's): shown while
// armed, gone after, and nothing in its row moves or grows as it comes and
// goes, however long it is.
TEST(ClickTwice, TheLineBesideMovesNothing) {
    ClickTwice guard(nullptr);
    QWidget row;
    auto* layout = new QHBoxLayout(&row);
    auto* other = new QPushButton("Rename");
    auto* remove = new QPushButton("Delete");
    auto* line = new QLabel;
    guard.show_line_in(line);
    layout->addWidget(other);
    layout->addWidget(remove);
    layout->addWidget(line, 1);
    row.resize(300, row.sizeHint().height());
    row.show();
    const QRect other_at = other->geometry();
    const QRect remove_at = remove->geometry();
    const QSize size = row.size();
    const QSize hint = row.sizeHint();

    guard.click(remove, QString(200, QLatin1Char('x')));
    QApplication::processEvents();
    EXPECT_EQ(line->text(), QString(200, QLatin1Char('x')));
    EXPECT_EQ(other->geometry(), other_at);
    EXPECT_EQ(remove->geometry(), remove_at);
    EXPECT_EQ(row.size(), size);
    EXPECT_EQ(row.sizeHint(), hint);

    guard.disarm();
    EXPECT_TRUE(line->text().isEmpty());
}

}  // namespace
}  // namespace vml::app
