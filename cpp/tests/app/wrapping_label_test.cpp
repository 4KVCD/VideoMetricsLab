// Lines that list every metric go on to more lines where they do not fit
// (label_widgets.h, WrappingLabel): Video Compare's frame line and the Videos tab's
// run lines were one line, cut at the window's edge. Rows of controls do
// the same (FlowLayout).
#include <QApplication>
#include <QCheckBox>
#include <QPushButton>
#include <QHBoxLayout>
#include <QLabel>
#include <QTest>
#include <QVBoxLayout>
#include <QWidget>

#include <gtest/gtest.h>

#include "label_widgets.h"
#include "layout_widgets.h"

namespace vml::app {
namespace {

TEST(WrappingLabel, GrowsToItsTextAndKeepsItsHeightUntilCleared) {
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* label = new WrappingLabel;
    layout->addWidget(label);
    layout->addStretch(1);
    window.resize(300, 300);
    window.show();
    ASSERT_TRUE(QTest::qWaitForWindowExposed(&window));
    const int one_line = label->height();

    QString scores;
    for (int metric = 0; metric < 20; ++metric) {
        scores += QStringLiteral("Metric%1 12.34 \u00B7 ").arg(metric);
    }
    label->set_text(scores);
    const int grown = label->height();
    EXPECT_GE(grown, one_line + 2 * label->fontMetrics().lineSpacing());
    // A shorter text: the height stays, so what is below does not move at
    // each frame or progress tick.
    label->set_text(QStringLiteral("Metric 12.34"));
    EXPECT_EQ(label->height(), grown);
    label->clear_text();
    EXPECT_EQ(label->height(), one_line);

    // unbroken() keeps a name and its score on one line, not broken at a
    // space or a hyphen; the text reads as it was given.
    const QString score = QStringLiteral("PSNR-HVS-M 90.00");
    const int margins = window.width() - label->width();
    window.resize(label->fontMetrics().horizontalAdvance(QStringLiteral("PSNR-HVS")) + margins, 300);
    QApplication::processEvents();
    // One line or more, told apart at half a line.
    const int half_line = label->fontMetrics().lineSpacing() / 2;
    label->set_text(score);
    EXPECT_GT(label->height(), one_line + half_line);  // free to break, it does
    label->clear_text();
    label->set_text(WrappingLabel::unbroken(score));
    const int narrow = label->height();
    EXPECT_EQ(label->full_text(), score);
    // Against the joined text on a line wide enough for it, not an empty
    // line: the joining characters can come from a taller font (Qt's
    // offscreen "Sans Serif" on macOS: 16 px against 15).
    window.resize(600, 300);
    QApplication::processEvents();
    label->clear_text();
    label->set_text(WrappingLabel::unbroken(score));
    EXPECT_LT(narrow, label->height() + half_line)
        << "narrow " << narrow << ", wide " << label->height() << ", line spacing "
        << label->fontMetrics().lineSpacing() << ", empty line " << one_line;
}

// A row of groups with separators between them (Metric Graphs' bar under
// the graph) goes on to another line where it has too little room: in a
// longer language it made the tab wider than the window at its least width,
// cutting off its right side. A separator is drawn only between two groups
// on one line, never at a line's start or end.
TEST(FlowLayout, ASeparatorIsDrawnOnlyBetweenGroupsOnOneLine) {
    QWidget window;
    auto* row = new FlowLayout;
    window.setLayout(row);
    auto* first = new QWidget;
    auto* second = new QWidget;
    auto* third = new QWidget;
    auto* line = new QWidget;
    auto* other_line = new QWidget;
    for (QWidget* group : {first, second, third}) {
        group->setFixedSize(100, 20);
    }
    for (QWidget* separator : {line, other_line}) {
        separator->setFixedSize(13, 20);  // its margins included, wider than the gap: it needs room of its own
    }
    row->addWidget(first);
    row->add_separator(line);
    row->addWidget(second);
    row->add_separator(other_line);
    row->addWidget(third);
    window.resize(1000, 200);
    window.show();
    QApplication::processEvents();
    EXPECT_EQ(first->y(), third->y());  // one line
    EXPECT_GT(line->x(), first->geometry().right());
    EXPECT_LT(line->geometry().right(), second->x());
    EXPECT_TRUE(line->isVisibleTo(&window));

    // Room for two groups a line: the second separator falls at the break.
    const QMargins margins = row->contentsMargins();
    window.resize(240 + margins.left() + margins.right(), 200);
    QApplication::processEvents();
    EXPECT_EQ(first->y(), second->y());
    EXPECT_GT(third->y(), second->y());
    EXPECT_TRUE(line->isVisibleTo(&window));
    EXPECT_FALSE(other_line->isVisibleTo(&window));
    EXPECT_LE(row->minimumSize().width(), 100 + margins.left() + margins.right());

    window.resize(1000, 200);  // one line again: both shown
    QApplication::processEvents();
    EXPECT_EQ(first->y(), third->y());
    EXPECT_TRUE(other_line->isVisibleTo(&window));
    EXPECT_LT(other_line->geometry().right(), third->x());
}

// The Bitrate Viewer's Reset zoom and Save graph: kept at the right end of
// the last line, narrowed down to their least (Save graph without its words)
// before they go to a line of their own, as a box layout after a stretch
// narrowed them. Going to another line sooner made the tab taller than the
// window at 150 % and its least size.
TEST(FlowLayout, AnEndGroupStaysAtTheRightAndNarrowsBeforeItWraps) {
    QWidget window;
    auto* row = new FlowLayout;
    window.setLayout(row);
    auto* group = new QWidget;
    group->setFixedSize(200, 20);
    row->addWidget(group);
    auto* end = new QHBoxLayout;
    auto* button = new QPushButton(QStringLiteral("Save the graph shown"));  // wider than 40
    button->setMinimumWidth(40);
    end->addWidget(button);
    end->setContentsMargins(0, 0, 0, 0);
    row->add_end(end);
    const QMargins margins = row->contentsMargins();
    const int sides = margins.left() + margins.right();
    const int wide = end->sizeHint().width();
    ASSERT_GT(wide, 40);
    window.resize(1000, 200);
    window.show();
    QApplication::processEvents();
    const auto right_end = [&] { return window.width() - margins.right() - 1; };
    EXPECT_EQ(button->geometry().right(), right_end());
    EXPECT_NEAR(button->geometry().center().y(), group->geometry().center().y(), 1);  // one line
    EXPECT_EQ(button->width(), wide);

    // Room for its least only: narrowed, on the same line.
    window.resize(200 + 60 + sides, 200);  // the gap and less than its whole width
    QApplication::processEvents();
    EXPECT_NEAR(button->geometry().center().y(), group->geometry().center().y(), 1);  // one line
    EXPECT_LT(button->width(), wide);
    EXPECT_GE(button->width(), 40);
    EXPECT_EQ(button->geometry().right(), right_end());

    // No room: a line of its own, at its right end.
    window.resize(200 + 20 + sides, 200);
    QApplication::processEvents();
    EXPECT_GT(button->y(), group->geometry().bottom());
    EXPECT_EQ(button->geometry().right(), right_end());
}

// An end group that stretches (the Videos tab's footer: its note, then
// Highlight best/worst scores) takes all the room left on its line: the note
// that room, the box at the right end, as the box layout it was gave them.
TEST(FlowLayout, AnEndGroupThatStretchesTakesTheRoomLeftOnItsLine) {
    QWidget window;
    auto* row = new FlowLayout;
    window.setLayout(row);
    auto* group = new QWidget;
    group->setFixedSize(200, 20);
    row->addWidget(group);
    auto* end = new QHBoxLayout;
    end->setContentsMargins(0, 0, 0, 0);
    auto* note = new QLabel(QStringLiteral("Click Remove all again to remove every test video."));
    note->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    end->addWidget(note, 1);
    auto* box = new QCheckBox(QStringLiteral("Highlight best/worst scores"));
    end->addWidget(box);
    row->add_end(end);
    const QMargins margins = row->contentsMargins();
    window.resize(1000, 200);
    window.show();
    QApplication::processEvents();
    EXPECT_EQ(box->geometry().right(), window.width() - margins.right() - 1);
    EXPECT_NEAR(box->geometry().center().y(), group->geometry().center().y(), 1);  // one line
    EXPECT_GT(note->width(), 300);  // the room between the group and the box
    EXPECT_GT(note->x(), group->geometry().right());
}

// A WrapRow tells its parent a plain height, its lines' at its width now,
// not a height for each width: one of the latter made the Bitrate Viewer's
// page ask its scroll area for its preferred height, and at the window's
// least size its table grew to its full height, the footer below the window.
TEST(WrapRow, TellsThePlainHeightOfItsLinesAtItsWidth) {
    QWidget window;
    auto* column = new QVBoxLayout(&window);
    auto* row = new WrapRow;
    row->flow()->setContentsMargins(0, 0, 0, 0);
    for (int group = 0; group < 3; ++group) {
        auto* control = new QWidget;
        control->setFixedSize(100, 20);
        row->flow()->addWidget(control);
    }
    column->addWidget(row);
    column->addStretch(1);
    EXPECT_FALSE(row->hasHeightForWidth());
    EXPECT_FALSE(window.hasHeightForWidth());
    window.resize(1000, 300);
    window.show();
    QApplication::processEvents();
    EXPECT_EQ(row->height(), 20);  // one line
    window.resize(250, 300);       // two a line
    QApplication::processEvents();
    QApplication::processEvents();
    EXPECT_GT(row->height(), 40);
    EXPECT_EQ(row->minimumSizeHint().height(), row->height());
}

}  // namespace
}  // namespace vml::app
