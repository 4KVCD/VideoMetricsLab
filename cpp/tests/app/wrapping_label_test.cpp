// Lines that list every metric go on to more lines where they do not fit
// (label_widgets.h, WrappingLabel): Video Compare's frame line and the Videos tab's
// run lines were one line, cut at the window's edge. Rows of controls do
// the same (FlowLayout).
#include <QApplication>
#include <QCheckBox>
#include <QProxyStyle>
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

TEST(FlowLayout, UsesControlSpacingWhenTheStyleHasNoFixedGap) {
    class Style final : public QProxyStyle {
        int pixelMetric(PixelMetric metric, const QStyleOption* option, const QWidget* widget) const override {
            if (metric == PM_LayoutHorizontalSpacing || metric == PM_LayoutVerticalSpacing) {
                return -1;
            }
            return QProxyStyle::pixelMetric(metric, option, widget);
        }

        int layoutSpacing(QSizePolicy::ControlType, QSizePolicy::ControlType, Qt::Orientation axis,
                          const QStyleOption*, const QWidget*) const override {
            return axis == Qt::Horizontal ? 7 : 11;
        }
    } style;
    QWidget host;
    host.setStyle(&style);
    host.setLayoutDirection(Qt::LeftToRight);
    auto* flow = new FlowLayout;
    host.setLayout(flow);
    flow->setContentsMargins(0, 0, 0, 0);
    for (int i = 0; i < 3; ++i) {
        auto* group = new QWidget;
        group->setFixedSize(100, 20);
        flow->addWidget(group);
    }
    EXPECT_EQ(flow->sizeHint(), QSize(314, 20));
    EXPECT_EQ(flow->heightForWidth(207), 51);
    flow->setGeometry({0, 0, 207, 51});
    EXPECT_EQ(flow->itemAt(1)->geometry().topLeft(), QPoint(107, 0));
    EXPECT_EQ(flow->itemAt(2)->geometry().topLeft(), QPoint(0, 31));

    flow->setSpacing(0);
    EXPECT_EQ(flow->sizeHint(), QSize(300, 20));
    EXPECT_EQ(flow->heightForWidth(200), 51);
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
        separator->setFixedSize(13, 20);  // Including the separator margins.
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

    // Measure the styled gap on the wide row. The native gap varies by platform.
    EXPECT_EQ(line->x() - first->geometry().right(), second->x() - line->geometry().right());
    const QMargins margins = row->contentsMargins();
    const int two = first->geometry().united(second->geometry()).width();
    const auto fit = [&](int width) {
        window.resize(width + margins.left() + margins.right(), 200);
        QApplication::processEvents();
        EXPECT_EQ(window.width() - margins.left() - margins.right(), width);
    };
    fit(two);
    EXPECT_EQ(first->y(), second->y());
    EXPECT_GT(third->y(), second->y());
    EXPECT_TRUE(line->isVisibleTo(&window));
    EXPECT_FALSE(other_line->isVisibleTo(&window));
    EXPECT_LE(row->minimumSize().width(), 100 + margins.left() + margins.right());

    fit(two - 1);
    EXPECT_GT(second->y(), first->y());
    EXPECT_GT(third->y(), second->y());
    EXPECT_FALSE(line->isVisibleTo(&window));
    EXPECT_FALSE(other_line->isVisibleTo(&window));

    window.resize(1000, 200);  // one line again: both shown
    QApplication::processEvents();
    EXPECT_EQ(first->y(), third->y());
    EXPECT_TRUE(line->isVisibleTo(&window));
    EXPECT_TRUE(other_line->isVisibleTo(&window));
    EXPECT_LT(other_line->geometry().right(), third->x());
}

// Both the graph button and the Videos footer occupy the trailing group.
struct EndGroup {
    QWidget window;
    FlowLayout* row = new FlowLayout;
    QWidget* group = new QWidget;
    QHBoxLayout* end = new QHBoxLayout;

    EndGroup() {
        window.setLayout(row);
        row->setSpacing(8);
        group->setFixedSize(200, 20);
        row->addWidget(group);
        end->setContentsMargins(0, 0, 0, 0);
        row->add_end(end);
    }

    void fit(int available) {
        const QMargins margins = row->contentsMargins();
        const int width = margins.left() + group->width() + row->spacing() + available + margins.right();
        window.resize(width, 200);
        EXPECT_EQ(window.width(), width);
        EXPECT_EQ(end->geometry().right(), width - margins.right() - 1);
    }
};

TEST(FlowLayout, AnEndGroupStaysAtTheRightAndNarrowsBeforeItWraps) {
    EndGroup layout;
    auto* button = new QPushButton(QStringLiteral("Save the graph shown"));
    button->setMinimumWidth(40);
    layout.end->addWidget(button);
    layout.window.show();
    const int wide = layout.end->sizeHint().width();
    const int least = layout.end->minimumSize().width();
    ASSERT_GT(wide, least);

    layout.fit(wide + 80);
    EXPECT_EQ(layout.end->geometry().width(), wide);
    EXPECT_NEAR(button->geometry().center().y(), layout.group->geometry().center().y(), 1);
    EXPECT_EQ(button->geometry().right(), layout.end->geometry().right());
    EXPECT_EQ(button->width(), wide);

    layout.fit(least);
    EXPECT_EQ(layout.end->geometry().width(), least);
    EXPECT_LT(button->width(), wide);
    EXPECT_GE(button->width(), 40);
    EXPECT_NEAR(button->geometry().center().y(), layout.group->geometry().center().y(), 1);
    EXPECT_EQ(button->geometry().right(), layout.end->geometry().right());

    layout.fit(least - 1);
    EXPECT_GT(button->y(), layout.group->geometry().bottom());
    EXPECT_EQ(button->geometry().right(), layout.end->geometry().right());
}

TEST(FlowLayout, AnEndGroupThatStretchesTakesTheRoomLeftOnItsLine) {
    EndGroup layout;
    auto* note = new QLabel(QStringLiteral("Click Remove all again to remove every test video."));
    note->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    layout.end->addWidget(note, 1);
    auto* box = new QCheckBox(QStringLiteral("Highlight best/worst scores"));
    layout.end->addWidget(box);
    layout.window.show();
    const int room = layout.end->sizeHint().width() + 320;
    layout.fit(room);
    EXPECT_NEAR(box->geometry().center().y(), layout.group->geometry().center().y(), 1);
    EXPECT_GT(note->width(), 300);
    EXPECT_GT(note->x(), layout.group->geometry().right());
    const int before = note->width();
    const int right = box->geometry().right();
    EXPECT_EQ(right, layout.end->geometry().right());
    layout.fit(room + 80);
    EXPECT_EQ(note->width(), before + 80);
    EXPECT_EQ(box->geometry().right(), right + 80);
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
    window.show();
    const auto fit = [&](int width) {
        window.resize(width, 300);
        QCoreApplication::sendPostedEvents(&window, QEvent::LayoutRequest);
        EXPECT_EQ(row->minimumSizeHint().height(), row->height());
    };
    fit(1000);
    EXPECT_EQ(row->height(), 20);
    fit(250);
    EXPECT_GT(row->height(), 40);
    fit(1000);
    EXPECT_EQ(row->height(), 20);
}

}  // namespace
}  // namespace vml::app
