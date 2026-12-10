// The window from the keyboard: Tab moves from control to control and out of
// every table and time box, as on Windows; Enter presses a button the keys
// moved to; the main actions have shortcuts (shortcuts.h).
#include <QAbstractItemView>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QFont>
#include <QHeaderView>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QScreen>
#include <QScrollArea>
#include <QTabWidget>
#include <QKeySequenceEdit>
#include <QTableWidget>
#include <QTest>
#include <QTimeEdit>
#include <QVBoxLayout>
#include <QWheelEvent>

#include <gtest/gtest.h>

#include <algorithm>
#include <optional>
#include <vector>

#include "app_dialog.h"
#include "dev_tools.h"
#include "keyboard.h"
#include "main_window.h"
#include "tab_widgets.h"
#include "test_session.h"
#include "options_panel.h"
#include "key_bindings.h"
#include "shortcuts.h"
#include "shortcuts_page.h"
#include "vml/options.h"
#include "vml/settings.h"

namespace vml::app {
namespace {

class KeyboardInWindow : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        window_ = new MainWindow(Settings::load(), test_session());
        window_->show();
        QApplication::processEvents();
    }
    static void TearDownTestSuite() {
        delete window_;
        window_ = nullptr;
    }
    static MainWindow* window_;
};

MainWindow* KeyboardInWindow::window_ = nullptr;

// The list of keys open now (F1): made anew for each opening, a closed one
// waiting to be deleted is not it.
ShortcutsDialog* shown_list(QWidget* window) {
    for (ShortcutsDialog* list : window->findChildren<ShortcutsDialog*>()) {
        if (list->isVisible()) {
            return list;
        }
    }
    return nullptr;
}

// Qt's tables take Tab for themselves by default (tabKeyNavigation): it moves
// to the next cell, and from the last back to the first, so once a table had
// rows Tab never left it. Every table in the window lets Tab go on to the
// next control; its arrows move between its cells. A table added without it
// fails here.
TEST_F(KeyboardInWindow, TabLeavesEveryTable) {
    int tables = 0;
    for (QAbstractItemView* view : window_->findChildren<QAbstractItemView*>()) {
        if (qobject_cast<QHeaderView*>(view) != nullptr || view->focusPolicy() == Qt::NoFocus ||
            !view->inherits("QTableView")) {
            continue;
        }
        ++tables;
        EXPECT_FALSE(view->tabKeyNavigation())
            << view->metaObject()->className() << " " << view->objectName().toStdString() << " in "
            << (view->parentWidget() != nullptr ? view->parentWidget()->objectName().toStdString() : "");
    }
    EXPECT_GE(tables, 6);  // the window's tables were found at all
}

// The list of keys (F1) and the shortcuts setting's tooltip name the tab
// keys as Ctrl+1 ... Ctrl+8, and the window gives a key to its first eight
// tabs: a tab added or taken away has them say a key there isn't, or leave
// a tab without one.
TEST_F(KeyboardInWindow, TheTabKeysAreOnePerTab) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    EXPECT_EQ(tabs->count(), 8) << "the tab keys' Ctrl+1 ... Ctrl+8 (shortcuts.cpp, settings_panel.cpp)";
    // The key table's Go to a tab actions (tab_1 ...), one per tab.
    const auto per_tab = std::count_if(key_actions().begin(), key_actions().end(),
                                       [](const KeyAction& action) { return action.group == KeyGroup::tabs; });
    EXPECT_EQ(per_tab, tabs->count());
}

// The window's shortcuts work wherever the focus is in it: Ctrl+, opens
// Settings, Ctrl+3 the third tab, F1 the list of keys. A button's key is in
// its tooltip.
TEST_F(KeyboardInWindow, ShortcutsWorkAnywhereInTheWindow) {
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(0);
    QWidget* focus = QApplication::focusWidget();
    ASSERT_NE(focus, nullptr);
    QTest::keyClick(focus, Qt::Key_Comma, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), tabs->count() - 1);  // Settings, the last
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 2);
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_F1);
    auto* list = shown_list(window_);
    ASSERT_NE(list, nullptr);
    EXPECT_TRUE(list->isVisible());
    // In two sides, the graphs' keys and Video Compare's beside the rest: in
    // one, it was taller than a 1080-line screen. On a screen with room for
    // them (the test's is narrower than the two).
    list->fit_to(QSize(4000, 4000));
    QApplication::processEvents();  // laid out
    const QLabel* window_heading = nullptr;
    const QLabel* graphs_heading = nullptr;
    for (const QLabel* label : list->findChildren<QLabel*>()) {
        if (label->text() == group_text(KeyGroup::window)) {
            window_heading = label;
        } else if (label->text() == group_text(KeyGroup::graphs)) {
            graphs_heading = label;
        }
    }
    ASSERT_NE(window_heading, nullptr);
    ASSERT_NE(graphs_heading, nullptr);
    EXPECT_GT(graphs_heading->x(), window_heading->x() + window_heading->width());
    EXPECT_EQ(graphs_heading->y(), window_heading->y());
    // Too narrow for two: one side under the other.
    list->fit_to(QSize(300, 4000));
    QApplication::processEvents();
    for (const QLabel* label : list->findChildren<QLabel*>()) {
        if (label->text() == group_text(KeyGroup::window)) {
            window_heading = label;
        } else if (label->text() == group_text(KeyGroup::graphs)) {
            graphs_heading = label;
        }
    }
    EXPECT_EQ(graphs_heading->x(), window_heading->x());
    EXPECT_GT(graphs_heading->y(), window_heading->y());
    EXPECT_LE(list->findChild<QScrollArea*>()->minimumWidth(), 300);  // and scrolls sideways
    list->close();
    tabs->setCurrentIndex(0);
    for (QPushButton* button : window_->findChildren<QPushButton*>()) {
        if (button->text() == "Calculate metrics") {
            EXPECT_TRUE(button->toolTip().endsWith("Shortcut: F5")) << button->toolTip().toStdString();
        }
    }
}

// The list of keys' group headings, in the order they are listed (the
// heading above the list left out).
std::vector<QString> list_headings(const ShortcutsDialog& list) {
    std::vector<QString> headings;
    for (const QLabel* label : list.findChild<QScrollArea*>()->widget()->findChildren<QLabel*>()) {
        if (label->property("vmlRole").toString() == QStringLiteral("title")) {
            headings.push_back(label->text());
        }
    }
    return headings;
}

bool list_has(const ShortcutsDialog& list, const QString& text) {
    const auto labels = list.findChild<QScrollArea*>()->widget()->findChildren<QLabel*>();
    return std::any_of(labels.begin(), labels.end(), [&text](const QLabel* label) { return label->text() == text; });
}

const QString worst_enter = "Open the selected row of Worst Frames' lists in Video Compare";

QString heading_text(const ShortcutsDialog& list) { return list.findChild<QLabel*>("shortcutsHeading")->text(); }

// F1 from the window, the window active, on `tab`: the list, active, or
// null.
ShortcutsDialog* open_list(MainWindow* window, QTabWidget* tabs, int tab) {
    // Qt's own active window, which the shortcuts and the focus follow:
    // qWaitForWindowActive can answer before it has changed.
    const auto active = [](QWidget* wanted) {
        return QTest::qWaitFor([wanted] { return QApplication::activeWindow() == wanted; }, 2000);
    };
    window->activateWindow();
    if (!active(window)) {
        return nullptr;
    }
    tabs->setCurrentIndex(tab);
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_F1);
    ShortcutsDialog* list = shown_list(window);
    return list != nullptr && active(list) ? list : nullptr;
}

// F1 lists the keys that work anywhere and the tab's own: the graphs' on the
// three tabs with graphs, Worst Frames' Enter on it alone, Video Compare's
// keys and mouse on it alone; none of their own on the others. Open, it
// follows the tab.
TEST_F(KeyboardInWindow, TheListOfKeysShowsTheTabsKeys) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    ShortcutsDialog* list = open_list(window_, tabs, 0);
    ASSERT_NE(list, nullptr);
    const QString window = group_text(KeyGroup::window);
    const QString go = group_text(KeyGroup::tabs);
    const QString graphs = group_text(KeyGroup::graphs);
    const QString compare = group_text(KeyGroup::video_compare);
    const QString mouse = "The mouse on Video Compare's video";
    const std::vector<std::vector<QString>> wanted{
        {window, go, group_text(KeyGroup::videos)},                // Videos
        {window, go, graphs},                                      // Metric Graphs
        {window, go, graphs, group_text(KeyGroup::worst_frames)},  // Worst Frames
        {window, go, compare, mouse},                              // Video Compare
        {window, go, graphs},                                      // Bitrate Viewer
        {window, go},                                              // BD-rate
        {window, go},                                              // Saved Results
    };
    for (int tab = 0; tab < static_cast<int>(wanted.size()); ++tab) {
        tabs->setCurrentIndex(tab);  // with the list open: it follows
        const QString name = tabs->tabText(tab).remove('&');
        EXPECT_EQ(list_headings(*list), wanted[static_cast<std::size_t>(tab)]) << name.toStdString();
        EXPECT_EQ(list_has(*list, worst_enter), tab == 2) << name.toStdString();
        EXPECT_EQ(heading_text(*list), tab < 5 ? "Keys on " + name : QString("Keys anywhere in the window"));
    }
    list->close();
    tabs->setCurrentIndex(0);
}

// F1 on Video Compare lists its mouse as set now, a gesture set to nothing
// left out, and anew when one is changed while it is open.
TEST_F(KeyboardInWindow, TheListOfKeysFollowsTheMouse) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    ShortcutsDialog* list = open_list(window_, tabs, 3);
    ASSERT_NE(list, nullptr);
    EXPECT_FALSE(list_has(*list, gesture_text("click")));  // nothing by default
    EXPECT_TRUE(list_has(*list, gesture_text("double_click")));
    const KeyBindings keys = key_bindings();
    const MouseBindings gestures = mouse_bindings();
    use_bindings(keys, {{"click", "next_worst"}, {"double_click", ""}});
    EXPECT_TRUE(list_has(*list, gesture_text("click")));
    EXPECT_FALSE(list_has(*list, gesture_text("double_click")));
    use_bindings(keys, gestures);
    list->close();
    tabs->setCurrentIndex(0);
}

// Show all tabs lists every group, the box staying put; unticked, the list
// shrinks back.
TEST_F(KeyboardInWindow, TheListOfKeysShowsAllTabs) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    ShortcutsDialog* list = open_list(window_, tabs, 5);
    ASSERT_NE(list, nullptr);
    const QString window = group_text(KeyGroup::window);
    const QString go = group_text(KeyGroup::tabs);
    auto* all = list->findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    const QPoint box = all->mapToGlobal(QPoint(0, 0));
    all->click();
    EXPECT_EQ(all->mapToGlobal(QPoint(0, 0)), box);
    EXPECT_EQ(list_headings(*list).size(), key_groups().size() + 1);  // and the mouse
    EXPECT_TRUE(list_has(*list, worst_enter));
    EXPECT_EQ(heading_text(*list), "Keys on every tab");
    const QPoint ticked = all->mapToGlobal(QPoint(0, 0));
    all->click();
    EXPECT_EQ(list_headings(*list), (std::vector<QString>{window, go}));
    EXPECT_EQ(list->size(), list->minimumSizeHint());  // as big as its list: shrunk too
    EXPECT_EQ(all->mapToGlobal(QPoint(0, 0)), ticked);
    // Right to left, its right edge kept (the box's side), whatever its new
    // width.
    list->setLayoutDirection(Qt::RightToLeft);
    const int right = list->frameGeometry().right();
    all->click();
    EXPECT_EQ(list->frameGeometry().right(), right);
    all->click();
    list->setLayoutDirection(Qt::LeftToRight);
    list->close();
    tabs->setCurrentIndex(0);
}

// F1 while the list is open raises it; closed, it is deleted, and the next
// F1 makes a new one, Show all tabs as it was left.
TEST_F(KeyboardInWindow, TheListOfKeysIsMadeAnewForEachOpening) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    ShortcutsDialog* list = open_list(window_, tabs, 5);
    ASSERT_NE(list, nullptr);
    auto* all = list->findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    all->click();
    // F1 while it is open: raised, no second list.
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitFor([] { return QApplication::activeWindow() == window_; }, 2000));
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_F1);
    EXPECT_EQ(shown_list(window_), list);
    EXPECT_EQ(window_->findChildren<ShortcutsDialog*>().size(), 1);
    list->close();
    // Closed, it is deleted; the next F1 makes a new one, Show all tabs kept.
    QPointer<ShortcutsDialog> closed = list;
    list = open_list(window_, tabs, 5);
    ASSERT_NE(list, nullptr);
    EXPECT_TRUE(closed.isNull());
    all = list->findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    EXPECT_TRUE(all->isChecked());
    EXPECT_EQ(list_headings(*list).size(), key_groups().size() + 1);
    all->click();
    list->close();
    tabs->setCurrentIndex(0);
}

// Put near the screen's foot, the list grown (Show all tabs) goes past it:
// moved up just enough that its foot is on the screen (its buttons in
// reach), not left hanging off it; sideways not at all; centred again at the
// next F1.
TEST_F(KeyboardInWindow, TheListOfKeysNearTheScreensFootMovesUpJustEnough) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    ShortcutsDialog* list = open_list(window_, tabs, 5);
    ASSERT_NE(list, nullptr);
    auto* all = list->findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    ASSERT_FALSE(all->isChecked());
    const QRect free = list->screen()->availableGeometry();
    list->move(free.left() + 10, free.bottom() - free.height() / 8);
    const QPoint put = list->pos();
    all->click();
    const QRect frame = list->frameGeometry();
    EXPECT_EQ(frame.bottom(), free.bottom());  // up just enough
    EXPECT_GE(frame.top(), free.top());
    EXPECT_LT(frame.top(), put.y());
    EXPECT_EQ(frame.left(), put.x());
    EXPECT_FALSE(list->testAttribute(Qt::WA_Moved));
    all->click();
    const QPoint moved_to = list->pos();
    list->close();
    list = open_list(window_, tabs, 5);  // a new list, centred over the window
    ASSERT_NE(list, nullptr);
    EXPECT_NE(list->pos(), moved_to);
    list->close();
    tabs->setCurrentIndex(0);
}

// Change keys in Settings > Shortcuts opens that page, the list closed.
TEST_F(KeyboardInWindow, TheListOfKeysOpensSettings) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    ShortcutsDialog* list = open_list(window_, tabs, 0);
    ASSERT_NE(list, nullptr);
    auto* change = list->findChild<QPushButton*>("shortcutsChange");
    ASSERT_NE(change, nullptr);
    QTest::keyClick(change, Qt::Key_Space);
    EXPECT_FALSE(list->isVisible());
    EXPECT_EQ(tabs->currentIndex(), tabs->count() - 1);
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    EXPECT_NE(qobject_cast<ShortcutsPage*>(sections->currentWidget()), nullptr);
    sections->setCurrentIndex(0);
    tabs->setCurrentIndex(0);
}

// Every F1 opens as the first, whatever had the focus when the list was
// last closed (a button Tab reached): the focus on the list, Enter's button
// Close, and no focus ring around the list, which nearly fills the dialog.
// A Tab from there rings where it goes.
TEST_F(KeyboardInWindow, TheListOfKeysOpensEachTimeOnTheList) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    for (int opening = 0; opening < 3; ++opening) {
        ShortcutsDialog* list = open_list(window_, tabs, 0);
        ASSERT_NE(list, nullptr);
        QApplication::processEvents();  // the ring is placed once the events settle
        ASSERT_EQ(QApplication::focusWidget(), list->findChild<QScrollArea*>()) << "opening " << opening;
        EXPECT_FALSE(keyboard::focus_visible()) << "opening " << opening;
        const keyboard::FocusRing* ring = keyboard::ring_in(list);
        EXPECT_TRUE(ring == nullptr || !ring->isVisible()) << "opening " << opening;
        auto* change = list->findChild<QPushButton*>("shortcutsChange");
        ASSERT_NE(change, nullptr);
        EXPECT_FALSE(change->isDefault());
        if (opening == 0) {
            change->setFocus(Qt::TabFocusReason);  // reached by Tab, then closed
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Escape);
        } else if (opening == 1) {
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Return);  // Close's: not Settings
            EXPECT_EQ(tabs->currentIndex(), 0);
        } else {
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
            QApplication::processEvents();
            EXPECT_TRUE(keyboard::focus_visible());
            ring = keyboard::ring_in(list);
            ASSERT_NE(ring, nullptr);
            EXPECT_TRUE(ring->isVisible());
            EXPECT_EQ(ring->target(), QApplication::focusWidget());
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Escape);
        }
        EXPECT_FALSE(list->isVisible()) << "opening " << opening;
    }
    keyboard::set_focus_visible(false);
}

// With the list's focus, the tab keys switch the window's tab as they do in
// the window (Go to a tab's as bound now; the next-tab key), the list
// following, active, its focus kept.
TEST_F(KeyboardInWindow, TheTabKeysWorkFromTheListOfKeys) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    ShortcutsDialog* list = open_list(window_, tabs, 0);
    ASSERT_NE(list, nullptr);
    QWidget* focus = QApplication::focusWidget();
    ASSERT_EQ(focus, list->findChild<QScrollArea*>());
    const auto kept = [&] {
        EXPECT_EQ(QApplication::activeWindow(), list);
        EXPECT_EQ(QApplication::focusWidget(), focus);
    };
    QTest::keyClick(focus, Qt::Key_2, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 1);
    EXPECT_EQ(heading_text(*list), "Keys on " + tabs->tabText(1).remove('&'));
    kept();
    QTest::keyClick(focus, Qt::Key_Tab, next_tab_keys(false)[0].keyboardModifiers());
    EXPECT_EQ(tabs->currentIndex(), 2);
    QTest::keyClick(focus, Qt::Key_Backtab, next_tab_keys(true)[0].keyboardModifiers());
    EXPECT_EQ(tabs->currentIndex(), 1);
    kept();
    // Rebound: the new key, not the old one.
    const KeyBindings keys = key_bindings();
    const MouseBindings gestures = mouse_bindings();
    KeyBindings rebound = keys;
    rebound["tab_4"] = {QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_F4)};
    use_bindings(rebound, gestures);
    QTest::keyClick(focus, Qt::Key_4, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 1);
    QTest::keyClick(focus, Qt::Key_F4, Qt::ControlModifier | Qt::ShiftModifier);
    EXPECT_EQ(tabs->currentIndex(), 3);
    kept();
    use_bindings(keys, gestures);
    // On a key's text (a click gives it the focus), made anew with the tab:
    // the focus back on the list, not lost with the label.
    auto* label = focus->findChildren<QLabel*>().value(0);
    ASSERT_NE(label, nullptr);
    label->setFocus(Qt::MouseFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), label);
    QTest::keyClick(label, Qt::Key_1, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 0);
    kept();
    list->close();
    tabs->setCurrentIndex(0);
}

// A shortcut whose button is grayed (Ctrl+O during a run) does nothing: it
// does not switch to the Videos tab either.
TEST_F(KeyboardInWindow, AGrayedButtonsShortcutLeavesTheTab) {
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    QPushButton* add = nullptr;
    for (QPushButton* button : window_->findChildren<QPushButton*>()) {
        if (button->text() == "Add files") {
            add = button;
        }
    }
    ASSERT_NE(add, nullptr);
    add->setEnabled(false);
    tabs->setCurrentIndex(2);
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_O, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 2);
    add->setEnabled(true);
    tabs->setCurrentIndex(0);
}

// Settings' "Enable keyboard shortcuts" unticked: the shortcuts do nothing
// and the buttons' tooltips leave out their keys; ticked again, both are
// back.
TEST_F(KeyboardInWindow, TheShortcutsCanBeTurnedOff) {
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(tabs->count() - 1);  // Settings, built now
    QApplication::processEvents();
    // Offscreen, building Settings leaves the window inactive (not so on
    // screen, where the keys go on working): active again, as window
    // shortcuts need.
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* use = window_->findChild<QCheckBox*>("useKeyboardShortcuts");
    ASSERT_NE(use, nullptr);
    QPushButton* run = nullptr;
    for (QPushButton* button : window_->findChildren<QPushButton*>()) {
        if (button->text() == "Calculate metrics") {
            run = button;
        }
    }
    ASSERT_NE(run, nullptr);
    use->setChecked(false);
    tabs->setCurrentIndex(0);
    tabs->tabBar()->setFocus();  // the box ticked is on a page now hidden
    QTest::keyClick(tabs->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 0);
    EXPECT_FALSE(run->toolTip().contains("Shortcut")) << run->toolTip().toStdString();
    use->setChecked(true);
    QTest::keyClick(tabs->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 2);
    EXPECT_TRUE(run->toolTip().endsWith("Shortcut: F5")) << run->toolTip().toStdString();
    tabs->setCurrentIndex(0);
}

// A key changed in Settings > Shortcuts works at once, and the old one no
// longer does; Settings' page refuses a key another action has, or one the
// window keeps, and saves only what changed.
TEST_F(KeyboardInWindow, AChangedKeyWorksAndTheOldOneNoLonger) {
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(tabs->count() - 1);  // Settings, and its Shortcuts page
    QApplication::processEvents();
    window_->activateWindow();  // as in TheShortcutsCanBeTurnedOff
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* page = window_->findChild<ShortcutsPage*>();
    ASSERT_NE(page, nullptr);
    EXPECT_FALSE(page->bind("tab_3", 0, QKeySequence(Qt::CTRL | Qt::Key_2)));  // Tab 2's
    EXPECT_TRUE(page->note().contains("Metric Graphs")) << page->note().toStdString();
    EXPECT_TRUE(page->note().contains("Go to a tab")) << page->note().toStdString();  // and its card
    EXPECT_FALSE(page->bind("tab_3", 0, QKeySequence(Qt::CTRL | Qt::Key_Tab)));  // the window's own
    EXPECT_FALSE(page->bind("tab_3", 0, QKeySequence(Qt::Key_K)));                // would stop typing
    ASSERT_TRUE(page->bind("tab_3", 0, QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_3)));
    // Enable keyboard shortcuts' tooltip names the keys in use.
    auto* use = window_->findChild<QCheckBox*>("useKeyboardShortcuts");
    ASSERT_NE(use, nullptr);
    EXPECT_TRUE(use->toolTip().contains("F5")) << use->toolTip().toStdString();
    ASSERT_TRUE(page->bind("calculate", 0, QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_K)));
    EXPECT_TRUE(use->toolTip().contains(QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_K).toString(QKeySequence::NativeText)))
        << use->toolTip().toStdString();
    EXPECT_FALSE(use->toolTip().contains("F5")) << use->toolTip().toStdString();
    tabs->setCurrentIndex(0);
    tabs->tabBar()->setFocus();
    QTest::keyClick(tabs->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 0);  // the old key: nothing
    QTest::keyClick(tabs->tabBar(), Qt::Key_3, Qt::ControlModifier | Qt::ShiftModifier);
    EXPECT_EQ(tabs->currentIndex(), 2);
    page->reset_all();
    tabs->setCurrentIndex(0);
    QTest::keyClick(tabs->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 2);
    // In the page: a double-click on Calculate's key opens a key box that
    // takes the next key, a window shortcut's too (Ctrl+1 is refused, as
    // Videos' tab has it, rather than switching tabs).
    tabs->setCurrentIndex(tabs->count() - 1);
    QApplication::processEvents();
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    sections->setCurrentWidget(page);
    QApplication::processEvents();
    QTableWidget* table = page->table_of("calculate");  // its card's
    ASSERT_NE(table, nullptr);
    int calculate = -1;
    for (int row = 0; row < table->rowCount(); ++row) {
        if (table->item(row, 0) != nullptr && table->item(row, 0)->data(Qt::UserRole).toString() == "calculate") {
            calculate = row;
        }
    }
    ASSERT_GE(calculate, 0);
    table->scrollToItem(table->item(calculate, 1));
    const QPoint cell = table->visualRect(table->model()->index(calculate, 1)).center();
    // As Windows sends it: a click, then the double-click (Qt's item views
    // answer a double-click only on the item the press was on).
    QTest::mouseClick(table->viewport(), Qt::LeftButton, Qt::NoModifier, cell);
    QTest::mouseDClick(table->viewport(), Qt::LeftButton, Qt::NoModifier, cell);
    auto* editor = table->findChild<QKeySequenceEdit*>();
    ASSERT_NE(editor, nullptr);
    editor->setFocus();
    QTest::keyClick(editor, Qt::Key_1, Qt::ControlModifier);
    QApplication::processEvents();
    EXPECT_EQ(tabs->currentIndex(), tabs->count() - 1);  // still Settings
    EXPECT_FALSE(page->note().isEmpty());
    EXPECT_EQ(table->item(calculate, 1)->text(), "F5");
    table->setCurrentCell(calculate, 1);
    table->setFocus();
    QTest::keyClick(table, Qt::Key_F2);
    editor = nullptr;  // the one shown: the first is hidden until deleted
    for (QKeySequenceEdit* box : table->findChildren<QKeySequenceEdit*>()) {
        if (box->isVisible()) {
            editor = box;
        }
    }
    ASSERT_NE(editor, nullptr);
    editor->setFocus();
    QTest::keyClick(editor, Qt::Key_NumLock);  // a lock key alone is no binding: still waiting
    QTest::keyClick(editor, Qt::Key_R, Qt::ControlModifier);
    QApplication::processEvents();
    EXPECT_EQ(table->item(calculate, 1)->text(), QKeySequence(Qt::CTRL | Qt::Key_R).toString(QKeySequence::NativeText));
    page->reset_all();
    tabs->setCurrentIndex(0);
}

// settings.json keeps only the actions changed, by id; an unknown action or
// a key Qt can't read is left out, and an unbound action stays unbound.
// Video Compare's wheel gestures (previous and next frame, by default) a
// notch each: a precision touchpad's small deltas add up to one, its glide
// after the fingers lift does nothing, and a turn back or with Ctrl starts
// afresh. One gesture an event raced through dozens of frames in a flick.
TEST(Keyboard, TheWheelCountsWholeNotches) {
    const auto wheel = [](int delta, Qt::KeyboardModifiers modifiers = Qt::NoModifier,
                          Qt::ScrollPhase phase = Qt::NoScrollPhase) {
        return QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, delta), Qt::NoButton, modifiers,
                           phase, false);
    };
    WheelNotches notches;
    EXPECT_EQ(notches.add(wheel(120)), 1);   // a mouse's notch
    EXPECT_EQ(notches.add(wheel(-240)), -2);  // two at once
    int sum = 0;
    for (int part = 0; part < 12; ++part) {
        sum += notches.add(wheel(30));  // a touchpad: 360, three notches
    }
    EXPECT_EQ(sum, 3);
    EXPECT_EQ(notches.add(wheel(90)), 0);
    EXPECT_EQ(notches.add(wheel(-60)), 0);  // the other way: the 90 let go
    EXPECT_EQ(notches.add(wheel(-60)), -1);
    EXPECT_EQ(notches.add(wheel(90)), 0);
    EXPECT_EQ(notches.add(wheel(60, Qt::ControlModifier)), 0);  // with Ctrl: afresh
    EXPECT_EQ(notches.add(wheel(60, Qt::ControlModifier)), 1);
    EXPECT_EQ(notches.add(wheel(600, Qt::ControlModifier, Qt::ScrollMomentum)), 0);  // the glide
}

// A part-notch left over from one gesture steps nothing in the next: a new
// gesture (Qt::ScrollBegin) or a pause lets it go. Kept, 100 of 120 left by a
// touch and a light touch much later stepped a frame.
TEST(Keyboard, APartNotchIsLetGoBetweenGestures) {
    WheelNotches notches;
    const auto add = [&notches](int delta, unsigned long at, Qt::ScrollPhase phase = Qt::NoScrollPhase) {
        QWheelEvent event(QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, delta), Qt::NoButton, Qt::NoModifier,
                          phase, false);
        event.setTimestamp(at);
        return notches.add(event);
    };
    EXPECT_EQ(add(50, 1000), 0);
    EXPECT_EQ(add(50, 1008), 0);  // 100 of 120, in one gesture
    EXPECT_EQ(add(30, 1016), 1);  // still that gesture: it adds up
    EXPECT_EQ(add(100, 2000), 0);
    EXPECT_EQ(add(30, 2000 + WheelNotches::pause_ms + 1), 0);  // after a pause: let go
    EXPECT_EQ(add(100, 4000), 0);
    EXPECT_EQ(add(0, 4010, Qt::ScrollBegin), 0);  // a new gesture at once: let go too
    EXPECT_EQ(add(30, 4020, Qt::ScrollUpdate), 0);
    EXPECT_EQ(add(90, 4030, Qt::ScrollUpdate), 1);  // and that gesture's own add up
}

// Saved keys that would clash (a default a later version gave a key the user
// bound elsewhere, a file edited by hand) are left out as they are read: two
// actions with one key would have Qt fire neither. The user's are kept first.
TEST(Keyboard, SavedKeysThatClashAreLeftOutAsTheyAreRead) {
    // F5 is Calculate metrics' by default: the user's Settings keeps it.
    KeyBindings read = parse_key_bindings(R"({"settings": ["F5"]})");
    EXPECT_EQ(read.at("settings"), std::vector<QKeySequence>{QKeySequence(Qt::Key_F5)});
    EXPECT_TRUE(read.at("calculate").empty());
    // Two of the user's: the first in the list keeps it.
    read = parse_key_bindings(R"({"cancel": ["Ctrl+K"], "pause": ["Ctrl+K", "Ctrl+J"]})");
    EXPECT_EQ(read.at("pause"),
              (std::vector<QKeySequence>{QKeySequence(Qt::CTRL | Qt::Key_K), QKeySequence(Qt::CTRL | Qt::Key_J)}));
    EXPECT_TRUE(read.at("cancel").empty());
    // Refused (the window's own), and a plain key outside Video Compare.
    read = parse_key_bindings(R"({"export_all": ["Tab", "Ctrl+E"], "settings": ["K"]})");
    EXPECT_EQ(read.at("export_all"), std::vector<QKeySequence>{QKeySequence(Qt::CTRL | Qt::Key_E)});
    EXPECT_TRUE(read.at("settings").empty());
    // Where the two can't both work: Video Compare's S and Videos' Delete as
    // they are; nothing changed.
    read = parse_key_bindings(R"({"show_source": ["Del"]})");
    EXPECT_EQ(read.size(), 1U);
    EXPECT_EQ(read.at("show_source"), std::vector<QKeySequence>{QKeySequence(Qt::Key_Delete)});
}

// Settings > Shortcuts from the keyboard: a row's reset follows the table in
// Tab's order (made as the key changed, it came last in the window), keeps
// the focus on that row (the table filled anew deleted the focused button,
// and the focus went to the window's tab bar), and a held Delete removes one
// key.
TEST_F(KeyboardInWindow, ResettingARowKeepsTheFocusAndAHeldDeleteRemovesOneKey) {
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(tabs->count() - 1);
    QApplication::processEvents();
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* page = window_->findChild<ShortcutsPage*>();
    ASSERT_NE(page, nullptr);
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    sections->setCurrentWidget(page);
    QApplication::processEvents();
    QTableWidget* table = page->table_of("export_all");
    ASSERT_NE(table, nullptr);
    const auto row_of = [table](const QString& id) {
        for (int row = 0; row < table->rowCount(); ++row) {
            if (table->item(row, 0) != nullptr && table->item(row, 0)->data(Qt::UserRole).toString() == id) {
                return row;
            }
        }
        return -1;
    };
    ASSERT_TRUE(page->bind("export_all", 0, QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_K)));
    QWidget* reset = table->cellWidget(row_of("export_all"), 3);
    ASSERT_NE(reset, nullptr);
    // Tab reaches it from the table, not after the rest of the window.
    QWidget* after = table->nextInFocusChain();
    while (after != table && (after == table->viewport() || (after->focusPolicy() & Qt::TabFocus) == 0 ||
                              !after->isVisible())) {
        after = after->nextInFocusChain();
    }
    EXPECT_EQ(after, reset) << after->metaObject()->className();
    reset->setFocus(Qt::TabFocusReason);
    QTest::keyClick(reset, Qt::Key_Space);
    QApplication::processEvents();
    EXPECT_EQ(keys_for("export_all"), std::vector<QKeySequence>{QKeySequence(Qt::CTRL | Qt::Key_E)});
    EXPECT_EQ(QApplication::focusWidget(), table);
    EXPECT_EQ(table->currentRow(), row_of("export_all"));
    // Two keys, Delete held on the first: one goes.
    ASSERT_TRUE(page->bind("export_all", 1, QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_K)));
    table->setCurrentCell(row_of("export_all"), 1);
    table->setFocus();
    QKeyEvent press(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier);
    QApplication::sendEvent(table, &press);
    QKeyEvent held(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier, QString(), true);
    QApplication::sendEvent(table, &held);
    EXPECT_EQ(keys_for("export_all").size(), 1U);
    // A change in the second key's column keeps the cell there.
    ASSERT_TRUE(page->bind("export_all", 1, QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_K)));
    table->setCurrentCell(row_of("export_all"), 2);
    table->setFocus();
    QKeyEvent second(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier);
    QApplication::sendEvent(table, &second);
    EXPECT_EQ(keys_for("export_all").size(), 1U);
    EXPECT_EQ(table->currentRow(), row_of("export_all"));
    EXPECT_EQ(table->currentColumn(), 2);
    // The keys the window keeps are listed in their card, under its table,
    // in italics, and not in the table, where they could be edited.
    QTableWidget* graphs = page->table_of("graph_zoom_in");
    ASSERT_NE(graphs, nullptr);
    QLabel* hide = nullptr;
    for (QLabel* label : graphs->parentWidget()->findChildren<QLabel*>()) {
        hide = label->text() == "Hide the cursor" ? label : hide;
    }
    ASSERT_NE(hide, nullptr);
    EXPECT_TRUE(hide->font().italic());
    EXPECT_EQ(graphs->findItems("Hide the cursor", Qt::MatchExactly).size(), 0);
    // Worst Frames' Enter, a QShortcut of its own outside the bindings, is
    // listed too, and the search finds it (the graphs' card, which names
    // Worst Frames in where its keys work, shows for "worst frames" alone).
    const QString open_row = "Open the selected row of Worst Frames' lists in Video Compare";
    QLabel* enter = nullptr;
    for (QLabel* label : page->findChildren<QLabel*>()) {
        enter = label->text() == open_row ? label : enter;
    }
    ASSERT_NE(enter, nullptr);
    // In Worst Frames' own card, as F1 lists it, not the window's.
    EXPECT_EQ(enter->parentWidget()->objectName(),
              QStringLiteral("shortcutsCard%1").arg(static_cast<int>(KeyGroup::worst_frames)));
    auto* search = page->findChild<QLineEdit*>("shortcutsSearch");
    ASSERT_NE(search, nullptr);
    search->setText("worst frames' lists");
    EXPECT_FALSE(enter->isHidden());
    EXPECT_TRUE(hide->isHidden());
    search->clear();
    page->reset_all();
    tabs->setCurrentIndex(0);
}

// The list of keys (F1) in a right-to-left language: every label on the
// right of its column, Latin keys and names (Space, BD-rate) too, which
// would otherwise follow their own text's direction.
TEST(Keyboard, TheListOfKeysKeepsToOneSideInRightToLeft) {
    QGuiApplication::setLayoutDirection(Qt::RightToLeft);
    {
        ShortcutsDialog list;
        int labels = 0;
        for (const QLabel* label : list.findChildren<QLabel*>()) {
            if (label->text().isEmpty() || label->parent() == nullptr) {
                continue;
            }
            if (label->alignment().testFlag(Qt::AlignAbsolute)) {
                ++labels;
                EXPECT_TRUE(label->alignment().testFlag(Qt::AlignRight)) << label->text().toStdString();
            }
        }
        EXPECT_GT(labels, 20);
    }
    QGuiApplication::setLayoutDirection(Qt::LeftToRight);
}

// Show all tabs heads every group, in key_groups()' order, and every group
// the key table or the window's own keys have is among them: a group added
// there is not left out of the list. The mouse is under them.
TEST(Keyboard, TheListOfKeysHasEveryGroupInTheTablesOrder) {
    std::vector<KeyGroup> used;
    for (const KeyAction& action : key_actions()) {
        used.push_back(action.group);
    }
    for (const FixedKey& fixed : fixed_keys()) {
        used.push_back(fixed.group);
    }
    for (const KeyGroup group : used) {
        EXPECT_NE(std::find(key_groups().begin(), key_groups().end(), group), key_groups().end())
            << group_text(group).toStdString();
    }
    std::vector<QString> groups;
    for (const KeyGroup group : key_groups()) {
        groups.push_back(group_text(group));
    }
    ShortcutsDialog list;
    auto* all = list.findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    all->setChecked(true);
    groups.push_back("The mouse on Video Compare's video");
    EXPECT_EQ(list_headings(list), groups);  // made in the list's order, whichever side each is on
    EXPECT_TRUE(list_has(list, worst_enter));  // Worst Frames' Enter, kept by the tab itself
    EXPECT_EQ(list.heading(), "Keys on every tab");
    all->setChecked(false);
    EXPECT_EQ(list.heading(), "Keys anywhere in the window");  // no tab given
    EXPECT_EQ(list_headings(list),
              (std::vector<QString>{group_text(KeyGroup::window), group_text(KeyGroup::tabs)}));
}

// Show all tabs ticked, then cleared: the list is as high as one never
// ticked. The longer list's gap rows past the shorter one's last row kept
// their 8 px (a grid's rows never go), blank space at the bottom.
TEST(Keyboard, TheListOfKeysShrinksBackAfterShowAllTabs) {
    const auto list_size = [](ShortcutsDialog& list) { return list.findChild<QScrollArea*>()->widget()->sizeHint(); };
    ShortcutsDialog fresh;
    ShortcutsDialog list;
    auto* all = list.findChild<QCheckBox*>("shortcutsShowAll");
    all->setChecked(true);
    ASSERT_GT(list_size(list).height(), list_size(fresh).height());
    all->setChecked(false);
    EXPECT_EQ(list_size(list), list_size(fresh));
}

// The list of keys (F1) at a large text size (Windows' Text size at 200%):
// no higher than the screen has room for, the rest a scroll away.
TEST(Keyboard, TheListOfKeysFitsTheScreenAtALargeTextSize) {
    const QFont normal = QApplication::font();
    QFont large = normal;
    large.setPointSizeF(normal.pointSizeF() * 3);
    QApplication::setFont(large);
    {
        ShortcutsDialog list;
        list.findChild<QCheckBox*>("shortcutsShowAll")->setChecked(true);  // the longest list
        auto* scroll = list.findChild<QScrollArea*>();
        ASSERT_NE(scroll, nullptr);
        const int room = QGuiApplication::primaryScreen()->availableGeometry().height() * 3 / 4;
        EXPECT_LE(scroll->minimumHeight(), room);
        EXPECT_GT(scroll->widget()->sizeHint().height(), scroll->minimumHeight());  // it scrolls
        // No wider than the screen either: one side under the other.
        EXPECT_LE(scroll->minimumWidth(), QGuiApplication::primaryScreen()->availableGeometry().width() * 9 / 10);
    }
    QApplication::setFont(normal);
}

TEST(Keyboard, KeyBindingsAreSavedByActionAndReadBack) {
    const KeyBindings bindings{{"calculate", {QKeySequence(Qt::CTRL | Qt::Key_R)}}, {"cancel", {}}};
    const std::string json = key_bindings_json(bindings);
    EXPECT_EQ(parse_key_bindings(json), bindings);
    const KeyBindings read = parse_key_bindings(R"({"calculate": ["Ctrl+R", "not a key at all+++"], "gone": ["F9"]})");
    ASSERT_EQ(read.size(), 1U);
    EXPECT_EQ(read.at("calculate"), std::vector<QKeySequence>{QKeySequence(Qt::CTRL | Qt::Key_R)});
    const MouseBindings mouse{{"click", ""}, {"wheel_up", "zoom_in"}};
    EXPECT_EQ(parse_mouse_bindings(mouse_bindings_json(mouse)), mouse);
    EXPECT_TRUE(parse_mouse_bindings(R"({"click": "launch_rockets", "nope": "play_pause"})").empty());
    // Play/Pause on a gesture is kept; on the click, only with nothing on
    // the double-click: a file with both (hand-edited, or a double-click not
    // saved, so zooming) keeps the double-click's and drops the click's, as
    // a settings file read or imported does.
    const MouseBindings play{{"click", "play_pause"}, {"double_click", ""}, {"middle", "play_pause"}};
    EXPECT_EQ(parse_mouse_bindings(mouse_bindings_json(play)), play);
    EXPECT_EQ(parse_mouse_bindings(R"({"click": "play_pause", "double_click": "zoom_100"})"),
              (MouseBindings{{"double_click", "zoom_100"}}));
    EXPECT_TRUE(parse_mouse_bindings(R"({"click": "play_pause"})").empty());
    EXPECT_EQ(Settings::from_object_text(R"({"mouse_bindings": {"click": "play_pause", "back": "play_pause"}})")
                  .mouse_bindings_json,
              R"({"back":"play_pause"})");
    EXPECT_EQ(Settings::from_object_text(R"({"mouse_bindings": {"click": "play_pause", "double_click": ""}})")
                  .mouse_bindings_json,
              R"({"click":"play_pause","double_click":""})");
}

// Settings > Shortcuts: Play/Pause chosen for the click empties the
// double-click, and an action chosen for the double-click then empties the
// click; the line under the mouse's table says so, and showing it moves
// nothing (its room is kept).
TEST(Keyboard, PlayPauseOnTheClickAndTheDoubleClickTakeTurns) {
    use_bindings({}, {});
    Settings settings;
    ShortcutsPage page(settings, {}, nullptr);
    page.resize(1200, 900);
    page.show();
    QApplication::processEvents();
    auto* table = page.findChild<QTableWidget*>("shortcutsMouseTable");
    ASSERT_NE(table, nullptr);
    const auto box = [&](int row) { return qobject_cast<QComboBox*>(table->cellWidget(row, 1)); };
    ASSERT_STREQ(mouse_gestures()[0].id, "click");
    ASSERT_STREQ(mouse_gestures()[1].id, "double_click");
    const auto choose = [&](int row, const char* action) {
        QComboBox* choice = box(row);
        const int index = choice->findData(QString::fromLatin1(action));
        ASSERT_GE(index, 0) << action;
        choice->setCurrentIndex(index);
        emit choice->activated(index);
        QApplication::processEvents();
    };
    auto* note = page.findChild<QLabel*>("shortcutsMouseNote");
    ASSERT_NE(note, nullptr);
    QApplication::processEvents();  // laid out once more: the tables fitted
    const QRect before = note->geometry();
    const int box_height = page.findChild<QWidget*>("shortcutsMouse")->height();
    EXPECT_TRUE(page.mouse_note().isEmpty());

    choose(0, "play_pause");
    EXPECT_EQ(action_for_gesture("click"), "play_pause");
    EXPECT_EQ(action_for_gesture("double_click"), "");
    EXPECT_EQ(box(1)->currentData().toString(), QString());
    EXPECT_FALSE(page.mouse_note().isEmpty());
    EXPECT_EQ(note->geometry(), before);
    EXPECT_EQ(page.findChild<QWidget*>("shortcutsMouse")->height(), box_height);
    EXPECT_EQ(parse_mouse_bindings(settings.mouse_bindings_json),
              (MouseBindings{{"click", "play_pause"}, {"double_click", ""}}));

    choose(2, "zoom_in");  // another gesture: the line goes
    EXPECT_TRUE(page.mouse_note().isEmpty());
    EXPECT_EQ(page.findChild<QWidget*>("shortcutsMouse")->height(), box_height);

    choose(1, "zoom_100");
    EXPECT_EQ(action_for_gesture("click"), "");
    EXPECT_EQ(action_for_gesture("double_click"), "zoom_100");
    EXPECT_FALSE(page.mouse_note().isEmpty());

    page.reset_all();
    EXPECT_TRUE(page.mouse_note().isEmpty());
    EXPECT_EQ(action_for_gesture("double_click"), "zoom_toggle");
    use_bindings({}, {});
}

// With the focus inside Settings, Ctrl+Tab switches the window's tabs, not
// Settings' sections; Ctrl+PgDn and Ctrl+PgUp step through the sections.
TEST_F(KeyboardInWindow, CtrlTabIsTheWindowsTabsEvenInsideSettings) {
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    const int settings_tab = tabs->count() - 1;
    tabs->setCurrentIndex(settings_tab);
    QApplication::processEvents();
    window_->activateWindow();  // as in TheShortcutsCanBeTurnedOff
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    sections->setCurrentIndex(0);
    auto* field = window_->findChild<QWidget*>("ffmpegFolder");  // a control inside Settings
    ASSERT_NE(field, nullptr);
    field->setFocus();
    QTest::keyClick(field, Qt::Key_PageDown, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 1);
    EXPECT_EQ(tabs->currentIndex(), settings_tab);
    QTest::keyClick(sections->currentWidget(), Qt::Key_PageUp, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 0);
    // With the focus on the page above the sections, where a tab switched to
    // by a key (Ctrl+,) puts it.
    tabs->currentWidget()->setFocus();
    QTest::keyClick(tabs->currentWidget(), Qt::Key_PageDown, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 1);
    QTest::keyClick(tabs->currentWidget(), Qt::Key_PageUp, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 0);
    field->setFocus();
    QTest::keyClick(field, Qt::Key_Tab, Qt::ControlModifier);
    EXPECT_EQ(tabs->currentIndex(), 0);  // past the last tab: the first
    EXPECT_EQ(sections->currentIndex(), 0);
    tabs->setCurrentIndex(0);
}

// The arrows on the window's tab bar go on through Video Compare's tab: its
// Left and Right (the test videos) leave the tab bar's to it.
TEST_F(KeyboardInWindow, TheArrowsOnTheTabBarGoOnPastVideoCompare) {
    window_->activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(2);  // Worst Frames
    tabs->tabBar()->setFocus(Qt::TabFocusReason);
    QTest::keyClick(tabs->tabBar(), Qt::Key_Right);
    EXPECT_EQ(tabs->currentIndex(), 3);  // Video Compare
    QTest::keyClick(tabs->tabBar(), Qt::Key_Right);
    EXPECT_EQ(tabs->currentIndex(), 4);
    QTest::keyClick(tabs->tabBar(), Qt::Key_Left);
    QTest::keyClick(tabs->tabBar(), Qt::Key_Left);
    EXPECT_EQ(tabs->currentIndex(), 2);
    tabs->setCurrentIndex(0);
}

// Settings' panel is built when first wanted, after the rest of the window
// (title bar buttons included): Tab from the tab bar still goes into it,
// not to the title bar, and on through it before leaving.
TEST_F(KeyboardInWindow, TabFromTheTabsGoesIntoSettings) {
    auto* tabs = window_->findChild<QTabWidget*>();
    ASSERT_NE(tabs, nullptr);
    tabs->setCurrentIndex(tabs->count() - 1);
    QApplication::processEvents();
    QWidget* settings = tabs->widget(tabs->count() - 1);
    // The Tab stops, as Qt's Tab goes through the window's focus chain
    // (visible, enabled, taking Tab): the first after the tab bar, its own
    // scroll arrows and its row's right end (Export) is Settings'.
    std::vector<QWidget*> stops;
    for (QWidget* widget = window_->nextInFocusChain(); widget != window_; widget = widget->nextInFocusChain()) {
        if ((widget->focusPolicy() & Qt::TabFocus) != 0 && widget->focusProxy() == nullptr && widget->isVisible() &&
            widget->isEnabled() && widget->window() == window_) {
            stops.push_back(widget);
        }
    }
    auto next = std::find(stops.begin(), stops.end(), tabs->tabBar());
    ASSERT_NE(next, stops.end());
    const QWidget* corner = tabs->cornerWidget(Qt::TopRightCorner);
    while (next != stops.end() && (*next == tabs->tabBar() || tabs->tabBar()->isAncestorOf(*next) ||
                                   (corner != nullptr && corner->isAncestorOf(*next)))) {
        ++next;
    }
    ASSERT_NE(next, stops.end());
    EXPECT_TRUE(settings->isAncestorOf(*next)) << (*next)->metaObject()->className() << " "
                                               << (*next)->objectName().toStdString();
    tabs->setCurrentIndex(0);
}

// Tab goes as the window is read, on every tab: the tab bar, then the right
// end of its row (Export, after the title bar's buttons where the app has
// no bar of its own), then the tab's own controls. Export was the last stop.
TEST_F(KeyboardInWindow, ExportFollowsTheTabBarOnEveryTab) {
    auto* tabs = window_->findChild<QTabWidget*>();
    auto* export_button = window_->findChild<QPushButton*>("tabExportButton");
    ASSERT_NE(tabs, nullptr);
    ASSERT_NE(export_button, nullptr);
    const QWidget* corner = tabs->cornerWidget(Qt::TopRightCorner);
    for (int tab = 0; tab < tabs->count(); ++tab) {
        tabs->setCurrentIndex(tab);
        QApplication::processEvents();
        const QWidget* page = tabs->currentWidget();
        const std::vector<QWidget*> stops = dev::tab_stops(window_);
        const auto bar = std::find(stops.begin(), stops.end(), tabs->tabBar());
        const auto exported = std::find(stops.begin(), stops.end(), export_button);
        ASSERT_NE(bar, stops.end()) << tab;
        ASSERT_NE(exported, stops.end()) << tab;
        ASSERT_LT(bar, exported) << tab;
        for (auto stop = stops.begin(); stop != bar; ++stop) {
            EXPECT_FALSE(page->isAncestorOf(*stop)) << tab << " " << (*stop)->metaObject()->className();
        }
        for (auto stop = bar + 1; stop != exported; ++stop) {  // the bar's scroll arrows, the corner's
            EXPECT_TRUE(tabs->tabBar()->isAncestorOf(*stop) || corner->isAncestorOf(*stop))
                << tab << " " << (*stop)->metaObject()->className();
        }
        // Then the page's own, where it has any (Worst Frames has none with no video scored).
        const auto in_page = [page](const QWidget* stop) { return page->isAncestorOf(stop); };
        if (std::any_of(stops.begin(), stops.end(), in_page)) {
            ASSERT_NE(exported + 1, stops.end()) << tab;
            EXPECT_TRUE(in_page(*(exported + 1))) << tab << " " << (*(exported + 1))->metaObject()->className();
        }
    }
    tabs->setCurrentIndex(0);
}

// No two of the window's keys are the same, and none is a key the text
// boxes, the tables or Video Compare already take for themselves.
TEST(Keyboard, TheShortcutsTakeNoKeyAlreadyTaken) {
    // Keys of the system's and the text boxes' a window-wide action must not
    // take, beyond those refused_key refuses.
    std::vector<QKeySequence> system;
    for (const QKeySequence::StandardKey standard :
         {QKeySequence::Find, QKeySequence::Save, QKeySequence::Close, QKeySequence::Quit, QKeySequence::Print,
          QKeySequence::NextChild, QKeySequence::PreviousChild}) {
        for (const QKeySequence& keys : QKeySequence::keyBindings(standard)) {
            system.push_back(keys);
        }
    }
    system.emplace_back(Qt::CTRL | Qt::Key_PageDown);  // Settings' sections, Metric Graphs' metrics
    system.emplace_back(Qt::CTRL | Qt::Key_PageUp);
    for (const KeyAction& action : key_actions()) {
        EXPECT_FALSE(action_text(action.id).isEmpty()) << action.id;
        EXPECT_LE(action.defaults.size(), 2U) << action.id;
        for (const QKeySequence& keys : action.defaults) {
            EXPECT_TRUE(refused_key(keys, action.group).isEmpty())
                << action.id << " " << keys.toString().toStdString();
            EXPECT_FALSE(clashing_action(action.id, keys, {})) << action.id << " " << keys.toString().toStdString();
            if (action.group == KeyGroup::window || action.group == KeyGroup::tabs) {
                EXPECT_EQ(std::count(system.begin(), system.end(), keys), 0) << action.id;
            }
        }
    }
    // The developers' keys (Ctrl+Alt+Shift+F1 to F7) and the window's own
    // can't be given to any action.
    for (const KeyGroup group : {KeyGroup::window, KeyGroup::video_compare}) {
        for (int key = Qt::Key_F1; key <= Qt::Key_F7; ++key) {
            EXPECT_FALSE(refused_key(QKeySequence(Qt::CTRL | Qt::ALT | Qt::SHIFT | key), group).isEmpty());
        }
        for (const QKeySequence& keys : {QKeySequence(Qt::Key_Tab), QKeySequence(Qt::CTRL | Qt::Key_Tab),
                                         QKeySequence(Qt::CTRL | Qt::Key_PageDown),
                                         QKeySequence(Qt::Key_Escape), QKeySequence(QKeySequence::Copy),
                                         // The menus' keys and the system's window keys.
                                         QKeySequence(Qt::Key_Menu), QKeySequence(Qt::SHIFT | Qt::Key_F10),
                                         QKeySequence(Qt::ALT | Qt::Key_Down),
#ifdef Q_OS_MACOS
                                         QKeySequence(Qt::CTRL | Qt::Key_Q), QKeySequence(Qt::CTRL | Qt::Key_W)
#else
                                         QKeySequence(Qt::ALT | Qt::Key_F4), QKeySequence(Qt::ALT | Qt::Key_Space)
#endif
         }) {
            EXPECT_FALSE(refused_key(keys, group).isEmpty()) << keys.toString().toStdString();
        }
    }
    // A plain letter stops typing everywhere but Video Compare.
    EXPECT_FALSE(refused_key(QKeySequence(Qt::Key_K), KeyGroup::window).isEmpty());
    EXPECT_TRUE(refused_key(QKeySequence(Qt::Key_K), KeyGroup::video_compare).isEmpty());
    // The developers' keys (VML_DEV=1) are taken before any shortcut, so none
    // can be given to an action.
    for (const dev::Key& key : dev::keys()) {
        for (const KeyGroup group : {KeyGroup::window, KeyGroup::video_compare}) {
            EXPECT_FALSE(refused_key(key.keys, group).isEmpty()) << key.keys.toString().toStdString();
        }
    }
}

// What the property means: Tab from a table with rows reaches the next
// control.
TEST(Keyboard, TabFromATableWithRowsLeavesIt) {
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* table = new QTableWidget(2, 2);
    table->setTabKeyNavigation(false);
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            table->setItem(row, column, new QTableWidgetItem(QStringLiteral("x")));
        }
    }
    auto* after = new QPushButton(QStringLiteral("after"));
    layout->addWidget(table);
    layout->addWidget(after);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    table->setFocus(Qt::TabFocusReason);
    table->setCurrentCell(0, 0);
    QTest::keyClick(table, Qt::Key_Tab);
    EXPECT_EQ(QApplication::focusWidget(), after);
    QTest::keyClick(after, Qt::Key_Backtab, Qt::ShiftModifier);
    EXPECT_EQ(QApplication::focusWidget(), table);
    QTest::keyClick(table, Qt::Key_Right);
    EXPECT_EQ(table->currentColumn(), 1);  // the arrows still move between the cells
}

// The Range's time boxes: one Tab leaves each (Qt's went through its four
// sections first); the arrows still move between the sections.
TEST(Keyboard, TabLeavesATimeBoxAtOnce) {
    OptionsPanel panel({});
    VmafOptions options;
    options.set_time_range(0, 1000);
    panel.show_options(options, {options});
    panel.show();
    panel.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&panel));
    QTimeEdit* start = panel.range_start_edit;
    ASSERT_TRUE(start->isVisible());
    start->setFocus(Qt::TabFocusReason);
    start->setCurrentSection(QDateTimeEdit::HourSection);
    QTest::keyClick(start, Qt::Key_Tab);
    EXPECT_NE(QApplication::focusWidget(), start);
    start->setFocus(Qt::TabFocusReason);
    start->setCurrentSection(QDateTimeEdit::HourSection);
    QTest::keyClick(start, Qt::Key_Right, Qt::NoModifier);
    QTest::keyClick(start, Qt::Key_Right, Qt::NoModifier);
    QTest::keyClick(start, Qt::Key_Right, Qt::NoModifier);
    EXPECT_EQ(start->currentSection(), QDateTimeEdit::MinuteSection);  // past "00:" to the minutes
}

// Enter presses a button the keys moved to, as Space does; after a click
// Enter is left alone (nothing shows where the focus is).
TEST(Keyboard, EnterPressesAButtonTheKeysMovedTo) {
    keyboard::install();
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* first = new QPushButton(QStringLiteral("first"));
    auto* second = new QPushButton(QStringLiteral("second"));
    layout->addWidget(first);
    layout->addWidget(second);
    int pressed = 0;
    QObject::connect(second, &QPushButton::clicked, [&pressed] { ++pressed; });
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    first->setFocus(Qt::OtherFocusReason);
    QTest::keyClick(first, Qt::Key_Tab);
    ASSERT_EQ(QApplication::focusWidget(), second);
    EXPECT_TRUE(keyboard::focus_visible());
    QTest::keyClick(second, Qt::Key_Return);
    EXPECT_EQ(pressed, 1);
    QTest::mouseClick(first, Qt::LeftButton);
    EXPECT_FALSE(keyboard::focus_visible());
    second->setFocus(Qt::OtherFocusReason);
    QTest::keyClick(second, Qt::Key_Return);
    QApplication::processEvents();
    EXPECT_EQ(pressed, 1);
}

// In a dialog too, as on Windows: Tab to Cancel, beside the default button
// Import, and Enter cancels; it imported (the default's) with the ring on
// Cancel. With no ring (the focus put there otherwise, as after a click),
// Enter is the default button's still.
TEST(Keyboard, EnterInADialogPressesTheButtonTheKeysMovedTo) {
    keyboard::install();
    Message message;
    message.title = QStringLiteral("Import settings");
    message.text = QStringLiteral("Import?");
    message.buttons = {{QStringLiteral("Import"), MessageButton::Role::primary},
                       {QStringLiteral("Cancel"), MessageButton::Role::plain}};
    message.default_button = 0;
    for (const bool ringed : {true, false}) {
        std::optional<int> answered;
        QPointer<AppDialog> dialog =
            message_dialog(nullptr, message, [&answered](const MessageAnswer& answer) { answered = answer.button; });
        dialog->show();
        dialog->activateWindow();
        ASSERT_TRUE(QTest::qWaitForWindowActive(dialog));
        QPushButton* cancel = nullptr;
        for (QPushButton* button : dialog->findChildren<QPushButton*>()) {
            if (button->text() == QStringLiteral("Cancel")) {
                cancel = button;
            }
        }
        ASSERT_NE(cancel, nullptr);
        ASSERT_NE(QApplication::focusWidget(), cancel);  // on the default, Import
        if (ringed) {
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
            ASSERT_EQ(QApplication::focusWidget(), cancel);
            EXPECT_TRUE(keyboard::focus_visible());
        } else {
            keyboard::set_focus_visible(false);
            cancel->setFocus(Qt::OtherFocusReason);
            ASSERT_EQ(QApplication::focusWidget(), cancel);
            EXPECT_FALSE(keyboard::focus_visible());
        }
        QTest::keyClick(cancel, Qt::Key_Return);
        QApplication::processEvents();
        EXPECT_EQ(answered, ringed ? 1 : 0) << (ringed ? "ringed" : "not ringed");
        delete dialog.data();
    }
    keyboard::set_focus_visible(false);
}

// An arrow a panel takes for itself (Video Compare's switch the test
// video) moves no focus, and shows no ring: a control clicked before it
// keeps Space for the panel. An arrow that moves the focus shows it.
TEST(Keyboard, AnArrowShowsTheRingOnlyIfItMovedTheFocus) {
    keyboard::install();
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* clicked = new QPushButton(QStringLiteral("clicked"));
    auto* table = new QTableWidget(3, 1);
    layout->addWidget(clicked);
    layout->addWidget(table);
    // As a panel's: Right does something else, Down goes to the table. Not as Tab goes there, which shows the ring
    // by itself (a push button's own Down does so).
    struct PanelsArrows : QObject {
        explicit PanelsArrows(QWidget* below) : below_(below) {}
        bool eventFilter(QObject* /*watched*/, QEvent* event) override {
            if (event->type() != QEvent::KeyPress) {
                return false;
            }
            const int key = static_cast<QKeyEvent*>(event)->key();
            if (key == Qt::Key_Down) {
                below_->setFocus(Qt::OtherFocusReason);
            }
            return key == Qt::Key_Down || key == Qt::Key_Right;
        }
        QWidget* below_;
    } arrows(table);
    clicked->installEventFilter(&arrows);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    keyboard::set_focus_visible(false);
    clicked->setFocus(Qt::MouseFocusReason);
    QTest::keyClick(clicked, Qt::Key_Right);
    QApplication::processEvents();
    EXPECT_FALSE(keyboard::focus_visible());
    // A focus moved by an arrow: shown.
    QTest::keyClick(clicked, Qt::Key_Down);
    QApplication::processEvents();
    ASSERT_EQ(QApplication::focusWidget(), table);
    EXPECT_TRUE(keyboard::focus_visible());
    keyboard::set_focus_visible(false);
}

}  // namespace
}  // namespace vml::app
