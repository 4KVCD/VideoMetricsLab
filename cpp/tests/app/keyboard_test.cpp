// Window navigation, keyboard focus and the shortcuts shared by F1 and Settings.
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QHash>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QPointer>
#include <QScreen>
#include <QScrollArea>
#include <QStringList>
#include <QTabBar>
#include <QTableView>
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
#include "test_window.h"
#include "options_panel.h"
#include "key_bindings.h"
#include "shortcuts.h"
#include "shortcuts_page.h"
#include "vml/options.h"
#include "vml/settings.h"

namespace vml::app {
namespace {

// Both the F1 dialog and key editors can have a hidden predecessor awaiting deletion.
template <class T>
T* visible_child(QWidget* parent) {
    for (T* child : parent->findChildren<T*>()) {
        if (child->isVisible()) {
            return child;
        }
    }
    return nullptr;
}

class KeyboardInWindow : public WindowTest {
protected:
    void SetUp() override {
        ASSERT_TRUE(activate(window_));
        tabs_->setCurrentIndex(0);
    }
    void TearDown() override {
        if (auto* list = visible_child<ShortcutsDialog>(window_)) {
            list->close();
        }
        use_bindings({}, {});
        keyboard::set_focus_visible(false);
        tabs_->setCurrentIndex(0);
    }

    // Building Settings on first use can deactivate the offscreen window.
    static bool open_settings() {
        tabs_->setCurrentIndex(tabs_->count() - 1);
        QApplication::processEvents();
        return activate(window_);
    }

    static void expect_rows(ShortcutsDialog* list, int tab, const QStringList& extra = {});

    static ShortcutsDialog* open_list(int tab) {
        if (!activate(window_)) {
            return nullptr;
        }
        tabs_->setCurrentIndex(tab);
        QTest::keyClick(QApplication::focusWidget(), Qt::Key_F1);
        auto* list = visible_child<ShortcutsDialog>(window_);
        return list && activate(list) ? list : nullptr;
    }
};

TEST_F(KeyboardInWindow, TabOrderAndNavigationAcrossEveryPage) {
    ASSERT_EQ(tabs_->count(), 8);  // Ctrl+1 through Ctrl+8
    const auto per_tab = std::count_if(key_actions().begin(), key_actions().end(),
                                       [](const KeyAction& action) { return action.group == KeyGroup::tabs; });
    EXPECT_EQ(per_tab, tabs_->count());

    // Every focusable table must let Tab leave even when it has rows.
    int tables = 0;
    for (auto* view : window_->findChildren<QTableView*>()) {
        if (view->focusPolicy() != Qt::NoFocus) {
            ++tables;
            EXPECT_FALSE(view->tabKeyNavigation()) << view->objectName().toStdString();
        }
    }
    EXPECT_GE(tables, 6);

    // Video Compare's own arrows must leave the tab bar's alone.
    tabs_->setCurrentIndex(2);  // Worst Frames
    tabs_->tabBar()->setFocus(Qt::TabFocusReason);
    QTest::keyClick(tabs_->tabBar(), Qt::Key_Right);
    EXPECT_EQ(tabs_->currentIndex(), 3);  // Video Compare
    QTest::keyClick(tabs_->tabBar(), Qt::Key_Right);
    EXPECT_EQ(tabs_->currentIndex(), 4);
    QTest::keyClick(tabs_->tabBar(), Qt::Key_Left);
    QTest::keyClick(tabs_->tabBar(), Qt::Key_Left);
    EXPECT_EQ(tabs_->currentIndex(), 2);

    // The bar, then Export (allowing corner controls), then the page's own stops.
    auto* export_button = window_->findChild<QPushButton*>("tabExportButton");
    ASSERT_NE(export_button, nullptr);
    const QWidget* corner = tabs_->cornerWidget(Qt::TopRightCorner);
    for (int tab = 0; tab < tabs_->count(); ++tab) {
        SCOPED_TRACE(tab);
        tabs_->setCurrentIndex(tab);
        QApplication::processEvents();
        const QWidget* page = tabs_->currentWidget();
        const std::vector<QWidget*> stops = dev::tab_stops(window_);
        const auto bar = std::find(stops.begin(), stops.end(), tabs_->tabBar());
        const auto exported = std::find(stops.begin(), stops.end(), export_button);
        const auto in_page = [page](const QWidget* stop) { return page->isAncestorOf(stop); };
        ASSERT_NE(bar, stops.end());
        ASSERT_NE(exported, stops.end());
        ASSERT_LT(bar, exported);
        EXPECT_TRUE(std::none_of(stops.begin(), bar, in_page));
        for (auto stop = bar + 1; stop != exported; ++stop) {
            EXPECT_TRUE(tabs_->tabBar()->isAncestorOf(*stop) || (corner && corner->isAncestorOf(*stop)));
        }
        const auto first = std::find_if(stops.begin(), stops.end(), in_page);
        if (first == stops.end()) {
            EXPECT_NE(tab, tabs_->count() - 1) << "no Tab stop in Settings";
        } else {
            EXPECT_EQ(first, exported + 1);
        }
    }
}

TEST_F(KeyboardInWindow, WindowShortcutsRespectSettingsAndDisabledButtons) {
    QWidget* focus = QApplication::focusWidget();
    ASSERT_NE(focus, nullptr);
    QTest::keyClick(focus, Qt::Key_Comma, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), tabs_->count() - 1);  // Settings, the last
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 2);
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_F1);
    auto* list = visible_child<ShortcutsDialog>(window_);
    ASSERT_NE(list, nullptr);
    list->close();
    tabs_->setCurrentIndex(0);
    const QPushButton* run = button_saying(window_, "Calculate metrics");
    ASSERT_NE(run, nullptr);
    EXPECT_TRUE(run->toolTip().endsWith("Shortcut: F5")) << run->toolTip().toStdString();

    // Ctrl+PgDn and Ctrl+PgUp step within Settings. Ctrl+Tab leaves it.
    ASSERT_TRUE(open_settings());
    const int settings_tab = tabs_->currentIndex();
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    sections->setCurrentIndex(0);
    auto* field = window_->findChild<QWidget*>("ffmpegFolder");  // a control inside Settings
    ASSERT_NE(field, nullptr);
    field->setFocus();
    QTest::keyClick(field, Qt::Key_PageDown, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 1);
    EXPECT_EQ(tabs_->currentIndex(), settings_tab);
    QTest::keyClick(sections->currentWidget(), Qt::Key_PageUp, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 0);
    // With the focus on the page above the sections, where a tab switched to
    // by a key (Ctrl+,) puts it.
    tabs_->currentWidget()->setFocus();
    QTest::keyClick(tabs_->currentWidget(), Qt::Key_PageDown, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 1);
    QTest::keyClick(tabs_->currentWidget(), Qt::Key_PageUp, Qt::ControlModifier);
    EXPECT_EQ(sections->currentIndex(), 0);
    field->setFocus();
    QTest::keyClick(field, Qt::Key_Tab, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 0);  // past the last tab: the first
    EXPECT_EQ(sections->currentIndex(), 0);

    ASSERT_TRUE(open_settings());
    auto* use = window_->findChild<QCheckBox*>("useKeyboardShortcuts");
    ASSERT_NE(use, nullptr);
    use->setChecked(false);
    tabs_->setCurrentIndex(0);
    tabs_->tabBar()->setFocus();  // the box ticked is on a page now hidden
    QTest::keyClick(tabs_->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 0);
    EXPECT_FALSE(run->toolTip().contains("Shortcut")) << run->toolTip().toStdString();
    use->setChecked(true);
    QTest::keyClick(tabs_->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 2);
    EXPECT_TRUE(run->toolTip().endsWith("Shortcut: F5")) << run->toolTip().toStdString();

    // Ctrl+O during a run must not even switch to Videos.
    QPushButton* add = button_saying(window_, "Add files");
    ASSERT_NE(add, nullptr);
    add->setEnabled(false);
    tabs_->setCurrentIndex(2);
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_O, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 2);
    add->setEnabled(true);
}

const QString worst_enter = "Open the selected row of Worst Frames' lists in Video Compare";
const QString mouse_heading = "The mouse on Video Compare's video";

// A tab change, rebind or resize can destroy every row. Read each layout once.
struct HelpRows {
    QStringList headings;
    QStringList labels;
    QHash<QString, QRect> bounds;

    explicit HelpRows(const QScrollArea* scroll) {
        for (const auto* label : scroll->widget()->findChildren<QLabel*>()) {
            const QString text = label->text();
            labels.append(text);
            if (label->property("vmlRole").toString() == "title") {
                headings.append(text);
                bounds.insert(text, label->geometry());
            }
        }
    }
};

void KeyboardInWindow::expect_rows(ShortcutsDialog* list, int tab, const QStringList& extra) {
    const QStringList global{group_text(KeyGroup::window), group_text(KeyGroup::tabs)};
    SCOPED_TRACE(tab);
    EXPECT_EQ(tabs_->currentIndex(), tab);
    auto* scroll = list->findChild<QScrollArea*>();
    ASSERT_NE(scroll, nullptr);
    const HelpRows rows(scroll);
    EXPECT_EQ(rows.headings, global + extra);
    EXPECT_EQ(rows.labels.contains(worst_enter), tab == 2);
    const QString name = tabs_->tabText(tab).remove('&');
    auto* heading = list->findChild<QLabel*>("shortcutsHeading");
    ASSERT_NE(heading, nullptr);
    EXPECT_EQ(heading->text(), extra.isEmpty() ? QString("Keys anywhere in the window") : "Keys on " + name);
}

TEST_F(KeyboardInWindow, F1FollowsTabShortcutsWithoutLosingFocus) {
    auto* list = open_list(0);
    ASSERT_NE(list, nullptr);
    auto* focus = list->findChild<QScrollArea*>();
    ASSERT_NE(focus, nullptr);
    ASSERT_EQ(QApplication::focusWidget(), focus);
    const QString graphs = group_text(KeyGroup::graphs);
    const auto kept = [&] {
        EXPECT_EQ(QApplication::activeWindow(), list);
        EXPECT_EQ(QApplication::focusWidget(), focus);
    };
    expect_rows(list, 0, {group_text(KeyGroup::videos)});
    QTest::keyClick(focus, Qt::Key_2, Qt::ControlModifier);
    expect_rows(list, 1, {graphs});
    kept();
    QTest::keyClick(focus, Qt::Key_Tab, next_tab_keys(false)[0].keyboardModifiers());
    expect_rows(list, 2, {graphs, group_text(KeyGroup::worst_frames)});
    QTest::keyClick(focus, Qt::Key_Backtab, next_tab_keys(true)[0].keyboardModifiers());
    EXPECT_EQ(tabs_->currentIndex(), 1);
    kept();
    // Rebound: the new key, not the old one.
    use_bindings({{"tab_4", {QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_F4)}}}, {});
    QTest::keyClick(focus, Qt::Key_4, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 1);
    QTest::keyClick(focus, Qt::Key_F4, Qt::ControlModifier | Qt::ShiftModifier);
    EXPECT_EQ(tabs_->currentIndex(), 3);
    kept();
    use_bindings({}, {});
    expect_rows(list, 3, {group_text(KeyGroup::video_compare), mouse_heading});
    // A focused key label gets destroyed on a tab switch. Focus returns to the list.
    auto* label = focus->findChild<QLabel*>();
    ASSERT_NE(label, nullptr);
    label->setFocus(Qt::MouseFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), label);
    QTest::keyClick(label, Qt::Key_1, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 0);
    kept();
}

TEST_F(KeyboardInWindow, F1TracksTabChangesAndGestureRebinding) {
    auto* list = open_list(4);
    ASSERT_NE(list, nullptr);
    expect_rows(list, 4, {group_text(KeyGroup::graphs)});
    for (int tab : {5, 6}) {
        tabs_->setCurrentIndex(tab);
        expect_rows(list, tab);
    }
    auto* focus = list->findChild<QScrollArea*>();
    ASSERT_NE(focus, nullptr);
    tabs_->setCurrentIndex(3);
    const auto gestures = [focus](bool single) {
        const HelpRows rows(focus);
        EXPECT_EQ(rows.labels.contains(gesture_text("click")), single);
        EXPECT_EQ(rows.labels.contains(gesture_text("double_click")), !single);
    };
    gestures(false);
    use_bindings({}, {{"click", "next_worst"}, {"double_click", ""}});
    gestures(true);
}

// Expanding and shrinking keeps the checkbox under the pointer until the dialog hits the screen edge.
TEST_F(KeyboardInWindow, TheListOfKeysFitsItsRowsAndTheScreen) {
    ShortcutsDialog* list = open_list(5);
    ASSERT_NE(list, nullptr);
    auto* all = list->findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    auto* scroll = list->findChild<QScrollArea*>();
    ASSERT_NE(scroll, nullptr);
    const QSize short_list = scroll->widget()->sizeHint();
    const QPoint box = all->mapToGlobal(QPoint(0, 0));
    all->click();
    EXPECT_EQ(HelpRows(scroll).headings.size(), static_cast<qsizetype>(key_groups().size()) + 1);  // and mouse
    EXPECT_EQ(all->mapToGlobal(QPoint(0, 0)), box);
    EXPECT_GT(scroll->widget()->sizeHint().height(), short_list.height());
    all->click();
    EXPECT_EQ(scroll->widget()->sizeHint(), short_list);
    EXPECT_EQ(list->size(), list->minimumSizeHint());
    EXPECT_EQ(all->mapToGlobal(QPoint(0, 0)), box);
}

TEST(ShortcutsLayout, ExpandingRespectsTheReadingEdgeAndScreenBounds) {
    ShortcutsDialog dialog;
    dialog.present();
    auto* list = &dialog;
    auto* all = list->findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    // Right to left, its right edge kept (the box's side), whatever its new width.
    list->setLayoutDirection(Qt::RightToLeft);
    const int right = list->frameGeometry().right();
    all->click();
    EXPECT_EQ(list->frameGeometry().right(), right);
    all->click();
    list->setLayoutDirection(Qt::LeftToRight);

    const QRect free = list->screen()->availableGeometry();
    list->move(free.left() + 10, free.bottom() - free.height() / 8);
    const QPoint put = list->pos();
    all->click();
    const QRect frame = list->frameGeometry();
    EXPECT_EQ(frame.bottom(), free.bottom());
    EXPECT_GE(frame.top(), free.top());
    EXPECT_LT(frame.top(), put.y());
    EXPECT_EQ(frame.left(), put.x());
    EXPECT_FALSE(list->testAttribute(Qt::WA_Moved));  // centred again at the next F1
}

TEST(ShortcutsLayout, AllRowsFitInOneOrTwoColumns) {
    ShortcutsDialog list(nullptr, true);
    list.present();
    auto* scroll = list.findChild<QScrollArea*>();
    ASSERT_NE(scroll, nullptr);
    // The same labels must sit side by side on a wide screen and stack on a narrow one.
    for (const QSize room : {QSize(4000, 4000), QSize(300, 200)}) {
        list.fit_to(room);
        QApplication::processEvents();
        const HelpRows rows(scroll);
        const QRect window = rows.bounds.value(group_text(KeyGroup::window));
        const QRect graphs = rows.bounds.value(group_text(KeyGroup::graphs));
        ASSERT_TRUE(window.isValid() && graphs.isValid());
        if (room.width() == 300) {
            EXPECT_EQ(graphs.x(), window.x());
            EXPECT_GT(graphs.y(), window.y());
            EXPECT_LE(scroll->minimumWidth(), room.width());
            EXPECT_LE(scroll->minimumHeight(), room.height());
        } else {
            EXPECT_GT(graphs.x(), window.right());
            EXPECT_EQ(graphs.y(), window.y());
        }
    }
}

// Reopening preserves Show all, resets focus and leaves Close as the default.
TEST_F(KeyboardInWindow, TheListOfKeysOpensEachTimeOnTheList) {
    QPointer<ShortcutsDialog> last;
    for (int opening = 0; opening < 2; ++opening) {
        SCOPED_TRACE("opening " + std::to_string(opening));
        ShortcutsDialog* list = open_list(0);
        ASSERT_NE(list, nullptr);
        EXPECT_TRUE(last.isNull());  // closed, deleted
        last = list;
        QApplication::processEvents();  // the ring is placed once the events settle
        ASSERT_EQ(QApplication::focusWidget(), list->findChild<QScrollArea*>());
        EXPECT_FALSE(keyboard::focus_visible());
        const keyboard::FocusRing* ring = keyboard::ring_in(list);
        EXPECT_TRUE(ring == nullptr || !ring->isVisible());
        auto* all = list->findChild<QCheckBox*>("shortcutsShowAll");
        ASSERT_NE(all, nullptr);
        EXPECT_EQ(all->isChecked(), opening == 1);
        auto* change = list->findChild<QPushButton*>("shortcutsChange");
        ASSERT_NE(change, nullptr);
        EXPECT_FALSE(change->isDefault());
        if (opening == 0) {
            all->click();
            ASSERT_TRUE(activate(window_));
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_F1);
            EXPECT_EQ(window_->findChildren<ShortcutsDialog*>(), QList<ShortcutsDialog*>{list});
            ASSERT_TRUE(activate(list));
            change->setFocus(Qt::TabFocusReason);  // reached by Tab, then closed
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Escape);
        } else {
            all->click();
            list->findChild<QScrollArea*>()->setFocus();
            QTest::keyClick(QApplication::focusWidget(), Qt::Key_Return);  // Close's: not Settings
            EXPECT_EQ(tabs_->currentIndex(), 0);
        }
        EXPECT_FALSE(list->isVisible());
    }
}

TEST_F(KeyboardInWindow, TabShowsFocusAndChangeKeysOpensSettings) {
    auto* list = open_list(0);
    ASSERT_NE(list, nullptr);
    auto* change = list->findChild<QPushButton*>("shortcutsChange");
    ASSERT_NE(change, nullptr);
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
    QApplication::processEvents();
    EXPECT_TRUE(keyboard::focus_visible());
    auto* ring = keyboard::ring_in(list);
    ASSERT_NE(ring, nullptr);
    EXPECT_TRUE(ring->isVisible());
    EXPECT_EQ(ring->target(), QApplication::focusWidget());
    // Change keys in Settings > Shortcuts opens that page, the list closed.
    QTest::keyClick(change, Qt::Key_Space);
    EXPECT_EQ(tabs_->currentIndex(), tabs_->count() - 1);
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    EXPECT_NE(qobject_cast<ShortcutsPage*>(sections->currentWidget()), nullptr);
    sections->setCurrentIndex(0);
    EXPECT_FALSE(list->isVisible());
}

int action_row(QTableWidget* table, const QString& id) {
    for (int row = 0; row < table->rowCount(); ++row) {
        if (auto* item = table->item(row, 0); item && item->data(Qt::UserRole).toString() == id) {
            return row;
        }
    }
    return -1;
}

TEST_F(KeyboardInWindow, AChangedKeyWorksAndTheOldOneNoLonger) {
    ASSERT_TRUE(open_settings());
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
    tabs_->setCurrentIndex(0);
    tabs_->tabBar()->setFocus();
    QTest::keyClick(tabs_->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 0);  // the old key: nothing
    QTest::keyClick(tabs_->tabBar(), Qt::Key_3, Qt::ControlModifier | Qt::ShiftModifier);
    EXPECT_EQ(tabs_->currentIndex(), 2);
    page->reset_all();
    tabs_->setCurrentIndex(0);
    QTest::keyClick(tabs_->tabBar(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 2);

    // Ctrl+1 inside the key editor is refused without switching tabs.
    tabs_->setCurrentIndex(tabs_->count() - 1);
    QApplication::processEvents();
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    sections->setCurrentWidget(page);
    QApplication::processEvents();
    QTableWidget* table = page->table_of("calculate");  // its card's
    ASSERT_NE(table, nullptr);
    const int calculate = action_row(table, "calculate");
    ASSERT_GE(calculate, 0);
    table->scrollToItem(table->item(calculate, 1));
    const QPoint cell = table->visualRect(table->model()->index(calculate, 1)).center();
    // Qt's item view needs a press on the same cell before the double-click.
    QTest::mouseClick(table->viewport(), Qt::LeftButton, Qt::NoModifier, cell);
    QTest::mouseDClick(table->viewport(), Qt::LeftButton, Qt::NoModifier, cell);
    auto* editor = table->findChild<QKeySequenceEdit*>();
    ASSERT_NE(editor, nullptr);
    editor->setFocus();
    QTest::keyClick(editor, Qt::Key_1, Qt::ControlModifier);
    QApplication::processEvents();
    EXPECT_EQ(tabs_->currentIndex(), tabs_->count() - 1);  // still Settings
    EXPECT_FALSE(page->note().isEmpty());
    EXPECT_EQ(table->item(calculate, 1)->text(), "F5");
    table->setCurrentCell(calculate, 1);
    table->setFocus();
    QTest::keyClick(table, Qt::Key_F2);
    editor = visible_child<QKeySequenceEdit>(table);
    ASSERT_NE(editor, nullptr);
    editor->setFocus();
    QTest::keyClick(editor, Qt::Key_NumLock);  // a lock key alone is no binding: still waiting
    QTest::keyClick(editor, Qt::Key_R, Qt::ControlModifier);
    QApplication::processEvents();
    EXPECT_EQ(table->item(calculate, 1)->text(), QKeySequence(Qt::CTRL | Qt::Key_R).toString(QKeySequence::NativeText));
    page->reset_all();
}

TEST_F(KeyboardInWindow, ResettingARowKeepsTheFocusAndAHeldDeleteRemovesOneKey) {
    ASSERT_TRUE(open_settings());
    auto* page = window_->findChild<ShortcutsPage*>();
    ASSERT_NE(page, nullptr);
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    sections->setCurrentWidget(page);
    QApplication::processEvents();
    QTableWidget* table = page->table_of("export_all");
    ASSERT_NE(table, nullptr);
    const QKeySequence custom(Qt::CTRL | Qt::SHIFT | Qt::Key_K);
    ASSERT_TRUE(page->bind("export_all", 0, custom));
    const int row = action_row(table, "export_all");
    ASSERT_GE(row, 0);
    QWidget* reset = table->cellWidget(row, 3);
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
    EXPECT_EQ(table->currentRow(), action_row(table, "export_all"));
    for (int column : {1, 2}) {
        SCOPED_TRACE(column);
        ASSERT_TRUE(page->bind("export_all", 1, custom));
        table->setCurrentCell(action_row(table, "export_all"), column);
        table->setFocus();
        QKeyEvent press(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier);
        QApplication::sendEvent(table, &press);
        if (column == 1) {
            QKeyEvent held(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier, QString(), true);
            QApplication::sendEvent(table, &held);
        }
        EXPECT_EQ(keys_for("export_all").size(), 1U);
    }
    EXPECT_EQ(table->currentRow(), action_row(table, "export_all"));
    EXPECT_EQ(table->currentColumn(), 2);

    // Fixed keys have searchable labels in the right card and no editable cell.
    QTableWidget* graphs = page->table_of("graph_zoom_in");
    ASSERT_NE(graphs, nullptr);
    QLabel* hide = nullptr;
    QLabel* enter = nullptr;
    for (auto* label : page->findChildren<QLabel*>()) {
        if (label->text() == "Hide the cursor" && graphs->parentWidget()->isAncestorOf(label)) {
            hide = label;
        } else if (label->text() == worst_enter) {
            enter = label;
        }
    }
    ASSERT_NE(hide, nullptr);
    EXPECT_TRUE(hide->font().italic());
    EXPECT_EQ(graphs->findItems("Hide the cursor", Qt::MatchExactly).size(), 0);
    ASSERT_NE(enter, nullptr);
    EXPECT_EQ(enter->parentWidget()->objectName(),
              QStringLiteral("shortcutsCard%1").arg(static_cast<int>(KeyGroup::worst_frames)));
    auto* search = page->findChild<QLineEdit*>("shortcutsSearch");
    ASSERT_NE(search, nullptr);
    search->setText("worst frames' lists");
    EXPECT_FALSE(enter->isHidden());
    EXPECT_TRUE(hide->isHidden());
    search->clear();
    page->reset_all();
}

TEST(Keyboard, WheelCountsWholeNotchesWithinEachGesture) {
    WheelNotches notches;
    const auto add = [&](int delta, unsigned long at = 0, Qt::ScrollPhase phase = Qt::NoScrollPhase,
                         Qt::KeyboardModifiers modifiers = Qt::NoModifier) {
        QWheelEvent event({}, {}, {}, QPoint(0, delta), Qt::NoButton, modifiers, phase, false);
        event.setTimestamp(at);
        return notches.add(event);
    };
    EXPECT_EQ(add(120), 1);
    EXPECT_EQ(add(-240), -2);
    for (int part = 1; part <= 12; ++part) {
        EXPECT_EQ(add(30), part % 4 == 0 ? 1 : 0);
    }
    EXPECT_EQ(add(90), 0);
    EXPECT_EQ(add(-60), 0);  // reversing discards the partial notch
    EXPECT_EQ(add(-60), -1);
    EXPECT_EQ(add(90), 0);
    EXPECT_EQ(add(60, 0, Qt::NoScrollPhase, Qt::ControlModifier), 0);
    EXPECT_EQ(add(60, 0, Qt::NoScrollPhase, Qt::ControlModifier), 1);
    EXPECT_EQ(add(600, 0, Qt::ScrollMomentum, Qt::ControlModifier), 0);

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

TEST(Keyboard, MouseBindingsAndEditorKeepPlayPauseExclusive) {
    const MouseBindings mouse{{"click", ""}, {"wheel_up", "zoom_in"}};
    EXPECT_EQ(parse_mouse_bindings(mouse_bindings_json(mouse)), mouse);
    EXPECT_TRUE(parse_mouse_bindings(R"({"click": "launch_rockets", "nope": "play_pause"})").empty());
    // Play/Pause cannot go on a click unless the double-click is unbound.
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
        ASSERT_NE(choice, nullptr);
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
    auto* mouse_group = page.findChild<QWidget*>("shortcutsMouse");
    ASSERT_NE(mouse_group, nullptr);
    const int box_height = mouse_group->height();
    EXPECT_TRUE(page.mouse_note().isEmpty());

    choose(0, "play_pause");
    EXPECT_EQ(action_for_gesture("click"), "play_pause");
    EXPECT_EQ(action_for_gesture("double_click"), "");
    EXPECT_EQ(box(1)->currentData().toString(), QString());
    EXPECT_FALSE(page.mouse_note().isEmpty());
    EXPECT_EQ(note->geometry(), before);
    EXPECT_EQ(mouse_group->height(), box_height);
    EXPECT_EQ(parse_mouse_bindings(settings.mouse_bindings_json),
              (MouseBindings{{"click", "play_pause"}, {"double_click", ""}}));

    choose(2, "zoom_in");  // another gesture: the line goes
    EXPECT_TRUE(page.mouse_note().isEmpty());
    EXPECT_EQ(mouse_group->height(), box_height);

    choose(1, "zoom_100");
    EXPECT_EQ(action_for_gesture("click"), "");
    EXPECT_EQ(action_for_gesture("double_click"), "zoom_100");
    EXPECT_FALSE(page.mouse_note().isEmpty());

    page.reset_all();
    EXPECT_TRUE(page.mouse_note().isEmpty());
    EXPECT_EQ(action_for_gesture("double_click"), "zoom_toggle");
    use_bindings({}, {});
}

TEST(Keyboard, DefaultAndSavedKeysRespectReservedKeysAndConflicts) {
    QList<QKeySequence> system;
    for (const QKeySequence::StandardKey standard :
         {QKeySequence::Find, QKeySequence::Save, QKeySequence::Close, QKeySequence::Quit, QKeySequence::Print,
          QKeySequence::NextChild, QKeySequence::PreviousChild}) {
        system.append(QKeySequence::keyBindings(standard));
    }
    system.emplaceBack(Qt::CTRL | Qt::Key_PageDown);  // Settings' sections, Metric Graphs' metrics
    system.emplaceBack(Qt::CTRL | Qt::Key_PageUp);
    for (const KeyAction& action : key_actions()) {
        EXPECT_FALSE(action_text(action.id).isEmpty()) << action.id;
        EXPECT_LE(action.defaults.size(), 2U) << action.id;
        for (const QKeySequence& keys : action.defaults) {
            EXPECT_TRUE(refused_key(keys, action.group).isEmpty())
                << action.id << " " << keys.toString().toStdString();
            EXPECT_FALSE(clashing_action(action.id, keys, {})) << action.id << " " << keys.toString().toStdString();
            if (action.group == KeyGroup::window || action.group == KeyGroup::tabs) {
                EXPECT_FALSE(system.contains(keys)) << action.id;
            }
        }
    }
    // Reserved keys include developer shortcuts even with developer mode off.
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
        for (const dev::Key& key : dev::keys()) {
            EXPECT_FALSE(refused_key(key.keys, group).isEmpty()) << key.keys.toString().toStdString();
        }
    }
    // A plain letter stops typing everywhere but Video Compare.
    EXPECT_FALSE(refused_key(QKeySequence(Qt::Key_K), KeyGroup::window).isEmpty());
    EXPECT_TRUE(refused_key(QKeySequence(Qt::Key_K), KeyGroup::video_compare).isEmpty());

    const KeyBindings bindings{{"calculate", {QKeySequence(Qt::CTRL | Qt::Key_R)}}, {"cancel", {}}};
    const std::string json = key_bindings_json(bindings);
    EXPECT_EQ(parse_key_bindings(json), bindings);
    const KeyBindings read = parse_key_bindings(R"({"calculate": ["Ctrl+R", "not a key at all+++"], "gone": ["F9"]})");
    ASSERT_EQ(read.size(), 1U);
    EXPECT_EQ(read.at("calculate"), std::vector<QKeySequence>{QKeySequence(Qt::CTRL | Qt::Key_R)});

    // A custom binding beats a default. Among custom bindings, action order wins.
    KeyBindings keys = parse_key_bindings(R"({"settings": ["F5"]})");
    EXPECT_EQ(keys.at("settings"), std::vector<QKeySequence>{QKeySequence(Qt::Key_F5)});
    EXPECT_TRUE(keys.at("calculate").empty());
    keys = parse_key_bindings(R"({"cancel": ["Ctrl+K"], "pause": ["Ctrl+K", "Ctrl+J"]})");
    EXPECT_EQ(keys.at("pause"),
              (std::vector<QKeySequence>{QKeySequence(Qt::CTRL | Qt::Key_K), QKeySequence(Qt::CTRL | Qt::Key_J)}));
    EXPECT_TRUE(keys.at("cancel").empty());
    // Refused (the window's own), and a plain key outside Video Compare.
    keys = parse_key_bindings(R"({"export_all": ["Tab", "Ctrl+E"], "settings": ["K"]})");
    EXPECT_EQ(keys.at("export_all"), std::vector<QKeySequence>{QKeySequence(Qt::CTRL | Qt::Key_E)});
    EXPECT_TRUE(keys.at("settings").empty());
    // Delete is available in Video Compare even though Videos also uses it.
    keys = parse_key_bindings(R"({"show_source": ["Del"]})");
    EXPECT_EQ(keys.size(), 1U);
    EXPECT_EQ(keys.at("show_source"), std::vector<QKeySequence>{QKeySequence(Qt::Key_Delete)});
}

TEST(Keyboard, AllGroupsAppearInOrderAndMirrorRightToLeft) {
    QStringList groups;
    for (const KeyGroup group : key_groups()) {
        groups.push_back(group_text(group));
    }
    const auto listed = [&](KeyGroup group) {
        const auto& order = key_groups();
        EXPECT_NE(std::find(order.begin(), order.end(), group), order.end()) << group_text(group).toStdString();
    };
    for (const auto& action : key_actions()) {
        listed(action.group);
    }
    for (const auto& key : fixed_keys()) {
        listed(key.group);
    }
    ShortcutsDialog list;
    auto* all = list.findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    all->setChecked(true);
    groups.append(mouse_heading);
    const auto* scroll = list.findChild<QScrollArea*>();
    ASSERT_NE(scroll, nullptr);
    const HelpRows rows(scroll);
    EXPECT_EQ(rows.headings, groups);
    EXPECT_TRUE(rows.labels.contains(worst_enter));
    EXPECT_EQ(list.heading(), "Keys on every tab");
    const QSize screen = QGuiApplication::primaryScreen()->availableGeometry().size();
    EXPECT_LE(scroll->minimumHeight(), screen.height() * 3 / 4);
    EXPECT_LE(scroll->minimumWidth(), screen.width() * 9 / 10);
    EXPECT_GT(scroll->widget()->sizeHint().height(), scroll->minimumHeight());
    all->setChecked(false);
    EXPECT_EQ(list.heading(), "Keys anywhere in the window");  // no tab given
    EXPECT_EQ(HelpRows(scroll).headings, (QStringList{group_text(KeyGroup::window), group_text(KeyGroup::tabs)}));

    QGuiApplication::setLayoutDirection(Qt::RightToLeft);
    {
        const ShortcutsDialog mirrored;
        int labels = 0;
        for (const QLabel* label : mirrored.findChildren<QLabel*>()) {
            if (!label->text().isEmpty() && label->alignment().testFlag(Qt::AlignAbsolute)) {
                ++labels;
                EXPECT_TRUE(label->alignment().testFlag(Qt::AlignRight)) << label->text().toStdString();
            }
        }
        EXPECT_GT(labels, 20);
    }
    QGuiApplication::setLayoutDirection(Qt::LeftToRight);
}

TEST(Keyboard, TabLeavesATimeBoxAtOnce) {
    OptionsPanel panel({});
    VmafOptions options;
    options.set_time_range(0, 1000);
    panel.show_options(options, {options});
    panel.show();
    ASSERT_TRUE(activate(&panel));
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

void check_focus_ring() {
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* first = new QPushButton(QStringLiteral("first"));
    auto* second = new QPushButton(QStringLiteral("second"));
    layout->addWidget(first);
    layout->addWidget(second);
    auto* table = new QTableWidget(3, 1);
    layout->addWidget(table);
    int pressed = 0;
    QObject::connect(second, &QPushButton::clicked, [&pressed] { ++pressed; });
    window.show();
    ASSERT_TRUE(activate(&window));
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

    // As in a panel, Right handles a command and Down moves focus without a Tab event.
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
    first->installEventFilter(&arrows);
    keyboard::set_focus_visible(false);
    first->setFocus(Qt::MouseFocusReason);
    QTest::keyClick(first, Qt::Key_Right);
    QApplication::processEvents();
    EXPECT_FALSE(keyboard::focus_visible());
    // A focus moved by an arrow: shown.
    QTest::keyClick(first, Qt::Key_Down);
    QApplication::processEvents();
    ASSERT_EQ(QApplication::focusWidget(), table);
    EXPECT_TRUE(keyboard::focus_visible());
    keyboard::set_focus_visible(false);
}

// Without a ring Enter invokes the default button, even if Cancel has focus.
TEST(Keyboard, EnterFollowsTheFocusRingInWindowsAndDialogs) {
    keyboard::install();
    ASSERT_NO_FATAL_FAILURE(check_focus_ring());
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
        ASSERT_TRUE(activate(dialog));
        QPushButton* cancel = button_saying(dialog, "Cancel");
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

}  // namespace
}  // namespace vml::app
