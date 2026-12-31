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
#include <QScopeGuard>
#include <QScreen>
#include <QScrollArea>
#include <QStringList>
#include <QTabBar>
#include <QTableView>
#include <QTabWidget>
#include <QKeySequenceEdit>
#include <QTableWidget>
#include <QTest>
#include <QTimer>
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
#include "modal_parent.h"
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

bool focus_window(QWidget* window) {
    window->activateWindow();
    QApplication::processEvents();
    return QApplication::activeWindow() == window;
}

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
        ASSERT_TRUE(focus_window(window_));
        tabs_->setCurrentIndex(0);
    }
    void TearDown() override {
        if (list && list->isVisible()) {
            // End with an unmodified key. Qt retains Shift after a simulated Backtab,
            // which changes how the next table interprets selectRow().
            QTest::keyClick(list, Qt::Key_Escape);
            EXPECT_FALSE(list && list->isVisible());
            EXPECT_EQ(QApplication::keyboardModifiers(), Qt::NoModifier);
        }
        use_bindings({}, {});
        keyboard::set_focus_visible(false);
        tabs_->setCurrentIndex(0);
    }

    // Building Settings on first use can deactivate the offscreen window.
    static bool open_settings() {
        tabs_->setCurrentIndex(tabs_->count() - 1);
        return focus_window(window_);
    }

    static QTableWidget* shortcut_table(ShortcutsPage* page, const char* action) {
        auto* sections = window_->findChild<QTabWidget*>("settingsSections");
        EXPECT_NE(sections, nullptr) << action;
        if (!sections) return nullptr;
        sections->setCurrentWidget(page);
        QApplication::processEvents();
        EXPECT_EQ(sections->currentWidget(), page) << action;
        return page->table_of(action);
    }

    QPointer<ShortcutsDialog> list;
    QScrollArea* scroll = nullptr;
    QCheckBox* all = nullptr;
    QPushButton* change = nullptr;

    void open_list() {
        ASSERT_TRUE(focus_window(window_));
        QTest::keyClick(QApplication::focusWidget(), Qt::Key_F1);
        list = visible_child<ShortcutsDialog>(window_);
        ASSERT_TRUE(list && focus_window(list));
        scroll = list->findChild<QScrollArea*>();
        all = list->findChild<QCheckBox*>("shortcutsShowAll");
        change = list->findChild<QPushButton*>("shortcutsChange");
        ASSERT_TRUE(scroll && all && change);
        ASSERT_EQ(QApplication::focusWidget(), scroll);
        EXPECT_FALSE(change->isDefault());
    }
};

TEST_F(KeyboardInWindow, TabOrderAndNavigationAcrossEveryPage) {
    ASSERT_EQ(tabs_->count(), 8);
    // Focus changes synchronously. Appearance tests cover repainting when leaving Video Compare.
    const auto restore = qScopeGuard([enabled = window_->updatesEnabled()] { window_->setUpdatesEnabled(enabled); });
    window_->setUpdatesEnabled(false);
    auto* bar = tabs_->tabBar();
    tabs_->setCurrentIndex(tab_worst_frames);
    bar->setFocus(Qt::TabFocusReason);
    for (int target : {tab_frame_compare, tab_bitrate, tab_frame_compare, tab_worst_frames}) {
        QTest::keyClick(bar, target > tabs_->currentIndex() ? Qt::Key_Right : Qt::Key_Left);
        EXPECT_EQ(tabs_->currentIndex(), target);
    }

    auto* export_button = window_->findChild<QPushButton*>("tabExportButton");
    ASSERT_NE(export_button, nullptr);
    const QWidget* corner = tabs_->cornerWidget(Qt::TopRightCorner);
    const auto check_page = [&](int tab) {
        SCOPED_TRACE(tab);
        QTest::keyClick(bar, static_cast<Qt::Key>(Qt::Key_1 + tab), Qt::ControlModifier);
        ASSERT_EQ(tabs_->currentIndex(), tab);
        const auto stops = dev::tab_stops(window_);
        const auto start = std::find(stops.begin(), stops.end(), bar);
        const auto exported = std::find(stops.begin(), stops.end(), export_button);
        ASSERT_NE(exported, stops.end());
        ASSERT_LT(start, exported);
        for (auto stop = start + 1; stop != exported; ++stop) {
            EXPECT_TRUE(bar->isAncestorOf(*stop) || (corner && corner->isAncestorOf(*stop)));
        }
        // Search the whole chain so a page control ahead of the bar also fails.
        const auto in_page = [page = tabs_->currentWidget()](const QWidget* stop) { return page->isAncestorOf(stop); };
        const auto first = std::find_if(stops.begin(), stops.end(), in_page);
        if (first == stops.end()) {
            EXPECT_NE(tab, tab_settings) << "no Tab stop in Settings";
        } else {
            EXPECT_EQ(first, exported + 1);
        }
    };
    for (int tab = 0; tab < tabs_->count(); ++tab) check_page(tab);

    // Tab must leave every focusable table, including the ones built on first opening Settings.
    int outside_settings = 0;
    for (auto* view : window_->findChildren<QTableView*>()) {
        if (view->focusPolicy() == Qt::NoFocus) continue;
        if (!tabs_->widget(tab_settings)->isAncestorOf(view)) ++outside_settings;
        EXPECT_FALSE(view->tabKeyNavigation()) << view->objectName().toStdString();
    }
    EXPECT_GE(outside_settings, 6);
}

TEST_F(KeyboardInWindow, WindowShortcutsRespectSettingsAndDisabledButtons) {
    QWidget* focus = QApplication::focusWidget();
    ASSERT_NE(focus, nullptr);
    QTest::keyClick(focus, Qt::Key_Comma, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), tabs_->count() - 1);  // Settings, the last
    QTest::keyClick(QApplication::focusWidget(), Qt::Key_3, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), 2);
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
    // Try both a child control and the Settings page itself.
    for (QWidget* focus_target : {field, tabs_->currentWidget()}) {
        focus_target->setFocus();
        QTest::keyClick(focus_target, Qt::Key_PageDown, Qt::ControlModifier);
        EXPECT_EQ(sections->currentIndex(), 1);
        EXPECT_EQ(tabs_->currentIndex(), settings_tab);
        auto* target = focus_target == field ? sections->currentWidget() : focus_target;
        QTest::keyClick(target, Qt::Key_PageUp, Qt::ControlModifier);
        EXPECT_EQ(sections->currentIndex(), 0);
    }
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

TEST_F(KeyboardInWindow, F1TracksTheOpenTabAndRestoresFocusWhenALabelDisappears) {
    ASSERT_NO_FATAL_FAILURE(open_list());
    const QStringList global{group_text(KeyGroup::window), group_text(KeyGroup::tabs)};
    const QString graphs = group_text(KeyGroup::graphs);
    const auto expect_tab = [&](int tab, const QStringList& extra = {}) {
        SCOPED_TRACE(tab);
        EXPECT_EQ(tabs_->currentIndex(), tab);
        EXPECT_EQ(QApplication::activeWindow(), list.data());
        EXPECT_EQ(QApplication::focusWidget(), scroll);
        const HelpRows rows(scroll);
        EXPECT_EQ(rows.headings, global + extra);
        EXPECT_EQ(rows.labels.contains(worst_enter), tab == tab_worst_frames);
        const QString name = tabs_->tabText(tab).remove('&');
        EXPECT_EQ(list->heading(), extra.empty() ? QString("Keys anywhere in the window") : "Keys on " + name);
    };
    expect_tab(tab_videos, {group_text(KeyGroup::videos)});
    QTest::keyClick(scroll, Qt::Key_Tab, next_tab_keys(false)[0].keyboardModifiers());
    expect_tab(tab_graph, {graphs});
    QTest::keyClick(scroll, Qt::Key_3, Qt::ControlModifier);
    expect_tab(tab_worst_frames, {graphs, group_text(KeyGroup::worst_frames)});

    // A focused label disappears when the tab changes. The list should regain focus.
    auto* label = scroll->findChild<QLabel*>();
    ASSERT_NE(label, nullptr);
    label->setFocus(Qt::MouseFocusReason);
    ASSERT_EQ(QApplication::focusWidget(), label);
    QTest::keyPress(label, Qt::Key_6, Qt::ControlModifier);
    QTest::keyRelease(scroll, Qt::Key_6, Qt::ControlModifier);
    expect_tab(tab_bd_rate);
    QTest::keyClick(scroll, Qt::Key_Backtab, next_tab_keys(true)[0].keyboardModifiers());
    expect_tab(tab_bitrate, {graphs});
}

TEST_F(KeyboardInWindow, F1TracksLiveShortcutAndGestureChanges) {
    ASSERT_NO_FATAL_FAILURE(open_list());
    use_bindings({{"tab_4", {QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_F4)}}}, {});
    QTest::keyClick(scroll, Qt::Key_4, Qt::ControlModifier);
    EXPECT_EQ(tabs_->currentIndex(), tab_videos);
    QTest::keyClick(scroll, Qt::Key_F4, Qt::ControlModifier | Qt::ShiftModifier);
    EXPECT_EQ(tabs_->currentIndex(), tab_frame_compare);
    EXPECT_EQ(HelpRows(scroll).headings, (QStringList{group_text(KeyGroup::window), group_text(KeyGroup::tabs),
                                                     group_text(KeyGroup::video_compare), mouse_heading}));
    const auto gestures = [&](bool single) {
        const HelpRows rows(scroll);
        EXPECT_EQ(rows.labels.contains(gesture_text("click")), single);
        EXPECT_EQ(rows.labels.contains(gesture_text("double_click")), !single);
        EXPECT_EQ(QApplication::focusWidget(), scroll);
    };
    gestures(false);
    use_bindings({}, {{"click", "next_worst"}, {"double_click", ""}});
    gestures(true);
}

TEST_F(KeyboardInWindow, ShowAllKeepsItsPositionAndSurvivesReopening) {
    ASSERT_NO_FATAL_FAILURE(open_list());
    ASSERT_FALSE(all->isChecked());
    const QSize compact = scroll->widget()->sizeHint();
    const QPoint box = all->mapToGlobal(QPoint());
    all->click();
    EXPECT_EQ(all->mapToGlobal(QPoint()), box);
    EXPECT_GT(scroll->widget()->sizeHint().height(), compact.height());
    const QSize screen = list->screen()->availableGeometry().size();
    EXPECT_LE(scroll->minimumHeight(), screen.height() * 3 / 4);
    EXPECT_LE(scroll->minimumWidth(), screen.width() * 9 / 10);
    change->setFocus(Qt::TabFocusReason);
    QTest::keyClick(change, Qt::Key_Escape);
    QCoreApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);
    ASSERT_TRUE(list.isNull());
    ASSERT_NO_FATAL_FAILURE(open_list());
    EXPECT_TRUE(all->isChecked());
    EXPECT_FALSE(keyboard::focus_visible());
    const auto* ring = keyboard::ring_in(list);
    EXPECT_TRUE(!ring || !ring->isVisible());
    const QPoint reopened = all->mapToGlobal(QPoint());
    all->click();
    EXPECT_EQ(scroll->widget()->sizeHint(), compact);
    EXPECT_EQ(list->size(), list->minimumSizeHint());
    EXPECT_EQ(all->mapToGlobal(QPoint()), reopened);
    scroll->setFocus();
    QTest::keyClick(scroll, Qt::Key_Return);
    EXPECT_TRUE(!list || !list->isVisible());
    EXPECT_EQ(tabs_->currentIndex(), 0);
}

TEST(ShortcutsLayout, ExpandingRespectsTheReadingEdgeAndScreenBounds) {
    ShortcutsDialog dialog;
    dialog.present();
    auto* all = dialog.findChild<QCheckBox*>("shortcutsShowAll");
    ASSERT_NE(all, nullptr);
    // Right to left, its right edge kept (the box's side), whatever its new width.
    dialog.setLayoutDirection(Qt::RightToLeft);
    const int right = dialog.frameGeometry().right();
    all->click();
    EXPECT_EQ(dialog.frameGeometry().right(), right);
    all->click();
    dialog.setLayoutDirection(Qt::LeftToRight);

    const QRect free = dialog.screen()->availableGeometry();
    dialog.move(free.left() + 10, free.bottom() - free.height() / 8);
    const QPoint put = dialog.pos();
    all->click();
    const QRect frame = dialog.frameGeometry();
    EXPECT_EQ(frame.bottom(), free.bottom());
    EXPECT_GE(frame.top(), free.top());
    EXPECT_LT(frame.top(), put.y());
    EXPECT_EQ(frame.left(), put.x());
    EXPECT_FALSE(dialog.testAttribute(Qt::WA_Moved));  // centred again at the next F1
}

TEST(ShortcutsLayout, LargerTextRefitsTheOpenListWithoutReplacingItsLabels) {
    ShortcutsDialog dialog;
    auto font = dialog.font();
    font.setPixelSize(8);
    dialog.setFont(font);
    dialog.show();
    QApplication::processEvents();
    dialog.show_tab({});
    auto* scroll = dialog.findChild<QScrollArea*>();
    ASSERT_NE(scroll, nullptr);
    QPointer<QLabel> first = scroll->widget()->findChild<QLabel*>();
    ASSERT_NE(first, nullptr);
    const auto before = scroll->widget()->sizeHint();
    // A very small initial budget makes the test independent of the monitor's dimensions.
    dialog.fit_to(QSize(80, 60));
    const auto small = scroll->minimumSize();
    font.setPixelSize(18);
    dialog.setFont(font);
    QApplication::processEvents();
    ASSERT_NE(first, nullptr);
    EXPECT_GT(scroll->widget()->sizeHint().height(), before.height());
    EXPECT_GT(scroll->minimumWidth(), small.width());
    EXPECT_GT(scroll->minimumHeight(), small.height());
}

TEST(ShortcutsLayout, AllRowsFitInOneOrTwoColumns) {
    ShortcutsDialog list(nullptr, true);
    list.present();
    auto* scroll = list.findChild<QScrollArea*>();
    ASSERT_NE(scroll, nullptr);
    QStringList groups;
    for (const auto group : key_groups()) {
        groups.append(group_text(group));
    }
    groups.append(mouse_heading);
    EXPECT_EQ(list.heading(), "Keys on every tab");
    // The same labels must sit side by side on a wide screen and stack on a narrow one.
    for (const QSize room : {QSize(4000, 4000), QSize(300, 200)}) {
        list.fit_to(room);
        QApplication::processEvents();
        const HelpRows rows(scroll);
        EXPECT_EQ(rows.headings, groups);
        EXPECT_TRUE(rows.labels.contains(worst_enter));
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

TEST_F(KeyboardInWindow, TabShowsFocusAndChangeKeysOpensSettings) {
    ASSERT_NO_FATAL_FAILURE(open_list());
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
    EXPECT_TRUE(!list || !list->isVisible());
}

int action_row(QTableWidget* table, const QString& id) {
    const auto* model = table->model();
    const auto rows = model->match(model->index(0, 0), Qt::UserRole, id, 1, Qt::MatchExactly);
    return rows.isEmpty() ? -1 : rows.front().row();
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
    auto* table = shortcut_table(page, "calculate");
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
    page->reset_all();
}

TEST(Keyboard, LockKeysKeepEditingAndEscapePreservesTheBinding) {
    const auto restore = qScopeGuard([keys = key_bindings(), mouse = mouse_bindings()] { use_bindings(keys, mouse); });
    use_bindings({}, {});
    Settings settings;
    ShortcutsPage page(settings, {}, nullptr);
    page.resize(1200, 900);
    page.show();
    QApplication::processEvents();
    auto* table = page.table_of("calculate");
    ASSERT_NE(table, nullptr);
    const int row = action_row(table, "calculate");
    ASSERT_GE(row, 0);
    const auto edit = [&]() -> QPointer<QKeySequenceEdit> {
        table->setCurrentCell(row, 1);
        table->setFocus();
        QTest::keyClick(table, Qt::Key_F2);
        return visible_child<QKeySequenceEdit>(table);
    };
    const auto check_key = [&](QKeySequence key) {
        EXPECT_EQ(keys_for("calculate"), std::vector<QKeySequence>{key});
        ASSERT_NE(table->item(row, 1), nullptr);
        EXPECT_EQ(table->item(row, 1)->text(), key.toString(QKeySequence::NativeText));
    };

    auto editor = edit();
    ASSERT_TRUE(editor);
    for (auto lock : {Qt::Key_NumLock, Qt::Key_CapsLock, Qt::Key_ScrollLock}) {
        SCOPED_TRACE(static_cast<int>(lock));
        QTest::keyClick(editor, lock);
        ASSERT_TRUE(editor && editor->isVisible());
        EXPECT_TRUE(editor->keySequence().isEmpty());
        EXPECT_EQ(keys_for("calculate"), std::vector<QKeySequence>{QKeySequence(Qt::Key_F5)});
    }
    const QKeySequence custom(Qt::CTRL | Qt::Key_R);
    QTest::keyClick(editor, Qt::Key_R, Qt::ControlModifier);
    QApplication::processEvents();
    EXPECT_FALSE(editor && editor->isVisible());
    check_key(custom);

    editor = edit();
    ASSERT_TRUE(editor);
    QTest::keyClick(editor, Qt::Key_Escape);
    EXPECT_FALSE(editor && editor->isVisible());
    check_key(custom);

    editor = edit();
    ASSERT_TRUE(editor);
    QTest::keyClick(editor, Qt::Key_Backspace);
    EXPECT_FALSE(editor && editor->isVisible());
    EXPECT_TRUE(keys_for("calculate").empty());
    ASSERT_NE(table->item(row, 1), nullptr);
    EXPECT_TRUE(table->item(row, 1)->text().isEmpty());
    page.reset_all();
    check_key(QKeySequence(Qt::Key_F5));
}

TEST_F(KeyboardInWindow, ResettingARowKeepsTheFocusAndAHeldDeleteRemovesOneKey) {
    ASSERT_TRUE(open_settings());
    auto* page = window_->findChild<ShortcutsPage*>();
    ASSERT_NE(page, nullptr);
    auto* table = shortcut_table(page, "export_all");
    ASSERT_NE(table, nullptr);
    const QKeySequence custom(Qt::CTRL | Qt::SHIFT | Qt::Key_K);
    ASSERT_TRUE(page->bind("export_all", 0, custom));
    const int row = action_row(table, "export_all");
    ASSERT_GE(row, 0);
    QWidget* reset = table->cellWidget(row, 3);
    ASSERT_NE(reset, nullptr);
    table->setFocus(Qt::TabFocusReason);
    QTest::keyClick(table, Qt::Key_Tab);
    ASSERT_EQ(QApplication::focusWidget(), reset);
    QTest::keyClick(reset, Qt::Key_Space);
    QApplication::processEvents();
    const QKeySequence primary(Qt::CTRL | Qt::Key_E);
    EXPECT_EQ(keys_for("export_all"), std::vector<QKeySequence>{primary});
    EXPECT_EQ(QApplication::focusWidget(), table);
    EXPECT_EQ(table->currentRow(), action_row(table, "export_all"));
    ASSERT_TRUE(page->bind("export_all", 1, primary));  // Duplicating a key must leave the other slot empty.
    EXPECT_EQ(keys_for("export_all"), std::vector<QKeySequence>{primary});
    for (int column : {2, 1}) {  // Deleting the secondary first leaves the default for the next edit.
        SCOPED_TRACE(column);
        ASSERT_TRUE(page->bind("export_all", 1, custom));
        ASSERT_EQ(keys_for("export_all"), (std::vector<QKeySequence>{primary, custom}));
        table->setCurrentCell(action_row(table, "export_all"), column);
        QKeyEvent press(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier);
        QApplication::sendEvent(table, &press);
        if (column == 1) {
            QKeyEvent held(QEvent::KeyPress, Qt::Key_Delete, Qt::NoModifier, QString(), true);
            QApplication::sendEvent(table, &held);
        }
        EXPECT_EQ(keys_for("export_all"), std::vector<QKeySequence>{column == 1 ? custom : primary});
        EXPECT_EQ(table->currentRow(), action_row(table, "export_all"));
        EXPECT_EQ(table->currentColumn(), column);
    }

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
    const auto& groups = key_groups();
    const auto listed = [&](KeyGroup group) { return std::find(groups.begin(), groups.end(), group) != groups.end(); };
    for (const auto& fixed : fixed_keys()) {
        EXPECT_TRUE(listed(fixed.group));
    }
    for (const KeyAction& action : key_actions()) {
        SCOPED_TRACE(action.id);
        EXPECT_TRUE(listed(action.group));
        EXPECT_FALSE(action_text(action.id).isEmpty());
        EXPECT_LE(action.defaults.size(), 2U);
        for (const QKeySequence& keys : action.defaults) {
            SCOPED_TRACE(keys.toString().toStdString());
            EXPECT_TRUE(refused_key(keys, action.group).isEmpty());
            EXPECT_FALSE(clashing_action(action.id, keys, {}));
            if (action.group == KeyGroup::window || action.group == KeyGroup::tabs) {
                EXPECT_FALSE(system.contains(keys));
            }
        }
    }
    // Reserved keys include developer shortcuts even with developer mode off.
    for (const KeyGroup group : {KeyGroup::window, KeyGroup::video_compare}) {
        for (const QKeySequence& keys : {QKeySequence(Qt::Key_Tab), QKeySequence(Qt::CTRL | Qt::Key_Tab),
                                         QKeySequence(Qt::CTRL | Qt::Key_PageDown),
                                         QKeySequence(Qt::Key_Escape), QKeySequence(QKeySequence::Copy),
                                         QKeySequence(Qt::Key_Return), QKeySequence(Qt::Key_Enter),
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
    // Avoid hijacking letters in text fields. Graphs and Video Compare allow plain keys.
    EXPECT_FALSE(refused_key(QKeySequence(Qt::Key_K), KeyGroup::window).isEmpty());
    EXPECT_TRUE(refused_key(QKeySequence(Qt::Key_K), KeyGroup::video_compare).isEmpty());
    EXPECT_TRUE(refused_key(QKeySequence(Qt::Key_K), KeyGroup::graphs).isEmpty());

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

TEST(Keyboard, ShortcutLabelsMirrorRightToLeft) {
    const auto original = QGuiApplication::layoutDirection();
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
    QGuiApplication::setLayoutDirection(original);
}

TEST(Keyboard, TabLeavesATimeBoxAtOnce) {
    OptionsPanel panel({});
    VmafOptions options;
    options.set_time_range(0, 1000);
    panel.show_options(options, {options});
    panel.show();
    ASSERT_TRUE(focus_window(&panel));
    auto* start = panel.range_start_edit;
    ASSERT_TRUE(start->isVisible());
    start->setFocus(Qt::TabFocusReason);
    QTest::keyClick(start, Qt::Key_Tab);
    EXPECT_NE(QApplication::focusWidget(), start);
    start->setFocus(Qt::TabFocusReason);
    auto* editor = start->findChild<QLineEdit*>();
    ASSERT_NE(editor, nullptr);
    editor->setCursorPosition(0);
    for (int i = 0; i < 3; ++i) {
        QTest::keyClick(start, Qt::Key_Right);
    }
    QTest::keyClick(start, Qt::Key_Up);  // past "00:" to the minutes
    EXPECT_EQ(start->text(), "00:01:00.000");
    start->selectAll();
    QTest::keyClicks(start, "24:03:01.004");
    QTest::keyClick(start, Qt::Key_Tab);
    EXPECT_EQ(panel.read_options().range_start, 86581004);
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
    ASSERT_TRUE(focus_window(&window));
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
        SCOPED_TRACE(ringed ? "keyboard focus" : "unringed focus");
        ModalParent parent(message.title);
        QTimer::singleShot(0, &parent, [&parent, ringed] {
            auto* dialog = parent.findChild<QDialog*>(Qt::FindDirectChildrenOnly);
            ASSERT_NE(dialog, nullptr);
            const auto close = qScopeGuard([dialog] {
                if (dialog->isVisible()) dialog->close();
            });
            ASSERT_EQ(QApplication::activeModalWidget(), dialog);
            ASSERT_TRUE(ModalParent::expects(dialog));
            ASSERT_TRUE(focus_window(dialog));
            QPushButton* cancel = button_saying(dialog, "Cancel");
            ASSERT_NE(cancel, nullptr);
            ASSERT_NE(QApplication::focusWidget(), cancel);  // on the default, Import
            if (ringed) {
                QTest::keyClick(QApplication::focusWidget(), Qt::Key_Tab);
            } else {
                keyboard::set_focus_visible(false);
                cancel->setFocus(Qt::OtherFocusReason);
            }
            ASSERT_EQ(QApplication::focusWidget(), cancel);
            EXPECT_EQ(keyboard::focus_visible(), ringed);
            QTest::keyClick(cancel, Qt::Key_Return);
            EXPECT_FALSE(dialog->isVisible());
        });
        EXPECT_EQ(show_message(&parent, message).button, ringed ? 1 : 0);
    }
    keyboard::set_focus_visible(false);
}

}  // namespace
}  // namespace vml::app
