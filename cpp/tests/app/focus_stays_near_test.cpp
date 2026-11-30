// The focus stays near a control that can no longer have it (keyboard.h):
// Qt moves the focus from a control disabled or hidden while focused to the
// next control in the window's Tab order, wherever that is, and from one
// deleted to none. BD-rate's Anchor Clear, grayed once there was nothing
// left to clear, sent it to the Test card's Name, and the Test's to Group
// by. Every button in the window, focused, then grayed or hidden, leaves
// the focus in its own card or section.
#include <QAbstractButton>
#include <QApplication>
#include <QFile>
#include <QGroupBox>
#include <QLineEdit>
#include <QPushButton>
#include <QTabBar>
#include <QTabWidget>
#include <QTemporaryDir>
#include <QTest>
#include <QVBoxLayout>

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "bd_rate_panel.h"
#include "fake_hosts.h"
#include "cvvdp_display_dialog.h"
#include "keyboard.h"
#include "main_window.h"
#include "resample_target_dialog.h"
#include "segment_rules_editor.h"
#include "test_session.h"
#include "vml/cvvdp.h"

namespace vml::app {
namespace {

// The card or section `widget` is in on `page`: its nearest container drawn
// as one (VML Modern's card, toolbar or footer, a group box), else the page.
const QWidget* card_of(const QWidget* widget, const QWidget* page) {
    for (const QWidget* parent = widget->parentWidget(); parent != nullptr && parent != page;
         parent = parent->parentWidget()) {
        const QString role = parent->property("vmlRole").toString();
        if (qobject_cast<const QGroupBox*>(parent) != nullptr || role == "card" || role == "toolbar" ||
            role == "footer" || role == "padding") {
            return parent;
        }
    }
    return page;
}

// Whether Tab can stop at `widget`.
bool takes_tab(const QWidget& widget) {
    return (widget.focusPolicy() & Qt::TabFocus) == Qt::TabFocus && widget.focusProxy() == nullptr &&
           widget.isEnabled() && widget.isVisible();
}

std::string named(const QWidget* widget) {
    if (widget == nullptr) {
        return "nothing";
    }
    std::string name = widget->metaObject()->className();
    if (const auto* button = qobject_cast<const QAbstractButton*>(widget); button != nullptr && !button->text().isEmpty()) {
        name += " \"" + button->text().toStdString() + "\"";
    } else if (!widget->objectName().isEmpty()) {
        name += " " + widget->objectName().toStdString();
    } else if (!widget->accessibleName().isEmpty()) {
        name += " [" + widget->accessibleName().toStdString() + "]";
    }
    return name;
}

// Each button Tab stops at on `page` focused, then grayed (or hidden, with
// `hide`): where the focus went, for each it left its card or section. In
// the card if anything else there takes the focus, else on the page; never
// on none or a tab bar. A button grayed for now (Clear with nothing to
// clear) is tried too, as it is once there is.
std::vector<std::string> jumps(QWidget* page, const std::string& surface, bool hide) {
    std::vector<std::string> found;
    // Not painted between the steps, which is most of the time a step takes.
    page->window()->setUpdatesEnabled(false);
    const QList<QAbstractButton*> buttons = page->findChildren<QAbstractButton*>();
    // What Tab stops at in each card, found once (each step leaves it as it
    // was): found for each button, a page of buttons was gone through as
    // often as it has buttons.
    std::map<const QWidget*, std::vector<const QWidget*>> stops;
    for (const QAbstractButton* button : buttons) {
        const QWidget* card = card_of(button, page);
        if (!stops.contains(card)) {
            std::vector<const QWidget*>& found_here = stops[card];
            for (const QWidget* other : card->findChildren<QWidget*>()) {
                if (takes_tab(*other) && other->window() == page->window()) {
                    found_here.push_back(other);
                }
            }
        }
    }
    for (QAbstractButton* button : buttons) {
        const bool grayed = button->testAttribute(Qt::WA_ForceDisabled) && button->parentWidget() != nullptr &&
                            button->parentWidget()->isEnabled();
        if (grayed) {
            button->setEnabled(true);
        }
        if (!takes_tab(*button) || button->window() != page->window()) {
            if (grayed) {
                button->setEnabled(false);
            }
            continue;
        }
        button->setFocus(Qt::TabFocusReason);
        const QWidget* card = card_of(button, page);
        const std::vector<const QWidget*>& card_stops = stops.at(card);
        const bool others =
            std::any_of(card_stops.begin(), card_stops.end(), [button](const QWidget* other) { return other != button; });
        if (QApplication::focusWidget() == button) {
            if (hide) {
                button->hide();
            } else {
                button->setEnabled(false);
            }
            QApplication::processEvents();
            const QWidget* focus = QApplication::focusWidget();
            const bool near = focus != nullptr && qobject_cast<const QTabBar*>(focus) == nullptr &&
                              (others ? card->isAncestorOf(focus) : page->isAncestorOf(focus));
            if (!near) {
                found.push_back(surface + ": " + named(button) + (hide ? " hidden" : " grayed") + " -> " + named(focus));
            }
            if (hide) {
                button->show();
            }
        }
        button->setEnabled(!grayed);
    }
    page->window()->setUpdatesEnabled(true);
    return found;
}

std::string listed(const std::vector<std::string>& lines) {
    std::string text;
    for (const std::string& line : lines) {
        text += "\n  " + line;
    }
    return text;
}

// The window's tabs and Settings' sections, each tried once with its
// buttons grayed and once hidden (the parameter's second half), in one
// window built for them all.
class FocusStaysNear : public ::testing::TestWithParam<std::tuple<int, bool>> {
protected:
    static void SetUpTestSuite() {
        window_ = new MainWindow(Settings::load(), test_session());
        window_->resize(1400, 1000);
        window_->show();
        QApplication::processEvents();
        tabs_ = window_->findChild<QTabWidget*>();
    }
    static void TearDownTestSuite() {
        delete window_;
        window_ = nullptr;
    }
    void SetUp() override {
        ASSERT_NE(tabs_, nullptr);
        window_->activateWindow();
        ASSERT_TRUE(QTest::qWaitForWindowActive(window_));
    }
    // Tab `index` shown, the window active (building Settings leaves it not,
    // offscreen: keyboard_test.cpp).
    static QWidget* show_tab(int index) {
        tabs_->setCurrentIndex(index);
        QApplication::processEvents();
        window_->activateWindow();
        EXPECT_TRUE(QTest::qWaitForWindowActive(window_));
        return tabs_->widget(index);
    }
    static MainWindow* window_;
    static QTabWidget* tabs_;
};

MainWindow* FocusStaysNear::window_ = nullptr;
QTabWidget* FocusStaysNear::tabs_ = nullptr;

// The tabs and sections the parameters below cover: one added is added
// there too.
TEST_F(FocusStaysNear, EveryTabAndSectionIsTried) {
    EXPECT_EQ(tabs_->count(), 8);  // Settings the last: its sections apart
    show_tab(tabs_->count() - 1);
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    EXPECT_EQ(sections->count(), 8);
    tabs_->setCurrentIndex(0);
}

// Each tab but Settings.
TEST_P(FocusStaysNear, OnEachTab) {
    const auto [index, hide] = GetParam();
    QWidget* page = show_tab(index);
    const std::vector<std::string> found = jumps(page, tabs_->tabText(index).toStdString(), hide);
    EXPECT_TRUE(found.empty()) << listed(found);
}

INSTANTIATE_TEST_SUITE_P(Tabs, FocusStaysNear, ::testing::Combine(::testing::Range(0, 7), ::testing::Bool()));

class FocusStaysNearInSettings : public FocusStaysNear {};

TEST_P(FocusStaysNearInSettings, OnEachSection) {
    const auto [index, hide] = GetParam();
    show_tab(tabs_->count() - 1);
    auto* sections = window_->findChild<QTabWidget*>("settingsSections");
    ASSERT_NE(sections, nullptr);
    ASSERT_LT(index, sections->count());
    sections->setCurrentIndex(index);
    QApplication::processEvents();
    const std::string surface = "Settings > " + sections->tabText(index).toStdString();
    const std::vector<std::string> found = jumps(sections->widget(index), surface, hide);
    EXPECT_TRUE(found.empty()) << listed(found);
    tabs_->setCurrentIndex(0);
}

INSTANTIATE_TEST_SUITE_P(Sections, FocusStaysNearInSettings,
                         ::testing::Combine(::testing::Range(0, 8), ::testing::Bool()));
// The dialogs with buttons of their own: CVVDP's display, and a resolution
// test's size.
TEST(FocusStaysNearInDialogs, OnEachDialog) {
    keyboard::install();
    std::vector<std::string> found;
    {
        CvvdpDisplayDialog dialog(builtin_cvvdp_presets().front().settings.display, nullptr, std::nullopt, true, {});
        dialog.show();
        dialog.activateWindow();
        ASSERT_TRUE(QTest::qWaitForWindowActive(&dialog));
        for (const bool hide : {false, true}) {
            const std::vector<std::string> more = jumps(&dialog, "CVVDP display", hide);
            found.insert(found.end(), more.begin(), more.end());
        }
    }
    {
        ResampleTargetDialog dialog({3840, 2160}, "lanczos", nullptr);
        dialog.show();
        dialog.activateWindow();
        ASSERT_TRUE(QTest::qWaitForWindowActive(&dialog));
        for (const bool hide : {false, true}) {
            const std::vector<std::string> more = jumps(&dialog, "Resolution test", hide);
            found.insert(found.end(), more.begin(), more.end());
        }
    }
    EXPECT_TRUE(found.empty()) << listed(found);
}

// As reported: BD-rate's Clear, reached with Tab and pressed with Space,
// grays itself with nothing left to clear; the focus stays in its card, on
// the control before it (Import CSV/JSON), ringed as Clear was. It went to
// the Test card's Name from the Anchor's Clear, and to Group by from the
// Test's.
TEST(FocusStaysNearInBdRate, ClearLeavesTheFocusInItsCard) {
    keyboard::install();
    QTemporaryDir folder;
    ASSERT_TRUE(folder.isValid());
    const QString path = folder.filePath("fast.csv");
    {
        QFile file(path);
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        file.write("sequence,kbps,vmaf\ns1,1000,30\ns1,2000,33\ns1,4000,36\ns1,8000,39\n");
    }
    FakeExports exports;  // made before the window, which deletes the panel
    exports.failures_unexpected = true;
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* panel = new BdRatePanel([] { return std::vector<GraphPanel::Run>{}; }, exports);
    layout->addWidget(panel);
    window.resize(1200, 900);
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    for (BdRatePanel::Side* side : {&panel->anchor, &panel->test}) {
        panel->import_file(*side, path);
        ASSERT_TRUE(side->clear_button->isEnabled());
        side->clear_button->setFocus(Qt::TabFocusReason);
        keyboard::set_focus_visible(true);
        QTest::keyClick(side->clear_button, Qt::Key_Space);
        QApplication::processEvents();
        EXPECT_FALSE(side->clear_button->isEnabled());
        EXPECT_EQ(QApplication::focusWidget(), side->import_button) << named(QApplication::focusWidget());
        EXPECT_TRUE(keyboard::focus_visible());
        const keyboard::FocusRing* ring = keyboard::ring_in(&window);
        ASSERT_NE(ring, nullptr);
        EXPECT_EQ(ring->target(), side->import_button);
    }
    // With the mouse: the focus stays as near, without the ring.
    panel->import_file(panel->anchor, path);
    keyboard::set_focus_visible(false);
    QTest::mouseClick(panel->anchor.clear_button, Qt::LeftButton);
    QApplication::processEvents();
    EXPECT_EQ(QApplication::focusWidget(), panel->anchor.import_button) << named(QApplication::focusWidget());
    EXPECT_FALSE(keyboard::focus_visible());
}

// A row deleted with its focused button (a weak-segment condition's Remove):
// the focus goes to the row before's Remove, rather than on to the next
// control.
TEST(FocusStaysNearInRows, ARowRemovedLeavesTheFocusInItsList) {
    keyboard::install();
    QWidget window;
    auto* layout = new QVBoxLayout(&window);
    auto* editor = new SegmentRulesEditor({"vmaf", "psnr"}, false);
    layout->addWidget(editor);
    editor->add_condition({"vmaf", '<', 80.0});
    editor->add_condition({"psnr", '<', 30.0});
    window.show();
    window.activateWindow();
    ASSERT_TRUE(QTest::qWaitForWindowActive(&window));
    std::vector<QPushButton*> removes;
    for (QPushButton* button : editor->findChildren<QPushButton*>()) {
        if (button->text() == "Remove") {
            removes.push_back(button);
        }
    }
    ASSERT_EQ(removes.size(), 2U);
    QPushButton* remove = removes[1];
    remove->setFocus(Qt::TabFocusReason);
    QTest::keyClick(remove, Qt::Key_Space);
    QApplication::sendPostedEvents(nullptr, QEvent::DeferredDelete);  // the row deleted
    QApplication::processEvents();  // the focus settled
    ASSERT_EQ(editor->condition_count(), 1);
    const QWidget* focus = QApplication::focusWidget();
    EXPECT_EQ(focus, removes[0]) << named(focus);

}

}  // namespace
}  // namespace vml::app
