// The app's title bar's hit test (title_bar_windows.h), where it can be checked
// without a window: which resize edge a point is on.

#ifdef _WIN32

#include <QAction>
#include <QMenu>
#include <QPoint>
#include <QSize>

#include <gtest/gtest.h>

#include <optional>
#include <utility>

#include <windows.h>

#include "title_bar.h"

namespace vml::app {
namespace {

// The window the maintainer measured on #178 (175% scaling): a 2526 x 1589
// client area, resize metrics of 12 pixels, the Close button over its right
// edge. The left, right and bottom edges resize only on Windows' border
// outside the client area, so the Close button's right side closes; the top
// keeps a band inside, with nothing above the bar.
TEST(TitleBar, ResizeEdgesLeaveTheClientAreaToItsContents) {
    const QSize client(2526, 1589);
    const auto edge = [&client](int x, int y) { return resize_edge(QPoint(x, y), client, 12, 12); };
    // Inside the left, right and bottom edges: the contents, the Close
    // button's right side among them (6 px in, below the top band).
    EXPECT_EQ(edge(3, 800), HTNOWHERE);
    EXPECT_EQ(edge(2526 - 6, 30), HTNOWHERE);
    EXPECT_EQ(edge(2526 - 4, 800), HTNOWHERE);
    EXPECT_EQ(edge(800, 1589 - 4), HTNOWHERE);
    EXPECT_EQ(edge(800, 800), HTNOWHERE);
    // Windows' invisible border, outside the client area.
    EXPECT_EQ(edge(-4, 800), HTLEFT);
    EXPECT_EQ(edge(2526 + 3, 800), HTRIGHT);
    EXPECT_EQ(edge(800, 1589 + 3), HTBOTTOM);
    EXPECT_EQ(edge(-3, 1589 - 5), HTBOTTOMLEFT);
    EXPECT_EQ(edge(2526 + 2, 1589 + 2), HTBOTTOMRIGHT);
    EXPECT_EQ(edge(5, 1589 + 3), HTBOTTOMLEFT);
    // The top: a band inside, its corners within the side metric.
    EXPECT_EQ(edge(800, 5), HTTOP);
    EXPECT_EQ(edge(5, 5), HTTOPLEFT);
    EXPECT_EQ(edge(2526 - 6, 5), HTTOPRIGHT);
    EXPECT_EQ(edge(800, 12), HTNOWHERE);  // below the band: the bar
}

// The theme menu offers Settings' theme and, below it, its looks: Light look
// and Dark look menus, ticked as Settings has them, each pick reported to go
// through Settings. Mocha is a Dark look, no longer a theme of the top menu.
TEST(TitleButtons, ThemeMenuOffersTheLooks) {
    TitleButtons buttons;
    QMenu* menu = nullptr;
    for (QMenu* candidate : buttons.findChildren<QMenu*>()) {
        if (candidate->title().isEmpty()) {
            menu = candidate;  // the theme menu; its submenus have titles
        }
    }
    ASSERT_NE(menu, nullptr);
    QStringList top;
    for (const QAction* action : menu->actions()) {
        top << action->text();
    }
    EXPECT_FALSE(top.contains("Mocha"));
    EXPECT_TRUE(top.contains("Light look"));
    EXPECT_TRUE(top.contains("Dark look"));
    const auto action_named = [&buttons](const QString& text) -> QAction* {
        for (QMenu* sub : buttons.findChildren<QMenu*>()) {
            for (QAction* action : sub->actions()) {
                if (action->text() == text) {
                    return action;
                }
            }
        }
        return nullptr;
    };
    buttons.set_theme("dark", "paper", "nitrate");
    ASSERT_NE(action_named("Paper"), nullptr);
    EXPECT_TRUE(action_named("Paper")->isChecked());
    EXPECT_TRUE(action_named("Nitrate")->isChecked());
    EXPECT_FALSE(action_named("Mocha")->isChecked());
    std::optional<std::pair<bool, QString>> chosen;
    QObject::connect(&buttons, &TitleButtons::look_chosen,
                     [&chosen](bool dark, const QString& look) { chosen = std::make_pair(dark, look); });
    action_named("Phosphor")->trigger();
    ASSERT_TRUE(chosen.has_value());
    EXPECT_TRUE(chosen->first);
    EXPECT_EQ(chosen->second, "phosphor");
    action_named("Desert")->trigger();
    EXPECT_FALSE(chosen->first);
    EXPECT_EQ(chosen->second, "desert");
}

// The window's place, closed and opened ten times, stays where it was (it
// moved 3 px down and grew 4 px wider each time with Qt's geometry alone):
// its client area is what is saved, and the window's rect is made from it
// with the frame the window has as it opens, Windows' 8, 0, 8, 8 px at
// 100 % or, before VML Modern's bar takes the caption's place, 8, 31, 8, 8.
// A screen left of the main one has negative coordinates. Text that is not
// a place is none.
TEST(TitleBar, PlaceKeepsTheWindowWhereItWasClosed) {
    for (const QMargins& frame : {QMargins(8, 0, 8, 8), QMargins(8, 31, 8, 8), QMargins(12, 0, 12, 12)}) {
        for (const QRect& closed : {QRect(239, 125, 1438, 906), QRect(-1913, -40, 1050, 1151)}) {
            std::string saved = place_text(WindowPlace{closed, 96});
            for (int start = 0; start < 10; ++start) {
                const std::optional<WindowPlace> place = place_from_text(saved);
                ASSERT_TRUE(place.has_value()) << saved;
                EXPECT_EQ(place->dpi, 96);
                const QRect opened = outer_for_client(place->client, frame).marginsRemoved(frame);
                saved = place_text(WindowPlace{opened, 96});
            }
            EXPECT_EQ(place_from_text(saved)->client, closed) << saved;
        }
    }
    EXPECT_EQ(place_text(WindowPlace{QRect(-7, 0, 1066, 1159), 144}), "-7,0,1066,1159@144");
    for (const std::string& text : {"", "1,2,3,4", "1,2,3,4@", "1,2,0,4@96", "1,2,3,4@0", "1,2,3,4@96 ", "a,2,3,4@96",
                                    "1;2;3;4@96", "AdnQywADAAAAAAD"}) {
        EXPECT_FALSE(place_from_text(text).has_value()) << text;
    }
}

// A window opened with one "Remember" setting on is fitted by what is seen
// of it: Windows' invisible border (7 px at the sides and bottom here) may
// lie past the work area's edge, the frame drawn may not. A 1920x1200
// screen with its taskbar below 1152.
TEST(TitleBar, FrameFittedByWhatIsSeen) {
    const QRect work(0, 0, 1920, 1152);
    const QMargins border(7, 0, 7, 7);
    const auto fitted = [&](const QRect& visible) {
        return frame_fitted(visible.marginsAdded(border), visible, work).marginsRemoved(border);
    };
    // Seen 8 px behind the taskbar: moved up by that, the border below kept.
    EXPECT_EQ(fitted(QRect(479, 260, 1434, 900)), QRect(479, 252, 1434, 900));
    // Seen flush with the right edge, its border past it: left as it is.
    EXPECT_EQ(fitted(QRect(486, 252, 1434, 900)), QRect(486, 252, 1434, 900));
    // Larger than the work area: its size, then inside.
    EXPECT_EQ(fitted(QRect(-10, 0, 2000, 1200)), work);
}

}  // namespace
}  // namespace vml::app

#endif
