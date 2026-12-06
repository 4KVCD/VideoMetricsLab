#include "shortcuts.h"

#include <QAbstractButton>
#include <QAction>
#include <QCheckBox>
#include <QGridLayout>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>

#include <algorithm>
#include <optional>
#include <string_view>
#include <utility>

#include "i18n.h"
#include "key_bindings.h"
#include "theme.h"
#ifdef _WIN32
#include "title_bar.h"
#endif

namespace vml::app {

namespace {

// The tooltip as it was before any shortcut line, kept on the button.
const char* const kept = "vmlTipWithoutShortcut";

// A key as the system names it ("Ctrl+O", in the window's language).
QString key_text(const QKeySequence& keys) { return keys.toString(QKeySequence::NativeText); }

}  // namespace

void show_shortcut_in_tip(QAbstractButton* button, const QKeySequence& keys, bool shown) {
    if (!button->property(kept).isValid()) {
        button->setProperty(kept, button->toolTip());
    }
    const QString before = button->property(kept).toString();
    const QString line = app::tr("Shortcut: {keys}", {{"keys", key_text(keys)}});
    button->setToolTip(!shown              ? before
                       : before.isEmpty() ? line
                                          : before + QStringLiteral("\n\n") + line);
}

void set_tip_before_shortcut(QAbstractButton* button, const QString& tip) {
    button->setToolTip(tip);
    button->setProperty(kept, tip);
}

ShortcutsDialog::ShortcutsDialog(QWidget* parent, bool show_all)
    : AppDialog(parent, app::tr("Keyboard shortcuts")) {
    setObjectName(QStringLiteral("shortcutsDialog"));
    auto* layout = new QVBoxLayout(body());
    // What the list shows, and Show all tabs, at the top, on the side the
    // window reads from: the list's growth (fit_to_screen keeps that corner
    // where it is) never moves them, so a click on the box leaves it under
    // the pointer. The heading on one line: wrapped, a longer one would push
    // the box down.
    heading_ = new QLabel;
    heading_->setObjectName(QStringLiteral("shortcutsHeading"));
    heading_->setTextFormat(Qt::PlainText);
    theme::set_role(heading_, "title");
    layout->addWidget(heading_);
    show_all_ = new QCheckBox(app::tr("Show all tabs"));
    show_all_->setObjectName(QStringLiteral("shortcutsShowAll"));
    show_all_->setChecked(show_all);  // the window's, kept while it is open (not saved)
    connect(show_all_, &QCheckBox::toggled, this, [this](bool on) {
        refresh();
        emit show_all_toggled(on);
    });
    layout->addWidget(show_all_, 0, Qt::AlignLeading);
    layout->addSpacing(8);
    // In a scroll area, sized to the list up to what the screen has room for
    // (fit_to_screen): at a large text size (Windows' Text size at 200%) on a
    // small screen, the list scrolls rather than going off it. The grid is
    // made by fill().
    auto* content = new QWidget;
    scroll_ = new QScrollArea;
    scroll_->setWidget(content);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    layout->addWidget(scroll_, 1);
    // Settings > Shortcuts, where the keys are changed: as its Keyboard
    // shortcuts button opens this list, this button opens it.
    auto* change = new QPushButton(app::tr("Change keys in Settings > Shortcuts"));
    change->setObjectName(QStringLiteral("shortcutsChange"));
    connect(change, &QPushButton::clicked, this, [this] {
        reject();
        emit settings_requested();
    });
    auto* close = close_ = new QPushButton(app::tr("Close"));
    connect(close, &QPushButton::clicked, this, &QDialog::reject);
    auto* buttons = new QHBoxLayout;
    buttons->addWidget(change);
    buttons->addStretch(1);
    buttons->addWidget(close);
    layout->addSpacing(8);
    layout->addLayout(buttons);
    // Enter closes it wherever the focus is, as before: not Settings'
    // button, the first of the two. The list has the first focus (present).
    close->setDefault(true);
    add_tab_keys();
    // Keys changed while it is open (Settings > Shortcuts): listed anew.
    connect(key_bindings_signal(), &KeyBindingsSignal::changed, this, [this] {
        use_tab_keys();
        if (isVisible()) {
            refresh();
        }
    });
    refresh();
}

void ShortcutsDialog::add_tab_keys() {
    // The window's shortcuts work while it is the active window only. The
    // list follows the tab, so the tab keys switch it from here too, the
    // focus staying here: Go to a tab's as bound now, and the next-tab key
    // with or without Shift. Actions of this window, as the window's are of
    // it: Qt matches their keys as it does the window's (on any keyboard
    // layout), before the focused control has them.
    const auto add = [this](const QList<QKeySequence>& keys, auto triggered) {
        auto* action = new QAction(this);
        action->setShortcutContext(Qt::WindowShortcut);
        action->setShortcuts(keys);
        connect(action, &QAction::triggered, this, triggered);
        addAction(action);
        return action;
    };
    for (const KeyAction& key : key_actions()) {
        if (key.group == KeyGroup::tabs) {
            const std::string id = key.id;
            tab_actions_.emplace_back(id, add({}, [this, id] { emit tab_action_requested(id); }));
        }
    }
    add({next_tab_keys(false)}, [this] { emit tab_step_requested(false); });
    add({next_tab_keys(true)}, [this] { emit tab_step_requested(true); });
    use_tab_keys();
}

void ShortcutsDialog::use_tab_keys() {
    for (const auto& [id, action] : tab_actions_) {
        const std::vector<QKeySequence> keys = keys_for(id);
        action->setShortcuts(QList<QKeySequence>(keys.begin(), keys.end()));
    }
}

void ShortcutsDialog::set_tab_keys_on(bool on) {
    for (const auto& [id, action] : tab_actions_) {
        action->setEnabled(on);
    }
}

void ShortcutsDialog::present() {
    show();
    raise();
    activateWindow();
    // The list first, its arrows scrolling it, and Enter's button Close: an
    // F1 while it is open (raised again) too. After show(): a control not
    // shown yet takes no focus.
    close_->setDefault(true);
    scroll_->setFocus(Qt::OtherFocusReason);
}

void ShortcutsDialog::show_tab(TabKeys keys) {
    tab_ = std::move(keys);
    refresh();
}

void ShortcutsDialog::refresh() {
    // The list's labels are made anew: one the focus was on (a click on a
    // key's text gives it the focus) is gone, the focus with it. The list
    // keeps it then, so its arrows still scroll it.
    QWidget* focus = focusWidget();
    const bool in_list = focus != nullptr && scroll_->widget()->isAncestorOf(focus);
    heading_->setText(heading());
    fit_to_screen();
    if (in_list) {
        scroll_->setFocus(Qt::OtherFocusReason);
    }
}

QString ShortcutsDialog::heading() const {
    if (show_all_->isChecked()) {
        return app::tr("Keys on every tab");
    }
    if (tab_.groups.empty() && !tab_.mouse) {
        return app::tr("Keys anywhere in the window");
    }
    return app::tr("Keys on {tab}", {{"tab", tab_.tab}});
}

void ShortcutsDialog::fill() {
    // A new grid each time: a grid's rows never go (takeAt leaves them, with
    // their minimum heights), so a shorter list after a longer one (Show all
    // tabs cleared, a tab with fewer keys) kept the longer one's 8 px gap
    // rows past its last row, blank space at the bottom.
    if (grid_ != nullptr) {
        while (QLayoutItem* item = grid_->takeAt(0)) {
            delete item->widget();
            delete item;
        }
        delete grid_;
    }
    grid_ = new QGridLayout(scroll_->widget());
    grid_->setHorizontalSpacing(24);
    grid_->setColumnStretch(1, 1);
    grid_->setColumnStretch(4, 1);
    grid_->setColumnMinimumWidth(2, 16);  // between the sides
    rows_[0] = rows_[1] = 0;
    // The groups that work anywhere, then the tab's own (all of them for Show
    // all tabs), in key_groups()' order. Each group's actions with keys
    // (unbound ones have nothing to press), then the keys of its that can't
    // be changed.
    const bool all = show_all_->isChecked();
    const auto shown = [&](KeyGroup group) {
        return all || group == KeyGroup::window || group == KeyGroup::tabs ||
               std::find(tab_.groups.begin(), tab_.groups.end(), group) != tab_.groups.end();
    };
    const auto right = [this](KeyGroup group) {
        return !one_side_ && (group == KeyGroup::graphs || group == KeyGroup::video_compare);
    };
    const std::vector<FixedKey> fixed_list = fixed_keys();
    for (const KeyGroup group : key_groups()) {
        if (!shown(group)) {
            continue;
        }
        side_ = right(group) ? 1 : 0;
        bool headed = false;
        const auto row = [&](const QString& keys, const QString& action) {
            if (!headed) {
                add_heading(group_text(group));
                headed = true;
            }
            add_row(keys, action);
        };
        for (const KeyAction& action : key_actions()) {
            if (const std::vector<QKeySequence> keys = keys_for(action.id); action.group == group && !keys.empty()) {
                row(keys_text(keys), action_text(action.id));
            }
        }
        for (const FixedKey& fixed : fixed_list) {  // the keys the window keeps (key_bindings.h)
            if (fixed.group == group) {
                row(fixed.keys, fixed.action);
            }
        }
    }
    // Video Compare's mouse, as its gestures are set now, under its keys;
    // a gesture set to nothing left out, as an unbound action is.
    if (all || tab_.mouse) {
        side_ = right(KeyGroup::video_compare) ? 1 : 0;
        bool headed = false;
        for (const MouseGesture& gesture : mouse_gestures()) {
            if (const std::string action = action_for_gesture(gesture.id); !action.empty()) {
                if (!headed) {
                    add_heading(app::tr("The mouse on Video Compare's video"));
                    headed = true;
                }
                add_row(gesture_text(gesture.id), action_text(action));
            }
        }
    }
}

void ShortcutsDialog::fit_to_screen() {
    const QScreen* screen = isVisible()              ? this->screen()
                            : parentWidget() != nullptr ? parentWidget()->screen()
                                                        : QGuiApplication::primaryScreen();
    if (screen == nullptr) {
        fit_to(QSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX));
        return;
    }
    const QRect free = screen->availableGeometry();
    QSize room(free.width() * 9 / 10, free.height() * 3 / 4);
    // As big as the list, no bigger: a list shorter than the one before (a
    // tab with fewer keys) shrinks it too.
    const auto fitted = [this](QSize list_room) {
        fit_to(list_room);
        body()->updateGeometry();  // measured now, not at the layouts' next pass
        layout()->activate();
        resize(minimumSizeHint());
    };
    if (!isVisible()) {
        // Centred over the window when shown (AppDialog), the whole dialog
        // within the screen's 3/4: the list's room less the title bar,
        // heading, box and buttons (the dialog's least height but the
        // list's, as the layout counts the list's: its set minimum, else its
        // own least).
        body()->updateGeometry();
        layout()->activate();
        const int list = scroll_->minimumHeight() > 0 ? scroll_->minimumHeight() : scroll_->minimumSizeHint().height();
        room.setHeight(std::max(free.height() / 4, room.height() - (minimumSizeHint().height() - list)));
        fitted(room);
        return;
    }
    // Open (a tab switched to, Show all tabs ticked): its top corner on the
    // side the window reads from stays where it is, so neither the heading
    // nor the box moves; the list grows down and away from it, as far as
    // the screen goes, and scrolls past that. Put by the user so near the
    // screen's edge that the list would be a sliver: a quarter of the
    // screen at least, and then moved just enough to bring the edges it
    // pushes off its screen (the one it is mostly on) back onto it, the
    // bottom and the far side; an edge on another screen (a dialog put
    // across two) is left where it is.
    const bool rtl = layoutDirection() == Qt::RightToLeft;
    const QRect frame = frameGeometry();
    const QSize around = frame.size() - scroll_->size();  // the title bar, heading, box and buttons
    room = room.boundedTo(QSize((rtl ? frame.right() - free.left() : free.right() - frame.left()) + 1 - around.width(),
                                free.bottom() + 1 - frame.top() - around.height()))
               .expandedTo(QSize(free.width() / 4, free.height() / 4));
    const int width_before = width();
    fitted(room);
    // Measured after the resize, the frame and its margins as they are now,
    // and moved by the difference only: the frame read before it may still
    // lack its margins just after the dialog is shown, and a move to its
    // corner then shifted the dialog by them.
    const QRect now = frameGeometry();
    QRect own = now;
    if (rtl) {
        own.translate(width_before - width(), 0);  // grown or shrunk on the left
    }
    const auto on_a_screen = [](const QPoint& point) {
        const QList<QScreen*> screens = QGuiApplication::screens();
        return std::any_of(screens.begin(), screens.end(),
                           [&point](const QScreen* one) { return one->availableGeometry().contains(point); });
    };
    // At or past an edge of its screen with no other screen beyond: what
    // Qt reckons the frame (its margins a few pixels off Windows' own) may
    // still leave the frame seen a pixel or two past the work area.
    const int near = 4;
    const bool at_bottom = own.bottom() + near > free.bottom() &&
                           !(on_a_screen(own.bottomLeft() + QPoint(0, near)) &&
                             on_a_screen(own.bottomRight() + QPoint(0, near)));
    const bool at_side = rtl ? own.left() - near < free.left() && !(on_a_screen(own.topLeft() - QPoint(near, 0)) &&
                                                                    on_a_screen(own.bottomLeft() - QPoint(near, 0)))
                             : own.right() + near > free.right() && !(on_a_screen(own.topRight() + QPoint(near, 0)) &&
                                                                      on_a_screen(own.bottomRight() + QPoint(near, 0)));
    if (at_bottom && own.bottom() > free.bottom()) {
        own.moveBottom(free.bottom());
    }
    if (at_side && !rtl && own.right() > free.right()) {
        own.moveRight(free.right());
    }
    if (at_side && rtl && own.left() < free.left()) {
        own.moveLeft(free.left());
    }
    own.moveTop(std::max(own.top(), std::min(now.top(), free.top())));  // its title bar kept in reach
    if (own.topLeft() != now.topLeft()) {
        move(pos() + (own.topLeft() - now.topLeft()));
        // Not "placed by its maker" (AppDialog::showEvent).
        setAttribute(Qt::WA_Moved, false);
    }
#ifdef _WIN32
    if (at_bottom || at_side) {
        fit_shown_frame(this);  // the frame Windows shows inside the work area, as the window's (#435)
    }
#endif
}

void ShortcutsDialog::fit_to(QSize room) {
    // The list whole where it fits; else as high as `room` (what the screen
    // leaves beside the title and Close), with a scroll bar. Wider than it (a
    // long-text language at a large text size on a small screen), one side
    // under the other; still wider, a scroll bar sideways too.
    QWidget* content = scroll_->widget();
    const auto filled = [&](bool one_side) {
        one_side_ = one_side;
        fill();
        // Shown now: a label added to a list already open would be shown only
        // later (Qt queues it), and left out of the size measured here.
        for (int at = 0; at < grid_->count(); ++at) {
            if (QWidget* widget = grid_->itemAt(at)->widget()) {
                widget->show();
            }
        }
        content->adjustSize();
        return content->sizeHint();
    };
    QSize wanted = filled(false);
    if (wanted.width() > room.width()) {
        wanted = filled(true);
    }
    const bool scrolls = wanted.height() > room.height();
    const int width = wanted.width() + (scrolls ? scroll_->verticalScrollBar()->sizeHint().width() : 0);
    const bool sideways = width > room.width();
    scroll_->setMinimumSize(std::min(width, room.width()),
                            std::min(wanted.height() + (sideways ? scroll_->horizontalScrollBar()->sizeHint().height() : 0),
                                     room.height()));
}

namespace {

// A label of the list, on the side the window reads from, whatever its text's
// own direction: in a right-to-left language a key or name in Latin letters
// (Space, BD-rate) would otherwise sit on the left of its column.
QLabel* list_label(const QString& text) {
    auto* label = new QLabel(text);
    label->setAlignment(Qt::AlignAbsolute | Qt::AlignVCenter |
                        (QGuiApplication::layoutDirection() == Qt::RightToLeft ? Qt::AlignRight : Qt::AlignLeft));
    return label;
}

}  // namespace

void ShortcutsDialog::add_heading(const QString& text) {
    auto* heading = list_label(text);
    QFont bold = heading->font();
    bold.setWeight(QFont::DemiBold);  // the same weight as the title role
    heading->setFont(bold);
    theme::set_role(heading, "title");
    int& row = rows_[side_];
    if (row > 0) {
        ++row;  // a gap above each heading but the first
        grid_->setRowMinimumHeight(row - 1, 8);
    }
    grid_->addWidget(heading, row++, side_ * 3, 1, 2, Qt::AlignTop);
}

void ShortcutsDialog::add_row(const QString& keys, const QString& action) {
    auto* key = list_label(keys);
    key->setTextInteractionFlags(Qt::TextSelectableByMouse);
    int& row = rows_[side_];
    grid_->addWidget(key, row, side_ * 3, Qt::AlignTop);
    grid_->addWidget(list_label(action), row, side_ * 3 + 1, Qt::AlignTop);
    ++row;
}

}  // namespace vml::app
