#include "shortcuts.h"

#include <QAbstractButton>
#include <QAction>
#include <QCheckBox>
#include <QEvent>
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
#include <string_view>
#include <utility>

#include "i18n.h"
#include "label_widgets.h"
#include "key_bindings.h"
#include "theme.h"
#ifdef _WIN32
#include "title_bar.h"
#endif

namespace vml::app {

namespace {

// Dynamic property storing a button's original tooltip before shortcut text is appended.
const char* const kept = "vmlTipWithoutShortcut";

}  // namespace

void show_shortcut_in_tip(QAbstractButton* button, std::string_view id, bool shown) {
    if (!button->property(kept).isValid()) {
        button->setProperty(kept, button->toolTip());
    }
    const QString before = button->property(kept).toString();
    const auto& keys = keys_for(id);
    if (!shown || keys.empty()) {
        button->setToolTip(before);
        return;
    }
    const QString line = app::tr("Shortcut: {keys}", {{"keys", keys.front().toString(QKeySequence::NativeText)}});
    button->setToolTip(before.isEmpty() ? line : before + QStringLiteral("\n\n") + line);
}

void set_tip_before_shortcut(QAbstractButton* button, const QString& tip) {
    button->setToolTip(tip);
    button->setProperty(kept, tip);
}

ShortcutsDialog::ShortcutsDialog(QWidget* parent, bool show_all, TabKeys tab)
    : AppDialog(parent, app::tr("Keyboard shortcuts")), tab_(std::move(tab)) {
    setObjectName(QStringLiteral("shortcutsDialog"));
    auto* layout = new QVBoxLayout(body());
    // Anchor heading (single-line) and "Show all tabs" at the leading top corner so
    // resizing the dialog on toggle never shifts the checkbox out from under the cursor.
    heading_ = title_label();
    heading_->setObjectName(QStringLiteral("shortcutsHeading"));
    layout->addWidget(heading_);
    show_all_ = new QCheckBox(app::tr("Show all tabs"));
    show_all_->setObjectName(QStringLiteral("shortcutsShowAll"));
    show_all_->setChecked(show_all);  // Session-only preference maintained by MainWindow
    connect(show_all_, &QCheckBox::toggled, this, [this](bool on) {
        refresh();
        emit show_all_toggled(on);
    });
    layout->addWidget(show_all_, 0, Qt::AlignLeading);
    layout->addSpacing(8);
    // Scroll area sized to content up to available screen room (fit_to_screen), so
    // high DPI / 200% text scaling scrolls cleanly instead of clipping off-screen.
    auto* content = new QWidget;
    scroll_ = new QScrollArea;
    scroll_->setWidget(content);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    layout->addWidget(scroll_, 1);
    // Link to Settings > Shortcuts to edit bindings.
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
    // Make Close the default button for Enter (rather than the Settings link button).
    close->setDefault(true);
    add_tab_keys();
    // Refresh live if bindings are edited in Settings > Shortcuts while this dialog is open.
    connect(key_bindings_signal(), &KeyBindingsSignal::changed, this, [this] {
        use_tab_keys();
        if (isVisible()) {
            refresh();
        }
    });
    refresh();
}

void ShortcutsDialog::add_tab_keys() {
    // Mirror MainWindow's tab-switching shortcuts locally so users can browse tabs
    // while this modeless dialog has focus.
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
    // Focus the scroll area after show() (hidden widgets reject focus) so arrow keys scroll immediately.
    close_->setDefault(true);
    scroll_->setFocus(Qt::OtherFocusReason);
}

void ShortcutsDialog::show_tab(TabKeys keys) {
    const bool same_rows = show_all_->isChecked() || (keys.groups == tab_.groups && keys.mouse == tab_.mouse);
    tab_ = std::move(keys);
    refresh(!same_rows);
}

void ShortcutsDialog::refresh(bool rebuild) {
    QWidget* focus = focusWidget();
    const bool in_list = focus != nullptr && scroll_->widget()->isAncestorOf(focus);
    heading_->setText(heading());
    if (rebuild) {
        fill();
    }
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
    delete scroll_->widget()->layout();
    for (const Row& row : rows_) {
        delete row.first;
        delete row.action;
    }
    rows_.clear();
    // Populate global groups plus active tab's groups (or all groups), skipping unbound actions.
    const bool all = show_all_->isChecked();
    const auto shown = [&](KeyGroup group) {
        return all || group == KeyGroup::window || group == KeyGroup::tabs ||
               std::find(tab_.groups.begin(), tab_.groups.end(), group) != tab_.groups.end();
    };

    const std::vector<FixedKey> fixed_list = fixed_keys();
    for (const KeyGroup group : key_groups()) {
        if (!shown(group)) {
            continue;
        }
        const bool right = group == KeyGroup::graphs || group == KeyGroup::video_compare;
        bool headed = false;
        const auto row = [&](const QString& keys, const QString& action) {
            if (!headed) {
                add_heading(group_text(group), right);
                headed = true;
            }
            add_row(keys, action, right);
        };
        for (const KeyAction& action : key_actions()) {
            if (action.group != group) {
                continue;
            }
            if (const auto keys = keys_for(action.id); !keys.empty()) {
                row(keys_text(keys), action_text(action.id));
            }
        }
        for (const FixedKey& fixed : fixed_list) {  // Non-rebindable built-in shortcuts (key_bindings.h)
            if (fixed.group == group) {
                row(fixed.keys, fixed.action);
            }
        }
    }
    // Append active Video Compare mouse gestures under its keyboard shortcuts.
    if (all || tab_.mouse) {
        bool headed = false;
        for (const MouseGesture& gesture : mouse_gestures()) {
            if (const std::string action = action_for_gesture(gesture.id); !action.empty()) {
                if (!headed) {
                    add_heading(app::tr("The mouse on Video Compare's video"), true);
                    headed = true;
                }
                add_row(gesture_text(gesture.id), action_text(action), true);
            }
        }
    }
    arrange(false);
}

bool ShortcutsDialog::event(QEvent* event) {
    // The content layout tracks label sizes, but the scroll area's minimum is
    // fitted explicitly. Recompute it after the child fonts and screen settle.
    const auto type = event->type();
    const bool metrics_changed = type == QEvent::FontChange || type == QEvent::StyleChange ||
                                 type == QEvent::DevicePixelRatioChange || type == QEvent::ScreenChangeInternal;
    if (metrics_changed && scroll_ && isVisible() && !refit_pending_) {
        refit_pending_ = true;
        QMetaObject::invokeMethod(this, [this] {
            refit_pending_ = false;
            if (isVisible()) fit_to_screen();
        }, Qt::QueuedConnection);
    }
    return AppDialog::event(event);  // DeferredDelete can destroy this dialog.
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
    // Resize tightly to fit the current list so switching to a shorter tab shrinks the dialog.
    const auto fitted = [this](QSize list_room) {
        fit_to(list_room);
        body()->updateGeometry();  // Force immediate layout measurement
        layout()->activate();
        resize(minimumSizeHint());
    };
    if (!isVisible()) {
        // Before first show: subtract non-list chrome height from the 3/4-screen budget.
        body()->updateGeometry();
        layout()->activate();
        const int list = scroll_->minimumHeight() > 0 ? scroll_->minimumHeight() : scroll_->minimumSizeHint().height();
        room.setHeight(std::max(free.height() / 4, room.height() - (minimumSizeHint().height() - list)));
        fitted(room);
        return;
    }
    // While already open, anchor the leading top corner so the heading and checkbox stay put,
    // growing down/outward within the screen and nudging back only if pushed past a dead edge.
    const bool rtl = layoutDirection() == Qt::RightToLeft;
    const QRect frame = frameGeometry();
    QSize around = frame.size() - scroll_->size();  // Non-list dialog chrome
#ifdef _WIN32
    // DWM draws a bottom border beyond Qt's custom frame. At fractional
    // scales the work area and frame also round independently. Leave room
    // so fitting the visible frame won't shift the checkbox on expansion.
    if (TitleBar::wanted()) {
        const auto scale = devicePixelRatioF();
        around.rheight() += scale == qRound(scale) ? 1 : 2;
    }
#endif
    room = room.boundedTo(QSize((rtl ? frame.right() - free.left() : free.right() - frame.left()) + 1 - around.width(),
                                free.bottom() + 1 - frame.top() - around.height()))
               .expandedTo(QSize(free.width() / 4, free.height() / 4));
    const int width_before = width();
    fitted(room);
    // Adjust position relative to post-resize frameGeometry() to avoid Qt frame-margin drift.
    const QRect now = frameGeometry();
    QRect own = now;
    if (rtl) {
        own.translate(width_before - width(), 0);  // Keep top-right corner anchored in RTL
    }
    const auto on_a_screen = [](const QPoint& point) {
        const QList<QScreen*> screens = QGuiApplication::screens();
        return std::any_of(screens.begin(), screens.end(),
                           [&point](const QScreen* one) { return one->availableGeometry().contains(point); });
    };
    // Detect edges touching a non-multi-monitor screen boundary (with 4 px slack for Qt/Windows frame mismatch).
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
    own.moveTop(std::max(own.top(), std::min(now.top(), free.top())));  // Keep title bar reachable
    if (own.topLeft() != now.topLeft()) {
        move(pos() + (own.topLeft() - now.topLeft()));
        // Clear WA_Moved so AppDialog::showEvent does not treat this as a manual user placement.
        setAttribute(Qt::WA_Moved, false);
    }
#ifdef _WIN32
    if (at_bottom || at_side) {
        fit_shown_frame(this);  // Clamp actual Win32 frame inside work area (#435)
    }
#endif
}

QSize ShortcutsDialog::arrange(bool stacked) {
    // A fresh grid clears old spacer heights. Its widgets stay with the content.
    QWidget* content = scroll_->widget();
    delete content->layout();
    auto* grid = new QGridLayout(content);
    grid->setHorizontalSpacing(24);
    grid->setColumnStretch(1, 1);
    grid->setColumnStretch(4, 1);
    grid->setColumnMinimumWidth(2, 16);
    int next[2] = {};
    for (const Row& row : rows_) {
        const int side = !stacked && row.right ? 1 : 0;
        int& line = next[side];
        const int column = side * 3;
        if (row.action == nullptr) {
            if (line > 0) {
                grid->setRowMinimumHeight(line++, 8);
            }
            grid->addWidget(row.first, line, column, 1, 2, Qt::AlignTop);
        } else {
            grid->addWidget(row.first, line, column, Qt::AlignTop);
            grid->addWidget(row.action, line, column + 1, Qt::AlignTop);
            row.action->show();
        }
        row.first->show();
        ++line;
    }
    stacked_ = stacked;
    content->adjustSize();
    return content->sizeHint();
}

void ShortcutsDialog::fit_to(QSize room) {
    QSize wanted = scroll_->widget()->sizeHint();
    // Two columns cannot fit if even the stacked list is too wide.
    if (stacked_ && wanted.width() <= room.width()) {
        wanted = arrange(false);
    }
    if (!stacked_ && wanted.width() > room.width()) {
        wanted = arrange(true);
    }
    const bool scrolls = wanted.height() > room.height();
    const int width = wanted.width() + (scrolls ? scroll_->verticalScrollBar()->sizeHint().width() : 0);
    const bool sideways = width > room.width();
    scroll_->setMinimumSize(std::min(width, room.width()),
                            std::min(wanted.height() + (sideways ? scroll_->horizontalScrollBar()->sizeHint().height() : 0),
                                     room.height()));
}

namespace {

// Creates a label aligned to the UI's reading edge regardless of Latin/RTL text direction.
QLabel* list_label(const QString& text) {
    auto* label = new QLabel(text);
    label->setAlignment(Qt::AlignAbsolute | Qt::AlignVCenter |
                        (QGuiApplication::layoutDirection() == Qt::RightToLeft ? Qt::AlignRight : Qt::AlignLeft));
    return label;
}

}  // namespace

void ShortcutsDialog::add_heading(const QString& text, bool right) {
    auto* heading = list_label(text);
    QFont bold = heading->font();
    bold.setWeight(QFont::DemiBold);  // Match the "title" role weight
    heading->setFont(bold);
    theme::set_role(heading, "title");
    rows_.push_back({heading, nullptr, right});
}

void ShortcutsDialog::add_row(const QString& keys, const QString& action, bool right) {
    auto* key = list_label(keys);
    key->setTextInteractionFlags(Qt::TextSelectableByMouse);
    rows_.push_back({key, list_label(action), right});
}

}  // namespace vml::app
