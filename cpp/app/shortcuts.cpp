#include "shortcuts.h"

#include <QAbstractButton>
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

#include "i18n.h"
#include "key_bindings.h"
#include "theme.h"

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

ShortcutsDialog::ShortcutsDialog(QWidget* parent) : AppDialog(parent, app::tr("Keyboard shortcuts")) {
    setObjectName(QStringLiteral("shortcutsDialog"));
    auto* layout = new QVBoxLayout(body());
    grid_ = new QGridLayout;
    grid_->setHorizontalSpacing(24);
    grid_->setColumnStretch(1, 1);
    grid_->setColumnStretch(4, 1);
    grid_->setColumnMinimumWidth(2, 16);  // between the sides
    // In a scroll area, sized to the list up to what the screen has room for
    // (fit_to_screen): at a large text size (Windows' Text size at 200%) on a
    // small screen, the list scrolls rather than going off it.
    auto* content = new QWidget;
    content->setLayout(grid_);
    scroll_ = new QScrollArea;
    scroll_->setWidget(content);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    layout->addWidget(scroll_, 1);
    auto* close = new QPushButton(app::tr("Close"));
    connect(close, &QPushButton::clicked, this, &QDialog::reject);
    auto* buttons = new QHBoxLayout;
    buttons->addStretch(1);
    buttons->addWidget(close);
    layout->addSpacing(8);
    layout->addLayout(buttons);
    refresh();
}

void ShortcutsDialog::refresh() { fit_to_screen(); }

void ShortcutsDialog::fill() {
    while (QLayoutItem* item = grid_->takeAt(0)) {
        delete item->widget();
        delete item;
    }
    rows_[0] = rows_[1] = 0;
    // Each group's actions with keys (unbound ones have nothing to press),
    // then the keys of its that can't be changed; the groups in the table's
    // order, so a group added there is listed too.
    std::vector<KeyGroup> groups;
    for (const KeyAction& action : key_actions()) {
        if (std::find(groups.begin(), groups.end(), action.group) == groups.end()) {
            groups.push_back(action.group);
        }
    }
    for (const KeyGroup group : groups) {
        side_ = !one_side_ && (group == KeyGroup::graphs || group == KeyGroup::video_compare) ? 1 : 0;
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
        if (group == KeyGroup::window) {  // Qt's own tab keys
            row(key_text(QKeySequence(Qt::CTRL | Qt::Key_Tab)) + QStringLiteral(", ") +
                    key_text(QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Tab)),
                app::tr("Next or previous tab"));
            row(key_text(QKeySequence(Qt::CTRL | Qt::Key_PageDown)) + QStringLiteral(", ") +
                    key_text(QKeySequence(Qt::CTRL | Qt::Key_PageUp)),
                app::tr("Next or previous section of Settings, or metric of Metric Graphs, Worst Frames or Video "
                        "Compare"));
        } else if (group == KeyGroup::graphs) {  // the system's menu keys, and Esc (ChartWidget)
            row(key_text(QKeySequence(Qt::Key_Menu)) + QStringLiteral(", ") +
                    key_text(QKeySequence(Qt::SHIFT | Qt::Key_F10)),
                app::tr("The graph's menu, with Show frame in Video Compare"));
            row(key_text(QKeySequence(Qt::Key_Escape)), app::tr("Hide the cursor"));
        }
    }
}

void ShortcutsDialog::fit_to_screen() {
    const QScreen* screen = parentWidget() != nullptr ? parentWidget()->screen() : QGuiApplication::primaryScreen();
    fit_to(screen != nullptr ? QSize(screen->availableGeometry().width() * 9 / 10,
                                     screen->availableGeometry().height() * 3 / 4)
                             : QSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX));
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
