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
    scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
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

void ShortcutsDialog::refresh() {
    while (QLayoutItem* item = grid_->takeAt(0)) {
        delete item->widget();
        delete item;
    }
    rows_[0] = rows_[1] = 0;
    // Each group's actions with keys (unbound ones have nothing to press),
    // then the keys of its that can't be changed.
    for (const KeyGroup group :
         {KeyGroup::window, KeyGroup::tabs, KeyGroup::videos, KeyGroup::graphs, KeyGroup::video_compare}) {
        side_ = group == KeyGroup::graphs || group == KeyGroup::video_compare ? 1 : 0;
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
                app::tr("Next or previous section of Settings, or metric of Metric Graphs"));
        } else if (group == KeyGroup::graphs) {  // the system's menu keys, and Esc (ChartWidget)
            row(key_text(QKeySequence(Qt::Key_Menu)) + QStringLiteral(", ") +
                    key_text(QKeySequence(Qt::SHIFT | Qt::Key_F10)),
                app::tr("The graph's menu, with Show frame in Video Compare"));
            row(key_text(QKeySequence(Qt::Key_Escape)), app::tr("Hide the cursor"));
        }
    }
    fit_to_screen();
}

void ShortcutsDialog::fit_to_screen() {
    // The list whole where it fits; else as high as the screen leaves room
    // for, beside the title and Close, with a scroll bar.
    QWidget* content = scroll_->widget();
    content->adjustSize();
    const QSize wanted = content->sizeHint();
    const QScreen* screen = parentWidget() != nullptr ? parentWidget()->screen() : QGuiApplication::primaryScreen();
    const int room = screen != nullptr ? screen->availableGeometry().height() * 3 / 4 : wanted.height();
    const bool scrolls = wanted.height() > room;
    scroll_->setMinimumSize(wanted.width() + (scrolls ? scroll_->verticalScrollBar()->sizeHint().width() : 0),
                            std::min(wanted.height(), room));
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
    bold.setWeight(QFont::DemiBold);  // in both interfaces; Modern's title role is the same weight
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
