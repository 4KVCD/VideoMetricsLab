#include "shortcuts.h"

#include <QAbstractButton>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>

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
    layout->addLayout(grid_);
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
    rows_ = 0;
    std::optional<KeyGroup> group;
    for (const KeyAction& action : key_actions()) {
        const std::vector<QKeySequence> keys = keys_for(action.id);
        if (keys.empty()) {
            continue;  // unbound: nothing to press
        }
        if (group != action.group) {
            if (action.group == KeyGroup::video_compare) {
                add_graph_rows();
            }
            group = action.group;
            add_heading(group_text(action.group));
        }
        add_row(keys_text(keys), action_text(action.id));
        if (action.id == std::string_view("shortcuts")) {
            // Fixed: Qt's own tab keys.
            add_row(key_text(QKeySequence(Qt::CTRL | Qt::Key_Tab)) + QStringLiteral(", ") +
                        key_text(QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Tab)),
                    app::tr("Next or previous tab"));
            add_row(key_text(QKeySequence(Qt::CTRL | Qt::Key_PageDown)) + QStringLiteral(", ") +
                        key_text(QKeySequence(Qt::CTRL | Qt::Key_PageUp)),
                    app::tr("Next or previous section of Settings, or metric of Metric Graphs"));
        }
    }
}

// Metric Graphs' and the Bitrate Viewer's graphs, once Tab or a click has
// given one the focus (ChartWidget::keyPressEvent).
void ShortcutsDialog::add_graph_rows() {
    add_heading(app::tr("Graphs"));
    const auto named = [](int key) { return key_text(QKeySequence(key)); };
    add_row(QString::fromUtf8("\xE2\x86\x90 \xE2\x86\x92"), app::tr("A frame back or forward (with Shift: ten)"));  // ← →
    add_row(named(Qt::Key_Home) + QStringLiteral(", ") + named(Qt::Key_End), app::tr("The first or last frame"));
    add_row(named(Qt::Key_PageUp) + QStringLiteral(", ") + named(Qt::Key_PageDown),
            app::tr("Back or forward the graph's width"));
    add_row(QString::fromUtf8("+ \xE2\x88\x92"), app::tr("Zoom in or out"));  // + −
    add_row(QStringLiteral("0"), app::tr("The whole graph"));
    add_row(named(Qt::Key_Menu) + QStringLiteral(", ") + key_text(QKeySequence(Qt::SHIFT | Qt::Key_F10)),
            app::tr("The graph's menu, with Show frame in Video Compare"));
    add_row(named(Qt::Key_Escape), app::tr("Hide the cursor"));
}

void ShortcutsDialog::add_heading(const QString& text) {
    auto* heading = new QLabel(text);
    QFont bold = heading->font();
    bold.setWeight(QFont::DemiBold);  // in both interfaces; Modern's title role is the same weight
    heading->setFont(bold);
    theme::set_role(heading, "title");
    if (rows_ > 0) {
        grid_->setRowMinimumHeight(rows_++, 8);  // a gap above each heading but the first
    }
    grid_->addWidget(heading, rows_++, 0, 1, 2);
}

void ShortcutsDialog::add_row(const QString& keys, const QString& action) {
    auto* key = new QLabel(keys);
    key->setTextInteractionFlags(Qt::TextSelectableByMouse);
    grid_->addWidget(key, rows_, 0);
    grid_->addWidget(new QLabel(action), rows_, 1);
    ++rows_;
}

}  // namespace vml::app
