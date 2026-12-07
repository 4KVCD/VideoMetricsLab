#include "shortcuts_page.h"

#include <QApplication>
#include <QComboBox>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QKeyEvent>
#include <QKeySequenceEdit>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QTableWidget>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>
#include <utility>

#include "i18n.h"
#include "keyboard.h"
#include "theme.h"
#include "vml/settings.h"

namespace vml::app {

namespace {

enum Column { action_column, keys_column, other_column, reset_column, column_count };

// The cards on the right: the keys of the tabs with graphs and of Video
// Compare, above the mouse on Video Compare's video; the window's own on
// the left.
bool on_the_right(KeyGroup group) { return group == KeyGroup::graphs || group == KeyGroup::video_compare; }

QString fixed_text() { return app::tr("Keys in italics are the window's own and can't be changed."); }

}  // namespace

ShortcutsPage::ShortcutsPage(Settings& settings, std::vector<QWidget*> top, std::function<void()> changed,
                             QWidget* parent)
    : QWidget(parent),
      settings_(settings),
      changed_(std::move(changed)),
      // The bindings in use, which the window read from the same settings
      // (MainWindow::add_shortcuts): read again here, what they left out
      // was logged twice.
      keys_(key_bindings()),
      mouse_(mouse_bindings()) {
    setObjectName(QStringLiteral("shortcutsPage"));
    auto* layout = new QVBoxLayout(this);
    auto* top_row = new QHBoxLayout;
    for (QWidget* widget : top) {
        top_row->addWidget(widget);
    }
    search_ = new QLineEdit;
    search_->setObjectName(QStringLiteral("shortcutsSearch"));
    search_->setPlaceholderText(app::tr("Find an action or key"));
    search_->setClearButtonEnabled(true);
    connect(search_, &QLineEdit::textChanged, this, [this](const QString& text) { filter(text); });
    top_row->addWidget(search_, 1);
    auto* reset = new QPushButton(app::tr("Reset all"));
    reset->setObjectName(QStringLiteral("resetAllShortcuts"));
    reset->setToolTip(app::tr("Every key and mouse action back to its default."));
    connect(reset, &QPushButton::clicked, this, [this] { reset_all(); });
    top_row->addWidget(reset);
    layout->addLayout(top_row);

    // Each group a card, as tall as its rows, in two columns: no table
    // stretched across the window with its keys far from their actions.
    // The cards scroll together where the window is too short for them.
    auto* content = new QWidget;
    auto* columns = new QGridLayout(content);
    columns->setContentsMargins(0, 0, 0, 0);
    auto* left = new QVBoxLayout;
    auto* right = new QVBoxLayout;
    columns->addLayout(left, 0, 0);
    columns->addLayout(right, 0, 1);
    columns->setColumnStretch(0, 1);
    columns->setColumnStretch(1, 1);
    // A card for each group with a key, those the window keeps alone too
    // (Worst Frames', its keys' table hidden: filter): every key that does
    // something is listed.
    const std::vector<FixedKey> fixed = fixed_keys();
    const auto has_keys = [&fixed](KeyGroup group) {
        return std::any_of(key_actions().begin(), key_actions().end(),
                           [group](const KeyAction& action) { return action.group == group; }) ||
               std::any_of(fixed.begin(), fixed.end(), [group](const FixedKey& one) { return one.group == group; });
    };
    for (const KeyGroup group : key_groups()) {
        if (has_keys(group)) {
            (on_the_right(group) ? right : left)->addWidget(make_card(group));
        }
    }

    // The mouse's card, in the keys' cards' manner: a table of the same
    // look, a gesture a row, its action picked in the row.
    auto* mouse_box = mouse_box_ = new QGroupBox(app::tr("The mouse on Video Compare's video"));
    mouse_box->setObjectName(QStringLiteral("shortcutsMouse"));
    auto* mouse_layout = new QVBoxLayout(mouse_box);
    auto* mouse_table = mouse_table_ = new QTableWidget(static_cast<int>(mouse_gestures().size()), 3);
    mouse_table->setObjectName(QStringLiteral("shortcutsMouseTable"));
    mouse_table->setAccessibleName(mouse_box->title());
    mouse_table->setHorizontalHeaderLabels({app::tr("Mouse"), app::tr("Action"), QString()});
    mouse_table->verticalHeader()->hide();
    mouse_table->setSelectionMode(QAbstractItemView::NoSelection);
    mouse_table->setEditTriggers(QAbstractItemView::NoEditTriggers);
    mouse_table->setTabKeyNavigation(false);
    mouse_table->setFocusPolicy(Qt::NoFocus);  // Tab goes to each row's box
    mouse_table->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    mouse_table->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    mouse_table->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Fixed);  // fit_height
    mouse_table->horizontalHeader()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    mouse_table->horizontalHeader()->setSectionResizeMode(2, QHeaderView::Stretch);
    mouse_table->horizontalHeader()->setDefaultAlignment(Qt::AlignLeading | Qt::AlignVCenter);
    mouse_table->verticalHeader()->setSectionResizeMode(QHeaderView::Fixed);
    mouse_table->setSizeAdjustPolicy(QAbstractScrollArea::AdjustToContents);
    mouse_table->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    mouse_layout->addWidget(mouse_table);
    int row = 0;
    for (const MouseGesture& gesture : mouse_gestures()) {
        auto* choice = new QComboBox;
        choice->setAccessibleName(gesture_text(gesture.id));  // a cell's box, which no label names
        for (const std::string& action : mouse_actions()) {
            choice->addItem(action_text(action), QString::fromStdString(action));
        }
        const std::string id = gesture.id;
        connect(choice, &QComboBox::activated, this, [this, id, choice] {
            const std::string action = choice->currentData().toString().toStdString();
            set_gesture(id, action);
            // Play/Pause on the click and an action on the double-click
            // can't go together (mouse_bindings_without_clash): the other
            // one is set to nothing, and the line under the table says so.
            bool cleared = false;
            if (id == "click" && action == "play_pause" && !gesture_action("double_click").empty()) {
                set_gesture("double_click", "");
                cleared = true;
            } else if (id == "double_click" && !action.empty() && gesture_action("click") == "play_pause") {
                set_gesture("click", "");
                cleared = true;
            }
            mouse_note_->setVisible(cleared);
            save();
            fill_tables();  // the combo boxes' bold for changed ones too
        });
        auto* name = new QTableWidgetItem(gesture_text(id));
        name->setFlags(Qt::ItemIsEnabled);
        mouse_table->setItem(row, 0, name);
        mouse_table->setCellWidget(row, 1, choice);
        gestures_[id] = choice;
        ++row;
    }
    // Said when choosing Play/Pause for the click emptied the double-click,
    // or the other way round. Its room kept while hidden: nothing below or
    // beside it moves when it shows.
    mouse_note_ = new QLabel(app::tr("{click} on {play_pause} and an action on {double_click} can't go together: "
                                     "the other one is now {nothing}.",
                                     {{"click", gesture_text("click")},
                                      {"play_pause", action_text("play_pause")},
                                      {"double_click", gesture_text("double_click")},
                                      {"nothing", action_text("")}}));
    mouse_note_->setObjectName(QStringLiteral("shortcutsMouseNote"));
    mouse_note_->setWordWrap(true);
    theme::set_role(mouse_note_, "notice");
    QSizePolicy kept = mouse_note_->sizePolicy();
    kept.setRetainSizeWhenHidden(true);
    mouse_note_->setSizePolicy(kept);
    mouse_note_->hide();
    mouse_layout->addWidget(mouse_note_);
    right->addWidget(mouse_box);  // measured with the cards (fill_tables)
    left->addStretch(1);
    right->addStretch(1);

    scroll_ = new QScrollArea;
    scroll_->setObjectName(QStringLiteral("shortcutsCards"));
    scroll_->setWidget(content);
    scroll_->setWidgetResizable(true);
    scroll_->setFrameShape(QFrame::NoFrame);
    // Sideways only where a long language at a large text size makes the
    // cards wider than the window (each table at least as wide as its
    // columns: fit_height).
    scroll_->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    layout->addWidget(scroll_, 1);

    auto* how = new QLabel(app::tr("Double-click a key, or press Enter or F2 on it, then press the new key. Esc "
                                   "cancels; Delete or Backspace removes the key.") +
                           QLatin1Char(' ') + fixed_text());
    how->setWordWrap(true);
    theme::set_role(how, "hint");
    layout->addWidget(how);
    note_ = new QLabel;
    note_->setObjectName(QStringLiteral("shortcutsNote"));
    note_->setWordWrap(true);
    theme::set_role(note_, "notice");
    note_->hide();
    layout->addWidget(note_);
    fill_tables();
}

QGroupBox* ShortcutsPage::make_card(KeyGroup group) {
    Card card;
    card.group = group;
    card.box = new QGroupBox(group_text(group));
    card.box->setObjectName(QStringLiteral("shortcutsCard%1").arg(static_cast<int>(group)));
    auto* card_layout = new QVBoxLayout(card.box);
    if (const QString where = group_where(group); !where.isEmpty()) {
        card.where = new QLabel(where);
        card.where->setWordWrap(true);
        theme::set_role(card.where, "hint");
        card_layout->addWidget(card.where);
    }
    card.table = new QTableWidget(0, column_count);
    card.table->setObjectName(QStringLiteral("shortcutsTable%1").arg(static_cast<int>(group)));
    card.table->setAccessibleName(group_text(group));
    card.table->setHorizontalHeaderLabels({app::tr("Action"), app::tr("Key"), app::tr("Other keys"), QString()});
    card.table->verticalHeader()->hide();
    card.table->setSelectionBehavior(QAbstractItemView::SelectItems);
    card.table->setSelectionMode(QAbstractItemView::SingleSelection);
    card.table->setEditTriggers(QAbstractItemView::NoEditTriggers);  // keys are taken by start_editing
    card.table->setTabKeyNavigation(false);  // Tab leaves the table; the arrows move between its cells
    card.table->setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);  // as tall as its rows (fit_height)
    card.table->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    // The names as wide as they need (fit_height), the keys right after
    // them, and what's left over after the reset buttons, at the right: no
    // gap between an action and its key however wide the window.
    card.table->horizontalHeader()->setSectionResizeMode(action_column, QHeaderView::Fixed);
    card.table->horizontalHeader()->setSectionResizeMode(keys_column, QHeaderView::ResizeToContents);
    card.table->horizontalHeader()->setSectionResizeMode(other_column, QHeaderView::ResizeToContents);
    card.table->horizontalHeader()->setSectionResizeMode(reset_column, QHeaderView::Stretch);
    card.table->horizontalHeader()->setDefaultAlignment(Qt::AlignLeading | Qt::AlignVCenter);
    card.table->verticalHeader()->setSectionResizeMode(QHeaderView::Fixed);
    // As tall as its header and rows shown, as Qt measures them with the
    // look's own margins: the cards scroll together, not each its own.
    card.table->setSizeAdjustPolicy(QAbstractScrollArea::AdjustToContents);
    card.table->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Fixed);
    card.table->installEventFilter(this);
    QTableWidget* table = card.table;
    connect(table, &QTableWidget::cellDoubleClicked, this,
            [this, table](int row, int column) { start_editing(table, row, column); });
    connect(table, &QTableWidget::currentCellChanged, this, [this, table](int row, int column) {
        if (row >= 0) {
            current_in(table);
            show_cell(table, row, column);
        }
    });
    card_layout->addWidget(card.table);
    // The keys the window keeps, under the table: shown so that every key
    // that does something here is listed, never edited; wrapped across the
    // card, which a table's cell would squeeze.
    auto* fixed_grid = new QGridLayout;
    fixed_grid->setColumnStretch(1, 1);
    for (const FixedKey& fixed : fixed_keys()) {
        if (fixed.group != group) {
            continue;
        }
        auto* keys = new QLabel(fixed.keys);
        auto* action = new QLabel(fixed.action);
        action->setWordWrap(true);
        for (QLabel* label : {keys, action}) {
            QFont italic = label->font();
            italic.setItalic(true);
            label->setFont(italic);
            label->setToolTip(fixed_text());
            label->setAccessibleDescription(fixed_text());  // italics, which a screen reader doesn't say
            label->setTextInteractionFlags(Qt::TextSelectableByMouse);
        }
        const int row = fixed_grid->rowCount();
        fixed_grid->addWidget(keys, row, 0, Qt::AlignTop);
        fixed_grid->addWidget(action, row, 1, Qt::AlignTop);
        card.fixed.emplace_back(keys, action);
    }
    if (!card.fixed.empty()) {
        card_layout->addLayout(fixed_grid);
    } else {
        delete fixed_grid;
    }
    cards_.push_back(card);
    return card.box;
}

std::string ShortcutsPage::id_of(const QTableWidget* table, int row) {
    const QTableWidgetItem* item = table->item(row, action_column);
    return item != nullptr ? item->data(Qt::UserRole).toString().toStdString() : std::string();
}

QTableWidget* ShortcutsPage::table_of(const std::string& id) const {
    for (const Card& card : cards_) {
        for (int row = 0; row < card.table->rowCount(); ++row) {
            if (id_of(card.table, row) == id) {
                return card.table;
            }
        }
    }
    return nullptr;
}

void ShortcutsPage::fill_tables() {
    // Filled anew, a table deletes its cells' buttons, the focused one too
    // (a row's reset): the focus goes back to that row's keys, ringed if it
    // was, not off to wherever Qt puts it (the window's tab bar).
    QWidget* focus = QApplication::focusWidget();
    std::string focused_id;
    for (const Card& card : cards_) {
        QTableWidget* table = card.table;
        if (focus != nullptr && (focus == table || table->isAncestorOf(focus))) {
            const QModelIndex at = focus == table ? table->currentIndex()
                                                  : table->indexAt(focus->mapTo(table->viewport(), QPoint(1, 1)));
            focused_id = id_of(table, at.isValid() ? at.row() : table->currentRow());
        }
    }
    const bool ringed = !focused_id.empty() && keyboard::focus_visible();
    // A key box open in a table about to be emptied: closed first, untaken,
    // not left to a focus-out in the middle of the rows' removal.
    finish_editing(false);
    for (Card& card : cards_) {
        fill_table(card);
    }
    order_resets();
    for (const MouseGesture& gesture : mouse_gestures()) {
        QComboBox* choice = gestures_.at(gesture.id);
        const auto changed = mouse_.find(gesture.id);
        const std::string action = changed != mouse_.end() ? changed->second : gesture.default_action;
        choice->setCurrentIndex(std::max(0, choice->findData(QString::fromStdString(action))));
        QFont font = choice->font();
        font.setBold(changed != mouse_.end());
        choice->setFont(font);
        choice->setToolTip(app::tr("Default: {keys}", {{"keys", action_text(gesture.default_action)}}));
    }
    fit_height(mouse_table_);  // its boxes' bold or not
    filter(search_->text());
    if (QTableWidget* table = focused_id.empty() ? nullptr : table_of(focused_id)) {
        for (int row = 0; row < table->rowCount(); ++row) {
            if (id_of(table, row) != focused_id) {
                continue;
            }
            // Its row hidden by the search now (a reset key no longer matches
            // it): the search box, not wherever Qt would put the focus.
            QWidget* to = table->isVisible() && !table->isRowHidden(row) ? static_cast<QWidget*>(table) : search_;
            if (to == table) {
                table->setCurrentCell(row, keys_column);
            }
            to->setFocus(Qt::OtherFocusReason);
            if (ringed) {
                keyboard::set_focus_visible(true);
            }
            break;
        }
    }
}

void ShortcutsPage::refit() {
    for (const Card& card : cards_) {
        fit_height(card.table);
    }
    fit_height(mouse_table_);
}

void ShortcutsPage::changeEvent(QEvent* event) {
    QWidget::changeEvent(event);
    if (event->type() == QEvent::FontChange || event->type() == QEvent::StyleChange) {
        refit();
    }
}

void ShortcutsPage::show_cell(QTableWidget* table, int row, int column) {
    const QRect cell = table->visualRect(table->model()->index(row, column));
    if (!cell.isValid() || scroll_->widget() == nullptr) {
        return;
    }
    const QPoint at = table->viewport()->mapTo(scroll_->widget(), cell.center());
    scroll_->ensureVisible(at.x(), at.y(), cell.width() / 2 + 8, cell.height() / 2 + 8);
}

void ShortcutsPage::current_in(const QTableWidget* table) {
    for (const Card& card : cards_) {
        if (card.table != table && card.table->currentRow() >= 0) {
            const QSignalBlocker quiet(card.table);
            card.table->clearSelection();
            card.table->setCurrentCell(-1, -1);
        }
    }
}

void ShortcutsPage::fill_table(Card& card) {
    QTableWidget* table = card.table;
    table->setRowCount(0);
    for (const KeyAction& action : key_actions()) {
        if (action.group != card.group) {
            continue;
        }
        const int row = table->rowCount();
        table->insertRow(row);
        auto* name = new QTableWidgetItem(action_text(action.id));
        name->setData(Qt::UserRole, QString::fromUtf8(action.id));
        name->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        table->setItem(row, action_column, name);
        show_row(table, row);
    }
    fit_height(table);
}

void ShortcutsPage::show_row(QTableWidget* table, int row) {
    const std::string id = id_of(table, row);
    const KeyAction* action = key_action(id);
    if (action == nullptr) {
        return;
    }
    const std::vector<QKeySequence> keys = keys_with(id, keys_);
    const bool changed = keys_.contains(id);
    const QString defaults = action->defaults.empty() ? app::tr("Nothing") : keys_text(action->defaults);
    for (const int column : {keys_column, other_column}) {
        const std::size_t slot = column == keys_column ? 0 : 1;
        auto* item = new QTableWidgetItem(slot < keys.size() ? keys[slot].toString(QKeySequence::NativeText) : QString());
        item->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable);
        QFont font = item->font();
        font.setBold(changed);
        item->setFont(font);
        item->setToolTip(app::tr("Default: {keys}", {{"keys", defaults}}));
        table->setItem(row, column, item);
    }
    if (changed) {
        auto* reset = new QToolButton;
        reset->setText(QString::fromUtf8("\xE2\x86\xBA"));  // ↺
        reset->setToolTip(app::tr("Reset to the default"));
        reset->setAccessibleName(reset->toolTip());  // not "↺"
        reset->setAutoRaise(true);
        connect(reset, &QToolButton::clicked, this, [this, id] { reset_row(id); });
        table->setCellWidget(row, reset_column, reset);
    } else {
        table->removeCellWidget(row, reset_column);
    }
}

void ShortcutsPage::fit_height(QTableWidget* table) {
    // The names' column as wide as the widest name, so that each key sits
    // right after its action; each row a line high, or as tall as a box or
    // button in it; the table as tall as that (AdjustToContents).
    const QFontMetrics metrics(table->font());
    const int padding = theme::scaled(16);  // the cell's margins either side
    int names = metrics.horizontalAdvance(table->horizontalHeaderItem(0)->text()) + padding;
    for (int row = 0; row < table->rowCount(); ++row) {
        if (const QTableWidgetItem* item = table->item(row, 0)) {
            names = std::max(names, metrics.horizontalAdvance(item->text()) + padding);
        }
    }
    table->setColumnWidth(0, names);
    const int line = metrics.height() + theme::scaled(8);
    for (int row = 0; row < table->rowCount(); ++row) {
        int row_height = line;
        for (int column = 0; column < table->columnCount(); ++column) {
            if (const QWidget* widget = table->cellWidget(row, column)) {
                row_height = std::max(row_height, widget->sizeHint().height());
            }
        }
        table->setRowHeight(row, row_height);
    }
    // At least as wide as its columns but the last, which takes what's
    // left: in a long language at a large text size the cards scroll
    // sideways rather than cut the keys off.
    int columns = 2 * table->frameWidth();
    for (int column = 0; column + 1 < table->columnCount(); ++column) {
        columns += table->columnWidth(column);
    }
    table->setMinimumWidth(columns);
    table->updateGeometry();
}

void ShortcutsPage::filter(const QString& text) {
    // An action or a key the window keeps shows when its name or keys have
    // the text; a whole card when its heading or where it works has it
    // ("Video Compare"); a card, and its table, while something in it shows.
    const QString wanted = text.trimmed();
    const auto has = [&wanted](const QString& in) { return in.contains(wanted, Qt::CaseInsensitive); };
    for (const Card& card : cards_) {
        const bool whole = wanted.isEmpty() || has(card.box->title()) || (card.where != nullptr && has(card.where->text()));
        bool rows = false;
        for (int row = 0; row < card.table->rowCount(); ++row) {
            bool shown = whole;
            for (const int column : {action_column, keys_column, other_column}) {
                const QTableWidgetItem* item = card.table->item(row, column);
                shown = shown || (item != nullptr && has(item->text()));
            }
            card.table->setRowHidden(row, !shown);
            rows = rows || shown;
        }
        bool fixed = false;
        for (const auto& [keys, action] : card.fixed) {
            const bool shown = whole || has(keys->text()) || has(action->text());
            keys->setVisible(shown);
            action->setVisible(shown);
            fixed = fixed || shown;
        }
        card.table->setVisible(rows);
        card.table->updateGeometry();
        card.box->setVisible(rows || fixed);
    }
    // The mouse's card the same way: a gesture, or the action it's set to.
    const bool whole = wanted.isEmpty() || has(mouse_box_->title());
    bool any = false;
    for (int row = 0; row < mouse_table_->rowCount(); ++row) {
        const auto* choice = qobject_cast<const QComboBox*>(mouse_table_->cellWidget(row, 1));
        const bool shown = whole || has(mouse_table_->item(row, 0)->text()) ||
                           (choice != nullptr && has(choice->currentText()));
        mouse_table_->setRowHidden(row, !shown);
        any = any || shown;
    }
    mouse_table_->updateGeometry();
    mouse_box_->setVisible(any);
}

bool ShortcutsPage::bind(const std::string& id, int slot, const QKeySequence& keys) {
    const KeyAction* action = key_action(id);
    if (action == nullptr || slot < 0 || slot > 1) {
        return false;
    }
    std::vector<QKeySequence> now = keys_with(id, keys_);
    if (!keys.isEmpty()) {
        if (const QString why = refused_key(keys, action->group); !why.isEmpty()) {
            say(why);
            return false;
        }
        if (std::find(now.begin(), now.end(), keys) != now.end()) {
            say(QString());
            return true;  // already one of its keys
        }
        if (const std::optional<std::string> other = clashing_action(id, keys, keys_)) {
            // Its card too: two cards can have actions of one name (Zoom in).
            const KeyAction* taken = key_action(*other);
            say(app::tr("{keys} is also {action} ({place}). Change that one first.",
                        {{"keys", keys.toString(QKeySequence::NativeText)},
                         {"action", action_text(*other)},
                         {"place", taken != nullptr ? group_text(taken->group) : QString()}}));
            return false;
        }
    }
    const auto at = static_cast<std::size_t>(slot);
    if (keys.isEmpty()) {
        if (at < now.size()) {
            now.erase(now.begin() + static_cast<std::ptrdiff_t>(at));
        }
    } else if (at < now.size()) {
        now[at] = keys;
    } else {
        now.push_back(keys);
    }
    if (now == action->defaults) {
        keys_.erase(id);
    } else {
        keys_[id] = now;
    }
    say(QString());
    save();
    for (const Card& card : cards_) {
        for (int row = 0; row < card.table->rowCount(); ++row) {
            if (id_of(card.table, row) == id) {
                show_row(card.table, row);
                fit_height(card.table);  // a reset button shown or gone
            }
        }
    }
    order_resets();
    return true;
}

void ShortcutsPage::order_resets() {
    for (const Card& card : cards_) {
        QWidget* before = card.table;
        for (int row = 0; row < card.table->rowCount(); ++row) {
            if (QWidget* reset = card.table->cellWidget(row, reset_column)) {
                QWidget::setTabOrder(before, reset);
                before = reset;
            }
        }
    }
}

void ShortcutsPage::reset_row(const std::string& id) {
    keys_.erase(id);
    save();
    fill_tables();
}

void ShortcutsPage::reset_all() {
    keys_.clear();
    mouse_.clear();
    say(QString());
    mouse_note_->hide();
    save();
    fill_tables();
}

std::string ShortcutsPage::gesture_action(const std::string& id) const {
    if (const auto changed = mouse_.find(id); changed != mouse_.end()) {
        return changed->second;
    }
    const auto& gestures = mouse_gestures();
    const auto known =
        std::find_if(gestures.begin(), gestures.end(), [&id](const MouseGesture& one) { return one.id == id; });
    return known != gestures.end() ? known->default_action : std::string();
}

void ShortcutsPage::set_gesture(const std::string& id, const std::string& action) {
    // Only changed gestures are kept (and saved).
    const auto& gestures = mouse_gestures();
    const auto known =
        std::find_if(gestures.begin(), gestures.end(), [&id](const MouseGesture& one) { return one.id == id; });
    if (known != gestures.end() && action == known->default_action) {
        mouse_.erase(id);
    } else {
        mouse_[id] = action;
    }
}

QString ShortcutsPage::mouse_note() const { return mouse_note_->isHidden() ? QString() : mouse_note_->text(); }

void ShortcutsPage::save() {
    settings_.key_bindings_json = key_bindings_json(keys_);
    settings_.mouse_bindings_json = mouse_bindings_json(mouse_);
    use_bindings(keys_, mouse_);
    if (changed_) {
        changed_();
    }
}

void ShortcutsPage::say(const QString& text) {
    note_->setText(text);
    note_->setVisible(!text.isEmpty());
}

QString ShortcutsPage::note() const { return note_->text(); }

void ShortcutsPage::start_editing(QTableWidget* table, int row, int column) {
    if ((column != keys_column && column != other_column) || id_of(table, row).empty()) {
        return;  // an action's name
    }
    finish_editing(false);
    editor_ = new QKeySequenceEdit;
    editor_->setMaximumSequenceLength(1);  // one key combination: no chords
    editor_->installEventFilter(this);
    editor_pressed_ = false;
    editing_table_ = table;
    editing_row_ = row;
    editing_column_ = column;
    connect(editor_, &QKeySequenceEdit::editingFinished, this, [this] { finish_editing(true); });
    table->setCellWidget(row, column, editor_);
    editor_->setFocus(Qt::OtherFocusReason);
}

void ShortcutsPage::finish_editing(bool take) {
    if (editor_ == nullptr) {
        return;
    }
    QKeySequenceEdit* editor = editor_.data();
    editor_ = nullptr;
    QTableWidget* table = std::exchange(editing_table_, nullptr);
    const int row = std::exchange(editing_row_, -1);
    const int column = std::exchange(editing_column_, -1);
    const QKeySequence keys = editor->keySequence();
    // The focus back to the table only if the box still had it: ended by a
    // click elsewhere (another card, the search box), the focus stays there.
    const bool had_focus = editor->hasFocus() || QApplication::focusWidget() == nullptr;
    editor->removeEventFilter(this);
    // Not deleted inside its own signal.
    table->removeCellWidget(row, column);
    editor->hide();
    editor->deleteLater();
    if (had_focus) {
        table->setCurrentCell(row, column);
        table->setFocus(Qt::OtherFocusReason);
    }
    if (take && !keys.isEmpty()) {
        bind(id_of(table, row), column == keys_column ? 0 : 1, QKeySequence(keys[0]));
    }
}

bool ShortcutsPage::eventFilter(QObject* watched, QEvent* event) {
    const auto card_table = std::find_if(cards_.begin(), cards_.end(),
                                         [watched](const Card& card) { return card.table == watched; });
    QTableWidget* table = card_table != cards_.end() ? card_table->table : nullptr;
    if (table != nullptr && event->type() == QEvent::FocusIn) {
        current_in(table);  // reached by Tab: the other cards' current cells cleared
    }
    const auto opens_editor = [](const QKeyEvent& key) {
        return key.modifiers() == Qt::NoModifier &&
               (key.key() == Qt::Key_Return || key.key() == Qt::Key_Enter || key.key() == Qt::Key_F2);
    };
    // Enter or F2 opens the key box on its press; the box then gets the
    // key's release, and QKeySequenceEdit ends on a release whose press it
    // never had, empty: a release before the box's first press is kept from
    // it.
    if (event->type() == QEvent::KeyRelease && watched == editor_ && !editor_pressed_) {
        return true;
    }
    if (event->type() != QEvent::KeyPress) {
        return QWidget::eventFilter(watched, event);
    }
    const auto* key = static_cast<QKeyEvent*>(event);
    const bool plain = key->modifiers() == Qt::NoModifier;
    if (watched == editor_) {
        // A lock key alone is no key to bind (QKeySequenceEdit would take
        // NumLock, as some keyboard tools send around each key).
        if (key->key() == Qt::Key_NumLock || key->key() == Qt::Key_CapsLock || key->key() == Qt::Key_ScrollLock) {
            return true;
        }
        editor_pressed_ = true;
        // In the key box: Esc cancels, Delete or Backspace removes the key.
        if (plain && key->key() == Qt::Key_Escape) {
            finish_editing(false);
            return true;
        }
        if (plain && (key->key() == Qt::Key_Delete || key->key() == Qt::Key_Backspace)) {
            QTableWidget* edited = editing_table_;
            const int row = editing_row_;
            const int column = editing_column_;
            finish_editing(false);
            if (!key->isAutoRepeat()) {
                bind(id_of(edited, row), column == keys_column ? 0 : 1, QKeySequence());
            }
            return true;
        }
        return false;
    }
    if (table != nullptr && plain) {
        const int row = table->currentRow();
        const int column = table->currentColumn();
        if (row < 0 || table->isRowHidden(row)) {
            return QWidget::eventFilter(watched, event);  // a row the search hides: not acted on unseen
        }
        if (opens_editor(*key)) {
            if (!key->isAutoRepeat()) {
                start_editing(table, row, column);
            }
            return true;
        }
        if ((key->key() == Qt::Key_Delete || key->key() == Qt::Key_Backspace) &&
            (column == keys_column || column == other_column) && !id_of(table, row).empty()) {
            // One key a press: held, the other key moved into its place would
            // go too.
            if (!key->isAutoRepeat()) {
                bind(id_of(table, row), column == keys_column ? 0 : 1, QKeySequence());
            }
            return true;
        }
    }
    return QWidget::eventFilter(watched, event);
}

}  // namespace vml::app
