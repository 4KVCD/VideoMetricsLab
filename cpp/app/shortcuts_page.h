// Settings > Shortcuts: every action's keys, changeable, and what the mouse
// does on Video Compare's video (key_bindings.h). In the manner of
// MPC-HC's Keys and Mouse pages: one row per action, a key changed in place,
// a search, a reset per row and for all; a key another action has where
// both work, or one the window keeps for itself, is refused and said why.
// Each group of keys is a card of its own, saying where they work, with the
// keys the window keeps (fixed_keys) under its table, in italics.
#pragma once

#include <QPointer>
#include <QWidget>

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "key_bindings.h"

class QComboBox;
class QGroupBox;
class QKeySequenceEdit;
class QLabel;
class QLineEdit;
class QScrollArea;
class QTableWidget;

namespace vml {
struct Settings;
}

namespace vml::app {

class ShortcutsPage : public QWidget {
    Q_OBJECT

public:
    // `top`: the controls shown above the cards (the shortcuts' on/off box,
    // the list's button). `changed` saves the settings.
    ShortcutsPage(Settings& settings, std::vector<QWidget*> top, std::function<void()> changed,
                  QWidget* parent = nullptr);

    // Gives `id`'s key `slot` (0 or 1) the keys `keys` (none: removes it).
    // Refused, with the reason shown, for a key the window keeps or another
    // action has where both work. Whether it was taken (tests too).
    bool bind(const std::string& id, int slot, const QKeySequence& keys);
    // Every key and gesture back to its default.
    void reset_all();
    // The note under the cards (tests).
    QString note() const;
    // The line under the mouse's table, while shown (tests): that choosing
    // Play/Pause for the click emptied the double-click, or the other way.
    QString mouse_note() const;
    // The table that lists `id` (tests); null if none does.
    QTableWidget* table_of(const std::string& id) const;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    // A new font or look (the system's text size, High Contrast): every
    // table measured again.
    void changeEvent(QEvent* event) override;

private:
    // One group's keys: a card with its table.
    struct Card {
        KeyGroup group;
        QGroupBox* box = nullptr;
        QLabel* where = nullptr;  // group_where's, or null
        QTableWidget* table = nullptr;
        // The keys the window keeps for this group (fixed_keys), under the
        // table: its keys and what they do, in italics.
        std::vector<std::pair<QLabel*, QLabel*>> fixed;
    };

    QGroupBox* make_card(KeyGroup group);
    void fill_tables();
    void fill_table(Card& card);
    void show_row(QTableWidget* table, int row);
    // The rows' reset buttons in Tab's order right after their table, in the
    // rows' order: made as each key is changed, they came last in the window.
    void order_resets();
    void fit_height(QTableWidget* table);
    void refit();
    // The cards scrolled so that `table`'s cell shows: a card is as tall as
    // its rows, so its own view never scrolls.
    void show_cell(QTableWidget* table, int row, int column);
    // `table` the only one with a current cell: one cell the keys act on.
    void current_in(const QTableWidget* table);
    void filter(const QString& text);
    void start_editing(QTableWidget* table, int row, int column);
    void finish_editing(bool take);
    void reset_row(const std::string& id);
    void save();
    void say(const QString& text);
    // A gesture's action as chosen here (its default unless changed), and
    // setting it, kept only where it differs from the default.
    std::string gesture_action(const std::string& id) const;
    void set_gesture(const std::string& id, const std::string& action);
    static std::string id_of(const QTableWidget* table, int row);

    Settings& settings_;
    std::function<void()> changed_;
    KeyBindings keys_;
    MouseBindings mouse_;
    QLineEdit* search_ = nullptr;
    std::vector<Card> cards_;
    QScrollArea* scroll_ = nullptr;
    QGroupBox* mouse_box_ = nullptr;
    QTableWidget* mouse_table_ = nullptr;
    QLabel* note_ = nullptr;
    QLabel* mouse_note_ = nullptr;  // under the mouse's table (mouse_note)
    QPointer<QKeySequenceEdit> editor_;
    QTableWidget* editing_table_ = nullptr;
    int editing_row_ = -1;
    int editing_column_ = -1;
    bool editor_pressed_ = false;  // a key pressed in the box since it opened
    std::map<std::string, QComboBox*> gestures_;
};

}  // namespace vml::app
