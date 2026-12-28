// Settings > Shortcuts page: rebindable keyboard shortcuts grouped into cards (with
// non-rebindable fixed keys listed in italics below each table), live search, per-row
// and global reset, conflict detection, and Video Compare mouse-gesture bindings.
#pragma once

#include <QPointer>
#include <QWidget>

#include <functional>
#include <map>
#include <string>
#include <utility>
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
    // `top` widgets are placed above the cards (enable checkbox, list button); `changed` persists settings.
    ShortcutsPage(Settings& settings, std::vector<QWidget*> top, std::function<void()> changed,
                  QWidget* parent = nullptr);

    // Assigns `keys` to `slot` (0 or 1) of action `id` (empty removes the binding).
    // Returns false and displays an inline notice if `keys` is reserved or conflicts.
    bool bind(const std::string& id, int slot, const QKeySequence& keys);
    // Resets all keyboard and mouse bindings to their defaults.
    void reset_all();
    // Test accessors for inline notices and group tables.
    QString note() const;
    QString mouse_note() const;
    QTableWidget* table_of(const std::string& id) const;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;
    // Re-measures table row heights and widths on font or style changes.
    void changeEvent(QEvent* event) override;

private:
    // One shortcut group's card, table, and fixed-key rows.
    struct Card {
        KeyGroup group;
        QGroupBox* box = nullptr;
        QLabel* where = nullptr;  // Optional scope subtitle from group_where()
        QTableWidget* table = nullptr;
        // Non-rebindable fixed keys displayed in italics below `table`.
        std::vector<std::pair<QLabel*, QLabel*>> fixed;
    };

    QGroupBox* make_card(KeyGroup group);
    void fill_tables();
    void fill_table(Card& card);
    void show_row(QTableWidget* table, int row);
    // Chains dynamically created per-row reset buttons in tab order right after their table.
    void order_resets(QTableWidget* table);
    void fit_height(QTableWidget* table);
    void refit();
    // Scrolls the outer QScrollArea so `table`'s active cell is visible.
    void show_cell(QTableWidget* table, int row, int column);
    // Clears selection/current cell in all other tables so only one cell is active at a time.
    void current_in(const QTableWidget* table);
    void filter(const QString& text);
    void start_editing(QTableWidget* table, int row, int column);
    void finish_editing(bool take);
    std::pair<QTableWidget*, int> row_of(const std::string& id) const;
    void update_row(QTableWidget* table, int row);
    void restore_focus(QTableWidget* table, int row, bool ringed);
    void refresh_mouse();
    void filter_mouse(const QString& wanted);
    void save();
    void say(const QString& text);
    // Reads or updates a mouse gesture override (erased when reset to default).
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
    QLabel* mouse_note_ = nullptr;  // Conflict notice below mouse_table_
    QPointer<QKeySequenceEdit> editor_;
    QTableWidget* editing_table_ = nullptr;
    int editing_row_ = -1;
    int editing_column_ = -1;
    bool editor_pressed_ = false;  // Guards against stray KeyRelease from the Enter/F2 that opened the editor
    std::map<std::string, QComboBox*> gestures_;
};

}  // namespace vml::app
