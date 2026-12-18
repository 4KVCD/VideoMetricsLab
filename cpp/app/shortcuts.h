// Tooltip shortcut helpers and the modeless Keyboard Shortcuts cheat sheet (F1).
// All displayed bindings come directly from key_bindings.h so the list always matches
// WindowShortcuts.
#pragma once

#include <QKeySequence>
#include <QString>

#include <string>
#include <utility>
#include <vector>

#include "app_dialog.h"
#include "key_bindings.h"

class QAbstractButton;
class QAction;
class QCheckBox;
class QGridLayout;
class QLabel;
class QPushButton;
class QScrollArea;

namespace vml::app {

// Appends "Shortcut: <keys>" to `button`'s original tooltip (or strips it when `shown` is false).
// Call after setting the button's base tooltip.
void show_shortcut_in_tip(QAbstractButton* button, const QKeySequence& keys, bool shown = true);
// Replaces `button`'s base tooltip stored for show_shortcut_in_tip().
void set_tip_before_shortcut(QAbstractButton* button, const QString& tip);

// Describes which shortcut groups ShortcutsDialog should display for the active tab.
struct TabKeys {
    QString tab;
    std::vector<KeyGroup> groups;
    bool mouse = false;
};

// Modeless keyboard-shortcuts reference dialog (F1): displays active bindings from
// key_bindings.h for the current tab (or all tabs when "Show all tabs" is checked),
// tracks tab switches and live rebindings, and forwards tab-switch shortcuts to MainWindow.
// Recreated fresh per open because reusing a hidden custom-title-bar AppDialog on Qt 6.12
// drifts by 3 px due to frame-margin recalculation (TitleBar::apply_place).
class ShortcutsDialog : public AppDialog {
    Q_OBJECT

public:
    // `show_all` initializes the "Show all tabs" checkbox (preserved per session by MainWindow).
    explicit ShortcutsDialog(QWidget* parent = nullptr, bool show_all = false);
    // Updates the displayed tab context and refreshes the list.
    void show_tab(TabKeys keys);
    // Shows/raises the dialog, focusing the scroll area and setting Close as default.
    void present();
    // Rebuilds rows from current key bindings and resizes to fit the screen.
    void refresh();
    // Lays out in two columns if they fit within `room`, falling back to one column otherwise.
    void fit_to(QSize room);
    // Returns the current heading text (e.g. "Keys on Video Compare").
    QString heading() const;
    // Enables or disables tab-switching shortcuts inside this dialog (tracks Settings::keyboard_shortcuts).
    void set_tab_keys_on(bool on);

signals:
    // Emitted when "Change keys in Settings > Shortcuts" is clicked (after closing this dialog).
    void settings_requested();
    // Emitted when a Go-to-tab shortcut (e.g. Ctrl+1) is pressed while this dialog has focus.
    void tab_action_requested(const std::string& id);
    // Emitted when Ctrl+Tab (`back == false`) or Ctrl+Shift+Tab (`back == true`) is pressed.
    void tab_step_requested(bool back);
    // Emitted when "Show all tabs" is toggled.
    void show_all_toggled(bool on);

private:
    void fill();
    void fit_to_screen();
    void add_tab_keys();
    void use_tab_keys();
    void add_heading(const QString& text);
    void add_row(const QString& keys, const QString& action);

    // Two-column layout (window/tabs/Videos/Worst Frames on left; graphs/Video Compare/mouse on right)
    // to keep the dialog shorter than the screen; collapses to one column when `one_side_` is true.
    QGridLayout* grid_ = nullptr;
    QScrollArea* scroll_ = nullptr;
    QLabel* heading_ = nullptr;
    QCheckBox* show_all_ = nullptr;
    QPushButton* close_ = nullptr;
    // Tab-switching QActions keyed by action ID (tab_1, ...).
    std::vector<std::pair<std::string, QAction*>> tab_actions_;
    TabKeys tab_;
    int side_ = 0;
    int rows_[2] = {0, 0};
    bool one_side_ = false;
};

}  // namespace vml::app
