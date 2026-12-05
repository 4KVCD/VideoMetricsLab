// The window's main actions that have keys, and the list of the keys
// (Keyboard shortcuts, F1). The keys themselves are key_bindings.h's: its
// one table makes the window's actions (MainWindow::add_shortcuts) and the
// list's rows, so the list cannot say a key the window does not have.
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

// Adds `button`'s shortcut to its tooltip ("Shortcut: F5"), after the
// tooltip it had when first called (none: the shortcut alone), or, `shown`
// false, takes it away again (the shortcuts turned off in Settings). Called
// after the tooltip is set.
void show_shortcut_in_tip(QAbstractButton* button, const QKeySequence& keys, bool shown = true);
// Sets `button`'s tooltip anew as the one show_shortcut_in_tip adds to.
void set_tip_before_shortcut(QAbstractButton* button, const QString& tip);

// What F1's list shows for a tab: the tab's name, and its own groups of keys
// (none: the window's alone) and Video Compare's mouse, besides the groups
// that work anywhere (the window's, Go to a tab).
struct TabKeys {
    QString tab;
    std::vector<KeyGroup> groups;
    bool mouse = false;
};

// The list: the keys as they are now (key_bindings.h) where the tab open
// works, by where they work, each beside what it does, in the app's own
// dialog; Show all tabs, every group. Not modal: it follows the tab
// (show_tab) and the keys (key_bindings_signal) while open, and the tab keys
// switch the window's tab from it (add_tab_keys). Esc or Close closes it.
// Made anew for each opening and deleted when closed (MainWindow): a dialog
// with the app's title bar, hidden and resized or moved again, is placed by
// Qt (6.12) with frame margins reckoned from its styles, 3 px off Windows'
// own (TitleBar::apply_place): it then shifted 3 px at each change and
// showed a light line inside its frame.
class ShortcutsDialog : public AppDialog {
    Q_OBJECT

public:
    // `show_all`: Show all tabs ticked (the window keeps it for the session).
    explicit ShortcutsDialog(QWidget* parent = nullptr, bool show_all = false);
    // The list for `keys`' tab, refreshed.
    void show_tab(TabKeys keys);
    // Shown, in front, the first focus on the list and Enter's button Close
    // (F1).
    void present();
    // The rows again, from the keys in use now, fitted to the screen.
    void refresh();
    // Fitted to `room` rather than the screen's (fit_to_screen): two sides
    // where they are no wider, else one.
    void fit_to(QSize room);
    // The heading above the list ("Keys on Video Compare").
    QString heading() const;
    // Whether the Go to a tab keys work here, as the window's do (off with
    // Settings' Enable keyboard shortcuts).
    void set_tab_keys_on(bool on);

signals:
    // Change keys in Settings > Shortcuts clicked (the dialog closed).
    void settings_requested();
    // A Go to a tab key (its action's id, tab_1 ...), as bound now, pressed
    // in the list: the window's shortcuts work only while it is the active
    // window, and the list follows the tab, so it has the keys too.
    void tab_action_requested(const std::string& id);
    // The next-tab key (Ctrl+Tab) pressed in the list; `back`: with Shift.
    void tab_step_requested(bool back);
    // Show all tabs ticked or not.
    void show_all_toggled(bool on);

private:
    void fill();
    void fit_to_screen();
    void add_tab_keys();
    void use_tab_keys();
    void add_heading(const QString& text);
    void add_row(const QString& keys, const QString& action);

    // Two sides, so the list stays lower than a screen: the window's, the
    // tabs', Videos' and Worst Frames' keys on the left, the graphs',
    // Video Compare's and its mouse's on the right. Each side a key column
    // and an action column (side_ * 3). One side alone where two would be
    // wider than the screen (one_side_).
    QGridLayout* grid_ = nullptr;
    QScrollArea* scroll_ = nullptr;  // holds the list
    QLabel* heading_ = nullptr;
    QCheckBox* show_all_ = nullptr;
    QPushButton* close_ = nullptr;
    // The tab keys (add_tab_keys), Go to a tab's by action id.
    std::vector<std::pair<std::string, QAction*>> tab_actions_;
    TabKeys tab_;
    int side_ = 0;
    int rows_[2] = {0, 0};
    bool one_side_ = false;
};

}  // namespace vml::app
