// Manages main-window keyboard shortcuts (window-wide and Videos-table-scoped
// QActions), appends active shortcut hints to button tooltips, and drives the
// F1 ShortcutsDialog (which tracks the active tab).
#pragma once

#include <QObject>
#include <QPointer>

#include <functional>
#include <map>
#include <string>

#include "shortcuts.h"
#include "vml/settings.h"

class QAction;
class QMainWindow;
class QPushButton;
class QTabWidget;
class QWidget;

namespace vml::app {

class SettingsPanel;

class WindowShortcuts : public QObject {
public:
    // Buttons triggered by shortcuts and annotated with shortcut tooltips.
    struct Buttons {
        QPushButton& add_files;
        QPushButton& choose_reference;
        QPushButton& import_run;
        QPushButton& calculate;
        QPushButton& pause;
        QPushButton& cancel;
        QPushButton& export_all;  // tab-bar Export button
        QPushButton& remove_selected;
    };
    // Dependencies injected by MainWindow.
    struct Window {
        QMainWindow& window;       // parent for window-wide actions and ShortcutsDialog
        QTabWidget& tabs;
        QWidget& table;            // Videos table (scopes table-only actions like Delete)
        const Settings& settings;  // keyboard_shortcuts, key_bindings_json, mouse_bindings_json
        Buttons buttons;
        // Returns SettingsPanel once lazily constructed (for its F1 button tooltip).
        std::function<SettingsPanel*()> built_settings_panel;
        // Navigates to Settings > Shortcuts when requested from ShortcutsDialog.
        std::function<void()> open_shortcut_settings;
    };

    // Registers actions from Settings bindings (or key_bindings.h defaults).
    explicit WindowShortcuts(Window window);

    // Syncs action enablement, key sequences, and button tooltips from Settings.
    void use_settings();
    // Opens or focuses the F1 keyboard-shortcuts dialog for the active tab.
    void show_list();
    // Updates the open ShortcutsDialog when the user switches to tab `index`.
    void follow_tab(int index);

private:
    // Dispatches a window-wide action ID from key_bindings.h.
    void run_action(const std::string& id);
    TabKeys tab_keys(int index) const;

    Window window_;
    std::map<std::string, QAction*> actions_;  // keyed by key_bindings.h action ID
    QPointer<ShortcutsDialog> list_;           // open F1 dialog (delete-on-close)
    bool list_shows_all_ = false;              // remembers "Show all tabs" for this session
};

}  // namespace vml::app
