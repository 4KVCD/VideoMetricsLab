// The window's keyboard shortcuts (shortcuts.h): each main action's key,
// window-wide or in the Videos table, that key in its button's tooltip, and
// the list of the keys (F1), which follows the tab open while it is shown.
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
    // The buttons whose clicks the actions make, and whose tooltips name their keys.
    struct Buttons {
        QPushButton& add_files;
        QPushButton& choose_reference;
        QPushButton& import_run;
        QPushButton& calculate;
        QPushButton& pause;
        QPushButton& cancel;
        QPushButton& export_all;  // the tab bar's Export
        QPushButton& remove_selected;
    };
    // What the shortcuts need of their window.
    struct Window {
        QMainWindow& window;  // the window-wide actions' parent, and the list's
        QTabWidget& tabs;
        QWidget& table;  // the Videos table: its own keys (Delete) act there only
        const Settings& settings;  // keyboard_shortcuts, key_bindings_json, mouse_bindings_json
        Buttons buttons;
        // The Settings tab's panel, or nullptr until it is first built: its
        // list button's tooltip names F1.
        std::function<SettingsPanel*()> built_settings_panel;
        // Settings > Shortcuts shown (the list's Change shortcuts...).
        std::function<void()> open_shortcut_settings;
    };

    // Adds the actions, with the keys Settings give (Settings > Shortcuts,
    // else key_bindings.h's defaults), on or off as Settings say.
    explicit WindowShortcuts(Window window);

    // The shortcuts on or off as Settings say (Settings.keyboard_shortcuts):
    // their actions, and the buttons' tooltip lines.
    void use_settings();
    // The list of keys (F1), for the tab open.
    void show_list();
    // The tab `index` opened: the list, while shown, lists its keys.
    void follow_tab(int index);

private:
    // Runs a window-wide action of key_bindings.h by its id.
    void run_action(const std::string& id);
    TabKeys tab_keys(int index) const;

    Window window_;
    std::map<std::string, QAction*> actions_;  // by action id (key_bindings.h)
    QPointer<ShortcutsDialog> list_;            // the list of keys while open (F1), deleted when closed
    bool list_shows_all_ = false;               // its Show all tabs, for the session
};

}  // namespace vml::app
