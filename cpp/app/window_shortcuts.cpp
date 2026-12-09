#include "window_shortcuts.h"

#include <QAbstractButton>
#include <QAction>
#include <QMainWindow>
#include <QPushButton>
#include <QTabBar>
#include <QTabWidget>

#include <utility>
#include <vector>

#include "key_bindings.h"
#include "main_window.h"
#include "settings_panel.h"
#include "tab_widgets.h"

namespace vml::app {

WindowShortcuts::WindowShortcuts(Window window) : window_(std::move(window)) {
    // Window-wide, while the window is the active one (not over a dialog),
    // whatever has the focus: a shortcut presses its button, so it does what
    // a click would, and nothing while the button is grayed. The keys are
    // the user's (Settings > Shortcuts), else the defaults (key_bindings.h).
    use_bindings(parse_key_bindings(window_.settings.key_bindings_json),
                 parse_mouse_bindings(window_.settings.mouse_bindings_json));
    for (const KeyAction& action : key_actions()) {
        if (action.group == KeyGroup::video_compare || action.group == KeyGroup::graphs) {
            continue;  // Video Compare's own (frame_compare_panel.cpp), the graphs' (ChartWidget)
        }
        const std::string id = action.id;
        QAction* added = nullptr;
        if (action.group == KeyGroup::videos) {
            // Delete in the test videos' table removes the selected rows.
            added = new QAction(&window_.table);
            added->setShortcutContext(Qt::WidgetShortcut);
            window_.table.addAction(added);
        } else {
            added = new QAction(&window_.window);
            added->setShortcutContext(Qt::WindowShortcut);
            window_.window.addAction(added);
        }
        connect(added, &QAction::triggered, this, [this, id] { run_action(id); });
        actions_[id] = added;
    }
    // Ctrl+PgDn and Ctrl+PgUp step the shown tab's own tabs (Settings'
    // sections; Metric Graphs', Worst Frames' and Video Compare's metrics)
    // wherever the focus is in it: a tab
    // switched to by a key gives the focus to its page, above those tabs,
    // where a key of theirs alone never reached them. Fixed, so on with the
    // shortcuts off too.
    for (const int step : {1, -1}) {
        auto* action = new QAction(&window_.window);
        action->setShortcut(QKeySequence(Qt::CTRL | (step > 0 ? Qt::Key_PageDown : Qt::Key_PageUp)));
        action->setShortcutContext(Qt::WindowShortcut);
        connect(action, &QAction::triggered, this, [this, step] {
            if (QTabBar* inner = ctrl_page_tabs_in(window_.tabs.currentWidget())) {
                step_tab(inner, step);
            }
        });
        window_.window.addAction(action);
    }
    connect(key_bindings_signal(), &KeyBindingsSignal::changed, this, [this] { use_settings(); });
    use_settings();
}

void WindowShortcuts::run_action(const std::string& id) {
    // Most press a button of the window's, so they do what a click would.
    // Those of the Videos tab go there first; nothing, the tab left as it is,
    // while the button is grayed (during a run).
    const auto on_videos = [this](QPushButton& button) {
        if (button.isEnabled()) {
            window_.tabs.setCurrentIndex(tab_videos);
            button.click();
        }
    };
    if (id == "add_videos") {
        on_videos(window_.buttons.add_files);
    } else if (id == "choose_reference") {
        on_videos(window_.buttons.choose_reference);
    } else if (id == "import_run") {
        on_videos(window_.buttons.import_run);
    } else if (id == "calculate") {
        window_.buttons.calculate.click();
    } else if (id == "pause") {
        window_.buttons.pause.click();
    } else if (id == "cancel") {
        window_.buttons.cancel.click();
    } else if (id == "export_all") {
        window_.buttons.export_all.click();  // its panel opens on the press (PopupPanel::open_on_press)
    } else if (id == "settings") {
        window_.tabs.setCurrentIndex(tab_settings);
    } else if (id == "shortcuts") {
        show_list();
    } else if (id.starts_with("tab_")) {
        window_.tabs.setCurrentIndex(std::stoi(id.substr(4)) - 1);
    } else if (id == "remove_selected") {
        window_.buttons.remove_selected.click();
    }
}

void WindowShortcuts::use_settings() {
    // Each action with its keys now; off (Settings), a disabled action lets
    // its key through to the focused control, as if there were no shortcut.
    const bool on = window_.settings.keyboard_shortcuts;
    for (const auto& [id, action] : actions_) {
        const std::vector<QKeySequence> keys = keys_for(id);
        action->setShortcuts(QList<QKeySequence>(keys.begin(), keys.end()));
        action->setEnabled(on);
    }
    // Each button's first key in its tooltip, while the keys work.
    const auto tip = [on](QAbstractButton* button, const char* id) {
        const std::vector<QKeySequence> keys = keys_for(id);
        show_shortcut_in_tip(button, keys.empty() ? QKeySequence() : keys.front(), on && !keys.empty());
    };
    tip(&window_.buttons.add_files, "add_videos");
    tip(&window_.buttons.choose_reference, "choose_reference");
    tip(&window_.buttons.import_run, "import_run");
    tip(&window_.buttons.calculate, "calculate");
    tip(&window_.buttons.pause, "pause");
    tip(&window_.buttons.cancel, "cancel");
    tip(&window_.buttons.export_all, "export_all");
    tip(&window_.buttons.remove_selected, "remove_selected");
    if (SettingsPanel* panel = window_.built_settings_panel()) {  // built when first shown (settings_panel)
        tip(panel->shortcuts_list_button, "shortcuts");
    }
    if (list_ != nullptr) {  // its Go to a tab keys, as the window's
        list_->set_tab_keys_on(on);
    }
}

TabKeys WindowShortcuts::tab_keys(int index) const {
    // Besides the keys that work anywhere: Videos' table's; the graphs' on
    // the three tabs with graphs, and Worst Frames' lists' on it; Video
    // Compare's keys and mouse. The other tabs have none of their own.
    TabKeys keys;
    keys.tab = window_.tabs.tabText(index).remove(QLatin1Char('&'));
    switch (index) {
    case tab_videos:
        keys.groups = {KeyGroup::videos};
        break;
    case tab_graph:
    case tab_bitrate:
        keys.groups = {KeyGroup::graphs};
        break;
    case tab_worst_frames:
        keys.groups = {KeyGroup::graphs, KeyGroup::worst_frames};
        break;
    case tab_frame_compare:
        keys.groups = {KeyGroup::video_compare};
        keys.mouse = true;
        break;
    default:
        break;
    }
    return keys;
}

void WindowShortcuts::show_list() {
    // Open: raised again. Else made anew, deleted when closed: a dialog with
    // the app's title bar, hidden and then resized or moved, is placed by
    // Qt (6.12) with frame margins 3 px off Windows' own (TitleBar::
    // apply_place), which a kept list met at each opening after the first.
    if (list_ == nullptr || !list_->isVisible()) {
        list_ = new ShortcutsDialog(&window_.window, list_shows_all_);
        list_->setAttribute(Qt::WA_DeleteOnClose);
        connect(list_, &ShortcutsDialog::show_all_toggled, this,
                [this](bool on) { list_shows_all_ = on; });
        connect(list_, &ShortcutsDialog::settings_requested, this,
                [this] { window_.open_shortcut_settings(); });
        // The tab keys pressed in the list: as in the window, Go to a tab's
        // through their actions (nothing while the shortcuts are off), the
        // next-tab key over the tabs that can be opened, as QTabWidget's.
        connect(list_, &ShortcutsDialog::tab_action_requested, this, [this](const std::string& id) {
            if (const auto found = actions_.find(id);
                found != actions_.end() && found->second->isEnabled()) {
                found->second->trigger();
            }
        });
        connect(list_, &ShortcutsDialog::tab_step_requested, this, [this](bool back) {
            const int count = window_.tabs.count();
            for (int step = 1; step < count; ++step) {
                const int index = (window_.tabs.currentIndex() + (back ? count - step : step)) % count;
                if (window_.tabs.isTabEnabled(index) && window_.tabs.isTabVisible(index)) {
                    window_.tabs.setCurrentIndex(index);
                    return;
                }
            }
        });
        list_->set_tab_keys_on(window_.settings.keyboard_shortcuts);
    }
    list_->show_tab(tab_keys(window_.tabs.currentIndex()));  // the keys as they are now
    list_->present();
}

void WindowShortcuts::follow_tab(int index) {
    if (list_ != nullptr && list_->isVisible()) {
        list_->show_tab(tab_keys(index));
    }
}

}  // namespace vml::app
