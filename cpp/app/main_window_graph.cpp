// MainWindow tab-switch handler (keeps result tabs, shortcuts, and save buttons in sync).
#include "main_window.h"

#include "quick_save.h"
#include "result_tabs.h"

#include <utility>

#include "saved_results_panel.h"
#include "settings_panel.h"
#include "update_offer.h"
#include "window_shortcuts.h"

namespace vml::app {

void MainWindow::on_tab_changed(int index) {
    // Force an immediate repaint when leaving Video Compare: its native video
    // child window leaves the area beneath it stale in Qt's backing store, so
    // the previous tab would briefly flash through before the next paint (KI-24).
    const int left = std::exchange(shown_tab_, index);
    place_status_line();
    if (left == tab_frame_compare && index != tab_frame_compare) {
        if (QWidget* page = tabs_->currentWidget()) {
            page->repaint();
        }
    }
    if (index == tab_frame_compare) {
        update_offer_->close_notice();  // Native video surface would overlap the notice.
    }
    // Refresh the newly opened tab.
    if (index == tab_saved_results) {
        saved_results_panel_->refresh();
    } else if (index == tab_settings) {
        settings_panel().refresh_status();  // Lazily builds SettingsPanel on first visit.
    } else {
        result_tabs_->opened(index);  // Metric Graphs, Worst Frames, or Video Compare.
    }
    // Sync the non-modal F1 shortcut list to the active tab.
    shortcuts_->follow_tab(index);
    // Refresh SaveButtons in case exportable state changed while on another tab.
    if (QWidget* page = tabs_->widget(index)) {
        for (SaveButton* save : page->findChildren<SaveButton*>()) {
            save->refresh();
        }
    }
    result_tabs_->prepare_video_compare(index);  // Pre-warm native playback from adjacent tabs.
}

}  // namespace vml::app
