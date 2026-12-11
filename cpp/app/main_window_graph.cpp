// The window's tab change: the tab opened brought up to date (the result tabs by ResultTabs).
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
    // Video Compare left: the tab opened is drawn now, before anything else.
    // Its video is a native window over the window's own picture, which is
    // not drawn under it: there, the picture still held the tab open before
    // Video Compare. The tab switch has hidden that window already, and
    // until the new tab was drawn at the next pass of the event loop, the
    // old tab showed through for a frame or two (KI-24).
    const int left = std::exchange(shown_tab_, index);
    if (left == tab_frame_compare && index != tab_frame_compare) {
        if (QWidget* page = tabs_->currentWidget()) {
            page->repaint();
        }
    }
    if (index == tab_frame_compare) {
        update_offer_->close_notice();  // the video's native window would cover it, its buttons too
    }
    // The tab just opened, brought up to date.
    if (index == tab_saved_results) {
        saved_results_panel_->refresh();
    } else if (index == tab_settings) {
        settings_panel().refresh_status();  // built the first time it is opened
    } else {
        result_tabs_->opened(index);  // Metric Graphs, Worst Frames or Video Compare
    }
    // The list of keys, open (not modal), lists the new tab's.
    shortcuts_->follow_tab(index);
    // Its save buttons greyed or not for what it shows now: what they save
    // may have changed while another tab was open.
    if (QWidget* page = tabs_->widget(index)) {
        for (SaveButton* save : page->findChildren<SaveButton*>()) {
            save->refresh();
        }
    }
    result_tabs_->prepare_video_compare(index);  // from the tabs beside it
}

}  // namespace vml::app
