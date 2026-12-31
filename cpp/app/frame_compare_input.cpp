// Video Compare input handling: tab visibility/resource release, keyboard
// shortcuts, source-hold watching, and mouse pan/zoom/click gestures.
#include "frame_compare_panel.h"
#include "frame_compare_parts.h"
#include "widgets.h"

#include <QAbstractButton>
#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QEvent>
#include <QKeyEvent>
#include <QLineEdit>
#include <QMouseEvent>
#include <QPushButton>
#include <QSpinBox>
#include <QStackedWidget>
#include <QTabBar>
#include <QTimer>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <functional>
#include <optional>
#include <string_view>
#include <utility>

#include "i18n.h"
#include "key_bindings.h"
#include "keyboard.h"
#include "shortcuts.h"
#include "video_compare_view.h"
#include "window_helpers.h"

// Use app::tr() explicitly because inside a Q_OBJECT class, bare tr() resolves to Qt's QObject::tr().
namespace vml::app {

using frame_compare_parts::log_off_screen;
using frame_compare_parts::release_after_ms;
using frame_compare_parts::takes_typing;

namespace {

// Matches a key event against an action's base key (ignoring modifiers, since
// key-release events may carry different modifiers than the press).
bool same_key(const QKeyEvent& key, std::string_view id) {
    for (const QKeySequence& keys : keys_for(id)) {
        if (keys[0].key() == key.key()) {
            return true;
        }
    }
    return false;
}

// Forwards application-wide key press/release events to a callback that returns
// true when the event is consumed.
class KeyWatch : public QObject {
public:
    KeyWatch(std::function<bool(QObject*, QKeyEvent&)> on_key, QObject* parent)
        : QObject(parent), on_key_(std::move(on_key)) {}

    bool eventFilter(QObject* watched, QEvent* event) override {
        const QEvent::Type type = event->type();
        return (type == QEvent::KeyPress || type == QEvent::KeyRelease) &&
               on_key_(watched, *static_cast<QKeyEvent*>(event));
    }

private:
    std::function<bool(QObject*, QKeyEvent&)> on_key_;
};

// Returns true when a key pressed in a seek box begins editing its text.
// Excludes value-stepping keys (Up/Down/PageUp/PageDown, which seek
// immediately) and standalone modifier/lock keys (e.g. Windows SendKeys
// toggling Num Lock around typed input).
bool edits_box(const QKeyEvent& key) {
    const int pressed = key.key();
    const bool steps = pressed == Qt::Key_Up || pressed == Qt::Key_Down || pressed == Qt::Key_PageUp ||
                       pressed == Qt::Key_PageDown;
    const bool alone = (pressed >= Qt::Key_Shift && pressed <= Qt::Key_ScrollLock) || pressed == Qt::Key_AltGr;
    return !steps && !alone;
}

}  // namespace

void FrameComparePanel::showEvent(QShowEvent* event) {
    // Install window-level event filters, refresh display HDR state, and load the current pair.
    QWidget::showEvent(event);
    on_screen_ = true;
    release_timer_->stop();
    if (off_screen_since_.isValid()) {
        log_off_screen(videos_released_ ? "shown again; its videos load again" : "shown again; its videos were kept",
                       off_screen_since_.elapsed());
        off_screen_since_.invalidate();
    }
    if (!window_filters_installed_) {
        QWidget* top = window();
        top->installEventFilter(this);
        for (QWidget* child : top->findChildren<QWidget*>()) {
            child->installEventFilter(this);
        }
        window_filters_installed_ = true;
    }
    display_retried_ = false;
    refresh_display_hdr();
    apply_last_frame();  // Re-check file availability now that the tab is visible.
    update_worst_row();  // Re-clamp worst-frame stops to the updated range.
    if (!entries_.empty()) {
        reload_current_pair();
    }
    // Defer focus until after the tab switch completes; keep existing focus on spontaneous restores (e.g. taskbar).
    if (!event->spontaneous()) {
        QTimer::singleShot(0, this, [this] { focus_controls(); });
    }
}

void FrameComparePanel::focus_controls() {
    // Move focus to Play (or "- Frame" in still mode) when entering the tab,
    // without stealing focus that sits outside this tab (e.g. on the tab bar).
    QWidget* focus = window()->focusWidget();
    if (!isVisible() || (focus != nullptr && !isAncestorOf(focus))) {
        return;
    }
    for (QWidget* control : {static_cast<QWidget*>(play_button), static_cast<QWidget*>(previous_frame_button)}) {
        if (control->isEnabled()) {
            control->setFocus(Qt::OtherFocusReason);
            return;
        }
    }
}

void FrameComparePanel::give_back_focus_after_choice() {
    // Defer until after the combo popup closes and returns focus to the combo box.
    if (!keyboard::focus_visible()) {
        QTimer::singleShot(0, this, [this] { focus_controls(); });
    }
}

void FrameComparePanel::hideEvent(QHideEvent* event) {
    // Stop background workers, pause playback, and schedule resource release if hidden for long.
    seek_timer_->stop();
    display_timer_->stop();
    missing_timer_->stop();
    // Cancel any pending single-click gesture so it does not fire after leaving the tab.
    click_timer_.stop();
    click_from_.reset();
    source_shown_by_click_ = false;
    display_retried_ = false;
    ++generation_;
    cancel_frame_extracts();
    black_bars_.cancel_detections();
    // Mark off-screen before pausing so a Loop-enabled pause at the final frame
    // does not trigger restart_loop_at_end() on a hidden tab.
    on_screen_ = false;
    if (video_view != nullptr) {
        video_view->set_playing(false);
    }
    videos_released_ = false;
    if (is_video_mode() && video_view != nullptr) {
        off_screen_since_.start();
        const std::string release_note =
            "; its videos are let go of after " + std::to_string(release_after_ms / 1000) + " s off screen";
        log_off_screen((event->spontaneous() ? "hidden with the window" : "left") + release_note);
    } else {
        off_screen_since_.invalidate();
    }
    release_stage_ = ReleaseStage::everything;
    release_timer_->start(release_after_ms);
    showing_source_ = false;
    if (source_hold_watch_ != nullptr) {
        QApplication::instance()->removeEventFilter(source_hold_watch_);
    }
    update_labels();
    QWidget::hideEvent(event);
}

bool FrameComparePanel::eventFilter(QObject* watched, QEvent* event) {
    // Intercepts window-wide compare shortcuts, video mouse gestures, combo popup
    // dismissals, and window display moves.
    const QEvent::Type type = event->type();
    if (type == QEvent::ChildAdded && watched == video_view) {
        // Attach the filter to native playback surfaces created dynamically after startup.
        if (QObject* child = static_cast<QChildEvent*>(event)->child(); child->isWidgetType()) {
            child->installEventFilter(this);
        }
    }
    if (!isVisible()) {
        return QWidget::eventFilter(watched, event);
    }
    // Track active text editing in Frame and Timestamp boxes (from first edit key
    // or text click until Enter or focus loss) so playback sync does not overwrite
    // what the user is typing.
    if (watched == frame_spin || watched == frame_spin_edit_ || watched == timestamp_edit) {
        bool& typing = watched == timestamp_edit ? time_typing_ : frame_typing_;
        if ((type == QEvent::KeyPress && edits_box(*static_cast<QKeyEvent*>(event))) ||
            (type == QEvent::MouseButtonPress && watched != frame_spin)) {
            typing = true;
        } else if (type == QEvent::FocusOut) {
            typing = false;
        }
    }
    if (type == QEvent::Hide) {
        // Combo popup closed (with or without a selection, e.g. Esc or outside click).
        if (const auto* list = qobject_cast<QWidget*>(watched);
            list != nullptr && list->isWindow() && qobject_cast<QComboBox*>(list->parentWidget()) != nullptr) {
            give_back_focus_after_choice();
        }
    }
    if (watched == window() && (type == QEvent::Move || type == QEvent::ScreenChangeInternal)) {
        // Re-check display HDR state once the window finishes moving.
        display_timer_->start();
    }
    if (on_video_mouse(watched, event)) {
        return true;
    }
    // Only intercept key events belonging to the main window (not child popups,
    // menus, or dialogs). Key releases for show_source over a popup are handled
    // by watch_source_hold().
    const auto* watched_widget = qobject_cast<QWidget*>(watched);
    const bool in_window = watched_widget == nullptr || watched_widget->window() == window();
    const bool key_event = (type == QEvent::KeyPress || type == QEvent::KeyRelease) && in_window;
    const auto* key = key_event ? static_cast<QKeyEvent*>(event) : nullptr;
    if (key != nullptr) {
        if (std::optional<bool> taken = on_compare_key(*key)) {
            return *taken ? true : QWidget::eventFilter(watched, event);
        }
    }
    // Clear hold-to-show-source if the panel or window hides/deactivates (ignore child hides).
    if ((type == QEvent::WindowDeactivate || (type == QEvent::Hide && (watched == this || watched == window()))) &&
        showing_source_) {
        set_showing_source(false);
    }
    return QWidget::eventFilter(watched, event);
}

void FrameComparePanel::set_showing_source(bool showing) {
    showing_source_ = showing;
    update_labels();
    show_or_request();
}

void FrameComparePanel::watch_source_hold() {
    // Temporarily filter application-wide key events while show_source is held so
    // key repeats/releases directed at a popup (combo list, menu, Advanced info)
    // still end the hold cleanly instead of typing into the popup.
    if (source_hold_watch_ == nullptr) {
        source_hold_watch_ = new KeyWatch(
            [this](QObject* watched, QKeyEvent& key) {
                if (!showing_source_) {
                    QApplication::instance()->removeEventFilter(source_hold_watch_);
                    return false;
                }
                const auto* widget = qobject_cast<QWidget*>(watched);
                if (widget == nullptr || widget->window() == window() || !same_key(key, "show_source")) {
                    return false;  // Main-window keys are handled by eventFilter().
                }
                if (key.type() == QEvent::KeyRelease && !key.isAutoRepeat()) {
                    set_showing_source(false);
                }
                return true;
            },
            this);
    }
    QApplication::instance()->installEventFilter(source_hold_watch_);
}

std::optional<bool> FrameComparePanel::on_compare_key(const QKeyEvent& key) {
    // Dispatches configured Video Compare shortcuts (key_bindings.h).
    // Returns true if consumed, false if deferred to the focused widget, or
    // nullopt if the key does not match any compare action.
    const QEvent::Type type = key.type();
    // Editable boxes keep their keys (including show_source), except a release
    // still ends an active show_source hold regardless of current focus.
    QWidget* focus = QApplication::focusWidget();
    const bool typing = takes_typing(focus);
    if ((type == QEvent::KeyPress && matches(key, "show_source") && !typing) ||
        (type == QEvent::KeyRelease && same_key(key, "show_source") && (showing_source_ || !typing))) {
        if (!key.isAutoRepeat()) {
            if (type == QEvent::KeyPress) watch_source_hold();
            set_showing_source(type == QEvent::KeyPress);
        }
        return true;
    }
    if (type != QEvent::KeyPress) {
        return std::nullopt;
    }
    // Let QTabBar and TabPills handle their own navigation keys when focused.
    const bool tab_bar_key = (qobject_cast<QTabBar*>(focus) != nullptr || qobject_cast<TabPills*>(focus) != nullptr) &&
                             (key.modifiers() & ~Qt::KeypadModifier) == Qt::NoModifier &&
                             (key.key() == Qt::Key_Left || key.key() == Qt::Key_Right || key.key() == Qt::Key_Home ||
                              key.key() == Qt::Key_End);
    if (matches(key, "play_pause")) {
        // When a button/checkbox was reached via keyboard (focus ring visible),
        // let Space activate it; mouse-focused buttons leave Space to play/pause.
        const bool focus_takes_space = key.key() == Qt::Key_Space && keyboard::focus_visible() &&
                                       qobject_cast<QAbstractButton*>(focus) != nullptr;
        if (typing || focus_takes_space) {
            return false;
        }
        if (!key.isAutoRepeat()) {
            run_compare_action("play_pause");
        }
        return true;
    }
    for (const KeyAction& action : key_actions()) {
        const std::string_view id = action.id;
        // Skip actions from other groups and the two handled above.
        if (action.group != KeyGroup::video_compare || id == "show_source" || id == "play_pause" ||
            !matches(key, action)) {
            continue;
        }
        // Only handle worst-frame shortcuts when the worst-frame row is visible.
        const bool worst = id.ends_with("_worst") || id == "worst_or_segments";
        if (worst && worst_row_->isHidden()) {
            return std::nullopt;
        }
        // Allow previous/next worst-frame keys (PageUp/PageDown by default) even
        // when a closed QComboBox has focus, so jumping from Worst Frames does
        // not accidentally cycle the video combo instead of stepping worst frames.
        const bool steps = id.ends_with("_worst");
        const bool combo = qobject_cast<QComboBox*>(focus) != nullptr;
        const bool kept_by_focus = steps ? typing && !combo : typing;
        if (kept_by_focus || tab_bar_key || qobject_cast<QSlider*>(focus) != nullptr) {
            return false;
        }
        // Allow auto-repeat for single-frame steps, but not for video or worst-frame switches.
        if (!key.isAutoRepeat() || id.ends_with("_frame")) {
            run_compare_action(id);
        }
        return true;
    }
    return std::nullopt;
}

void FrameComparePanel::run_compare_action(std::string_view id) {
    // Executes a Video Compare keyboard or mouse action (key_bindings.h).
    if (id == "play_pause") {
        on_play_clicked();
    } else if (id == "show_source") {
        set_showing_source(!showing_source_);  // Toggle mode for non-held gestures.
    } else if (id == "previous_video" || id == "next_video") {
        cycle_distorted(id == "previous_video" ? -1 : 1);
    } else if (id == "previous_frame" || id == "next_frame") {
        set_frame(frame_ + (id == "previous_frame" ? -1 : 1));
    } else if (id == "previous_worst" || id == "next_worst") {
        if (!worst_row_->isHidden()) {  // Only active when a scored pair is shown.
            step_worst(id == "previous_worst" ? -1 : 1);
        }
    } else if (id == "worst_or_segments") {
        if (!worst_row_->isHidden()) {
            set_segments_stepped(!segments_stepped());
        }
    } else if (id == "zoom_fit") {
        apply_zoom(std::nullopt);
    } else if (id == "zoom_100") {
        apply_zoom(1.0);
    } else if (id == "zoom_toggle") {
        apply_zoom(zoom_.factor ? std::nullopt : std::optional(1.0));
    } else if (id == "zoom_in") {
        // Step up from the current zoom (treating fit-to-window as 100%).
        const double now = zoom_.factor.value_or(1.0);
        const auto next = std::find_if(zoom_steps.begin(), zoom_steps.end(), [now](double step) { return step > now; });
        apply_zoom(next != zoom_steps.end() ? *next : zoom_steps.back());
    } else if (id == "zoom_out") {
        const double now = zoom_.factor.value_or(1.0);
        const auto next =
            std::find_if(zoom_steps.rbegin(), zoom_steps.rend(), [now](double step) { return step < now; });
        apply_zoom(next != zoom_steps.rend() ? *next : zoom_steps.front());
    }
}

void FrameComparePanel::on_video_click() {
    // Delay single-click actions until the double-click interval elapses so a
    // double-click does not also trigger single-click. Exceptions that run
    // immediately: no double-click action is bound, play_pause (never combined
    // with double-click per mouse_bindings_without_clash), and show_source
    // (which a double-click cleanly undoes before running its own action).
    const std::string action = action_for_gesture("click");
    if (action.empty()) {
        return;
    }
    if (action_for_gesture("double_click").empty() || action == "play_pause") {
        run_compare_action(action);
    } else if (action == "show_source") {
        run_compare_action(action);
        source_shown_by_click_ = true;
    } else {
        click_timer_.start(QApplication::doubleClickInterval());
    }
}

bool FrameComparePanel::on_video_mouse(QObject* watched, QEvent* event) {
    // Handles configured mouse gestures on the still viewer and playback surfaces.
    // A click requires press+release within startDragDistance so panning a zoomed
    // frame does not trigger click actions. Returns true if the event is consumed.
    // Check event type first since this filter sees every event on all watched widgets.
    const QEvent::Type type = event->type();
    if (type != QEvent::MouseButtonPress && type != QEvent::MouseButtonRelease &&
        type != QEvent::MouseButtonDblClick && type != QEvent::Wheel) {
        return false;
    }
    // Still viewer, FFmpeg playback surface, or native playback host widget.
    if (!watched->inherits("vml::app::FrameView") && !watched->inherits("vml::app::StreamSurface") &&
        !watched->inherits("vml::app::PairedFrameWidget")) {
        return false;
    }
    const auto run = [this](const char* gesture) {
        const std::string action = action_for_gesture(gesture);
        if (!action.empty()) {
            run_compare_action(action);
        }
        return !action.empty();
    };
    switch (type) {
    case QEvent::MouseButtonPress: {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() == Qt::LeftButton) {
            click_from_ = mouse->globalPosition().toPoint();
            return false;  // Let FrameDrag handle panning too.
        }
        if (mouse->button() == Qt::MiddleButton) {
            if (action_for_gesture("middle") == "show_source") {  // Hold while middle button is down.
                set_showing_source(true);
                return true;
            }
            return run("middle");
        }
        if (mouse->button() == Qt::BackButton || mouse->button() == Qt::ForwardButton) {
            return run(mouse->button() == Qt::BackButton ? "back" : "forward");
        }
        return false;
    }
    case QEvent::MouseButtonRelease: {
        const auto* mouse = static_cast<QMouseEvent*>(event);
        if (mouse->button() == Qt::MiddleButton && action_for_gesture("middle") == "show_source") {
            set_showing_source(false);
            return true;
        }
        if (mouse->button() == Qt::LeftButton) {
            source_shown_by_click_ = false;  // Clear on drag release too.
            if (click_from_ && (mouse->globalPosition().toPoint() - *click_from_).manhattanLength() <=
                                   QApplication::startDragDistance()) {
                on_video_click();
            }
        }
        click_from_.reset();
        return false;
    }
    case QEvent::MouseButtonDblClick:
        if (const auto* mouse = static_cast<QMouseEvent*>(event); mouse->button() == Qt::LeftButton) {
            if (action_for_gesture("double_click").empty()) {
                // No double-click action: treat as the press of a second single click
                // (Qt omits MouseButtonPress for the second click of a double-click).
                click_from_ = mouse->globalPosition().toPoint();
                return false;
            }
            click_timer_.stop();  // Suppress pending single-click action.
            click_from_.reset();
            if (source_shown_by_click_) {
                run_compare_action("show_source");  // Undo the immediate first-click toggle.
                source_shown_by_click_ = false;
            }
            return run("double_click");
        }
        return false;
    case QEvent::Wheel: {
        // Trigger once per wheel notch; small touchpad deltas accumulate and
        // post-lift momentum is ignored by WheelNotches.
        const auto* wheel = static_cast<QWheelEvent*>(event);
        const int delta = wheel->angleDelta().y();
        if (delta == 0) {
            wheel_notches_.add(*wheel);  // A touchpad can begin a new gesture without moving.
            return false;
        }
        const bool ctrl = wheel->modifiers().testFlag(Qt::ControlModifier);
        const char* const up = ctrl ? "ctrl_wheel_up" : "wheel_up";
        const char* const down = ctrl ? "ctrl_wheel_down" : "wheel_down";
        if (action_for_gesture(delta > 0 ? up : down).empty()) {
            return false;
        }
        const int notches = wheel_notches_.add(*wheel);
        for (int notch = 0; notch < std::abs(notches); ++notch) {
            run(notches > 0 ? up : down);
        }
        return true;  // Consume partial notches too so the bound wheel does not scroll elsewhere.
    }
    default:
        return false;
    }
}

// ------------------------------------------------------------------ Playback


}  // namespace vml::app
