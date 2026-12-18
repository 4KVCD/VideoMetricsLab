// Custom theme-colored Windows title bar (icon, title, TitleButtons, and
// minimize/maximize/close caption buttons).
//
// Uses Qt::ExpandedClientAreaHint so the app draws up to the top edge while
// keeping the native DWM frame (shadow, rounded corners, resize borders, Snap).
// TitleBar::attach() restores Win32 styles (WS_CAPTION, WS_SYSMENU, etc.)
// needed for double-click maximize, snapping, and taskbar minimize.
// TitleBar::native_event() handles WM_NCHITTEST for the entire window (bypassing
// Qt 6.12's QWindowsWindow::handleNonClientHitTest double-click bug QTBUG-152532),
// tracks hover/press for HTMAXBUTTON (enabling Windows 11 Snap Layouts), and
// shows the native system menu for Alt+Space, icon clicks, and bar right-clicks.
#pragma once

#include <QMargins>
#include <QPoint>
#include <QRect>
#include <QSize>
#include <QWidget>

#include <optional>
#include <string>

class QLabel;

namespace vml::app {

class CaptionButton;
class TitleButtons;

// Returns the WM_NCHITTEST resize edge for `point` (client pixels) in a window
// of size `client`, or HTNOWHERE (0). Left, right, and bottom edges only match
// outside the client rect (on Windows' invisible border) so they do not steal
// clicks from edge controls like Close; the top edge has no outer border above
// the bar, so it uses an inner band of height `edge_y` (and corner width `edge_x`).
int resize_edge(QPoint point, QSize client, int edge_x, int edge_y);

// Persisted normal window client rect and monitor DPI in physical pixels
// (stored as settings.json `window_place`).
struct WindowPlace {
    QRect client;
    int dpi = 0;
};
// Formats as "left,top,width,height@dpi".
std::string place_text(const WindowPlace& place);
// Parses `place_text()` output; returns nullopt if empty, malformed, or empty area.
std::optional<WindowPlace> place_from_text(const std::string& text);
// Expands a client rect by `frame` margins to obtain the outer window rect.
QRect outer_for_client(const QRect& client, const QMargins& frame);

// Adjusts `outer` (GetWindowRect) so the visible frame (`visible`, excluding
// Windows' invisible resize border) fits inside `work`, preserving the border.
QRect frame_fitted(const QRect& outer, const QRect& visible, const QRect& work);
// Fits a normal (non-maximized, non-minimized) window's visible frame inside
// its current monitor's work area.
void fit_shown_frame(QWidget* window);

class TitleBar : public QWidget {
public:
    // True on Windows (non-offscreen platform) when no OS contrast theme is active.
    static bool wanted();

    // Creates a title bar for the main window (with TitleButtons and min/max/close)
    // or a dialog (`dialog = true`: icon, title, and close only).
    explicit TitleBar(QWidget* window, bool dialog = false);

    // Configures window flags and safe-area attributes before first show.
    void prepare();
    // Restores Win32 frame styles and defers ExpandedClientAreaHint attachment
    // for the main window; call once in the first showEvent.
    void attach();
    // Handles Win32 messages forwarded from QWidget::nativeEvent().
    bool native_event(void* message, qintptr* result);

    TitleButtons* buttons() const { return buttons_; }

    // Stores the saved `window_place` string to apply once the window is shown.
    void restore_place(const std::string& saved);
    // Measures the non-maximized native frame margins in the first showEvent
    // (after attach(), while still hidden and normal) for apply_place().
    void measure_place();
    // Restores the exact saved client rect if the same monitor and DPI are
    // present; otherwise leaves Qt's restored geometry intact.
    void apply_place();
    // Returns the last recorded normal (non-maximized/minimized/fullscreen)
    // client rect as `place_text()`, or empty if unknown.
    std::string place() const;

protected:
    void paintEvent(QPaintEvent* event) override;
    void changeEvent(QEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    // Opens the Win32 system menu at `at` (screen physical pixels) with items
    // enabled according to the window's current state.
    void show_system_menu(QPoint at);
    // Computes WM_NCHITTEST for screen point `native` (physical pixels).
    int hit_test(QPoint native) const;
    void show_window_state();
    void show_active();
    // Records the current normal client rect and DPI (ignoring maximized,
    // minimized, fullscreen, or hidden windows unless `hidden` is true).
    void note_place(bool hidden);

    std::string saved_place_;  // pending restore_place() value until apply_place()
    WindowPlace normal_place_;
    QMargins frame_;  // native frame margins recorded by measure_place()
    bool measured_ = false;
    QWidget* window_;
    bool dialog_ = false;
    QLabel* icon_ = nullptr;
    QLabel* title_ = nullptr;
    TitleButtons* buttons_ = nullptr;
    CaptionButton* minimize_ = nullptr;
    CaptionButton* maximize_ = nullptr;
    CaptionButton* close_ = nullptr;
    // Restores Win32 caption/sysmenu/min/max styles on the native HWND.
    void give_back_styles();
    // Uncloaks the main window once it has painted with ExpandedClientAreaHint.
    void uncloak();
    bool attached_ = false;
    bool cloaked_ = false;
};

}  // namespace vml::app
