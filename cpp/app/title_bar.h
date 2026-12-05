// VML Modern's title bar and its quiet buttons.
//
// TitleButtons is three small buttons any tab can use: a run's progress
// (always there: Ready, the run's progress, how it ended; its details in
// a panel under it, ProgressPanel; a click opens the Videos tab), the
// theme (a menu of the themes), and an update's badge (shown only when one
// is available; a click shows it). In VML Modern, on
// Windows they sit in the title bar; elsewhere, and on Windows where the
// title bar stays the system's, at the right end of the tab bar.
//
// TitleBar (Windows) is the window's title bar drawn by the app, in the
// theme's colours: the icon, the title, the TitleButtons and the minimize,
// maximize and close buttons. Qt's Qt::ExpandedClientAreaHint gives the
// window's area to the app up to its top edge, the system's frame staying
// (its shadow, rounded corners, resize edges and snapping). Asked for
// without a title or buttons, Qt draws none of its own, and the window's
// styles that Windows' own behaviours look for (double-click to maximize,
// snapping, the taskbar's minimize) are given back (TitleBar::attach). The
// window's nativeEvent passes its messages to TitleBar::native_event, which
// answers Windows' hit test for every point of the window: the edges, the
// bar, the maximize button (so that hovering it opens Windows 11's snap
// layouts) and the rest. Left to Qt, that hit test made a mouse press or
// release of its own beside Windows' (Qt 6.12, QTBUG-152532), so that every
// click came twice. native_event also draws the maximize button's
// hover and press, and shows the system menu for Alt+Space, a click on the
// icon or a right-click on the bar, Minimize and Maximize included.
#pragma once

#include <QMargins>
#include <QRect>
#include <QWidget>

#include <optional>
#include <string>

class QAbstractButton;
class QLabel;
class QMainWindow;
class QMenu;
class QProgressBar;
class QToolButton;

namespace vml::app {

class CaptionButton;
class ProgressPanel;

class TitleButtons : public QWidget {
    Q_OBJECT

public:
    explicit TitleButtons(QWidget* parent = nullptr);

    // The progress button: `text` ("2 of 5 · 43 %") on it, `fraction` (0
    // to 1) as its thin bar, `details` (rich text) in its panel
    // (ProgressPanel), `state` for its accessible name ("2 of 5, 43 %"), and
    // its text and bar in the error colour or muted. The panel open is
    // updated in place.
    struct Progress {
        enum class Tone { normal, error, muted };
        QString text;
        double fraction = 0.0;
        QString details;
        QString state;
        Tone tone = Tone::normal;
    };
    void set_progress(const Progress& progress);
    // An update's version on its badge; empty: none, the badge hidden.
    void set_update(const QString& version);
    // The theme ticked in the theme menu ("", "light" or "dark"), and the
    // looks ticked in its Light look and Dark look menus.
    void set_theme(const QString& theme, const QString& light_look, const QString& dark_look);

    QWidget* progress_button() const;
    ProgressPanel* progress_panel() const;
    QWidget* update_button() const;

signals:
    void progress_clicked();
    // The progress button's panel is about to open: set_progress, with its
    // details as they are now.
    void progress_panel_opening();
    void update_clicked();
    void theme_chosen(const QString& theme);
    // A look picked in the Light look (`dark` false) or Dark look menu.
    void look_chosen(bool dark, const QString& look);
    // The theme menu is about to open: set_theme, with the theme saved now.
    void theme_menu_opening();

protected:
    void changeEvent(QEvent* event) override;

private:
    // The theme button's glyph at the text's size (theme::text_scale).
    void size_glyphs();

    QToolButton* progress_ = nullptr;
    ProgressPanel* progress_panel_ = nullptr;
    QProgressBar* progress_bar_ = nullptr;
    QToolButton* theme_ = nullptr;
    QMenu* theme_menu_ = nullptr;
    QActionGroup* modes_ = nullptr;        // the theme menu's Same as Windows, Light, Dark
    QActionGroup* light_looks_ = nullptr;  // its Light look menu's
    QActionGroup* dark_looks_ = nullptr;   // its Dark look menu's
    QToolButton* update_ = nullptr;
    QString update_version_;
    QString theme_value_;
};

#ifdef _WIN32

// The resize edge WM_NCHITTEST answers at `point` (client pixels) of a
// window whose client area is `client` pixels, or 0 for none (HTNOWHERE).
// The left, right and bottom edges resize only outside the client area, on
// Windows' own invisible border there: a band inside would take what is drawn
// at the edge, such as the Close button's right side. The top has no border
// above the app's bar, so it resizes within `edge_y` of it, and its corners
// within `edge_x` of the sides.
int resize_edge(QPoint point, QSize client, int edge_x, int edge_y);

// A window's place as settings.json's window_place keeps it (TitleBar::place):
// its client area on the screen, and the DPI it had there, in physical pixels.
struct WindowPlace {
    QRect client;
    int dpi = 0;
};
// "left,top,width,height@dpi".
std::string place_text(const WindowPlace& place);
// None for text that is not a place: empty, damaged, or with no area.
std::optional<WindowPlace> place_from_text(const std::string& text);
// The window's rect that has `client` for its client area, in a frame that
// adds `frame` on each side (the window's rect less its client area).
QRect outer_for_client(const QRect& client, const QMargins& frame);

// A window's rect (`outer`, as GetWindowRect gives it) moved, and made
// smaller first, so that what is seen of it (`visible`, without Windows'
// invisible resize border) lies inside `work`, a screen's work area. The
// invisible border is kept around it: fitting the outer rect would leave
// a gap at the edge.
QRect frame_fitted(const QRect& outer, const QRect& visible, const QRect& work);
// The shown window, not maximized or minimized, fitted so (frame_fitted) in
// the work area of the screen its centre is on.
void fit_shown_frame(QWidget* window);

class TitleBar : public QWidget {
public:
    // Whether the window can have the app's title bar: Windows, VML Modern
    // and not high contrast (whose colours are the system's).
    static bool wanted();

    // window's bar: the main window's (its TitleButtons, minimize,
    // maximize and close), or with dialog a dialog's (AppDialog: its title
    // and close alone, moved but not resized, minimized or maximized).
    explicit TitleBar(QWidget* window, bool dialog = false);

    // Asks Qt for the window's area up to its top edge, with no title or
    // buttons of its own: before the window is first shown.
    void prepare();
    // Gives the window back the styles Windows' behaviours look for: once its
    // native window is made (the window's first showEvent).
    void attach();
    // The window's native messages: true if handled, with `result` for it.
    bool native_event(void* message, qintptr* result);

    TitleButtons* buttons() const { return buttons_; }

    // The main window's place from its last close (settings' window_place):
    // set before it is first shown, then by apply_place.
    void restore_place(const std::string& saved);
    // The frame Windows gives the window when not maximized, which
    // apply_place needs: in its first showEvent, after attach, while it is
    // still hidden and not maximized.
    void measure_place();
    // Puts the window's client area exactly where it was saved, if the
    // screen it was on is there at the same DPI; Qt's place stands
    // otherwise. Once it is first shown, maximized or not.
    void apply_place();
    // Where the window's client area was when last not maximized, minimized
    // or full screen, as window_place keeps it; empty if not known.
    std::string place() const;

protected:
    void paintEvent(QPaintEvent* event) override;
    void changeEvent(QEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    // The system menu at `at` (global, native pixels), Minimize, Maximize,
    // Restore, Move and Size enabled as the window's state allows.
    void show_system_menu(QPoint at);
    // WM_NCHITTEST's answer for `native` (a screen point in native
    // pixels), anywhere in the window: the edges, the bar's parts, the rest
    // client.
    int hit_test(QPoint native) const;
    void show_window_state();
    void show_active();
    // place: the window's client area now, unless maximized, minimized, full
    // screen, or (unless `hidden`) not shown.
    void note_place(bool hidden);

    std::string saved_place_;  // restore_place's, until apply_place
    WindowPlace normal_place_;
    QMargins frame_;  // measure_place's
    bool measured_ = false;
    QWidget* window_;
    bool dialog_ = false;
    QLabel* icon_ = nullptr;
    QLabel* title_ = nullptr;
    TitleButtons* buttons_ = nullptr;
    CaptionButton* minimize_ = nullptr;
    CaptionButton* maximize_ = nullptr;
    CaptionButton* close_ = nullptr;
    // Windows' styles for the bar's behaviours, set on the native window (attach).
    void give_back_styles();
    // The main window shown on screen once it has drawn itself with the
    // bar's hints (attach).
    void uncloak();
    bool attached_ = false;
    bool cloaked_ = false;
};

#endif

}  // namespace vml::app
