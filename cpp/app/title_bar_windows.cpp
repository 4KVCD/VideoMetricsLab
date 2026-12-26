#include "title_bar_windows.h"

#include <QAbstractButton>
#include <QApplication>
#include <QColor>
#include <QEvent>
#include <QFont>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QIcon>
#include <QImage>
#include <QLabel>
#include <QPainter>
#include <QPalette>
#include <QPixmap>
#include <QString>
#include <QTimer>
#include <QWindow>

#include <windows.h>

#include <dwmapi.h>

#include <charconv>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

#include "i18n.h"
#include "theme.h"
#include "title_buttons.h"
#include "window_helpers.h"

namespace vml::app {

// ============================================================= Caption buttons

// Windows 11-style minimize, maximize/restore, or close button. Because
// maximize reports HTMAXBUTTON for Windows 11 Snap Layouts, pointer events
// arrive as Win32 non-client messages and TitleBar drives set_hot()/set_pressed().
class CaptionButton : public QAbstractButton {
public:
    CaptionButton(QString glyph, bool close, QWidget* parent) : QAbstractButton(parent), close_(close) {
        setText(std::move(glyph));
        setFocusPolicy(Qt::NoFocus);
        setAttribute(Qt::WA_Hover);
    }
    void set_hot(bool hot) {
        if (hot_ != hot) {
            hot_ = hot;
            update();
        }
    }
    void set_pressed(bool pressed) {
        if (pressed_ != pressed) {
            pressed_ = pressed;
            update();
        }
    }
    bool pressed() const { return pressed_; }
    // Standard 46x32 Windows caption size at 100%, scaled with text_scale().
    QSize sizeHint() const override { return QSize(theme::scaled(46), theme::scaled(32)); }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        const bool hot = hot_ || underMouse();
        const bool down = pressed_ || isDown();
        const QColor ink = palette().windowText().color();
        QColor glyph = window()->isActiveWindow() ? ink : faded(ink, 0.45);
        if (close_ && (hot || down)) {
            painter.fillRect(rect(), down ? QColor(0xc4, 0x2b, 0x1c).lighter(115) : QColor(0xc4, 0x2b, 0x1c));
            glyph = Qt::white;
        } else if (down) {
            painter.fillRect(rect(), faded(ink, 0.04));
            glyph = faded(ink, 0.7);
        } else if (hot) {
            painter.fillRect(rect(), faded(ink, 0.07));
            glyph = ink;
        }
        painter.setPen(glyph);
        QFont font(glyph_font());
        font.setPixelSize(theme::scaled(10));
        painter.setFont(font);
        painter.drawText(rect(), Qt::AlignCenter, text());
    }
    void leaveEvent(QEvent* event) override {
        set_hot(false);
        QAbstractButton::leaveEvent(event);
    }

private:
    bool close_;
    bool hot_ = false;
    bool pressed_ = false;
};

// =================================================================== TitleBar

namespace {

constexpr int bar_height = 32;

const QString minimize_glyph = QStringLiteral("\uE921");
const QString maximize_glyph = QStringLiteral("\uE922");
const QString restore_glyph = QStringLiteral("\uE923");
const QString close_glyph = QStringLiteral("\uE8BB");

// Returns the existing HWND without creating one (calling winId() during
// window creation can trigger re-entrant native messages).
HWND hwnd_of(const QWidget* window) { return reinterpret_cast<HWND>(window->internalWinId()); }

// Cloaks or uncloaks the window in DWM so it stays hidden on screen while
// Windows still treats it as shown and active.
void set_cloaked(HWND hwnd, bool cloaked) {
    const BOOL value = cloaked ? TRUE : FALSE;
    DwmSetWindowAttribute(hwnd, DWMWA_CLOAK, &value, sizeof(value));
}

// Returns the non-client frame thickness on each side in physical pixels.
RECT frame_margins(HWND hwnd) {
    RECT outer{};
    RECT client{};
    GetWindowRect(hwnd, &outer);
    GetClientRect(hwnd, &client);
    MapWindowPoints(hwnd, nullptr, reinterpret_cast<POINT*>(&client), 2);
    return {client.left - outer.left, client.top - outer.top, outer.right - client.right, outer.bottom - client.bottom};
}

// Loads a scaled 16dp window icon from QWidget::windowIcon(), falling back to the
// executable's IDI_ICON1 resource (VideoMetricsLab.rc).
QPixmap icon_pixmap(const QWidget* window) {
    const double ratio = window->devicePixelRatioF();
    const int dp = theme::scaled(16);
    const int size = qRound(dp * ratio);
    QPixmap pixmap;
    if (!window->windowIcon().isNull()) {
        pixmap = window->windowIcon().pixmap(QSize(dp, dp), ratio);
    } else if (HICON icon = static_cast<HICON>(
                   LoadImageW(GetModuleHandleW(nullptr), L"IDI_ICON1", IMAGE_ICON, size, size, LR_DEFAULTCOLOR))) {
        pixmap = QPixmap::fromImage(QImage::fromHICON(icon));
        pixmap.setDevicePixelRatio(ratio);
        DestroyIcon(icon);
    }
    return pixmap;
}

}  // namespace

bool TitleBar::wanted() {
    // Only on the real Windows QPA platform (not offscreen unit tests).
    if (QGuiApplication::platformName() != QLatin1String("windows")) {
        return false;
    }
    return !theme::system_contrast();  // keep native title bar in high-contrast themes
}

TitleBar::TitleBar(QWidget* window, bool dialog) : QWidget(window), window_(window), dialog_(dialog) {
    setFixedHeight(theme::scaled(bar_height));
    setAutoFillBackground(false);
    auto* row = new QHBoxLayout(this);
    row->setContentsMargins(10, 0, 0, 0);
    row->setSpacing(8);

    icon_ = new QLabel;
    const int icon_dp = theme::scaled(16);
    icon_->setFixedSize(icon_dp, icon_dp);
    icon_->setToolTip(app::tr("Window menu (Alt+Space)"));
    icon_->setAccessibleName(icon_->toolTip());  // expose clickable icon to screen readers
    icon_->installEventFilter(this);  // click opens the Win32 system menu
    row->addWidget(icon_);
    title_ = new QLabel;
    title_->setAttribute(Qt::WA_TransparentForMouseEvents);
    row->addWidget(title_);
    row->addStretch(1);

    auto* captions = new QHBoxLayout;
    captions->setSpacing(0);
    if (!dialog_) {  // dialogs only show icon, title, and close
        buttons_ = new TitleButtons;
        row->addWidget(buttons_);
        row->addSpacing(6);
        minimize_ = new CaptionButton(minimize_glyph, false, this);
        minimize_->setToolTip(app::tr("Minimize"));
        minimize_->setAccessibleName(app::tr("Minimize"));
        connect(minimize_, &QAbstractButton::clicked, window_, &QWidget::showMinimized);
        maximize_ = new CaptionButton(maximize_glyph, false, this);
        // Mouse clicks arrive via Win32 non-client messages (HTMAXBUTTON), not
        // Qt's clicked() signal; this handler serves UI Automation clients
        // (Narrator, Voice Access) that invoke the button via InvokePattern.
        connect(maximize_, &QAbstractButton::clicked, window_,
                [this] { window_->isMaximized() ? window_->showNormal() : window_->showMaximized(); });
        captions->addWidget(minimize_);
        captions->addWidget(maximize_);
    }
    close_ = new CaptionButton(close_glyph, true, this);
    close_->setToolTip(app::tr("Close"));
    close_->setAccessibleName(app::tr("Close"));
    connect(close_, &QAbstractButton::clicked, window_, &QWidget::close);
    captions->addWidget(close_);
    row->addLayout(captions);

    window_->installEventFilter(this);
    title_->setText(window_->windowTitle());
    icon_->setPixmap(icon_pixmap(window_));
    show_window_state();
}

// Flags that let the app draw into the title bar area without a native caption.
constexpr Qt::WindowFlags bar_hints = Qt::ExpandedClientAreaHint | Qt::NoTitleBarBackgroundHint;

void TitleBar::prepare() {
    // Request a frameless-caption window before native HWND creation.
    // For the main window, defer `bar_hints` until attach(): with
    // ExpandedClientAreaHint set upfront, Qt shows an internal helper window
    // during HWND creation that consumes Windows' one-shot foreground launch
    // right, causing the app to open behind Explorer. Dialogs open from an
    // already-foreground window so they take `bar_hints` immediately.
    // Note: main-window `bar_hints` are later applied on QWindow directly, so
    // calling QWidget::setWindowFlags() afterward would drop them.
    window_->setWindowFlags(dialog_ ? Qt::Dialog | Qt::CustomizeWindowHint | bar_hints
                                    : Qt::Window | Qt::CustomizeWindowHint);
    // Allow our TitleBar to occupy Qt's top safe-area inset.
    window_->setAttribute(Qt::WA_ContentsMarginsRespectsSafeArea, false);
}

void TitleBar::attach() {
    if (attached_) {
        return;
    }
    attached_ = true;
    window_->winId();  // ensure native HWND exists
    give_back_styles();
    if (!dialog_) {
        // Apply `bar_hints` on the next event-loop turn after show() brings the
        // window to the foreground, then re-activate and restore Win32 styles.
        // Removing the native caption shrinks the top frame, which would
        // otherwise grow the client area by ~31px on each launch and drop
        // WS_MAXIMIZE; preserve exact client size and maximized state via
        // WINDOWPLACEMENT. Cloak the window in DWM until the first expose paints
        // so the user never sees a brief native caption flash.
        set_cloaked(hwnd_of(window_), true);
        cloaked_ = true;
        QTimer::singleShot(0, window_, [this] {
            const HWND hwnd = hwnd_of(window_);
            QWindow* handle = window_->windowHandle();
            if (handle == nullptr) {
                uncloak();
                return;
            }
            WINDOWPLACEMENT place{};
            place.length = sizeof(place);
            GetWindowPlacement(hwnd, &place);
            const RECT before = frame_margins(hwnd);
            handle->setFlags(handle->flags() | bar_hints);
            give_back_styles();
            const RECT after = frame_margins(hwnd);
            place.rcNormalPosition.left += before.left - after.left;
            place.rcNormalPosition.top += before.top - after.top;
            place.rcNormalPosition.right -= before.right - after.right;
            place.rcNormalPosition.bottom -= before.bottom - after.bottom;
            place.flags = 0;
            SetWindowPlacement(hwnd, &place);
            window_->activateWindow();
            // Wait for the next expose paint before uncloaking to avoid a blank
            // white frame; fall back to a 500 ms safety timeout.
            handle->installEventFilter(this);
            QTimer::singleShot(500, this, [this] { uncloak(); });
        });
    }
}

QRect frame_fitted(const QRect& outer, const QRect& visible, const QRect& work) {
    const QRect fitted = fit_inside(visible, work);
    return {outer.left() + fitted.left() - visible.left(), outer.top() + fitted.top() - visible.top(),
            outer.width() - (visible.width() - fitted.width()), outer.height() - (visible.height() - fitted.height())};
}

void fit_shown_frame(QWidget* window) {
    const HWND hwnd = hwnd_of(window);
    if (hwnd == nullptr || IsZoomed(hwnd) || IsIconic(hwnd) || window->isFullScreen()) {
        return;
    }
    // All coordinates are in physical pixels (per-monitor DPI aware).
    RECT outer{};
    RECT seen{};
    if (!GetWindowRect(hwnd, &outer) ||
        FAILED(DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &seen, sizeof(seen)))) {
        return;
    }
    MONITORINFO screen{};
    screen.cbSize = sizeof(screen);
    const POINT centre{(seen.left + seen.right) / 2, (seen.top + seen.bottom) / 2};
    if (!GetMonitorInfoW(MonitorFromPoint(centre, MONITOR_DEFAULTTOPRIMARY), &screen)) {
        return;
    }
    const auto rect = [](const RECT& r) { return QRect(r.left, r.top, r.right - r.left, r.bottom - r.top); };
    const QRect before = rect(outer);
    const QRect after = frame_fitted(before, rect(seen), rect(screen.rcWork));
    if (after != before) {
        SetWindowPos(hwnd, nullptr, after.x(), after.y(), after.width(), after.height(),
                     SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER);
    }
}

void TitleBar::uncloak() {
    if (!cloaked_) {
        return;
    }
    cloaked_ = false;
    if (QWindow* handle = window_->windowHandle()) {
        handle->removeEventFilter(this);
    }
    DwmFlush();  // ensure the painted frame reaches DWM before uncloaking
    set_cloaked(hwnd_of(window_), false);
}

void TitleBar::give_back_styles() {
    // Restore Win32 styles omitted by CustomizeWindowHint so Windows provides
    // double-click maximize, Aero Snap, and taskbar minimize/restore.
    const HWND hwnd = hwnd_of(window_);
    const LONG_PTR style = GetWindowLongPtrW(hwnd, GWL_STYLE);
    SetWindowLongPtrW(hwnd, GWL_STYLE,
                      style | WS_CAPTION | WS_SYSMENU | (dialog_ ? 0 : WS_MINIMIZEBOX | WS_MAXIMIZEBOX));
    SetWindowPos(hwnd, nullptr, 0, 0, 0, 0,
                 SWP_FRAMECHANGED | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER);
}

int resize_edge(QPoint point, QSize client, int edge_x, int edge_y) {
    const bool near_left = point.x() < edge_x;
    const bool near_right = point.x() >= client.width() - edge_x;
    if (point.y() < edge_y) {  // inner top band (no outer border above bar)
        return near_left ? HTTOPLEFT : near_right ? HTTOPRIGHT : HTTOP;
    }
    const bool near_bottom = point.y() >= client.height() - edge_y;
    if (point.x() < 0) {  // outer invisible Windows resize borders
        return near_bottom ? HTBOTTOMLEFT : HTLEFT;
    }
    if (point.x() >= client.width()) {
        return near_bottom ? HTBOTTOMRIGHT : HTRIGHT;
    }
    if (point.y() >= client.height()) {
        return near_left ? HTBOTTOMLEFT : near_right ? HTBOTTOMRIGHT : HTBOTTOM;
    }
    return HTNOWHERE;
}

int TitleBar::hit_test(QPoint native) const {
    // Handle WM_NCHITTEST for every point in the window: delegating to Qt 6.12's
    // QWindowsWindow::handleNonClientHitTest synthesizes extra mouse press/release
    // events from GetAsyncKeyState whenever button state changes, causing every
    // click to fire twice (QTBUG-152532).
    const HWND hwnd = hwnd_of(window_);
    POINT point{native.x(), native.y()};
    ScreenToClient(hwnd, &point);
    RECT client;
    GetClientRect(hwnd, &client);
    // Allow resizing on normal (non-dialog, non-maximized, non-fullscreen) windows.
    if (!dialog_ && !window_->isMaximized() && !window_->isFullScreen()) {
        const UINT dpi = GetDpiForWindow(hwnd);
        const int padding = GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi);
        const int edge = resize_edge(QPoint(point.x, point.y), QSize(client.right, client.bottom),
                                     GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi) + padding,
                                     GetSystemMetricsForDpi(SM_CYSIZEFRAME, dpi) + padding);
        if (edge != HTNOWHERE) {
            return edge;
        }
    }
    const double ratio = window_->devicePixelRatioF();
    const QPoint local = mapFrom(window_, QPoint(qRound(point.x / ratio), qRound(point.y / ratio)));
    if (!rect().contains(local)) {
        return HTCLIENT;  // window body below the title bar
    }
    const QWidget* child = childAt(local);
    if (child != nullptr && child == maximize_) {
        return HTMAXBUTTON;
    }
    for (const QWidget* widget = child; widget != nullptr && widget != this; widget = widget->parentWidget()) {
        if (qobject_cast<const QAbstractButton*>(widget) != nullptr || widget == icon_) {
            return HTCLIENT;  // interactive title-bar buttons and window icon
        }
    }
    return HTCAPTION;  // draggable title-bar area
}

void TitleBar::show_system_menu(QPoint at) {
    const HWND hwnd = hwnd_of(window_);
    const HMENU menu = GetSystemMenu(hwnd, FALSE);
    if (menu == nullptr) {
        return;
    }
    const bool maximized = IsZoomed(hwnd) != 0;
    const auto enable = [menu](UINT item, bool on) { EnableMenuItem(menu, item, MF_BYCOMMAND | (on ? MF_ENABLED : MF_GRAYED)); };
    enable(SC_RESTORE, maximized);
    enable(SC_MOVE, !maximized);
    enable(SC_SIZE, !maximized && !dialog_);
    enable(SC_MINIMIZE, !dialog_);
    enable(SC_MAXIMIZE, !maximized && !dialog_);
    enable(SC_CLOSE, true);
    SetMenuDefaultItem(menu, SC_CLOSE, FALSE);
    const UINT flags = TPM_RETURNCMD | TPM_RIGHTBUTTON | (QApplication::isRightToLeft() ? TPM_LAYOUTRTL : 0);
    const int command = TrackPopupMenu(menu, flags, at.x(), at.y(), 0, hwnd, nullptr);
    if (command != 0) {
        PostMessageW(hwnd, WM_SYSCOMMAND, static_cast<WPARAM>(command), 0);
    }
}

bool TitleBar::native_event(void* message, qintptr* result) {
    const MSG* msg = static_cast<const MSG*>(message);
    if (msg->hwnd == nullptr || msg->hwnd != hwnd_of(window_)) {
        return false;
    }
    switch (msg->message) {
    case WM_NCHITTEST:
        *result = hit_test(QPoint(static_cast<short>(LOWORD(msg->lParam)), static_cast<short>(HIWORD(msg->lParam))));
        return true;
    case WM_NCMOUSEMOVE:
        // Track non-client hover over HTMAXBUTTON for our custom maximize button.
        if (maximize_ == nullptr) {
            return false;
        }
        maximize_->set_hot(msg->wParam == HTMAXBUTTON);
        if (msg->wParam == HTMAXBUTTON) {
            TRACKMOUSEEVENT track{sizeof(TRACKMOUSEEVENT), TME_LEAVE | TME_NONCLIENT, msg->hwnd, 0};
            TrackMouseEvent(&track);
        } else {
            maximize_->set_pressed(false);
        }
        return false;
    case WM_NCMOUSELEAVE:
        if (maximize_ == nullptr) {
            return false;
        }
        maximize_->set_hot(false);
        maximize_->set_pressed(false);
        return false;
    case WM_NCLBUTTONDOWN:
    case WM_NCLBUTTONDBLCLK:
        if (msg->wParam == HTMAXBUTTON) {
            maximize_->set_pressed(true);  // suppress Windows painting a native button over ours
            *result = 0;
            return true;
        }
        return false;
    case WM_NCLBUTTONUP:
        if (msg->wParam == HTMAXBUTTON) {
            if (maximize_->pressed()) {
                maximize_->set_pressed(false);
                window_->isMaximized() ? window_->showNormal() : window_->showMaximized();
            }
            *result = 0;
            return true;
        }
        return false;
    case WM_NCRBUTTONUP:
        if (msg->wParam == HTCAPTION) {
            show_system_menu(QPoint(static_cast<short>(LOWORD(msg->lParam)), static_cast<short>(HIWORD(msg->lParam))));
            *result = 0;
            return true;
        }
        return false;
    case WM_SYSKEYDOWN:
        // Handle Alt+Space ourselves; Qt's default menu disables Minimize/Maximize
        // because CustomizeWindowHint omits those button flags.
        if (msg->wParam == VK_SPACE) {
            const double ratio = window_->devicePixelRatioF();
            const QPoint corner = mapTo(window_, QPoint(0, height()));
            POINT point{qRound(corner.x() * ratio), qRound(corner.y() * ratio)};
            ClientToScreen(msg->hwnd, &point);
            show_system_menu(QPoint(point.x, point.y));
            *result = 0;
            return true;
        }
        return false;
    case WM_WINDOWPOSCHANGED:
        // Track normal client geometry after moves/resizes.
        note_place(false);
        return false;
    default:
        return false;
    }
}

bool TitleBar::eventFilter(QObject* watched, QEvent* event) {
    if (watched == window_) {
        switch (event->type()) {
        case QEvent::WindowTitleChange:
            title_->setText(window_->windowTitle());
            break;
        case QEvent::WindowIconChange:
            icon_->setPixmap(icon_pixmap(window_));
            break;
        case QEvent::WindowStateChange:
            show_window_state();
            break;
        case QEvent::ActivationChange:
            show_active();
            for (QWidget* button : {static_cast<QWidget*>(minimize_), static_cast<QWidget*>(maximize_),
                                    static_cast<QWidget*>(close_)}) {
                if (button != nullptr) {
                    button->update();
                }
            }
            break;
        default:
            break;
        }
    } else if (cloaked_ && watched == window_->windowHandle() && event->type() == QEvent::Expose) {
        // Uncloak on the next event-loop turn after Qt finishes painting the expose.
        QTimer::singleShot(0, this, [this] { uncloak(); });
    } else if (watched == icon_ && event->type() == QEvent::MouseButtonPress) {
        const double ratio = window_->devicePixelRatioF();
        const QPoint corner = mapTo(window_, QPoint(0, height()));
        POINT point{qRound(corner.x() * ratio), qRound(corner.y() * ratio)};
        ClientToScreen(hwnd_of(window_), &point);
        show_system_menu(QPoint(point.x, point.y));
        return true;
    }
    return QWidget::eventFilter(watched, event);
}

void TitleBar::show_window_state() {
    if (maximize_ == nullptr) {
        return;
    }
    const bool maximized = window_->isMaximized();
    maximize_->setText(maximized ? restore_glyph : maximize_glyph);
    maximize_->setToolTip(maximized ? app::tr("Restore Down") : app::tr("Maximize"));
    maximize_->setAccessibleName(maximize_->toolTip());
}

void TitleBar::show_active() {
    // Dim title text when the window is inactive, matching native Windows bars.
    const QColor text = palette().windowText().color();
    QPalette colours = title_->palette();
    colours.setColor(QPalette::WindowText, window_->isActiveWindow() ? text : faded(text, 0.45));
    title_->setPalette(colours);
    update();
}

// ----------------------------------------------------------- Window placement

std::string place_text(const WindowPlace& place) {
    const QRect& area = place.client;
    return std::to_string(area.left()) + ',' + std::to_string(area.top()) + ',' + std::to_string(area.width()) + ',' +
           std::to_string(area.height()) + '@' + std::to_string(place.dpi);
}

std::optional<WindowPlace> place_from_text(const std::string& text) {
    // Parse exact "left,top,width,height@dpi" with positive width, height, and DPI.
    int numbers[5]{};
    const char* at = text.data();
    const char* const end = text.data() + text.size();
    for (int i = 0; i < 5; ++i) {
        const auto [next, error] = std::from_chars(at, end, numbers[i]);
        if (error != std::errc()) {
            return std::nullopt;
        }
        at = next;
        if (i < 4) {
            if (at == end || *at != (i == 3 ? '@' : ',')) {
                return std::nullopt;
            }
            ++at;
        }
    }
    if (at != end || numbers[2] <= 0 || numbers[3] <= 0 || numbers[4] <= 0) {
        return std::nullopt;
    }
    return WindowPlace{QRect(numbers[0], numbers[1], numbers[2], numbers[3]), numbers[4]};
}

QRect outer_for_client(const QRect& client, const QMargins& frame) { return client.marginsAdded(frame); }

namespace {

// Returns the window's client rectangle in physical screen coordinates.
QRect client_on_screen(HWND hwnd) {
    RECT client{};
    GetClientRect(hwnd, &client);
    POINT corner{0, 0};
    ClientToScreen(hwnd, &corner);
    return QRect(corner.x, corner.y, client.right, client.bottom);
}

}  // namespace

void TitleBar::restore_place(const std::string& saved) { saved_place_ = saved; }

void TitleBar::measure_place() {
    const HWND hwnd = hwnd_of(window_);
    if (measured_ || dialog_ || hwnd == nullptr || IsZoomed(hwnd) || IsIconic(hwnd)) {
        return;
    }
    measured_ = true;
    RECT outer{};
    GetWindowRect(hwnd, &outer);
    const QRect client = client_on_screen(hwnd);
    frame_ = QMargins(client.left() - outer.left, client.top() - outer.top,
                      outer.right - (client.left() + client.width()), outer.bottom - (client.top() + client.height()));
    // Record initial geometry even while hidden, as a baseline if not overridden.
    note_place(true);
}

void TitleBar::apply_place() {
    const HWND hwnd = hwnd_of(window_);
    const std::optional<WindowPlace> saved = place_from_text(saved_place_);
    saved_place_.clear();
    if (!measured_ || !saved || hwnd == nullptr) {
        return;
    }
    // Qt 6.12's restoreGeometry() drifts by several pixels per launch with
    // ExpandedClientAreaHint because Qt estimates frame margins from window
    // styles (5,3,5,5 px at 100%) instead of Windows' actual margins (8,0,8,8 px),
    // shifting the window down/wider each start (and shifting rcNormalPosition
    // when closed maximized). Apply the exact saved client rect once shown using
    // our measured frame margins, provided the target monitor and DPI still match.
    const QRect& area = saved->client;
    const RECT wanted{area.left(), area.top(), area.left() + area.width(), area.top() + area.height()};
    const HMONITOR monitor = MonitorFromRect(&wanted, MONITOR_DEFAULTTONULL);
    if (monitor == nullptr || monitor != MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL) ||
        static_cast<int>(GetDpiForWindow(hwnd)) != saved->dpi) {
        return;
    }
    const QRect place = outer_for_client(area, frame_);
    if (IsZoomed(hwnd)) {
        // For maximized windows, update rcNormalPosition in work-area coordinates.
        MONITORINFO screen{};
        screen.cbSize = sizeof(screen);
        GetMonitorInfoW(monitor, &screen);
        const QPoint work(screen.rcWork.left - screen.rcMonitor.left, screen.rcWork.top - screen.rcMonitor.top);
        const QRect normal = place.translated(-work);
        WINDOWPLACEMENT placement{};
        placement.length = sizeof(placement);
        GetWindowPlacement(hwnd, &placement);
        placement.rcNormalPosition = {normal.left(), normal.top(), normal.left() + normal.width(),
                                      normal.top() + normal.height()};
        placement.showCmd = SW_SHOWMAXIMIZED;
        placement.flags = 0;
        SetWindowPlacement(hwnd, &placement);
        normal_place_ = *saved;
    } else if (!IsIconic(hwnd)) {
        SetWindowPos(hwnd, nullptr, place.x(), place.y(), place.width(), place.height(),
                     SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER);
    }
}

void TitleBar::note_place(bool hidden) {
    const HWND hwnd = hwnd_of(window_);
    if (dialog_ || hwnd == nullptr || IsZoomed(hwnd) || IsIconic(hwnd) || window_->isFullScreen() ||
        (!hidden && !IsWindowVisible(hwnd))) {
        return;
    }
    normal_place_ = WindowPlace{client_on_screen(hwnd), static_cast<int>(GetDpiForWindow(hwnd))};
}

std::string TitleBar::place() const { return normal_place_.dpi > 0 ? place_text(normal_place_) : std::string(); }

void TitleBar::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.fillRect(rect(), palette().window());
}

void TitleBar::changeEvent(QEvent* event) {
    if (event->type() == QEvent::PaletteChange) {
        show_active();
    }
    if (event->type() == QEvent::FontChange) {  // rescale bar and buttons for new text size
        setFixedHeight(theme::scaled(bar_height));
        for (QAbstractButton* button : findChildren<QAbstractButton*>()) {
            button->updateGeometry();
        }
    }
    QWidget::changeEvent(event);
}

}  // namespace vml::app
