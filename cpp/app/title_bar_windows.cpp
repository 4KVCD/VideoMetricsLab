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

// ======================================================= the minimize, maximize
// and close buttons

// One of the bar's three buttons on its right, drawn as Windows 11 draws
// them: a glyph, a light wash on hover (red for close). The maximize button
// is a maximize button to Windows (HTMAXBUTTON, for its snap layouts), whose
// pointer then comes as the window's non-client messages: TitleBar sets its
// hover and press from them (set_hot, set_pressed).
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
    // Windows' own size at 100 % text size, larger with the text
    // (theme::text_scale) so that a larger title fits; Windows' own title
    // bars keep theirs.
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

// =================================================================== the bar

namespace {

constexpr int bar_height = 32;

const QString minimize_glyph = QStringLiteral("\uE921");
const QString maximize_glyph = QStringLiteral("\uE922");
const QString restore_glyph = QStringLiteral("\uE923");
const QString close_glyph = QStringLiteral("\uE8BB");

// The window's native window, or none while it is being made: winId()
// would make it, inside the messages of its making.
HWND hwnd_of(const QWidget* window) { return reinterpret_cast<HWND>(window->internalWinId()); }

// The window kept off the screen by the desktop compositor, or given back to
// it; Windows treats it as shown all the while (DWMWA_CLOAK).
void set_cloaked(HWND hwnd, bool cloaked) {
    const BOOL value = cloaked ? TRUE : FALSE;
    DwmSetWindowAttribute(hwnd, DWMWA_CLOAK, &value, sizeof(value));
}

// What the window's frame adds to its client area on each side, in physical
// pixels.
RECT frame_margins(HWND hwnd) {
    RECT outer{};
    RECT client{};
    GetWindowRect(hwnd, &outer);
    GetClientRect(hwnd, &client);
    MapWindowPoints(hwnd, nullptr, reinterpret_cast<POINT*>(&client), 2);
    return {client.left - outer.left, client.top - outer.top, outer.right - client.right, outer.bottom - client.bottom};
}

// The window's icon at 16 pixels: its own, or else the program's (IDI_ICON1,
// VideoMetricsLab.rc), which Qt gives Windows but not the window.
QPixmap icon_pixmap(const QWidget* window) {
    const double ratio = window->devicePixelRatioF();
    const int size = qRound(16 * ratio);
    QPixmap pixmap;
    if (!window->windowIcon().isNull()) {
        pixmap = window->windowIcon().pixmap(QSize(16, 16), ratio);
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
    // Windows' own windows: not offscreen (the tests), where there are none.
    if (QGuiApplication::platformName() != QLatin1String("windows")) {
        return false;
    }
    return !theme::system_contrast();  // in a contrast theme, the system's bar in its colours
}

TitleBar::TitleBar(QWidget* window, bool dialog) : QWidget(window), window_(window), dialog_(dialog) {
    setFixedHeight(theme::scaled(bar_height));
    setAutoFillBackground(false);
    auto* row = new QHBoxLayout(this);
    row->setContentsMargins(10, 0, 0, 0);
    row->setSpacing(8);

    icon_ = new QLabel;
    icon_->setFixedSize(16, 16);
    icon_->setToolTip(app::tr("Window menu (Alt+Space)"));
    icon_->setAccessibleName(icon_->toolTip());  // a click opens the menu: named for a screen reader too
    icon_->installEventFilter(this);  // a click opens the system menu
    row->addWidget(icon_);
    title_ = new QLabel;
    title_->setAttribute(Qt::WA_TransparentForMouseEvents);
    row->addWidget(title_);
    row->addStretch(1);

    auto* captions = new QHBoxLayout;
    captions->setSpacing(0);
    if (!dialog_) {  // a dialog's bar: its title and close alone
        buttons_ = new TitleButtons;
        row->addWidget(buttons_);
        row->addSpacing(6);
        minimize_ = new CaptionButton(minimize_glyph, false, this);
        minimize_->setToolTip(app::tr("Minimize"));
        minimize_->setAccessibleName(app::tr("Minimize"));
        connect(minimize_, &QAbstractButton::clicked, window_, &QWidget::showMinimized);
        maximize_ = new CaptionButton(maximize_glyph, false, this);
        // A click on it with the pointer comes as the window's non-client
        // messages (native_event: it is HTMAXBUTTON to Windows) and never
        // reaches Qt as a click; this is for everything else that presses it:
        // Narrator, Voice Access and other UI Automation clients
        // (InvokePattern), which click it as they do Minimize and Close.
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

// The hints that give the window the app's own bar in place of Windows'.
constexpr Qt::WindowFlags bar_hints = Qt::ExpandedClientAreaHint | Qt::NoTitleBarBackgroundHint;

void TitleBar::prepare() {
    // No title, icon or buttons of Qt's own: the bar is the app's. Asked for
    // before the native window is made, which these choose the kind of.
    // The main window takes the bar's hints only once it is shown (attach):
    // with Qt::ExpandedClientAreaHint, Qt shows a helper window of its own as
    // the native window is made, and that first ShowWindow used up the one
    // right Windows gives a program started from Explorer to come to the
    // front. The window then opened behind Explorer, which kept the keys.
    // A dialog opens from a window already in front: it takes them at once.
    // The main window's hints are set on its QWindow alone: its
    // QWidget::windowFlags() does not hold them, and a later setWindowFlags()
    // call on it would drop them.
    window_->setWindowFlags(dialog_ ? Qt::Dialog | Qt::CustomizeWindowHint | bar_hints
                                    : Qt::Window | Qt::CustomizeWindowHint);
    // The bar goes where Qt's own would have been: the window's contents
    // are not kept below it (Qt's safe area, for a bar of its own).
    window_->setAttribute(Qt::WA_ContentsMarginsRespectsSafeArea, false);
}

void TitleBar::attach() {
    if (attached_) {
        return;
    }
    attached_ = true;
    window_->winId();  // made by now (the first showEvent); made here if not
    give_back_styles();
    if (!dialog_) {
        // The bar's hints once the window is on screen and in front (prepare):
        // after show() returns, then the window made active again, as the
        // helper window Qt shows for them takes the front. Qt sets the native
        // styles again for new flags, so they are given back once more.
        // Qt keeps the window's outer rect as its frame shrinks by Windows'
        // caption, so the client area grew by it (31 px at 100 %) at every
        // start, the saved size with it; and the new styles drop
        // WS_MAXIMIZE, so a window closed maximized came back as a
        // screen-sized normal one. The window's placement from before is
        // set again instead, its normal rect fitted to the new frame: the
        // same client area, maximized if it was.
        // Until it has drawn itself with them the window is cloaked: shown and
        // in front, but not on screen. Uncloaked, it opened with Windows' own
        // caption over an empty client area, then moved up by the caption.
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
            // Shown once its next expose is drawn (eventFilter): uncloaked
            // now, its first frame on screen was an empty white one. At the
            // latest after half a second, should no expose come.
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
    // All in physical pixels: the app is per-monitor DPI aware.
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
    DwmFlush();  // what was drawn reaches the compositor first
    set_cloaked(hwnd_of(window_), false);
}

void TitleBar::give_back_styles() {
    // Without a title or buttons asked for, Qt makes the window without the
    // styles Windows' own behaviours look for: given back, double-clicking
    // the bar maximizes, the window snaps and the taskbar minimizes it. Qt
    // draws nothing for them: its own bar is not asked for.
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
    if (point.y() < edge_y) {  // the top: a band inside, nothing above the bar
        return near_left ? HTTOPLEFT : near_right ? HTTOPRIGHT : HTTOP;
    }
    const bool near_bottom = point.y() >= client.height() - edge_y;
    if (point.x() < 0) {  // the rest: Windows' border, outside the client area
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
    // Every point of the window is answered here: left to Qt, a window with
    // Qt::ExpandedClientAreaHint and CustomizeWindowHint has its hit test
    // answered by QWindowsWindow::handleNonClientHitTest, which makes a
    // mouse press or release of its own wherever the buttons' state has
    // changed since it last looked (GetAsyncKeyState), besides the one
    // Windows sends: every click came twice (Qt 6.12, QTBUG-152532;
    // AetherSDR's PR #6328 found the same).
    const HWND hwnd = hwnd_of(window_);
    POINT point{native.x(), native.y()};
    ScreenToClient(hwnd, &point);
    RECT client;
    GetClientRect(hwnd, &client);
    // The edges resize, unless maximized or full screen (resize_edge), or a
    // dialog, which keeps its size.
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
        return HTCLIENT;  // the window's contents, below the bar
    }
    const QWidget* child = childAt(local);
    if (child != nullptr && child == maximize_) {
        return HTMAXBUTTON;
    }
    for (const QWidget* widget = child; widget != nullptr && widget != this; widget = widget->parentWidget()) {
        if (qobject_cast<const QAbstractButton*>(widget) != nullptr || widget == icon_) {
            return HTCLIENT;  // the app's: its buttons, the icon's menu
        }
    }
    return HTCAPTION;  // the rest drags the window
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
        // The maximize button's pointer, which Windows has while it is a
        // maximize button to it.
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
            maximize_->set_pressed(true);  // Windows' own would draw a button of its own over the bar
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
        // Alt+Space. Qt shows a menu of its own for it, with Minimize and
        // Maximize off, as the window asked Qt for no buttons.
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
        // Moved or resized: where its area is now, if not maximized (place).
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
        // Uncloaked once Qt has drawn this expose: the next turn of the loop.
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
    // An inactive window's title and glyphs dimmed, as Windows' own are.
    const QColor text = palette().windowText().color();
    QPalette colours = title_->palette();
    colours.setColor(QPalette::WindowText, window_->isActiveWindow() ? text : faded(text, 0.45));
    title_->setPalette(colours);
    update();
}

// ----------------------------------------------------------- the window's place

std::string place_text(const WindowPlace& place) {
    const QRect& area = place.client;
    return std::to_string(area.left()) + ',' + std::to_string(area.top()) + ',' + std::to_string(area.width()) + ',' +
           std::to_string(area.height()) + '@' + std::to_string(place.dpi);
}

std::optional<WindowPlace> place_from_text(const std::string& text) {
    // Five whole numbers, separated as place_text separates them, and nothing else.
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

// The window's client area on the screen, in physical pixels.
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
    // Not yet shown: where Qt opens it, maximized or not, if not set again.
    note_place(true);
}

void TitleBar::apply_place() {
    const HWND hwnd = hwnd_of(window_);
    const std::optional<WindowPlace> saved = place_from_text(saved_place_);
    saved_place_.clear();
    if (!measured_ || !saved || hwnd == nullptr) {
        return;
    }
    // Qt's own place (restoreGeometry) is a few pixels off. For a window
    // with Qt::ExpandedClientAreaHint, Qt (6.12) reckons the frame from the
    // window's styles at each move or resize: 2 px less than their frame at
    // the sides and bottom, the rest of the height at the top, so 5, 3, 5
    // and 5 px at 100 %, where the frame Windows gives the window adds 8, 0,
    // 8 and 8 px. So the area Qt saves is not the window's; and the window
    // it makes from it is reckoned with yet another frame, the styles' 7 px
    // a side. Closed and opened again, the window moved 3 px down and grew
    // 4 px wider each time; closed maximized, its normal place moved 10 px
    // down and lost 8 px of height. Set here once shown, with the frame Windows gave
    // it, its area is the one it was closed with: on the screen it was on,
    // at the DPI it had there; Qt's place otherwise. (Set before it is
    // shown, Qt puts its own place back as it shows the window.)
    const QRect& area = saved->client;
    const RECT wanted{area.left(), area.top(), area.left() + area.width(), area.top() + area.height()};
    const HMONITOR monitor = MonitorFromRect(&wanted, MONITOR_DEFAULTTONULL);
    if (monitor == nullptr || monitor != MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL) ||
        static_cast<int>(GetDpiForWindow(hwnd)) != saved->dpi) {
        return;
    }
    const QRect place = outer_for_client(area, frame_);
    if (IsZoomed(hwnd)) {
        // Maximized: the place it is restored to, in the work area's
        // coordinates, as Windows keeps it.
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
    if (event->type() == QEvent::FontChange) {  // a new text size: the bar's height, and its buttons'
        setFixedHeight(theme::scaled(bar_height));
        for (QAbstractButton* button : findChildren<QAbstractButton*>()) {
            button->updateGeometry();
        }
    }
    QWidget::changeEvent(event);
}

}  // namespace vml::app
