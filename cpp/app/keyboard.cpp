#include "keyboard.h"

#include <QAbstractButton>
#include <QApplication>
#include <QContextMenuEvent>
#include <QKeyEvent>
#include <QMenu>
#include <QPainter>
#include <QPushButton>
#include <QStackedWidget>
#include <QTabBar>
#include <QTimer>
#include <QToolButton>

#include <cstddef>
#include <optional>
#include <vector>


namespace vml::app::keyboard {

namespace {

// Keys that move the focus, or move within the focused control as the
// focus would: after one, the ring shows.
bool moves_focus(const QKeyEvent& key) {
    // With Ctrl, Tab and Page Up and Down switch tabs (Ctrl+Tab, Ctrl+PgDn):
    // where Qt then puts the focus is not where the keys moved it.
    if (key.modifiers() & (Qt::AltModifier | Qt::ControlModifier | Qt::MetaModifier)) {
        return false;
    }
    switch (key.key()) {
    case Qt::Key_Tab:
    case Qt::Key_Backtab:
    case Qt::Key_Up:
    case Qt::Key_Down:
    case Qt::Key_Left:
    case Qt::Key_Right:
    case Qt::Key_Home:
    case Qt::Key_End:
    case Qt::Key_PageUp:
    case Qt::Key_PageDown:
        return true;
    default:
        return false;
    }
}

// Whether the ring goes around `widget` when it has the focus: not in a menu
// or a combo box's open list, which mark their own current item.
bool ringed(const QWidget& widget) {
    const QWidget* window = widget.window();
    return qobject_cast<const QMenu*>(window) == nullptr && !window->inherits("QComboBoxPrivateContainer");
}

// Whether Tab could stop at `widget`, as QWidget::focusNextPrevChild has it.
bool takes_tab(const QWidget& widget) {
    return (widget.focusPolicy() & Qt::TabFocus) == Qt::TabFocus && widget.focusProxy() == nullptr &&
           widget.isEnabled() && widget.isVisible() && qobject_cast<const FocusRing*>(&widget) == nullptr;
}

// A focus Qt moved on by itself, from a control disabled, hidden or deleted
// while focused (a Clear button with nothing left to clear): to the next
// control in the window's Tab order, wherever that is (BD-rate's Anchor
// Clear sent it to the Test card's Name, the Test's to Group by), or to none.
struct Forced {
    QPointer<QWidget> from;
    std::vector<QPointer<QWidget>> ancestors;  // the control's parent up to its window
    std::vector<QPointer<QWidget>> chain;      // the window's Tab order then
    std::ptrdiff_t at = -1;                    // the control's place in it, if there
    // The controls before it in the Tab order, the nearest first, as they
    // were when it took the focus: one deleted has left the order already.
    std::vector<QPointer<QWidget>> before;
    QPointer<QWidget> to;                      // where Qt moved it
    bool to_none = false;
    bool ringed = false;  // the control had the ring
};

// Where the focus goes instead: the nearest control in the same card or
// section (the innermost of the control's containers with one Tab stops
// at), the one before it in the Tab order, or after it if it was the first;
// a container that takes the focus itself (a table whose cell's button was
// deleted) when the control is gone. Never out of its tab's page, and none
// when the page itself went (a tab switch, which places the focus itself).
QWidget* nearest(const Forced& forced) {
    bool first = true;
    for (const QPointer<QWidget>& container : forced.ancestors) {
        if (container.isNull() || !container->isVisible()) {
            continue;
        }
        if (first && qobject_cast<QStackedWidget*>(container.data()) != nullptr) {
            return nullptr;  // the page holding it was switched away
        }
        first = false;
        QWidget* before = nullptr;
        QWidget* after = nullptr;
        for (std::ptrdiff_t index = 0; index < std::ssize(forced.chain); ++index) {
            QWidget* widget = forced.chain[static_cast<std::size_t>(index)];
            if (widget == nullptr || widget == forced.from || widget == container || !container->isAncestorOf(widget) ||
                widget->window() != container->window() || !takes_tab(*widget)) {
                continue;
            }
            if (forced.at >= 0 && index < forced.at) {
                before = widget;
            } else if (after == nullptr) {
                after = widget;
            }
        }
        if (forced.at < 0) {
            for (const QPointer<QWidget>& widget : forced.before) {
                if (!widget.isNull() && container->isAncestorOf(widget) && takes_tab(*widget)) {
                    return widget;
                }
            }
            if (takes_tab(*container)) {
                return container;
            }
        }
        if (before != nullptr || after != nullptr) {
            return before != nullptr ? before : after;
        }
        if (container->isWindow() || qobject_cast<QStackedWidget*>(container->parentWidget()) != nullptr) {
            return nullptr;  // nothing left on the page: Qt's choice stands
        }
    }
    return nullptr;
}

class FocusFollower : public QObject {
public:
    explicit FocusFollower(QObject* parent) : QObject(parent) {}

    bool visible = false;

    void queue() {
        if (!queued_) {
            queued_ = true;
            QTimer::singleShot(0, this, [this] {
                queued_ = false;
                update_rings();
            });
        }
    }

    // The ring where the focus is, while it is visible; every other window's
    // hidden.
    void update_rings() {
        QWidget* focus = QApplication::focusWidget();
        const bool wanted = shown() && focus->isVisible() && ringed(*focus);
        std::erase_if(rings_, [](const QPointer<FocusRing>& ring) { return ring.isNull(); });
        FocusRing* shown = nullptr;
        if (wanted) {
            for (const QPointer<FocusRing>& ring : rings_) {
                if (ring->parentWidget() == focus->window()) {
                    shown = ring;
                }
            }
            if (shown == nullptr) {
                shown = new FocusRing(focus->window());
                rings_.emplace_back(shown);
            }
            shown->follow(focus);
        }
        for (const QPointer<FocusRing>& ring : rings_) {
            if (ring != shown) {
                ring->follow(nullptr);
            }
        }
    }

    // Whether the ring is wanted where the focus is: on, and the focus on the
    // control the keys chose.
    bool shown() const {
        QWidget* focus = QApplication::focusWidget();
        return visible && focus != nullptr && focus == chosen_;
    }

    // The ring on (or off) for the focus as it is now.
    void show_for_focus(bool on) {
        visible = on;
        chosen_ = on ? QApplication::focusWidget() : nullptr;
        update_rings();
    }

    FocusRing* ring_in(const QWidget* window) const {
        for (const QPointer<FocusRing>& ring : rings_) {
            if (!ring.isNull() && ring->parentWidget() == window) {
                return ring;
            }
        }
        return nullptr;
    }

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        switch (event->type()) {
        case QEvent::KeyPress: {
            const auto* key = static_cast<QKeyEvent*>(event);
            if (watched != QApplication::focusWidget()) {
                break;  // the same key on its way up to the focus's parents
            }
            if (moves_focus(*key)) {
                if (key->key() == Qt::Key_Tab || key->key() == Qt::Key_Backtab) {
                    visible = true;  // the control it moves to is chosen as it gets the focus (FocusIn)
                    queue();
                } else {
                    // An arrow or paging key shows the ring only if it moved
                    // the focus, seen once the key has been handled: one a
                    // panel takes for itself (Video Compare's arrows switch
                    // the test video) leaves a clicked control unringed, and
                    // Space there still plays.
                    QTimer::singleShot(0, this, [this, before = QPointer<QWidget>(QApplication::focusWidget())] {
                        if (QApplication::focusWidget() != before) {
                            visible = true;
                            chosen_ = QApplication::focusWidget();
                            queue();
                        }
                    });
                }
            }
            if (shown() && press_with_enter(*key)) {
                return true;
            }
#ifndef Q_OS_WIN
            if (open_menu_with_keys(*key)) {
                return true;
            }
#endif
            break;
        }
        case QEvent::MouseButtonPress:
        case QEvent::MouseButtonDblClick:
        case QEvent::TouchBegin:
            if (visible) {
                visible = false;
                queue();
            }
            break;
        case QEvent::FocusOut:
            note_forced(watched, static_cast<QFocusEvent*>(event)->reason());
            break;
        case QEvent::FocusIn: {
            const Qt::FocusReason reason = static_cast<QFocusEvent*>(event)->reason();
            // Moved to by Tab, Shift+Tab or a mnemonic: the control the keys
            // chose. Any other move (Qt handing the focus to a page a tab
            // switch shows, or on from a control disabled or hidden, which
            // Qt does as a Tab) is not.
            const bool forced = forced_.has_value() && forced_->to == watched;
            if (!forced &&
                (reason == Qt::TabFocusReason || reason == Qt::BacktabFocusReason || reason == Qt::ShortcutFocusReason)) {
                visible = true;
                if (watched->isWidgetType()) {
                    chosen_ = static_cast<QWidget*>(watched);
                }
            }
            if (watched->isWidgetType() && watched == QApplication::focusWidget()) {
                note_before(static_cast<QWidget*>(watched));
            }
            queue();
            break;
        }
        case QEvent::Show:
        case QEvent::Move:
        case QEvent::Resize:
        case QEvent::Hide:
        case QEvent::LayoutRequest:
            // The focused control, or what holds it (a page scrolled), moved.
            if (visible && watched->isWidgetType()) {
                QWidget* focus = QApplication::focusWidget();
                auto* widget = static_cast<QWidget*>(watched);
                if (focus != nullptr && (widget == focus || widget->isAncestorOf(focus)) &&
                    qobject_cast<FocusRing*>(widget) == nullptr) {
                    queue();
                }
            }
            break;
        default:
            break;
        }
        return QObject::eventFilter(watched, event);
    }

private:
    // The focus leaving `watched`: if Qt moved it on because the control can
    // no longer have it, noted, and settled once the event that did it is
    // handled (settle_forced). Qt sends it as Tab (disabled, hidden) or as
    // none (deleted, or a container of it disabled): the focus then on the
    // next control in the window's Tab order, or on none.
    void note_forced(QObject* watched, Qt::FocusReason reason) {
        if (!watched->isWidgetType() ||
            (reason != Qt::TabFocusReason && reason != Qt::BacktabFocusReason && reason != Qt::OtherFocusReason)) {
            return;
        }
        auto* from = static_cast<QWidget*>(watched);
        QWidget* now = QApplication::focusWidget();
        QWidget* window = from->window();
        const bool lost = !from->isEnabled() || !from->isVisible() || (reason == Qt::OtherFocusReason && now == nullptr);
        // Not a window closing (a dialog, a popup): the focus goes back to
        // the window under it, as it should.
        if (!lost || !window->isVisible() || (now != nullptr && now->window() != window)) {
            return;
        }
        if (forced_.has_value() && !forced_->to_none && forced_->to == from) {
            // On again from where Qt had just put it (that one disabled too).
            forced_->to = now;
            forced_->to_none = now == nullptr;
            return;
        }
        Forced forced;
        forced.from = from;
        for (QWidget* parent = from->parentWidget(); parent != nullptr; parent = parent->parentWidget()) {
            forced.ancestors.emplace_back(parent);
            if (parent->isWindow()) {
                break;
            }
        }
        QWidget* widget = window;
        do {
            if (widget == from) {
                forced.at = std::ssize(forced.chain);
            }
            forced.chain.emplace_back(widget);
            widget = widget->nextInFocusChain();
        } while (widget != nullptr && widget != window);
        if (focus_ == from) {
            forced.before = before_focus_;
        }
        forced.to = now;
        forced.to_none = now == nullptr;
        forced.ringed = visible && chosen_ == from;
        const bool queued = forced_.has_value();
        forced_ = std::move(forced);
        if (!queued) {
            QTimer::singleShot(0, this, [this] { settle_forced(); });
        }
    }

    // The controls before `focus` in the Tab order, for when it is deleted:
    // a row's, past the row's other controls deleted with it.
    void note_before(QWidget* focus) {
        constexpr int kept = 16;
        focus_ = focus;
        before_focus_.clear();
        QWidget* widget = focus->previousInFocusChain();
        while (widget != nullptr && widget != focus && std::ssize(before_focus_) < kept) {
            before_focus_.emplace_back(widget);
            if (widget->isWindow()) {
                break;
            }
            widget = widget->previousInFocusChain();
        }
    }

    // The focus Qt moved on by itself given to the nearest control in the
    // same card instead (nearest), ringed if the control it left was. Not if
    // it has moved since (a tab switch, a panel rebuilt giving it back to
    // the same row, the user), or the control it left can have it again.
    void settle_forced() {
        if (!forced_.has_value()) {
            return;
        }
        const Forced forced = std::move(*forced_);
        forced_.reset();
        QWidget* now = QApplication::focusWidget();
        if (forced.to_none ? now != nullptr : (forced.to.isNull() || now != forced.to)) {
            return;
        }
        if (!forced.from.isNull() && forced.from->isEnabled() && forced.from->isVisible()) {
            return;
        }
        QWidget* place = nearest(forced);
        if (place == nullptr) {
            place = now;  // Qt's choice stands
        } else if (place != now) {
            place->setFocus(Qt::OtherFocusReason);
        }
        if (forced.ringed && place != nullptr) {
            visible = true;
            chosen_ = place;
        }
        update_rings();
    }

    // Shift+F10 and the menu key open the focused control's context menu
    // (the graphs', the tables', the Save buttons'). Windows sends both keys
    // as a context menu event of its own; Qt on other systems makes one from
    // the menu key only, which a Mac keyboard does not have. And on macOS the
    // menu key gives a menu only to a control that leaves the key alone: a
    // table takes it, as a key with text, for its type-to-find (Linux sends
    // the menu key's event beside the key, so it is left to Qt there). So the
    // event is sent here, placed where Qt places a keyboard menu: at the
    // control's text cursor, or its middle. On its way up the parents as any
    // context menu event is, to the first that has a menu. A held key's
    // repeats are taken, for no more menus.
    static bool open_menu_with_keys(const QKeyEvent& key) {
        QWidget* focus = QApplication::focusWidget();
        const bool shift_f10 =
            key.key() == Qt::Key_F10 && (key.modifiers() & ~Qt::KeypadModifier) == Qt::ShiftModifier;
#ifdef Q_OS_MACOS
        // The menu key by its key code too (kVK_ContextualMenu): sent without
        // a character, as macOS 15's context menu key, Qt names it no key it
        // knows (16, with the text U+0010) rather than Qt::Key_Menu.
        constexpr quint32 mac_menu_key_code = 110;
        const bool menu_key = key.key() == Qt::Key_Menu || key.nativeVirtualKey() == mac_menu_key_code;
#else
        const bool menu_key = false;
#endif
        if ((!shift_f10 && !menu_key) || focus == nullptr) {
            return false;
        }
        if (key.isAutoRepeat()) {
            return true;
        }
        const QPoint at = focus->inputMethodQuery(Qt::ImCursorRectangle).toRect().center();
        QContextMenuEvent menu(QContextMenuEvent::Keyboard, at, focus->mapToGlobal(at), key.modifiers());
        QApplication::sendEvent(focus, &menu);
        return true;
    }

    // Enter on a focused button presses it, as Space does, in a dialog too
    // (as on Windows, where Enter presses the button with the focus): only
    // while the ring shows, so after a click, or with the focus on a box,
    // Enter stays the dialog's default button's (Qt's own).
    static bool press_with_enter(const QKeyEvent& key) {
        if ((key.key() != Qt::Key_Return && key.key() != Qt::Key_Enter) ||
            (key.modifiers() & ~Qt::KeypadModifier) != Qt::NoModifier || key.isAutoRepeat()) {
            return false;
        }
        auto* button = qobject_cast<QAbstractButton*>(QApplication::focusWidget());
        if (button == nullptr || !button->isEnabled() ||
            (qobject_cast<QPushButton*>(button) == nullptr && qobject_cast<QToolButton*>(button) == nullptr)) {
            return false;
        }
        button->click();  // pressed, then clicked: a button opening a panel on its press opens it
        return true;
    }

    bool queued_ = false;
    std::vector<QPointer<FocusRing>> rings_;
    // The control the keys last moved the focus to (Tab, an arrow, a
    // mnemonic). The ring, and Enter and Video Compare's Space pressing a
    // button, are for it alone: not for one Qt then moved the focus to
    // itself, as to the first control of a page a tab switch shows (Video
    // Compare's previous-video button, after Ctrl+4).
    QPointer<QWidget> chosen_;
    std::optional<Forced> forced_;  // a move Qt made by itself, until settled
    QPointer<QWidget> focus_;       // the focus, and the controls before it (note_before)
    std::vector<QPointer<QWidget>> before_focus_;
};

FocusFollower* follower = nullptr;

}  // namespace

void install() {
    if (follower != nullptr || qApp == nullptr) {
        return;
    }
    follower = new FocusFollower(qApp);
    qApp->installEventFilter(follower);
    QObject::connect(qApp, &QApplication::focusChanged, follower, [] { follower->queue(); });
}

bool focus_visible() { return follower != nullptr && follower->shown(); }

void set_focus_visible(bool visible) {
    if (follower != nullptr) {
        follower->show_for_focus(visible);
    }
}

FocusRing* ring_in(QWidget* window) { return follower != nullptr ? follower->ring_in(window) : nullptr; }

FocusRing::FocusRing(QWidget* window) : QWidget(window) {
    setObjectName(QStringLiteral("focusRing"));
    setAttribute(Qt::WA_TransparentForMouseEvents);
    setFocusPolicy(Qt::NoFocus);
    hide();
}

void FocusRing::follow(QWidget* target) {
    if (target_ != target) {
        if (auto* bar = qobject_cast<QTabBar*>(target_.data())) {
            disconnect(bar, nullptr, this, nullptr);
        }
        target_ = target;
        // A tab bar's ring is around its current tab, which the arrows change.
        if (auto* bar = qobject_cast<QTabBar*>(target)) {
            connect(bar, &QTabBar::currentChanged, this, [this] { follow(target_); });
        }
    }
    QRect area;
    if (target != nullptr) {
        // Only the part shown: a control half scrolled out of its page has
        // its ring around the half on screen.
        area = target->visibleRegion().boundingRect();
        if (auto* bar = qobject_cast<QTabBar*>(target); bar != nullptr && bar->currentIndex() >= 0) {
            area = area.intersected(bar->tabRect(bar->currentIndex()));
        }
    }
    if (area.isEmpty()) {
        hide();
        return;
    }
    const QRect drawn(target->mapTo(parentWidget(), area.topLeft()), area.size());
    if (isVisible() && drawn == drawn_) {
        // Where it is already: not raised and painted again each time a
        // parent moves or lays out (each frame of Video Compare playing).
        return;
    }
    drawn_ = drawn;
    const int out = gap + width;
    setGeometry(drawn_.adjusted(-out, -out, out, out));
    raise();
    show();
    update();
}

void FocusRing::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing);
    QPen pen(QApplication::palette().color(QPalette::Accent), width);
    painter.setPen(pen);
    painter.setBrush(Qt::NoBrush);
    // The pen centred on a line half its width inside the edge; the corners
    // round as the controls' do (6 px), widened by the gap.
    const qreal inset = width / 2.0;
    const QRectF line = QRectF(rect()).adjusted(inset, inset, -inset, -inset);
    const qreal radius = 6 + gap + inset;
    painter.drawRoundedRect(line, radius, radius);
}

}  // namespace vml::app::keyboard
