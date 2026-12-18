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

// Returns true for unmodified navigation keys that should reveal the focus ring.
bool moves_focus(const QKeyEvent& key) {
    // Ctrl+Tab / Ctrl+PgDn switch tabs rather than moving widget focus directly.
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

// Excludes menus and combo popups, which already highlight their active item.
bool ringed(const QWidget& widget) {
    const QWidget* window = widget.window();
    return qobject_cast<const QMenu*>(window) == nullptr && !window->inherits("QComboBoxPrivateContainer");
}

// Mirrors QWidget::focusNextPrevChild's eligibility check for Tab focus.
bool takes_tab(const QWidget& widget) {
    return (widget.focusPolicy() & Qt::TabFocus) == Qt::TabFocus && widget.focusProxy() == nullptr &&
           widget.isEnabled() && widget.isVisible() && qobject_cast<const FocusRing*>(&widget) == nullptr;
}

// Snapshot of a forced focus departure (widget disabled, hidden, or deleted)
// captured so settle_forced() can redirect focus to a nearby control in the same card.
struct Forced {
    QPointer<QWidget> from;
    std::vector<QPointer<QWidget>> ancestors;  // Parent chain up to the window.
    std::vector<QPointer<QWidget>> chain;      // Window focus chain at FocusOut time.
    std::ptrdiff_t at = -1;                    // Index of `from` in `chain`, if still present.
    // Preceding focus-chain widgets captured at FocusIn (used when `from` was deleted).
    std::vector<QPointer<QWidget>> before;
    QPointer<QWidget> to;                      // Widget Qt moved focus to.
    bool to_none = false;
    bool ringed = false;  // Whether `from` had the focus ring visible.
};

// Finds the nearest Tab-focusable sibling within the innermost visible ancestor
// container (preferring the control before `from`, else after, or the container
// itself if `from` was deleted). Stops at QStackedWidget page boundaries so
// tab switches are left to the tab widget's own focus logic.
QWidget* nearest(const Forced& forced) {
    bool first = true;
    for (const QPointer<QWidget>& container : forced.ancestors) {
        if (container.isNull() || !container->isVisible()) {
            continue;
        }
        if (first && qobject_cast<QStackedWidget*>(container.data()) != nullptr) {
            return nullptr;  // Containing stacked page was switched away.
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
            return nullptr;  // Nothing focusable left on this page; keep Qt's choice.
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

    // Shows the ring on the active window's focused widget and hides all others.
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

    // True when keyboard focus mode is active and focus is still on the keyboard-chosen widget.
    bool shown() const {
        QWidget* focus = QApplication::focusWidget();
        return visible && focus != nullptr && focus == chosen_;
    }

    // Explicitly enables/disables the ring for the currently focused widget.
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
                break;  // Ignore key events bubbling up to ancestors.
            }
            if (moves_focus(*key)) {
                if (key->key() == Qt::Key_Tab || key->key() == Qt::Key_Backtab) {
                    visible = true;  // Target widget will be recorded in FocusIn.
                    queue();
                } else {
                    // Only show the ring for arrow/page keys if they actually moved focus
                    // (e.g. Video Compare arrows switch videos without changing focus).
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
            // Record keyboard-driven focus arrivals (Tab/Backtab/mnemonic), excluding
            // forced jumps from disabled/hidden controls.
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
            // Reposition ring if the focused widget or any of its ancestors moved/resized.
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
    // Captures a forced FocusOut when a focused widget is disabled, hidden, or
    // deleted, and schedules settle_forced() on the next event-loop tick.
    void note_forced(QObject* watched, Qt::FocusReason reason) {
        if (!watched->isWidgetType() ||
            (reason != Qt::TabFocusReason && reason != Qt::BacktabFocusReason && reason != Qt::OtherFocusReason)) {
            return;
        }
        auto* from = static_cast<QWidget*>(watched);
        QWidget* now = QApplication::focusWidget();
        QWidget* window = from->window();
        const bool lost = !from->isEnabled() || !from->isVisible() || (reason == Qt::OtherFocusReason && now == nullptr);
        // Ignore window/dialog/popup closes where focus naturally returns to the parent window.
        if (!lost || !window->isVisible() || (now != nullptr && now->window() != window)) {
            return;
        }
        if (forced_.has_value() && !forced_->to_none && forced_->to == from) {
            // Chained disable/hide: update the landing widget without losing the original `from`.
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

    // Records up to 16 widgets preceding `focus` in the focus chain so deletion
    // of a whole row can still fall back to an earlier surviving control.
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

    // Redirects a forced focus move to nearest(forced) unless focus already moved
    // elsewhere or the original widget became focusable again.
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
            place = now;  // Keep Qt's fallback choice.
        } else if (place != now) {
            place->setFocus(Qt::OtherFocusReason);
        }
        if (forced.ringed && place != nullptr) {
            visible = true;
            chosen_ = place;
        }
        update_rings();
    }

    // Synthesizes a QContextMenuEvent for Shift+F10 (and macOS kVK_ContextualMenu)
    // on non-Windows platforms where Qt does not emit one automatically.
    static bool open_menu_with_keys(const QKeyEvent& key) {
        QWidget* focus = QApplication::focusWidget();
        const bool shift_f10 =
            key.key() == Qt::Key_F10 && (key.modifiers() & ~Qt::KeypadModifier) == Qt::ShiftModifier;
#ifdef Q_OS_MACOS
        // macOS 15's context menu key (kVK_ContextualMenu = 110) arrives with unknown Qt::Key.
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

    // Activates a keyboard-focused QPushButton/QToolButton on Enter (only while
    // the ring is visible, so dialogs keep their default-button Enter behavior otherwise).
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
        button->click();  // Emits pressed() then clicked(), opening press-triggered popups too.
        return true;
    }

    bool queued_ = false;
    std::vector<QPointer<FocusRing>> rings_;
    // The widget explicitly reached via keyboard navigation; prevents programmatic
    // or tab-switch focus moves from inheriting the ring.
    QPointer<QWidget> chosen_;
    std::optional<Forced> forced_;
    QPointer<QWidget> focus_;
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
        // Track the active tab rect for QTabBar targets.
        if (auto* bar = qobject_cast<QTabBar*>(target)) {
            connect(bar, &QTabBar::currentChanged, this, [this] { follow(target_); });
        }
    }
    QRect area;
    if (target != nullptr) {
        // Clip to the visible portion of scrolled controls.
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
        // Skip redundant raise/repaint when the target geometry did not change.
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
    // Inset stroke by half the pen width; match 6 px control corner radius + gap.
    const qreal inset = width / 2.0;
    const QRectF line = QRectF(rect()).adjusted(inset, inset, -inset, -inset);
    const qreal radius = 6 + gap + inset;
    painter.drawRoundedRect(line, radius, radius);
}

}  // namespace vml::app::keyboard
