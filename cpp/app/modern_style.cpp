#include "modern_style.h"

#include <QAbstractItemDelegate>
#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QColor>
#include <QComboBox>
#include <QGroupBox>
#include <QLineEdit>
#include <QModelIndex>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QPen>
#include <QPointF>
#include <QProxyStyle>
#include <QRect>
#include <QRectF>
#include <QScrollBar>
#include <QStyle>
#include <QStyleFactory>
#include <QStyleOption>
#include <QStyledItemDelegate>
#include <QWidget>

#include <algorithm>
#include <cmath>

#include "theme.h"

namespace vml::app::theme {

namespace {

// Fusion-based QProxyStyle for VML Modern: custom-paints checkboxes and radio
// buttons (Fusion's borders vanish on dark cards, and QSS omits checkmarks)
// and styles spin boxes and combo-box popups.
class ModernStyle : public QProxyStyle {
public:
    // Left text inset for spin boxes so they align with combo-box padding (2 + 5 = 1px border + 6px padding).
    static constexpr int spin_text_inset = 5;
    // Vertical gap between a combo box and its popup list (minus 1px border).
    static constexpr int list_gap = 3;

    ModernStyle() : QProxyStyle(QStyleFactory::create(QStringLiteral("fusion"))) {}

    // Tag untitled QGroupBoxes via dynamic property (QSS [title=""] doesn't match)
    // and inset QAbstractSpinBox line edits to match combo-box padding (#250).
    void polish(QWidget* widget) override {
        QProxyStyle::polish(widget);
        if (auto* box = qobject_cast<QGroupBox*>(widget)) {
            box->setProperty("vmlUntitled", box->title().isEmpty());
        }
        if (qobject_cast<QAbstractSpinBox*>(widget) != nullptr) {
            if (auto* edit = widget->findChild<QLineEdit*>(Qt::FindDirectChildrenOnly)) {
                edit->setTextMargins(spin_text_inset, 0, 0, 0);
            }
        }
    }

    using QProxyStyle::polish;

    // Scale checkbox and radio indicators with text_scale() (Fusion uses fixed sizes).
    int pixelMetric(PixelMetric metric, const QStyleOption* option, const QWidget* widget) const override {
        const int pixels = QProxyStyle::pixelMetric(metric, option, widget);
        switch (metric) {
        case PM_IndicatorWidth:
        case PM_IndicatorHeight:
        case PM_ExclusiveIndicatorWidth:
        case PM_ExclusiveIndicatorHeight:
            return static_cast<int>(std::lround(pixels * text_scale()));
        default:
            return pixels;
        }
    }

    // Customize combo-box popups lazily when first opened (#250):
    // - Replace Qt's built-in combo delegate with QStyledItemDelegate so QSS ::item rules apply.
    // - Make the popup window translucent/frameless/shadowless so rounded corners render cleanly.
    // - Widen the popup to fit its longest entry (required when SH_ComboBox_Popup == 0).
    // - Add `list_gap` spacing between the field and the popup.
    QRect subControlRect(ComplexControl control, const QStyleOptionComplex* option, SubControl sub,
                         const QWidget* widget) const override {
        QRect rect = QProxyStyle::subControlRect(control, option, sub, widget);
        auto* combo = const_cast<QComboBox*>(qobject_cast<const QComboBox*>(widget));
        if (control != CC_ComboBox || sub != SC_ComboBoxListBoxPopup || combo == nullptr) {
            return rect;
        }
        QAbstractItemDelegate* delegate = combo->itemDelegate();
        if (delegate != nullptr && (delegate->inherits("QComboBoxDelegate") || delegate->inherits("QComboMenuDelegate"))) {
            combo->setItemDelegate(new QStyledItemDelegate(combo));
            delete delegate;
        }
        QAbstractItemView* view = combo->view();
        QWidget* list_window = view->window();
        if (list_window != combo->window() && !list_window->testAttribute(Qt::WA_TranslucentBackground)) {
            list_window->setAttribute(Qt::WA_TranslucentBackground);
            list_window->setWindowFlags(list_window->windowFlags() | Qt::FramelessWindowHint |
                                        Qt::NoDropShadowWindowHint);
        }
        int widest = 0;
        for (int row = 0; row < combo->count(); ++row) {
            const QModelIndex index = combo->model()->index(row, combo->modelColumn(), combo->rootModelIndex());
            widest = std::max(widest, view->sizeHintForIndex(index).width());
        }
        int width = widest + 2 * view->frameWidth();
        if (combo->count() > combo->maxVisibleItems()) {
            width += view->verticalScrollBar()->sizeHint().width();
        }
        if (width > rect.width()) {
            if (option->direction == Qt::RightToLeft) {
                rect.setLeft(rect.right() + 1 - width);
            } else {
                rect.setWidth(width);
            }
        }
        return rect.adjusted(0, -list_gap, 0, list_gap);
    }

    // Jump sliders directly to left-click position (matching Windows style, #203).
    int styleHint(StyleHint hint, const QStyleOption* option, const QWidget* widget,
                  QStyleHintReturn* returned) const override {
        if (hint == SH_Slider_AbsoluteSetButtons) {
            return Qt::LeftButton;
        }
        if (hint == SH_Slider_PageSetButtons) {
            return Qt::NoButton;
        }
        // Open combo-box lists below the field rather than overlaying it (#250).
        if (hint == SH_ComboBox_Popup) {
            return 0;
        }
        return QProxyStyle::styleHint(hint, option, widget, returned);
    }

    void drawPrimitive(PrimitiveElement element, const QStyleOption* option, QPainter* painter,
                       const QWidget* widget) const override {
        const bool check = element == PE_IndicatorCheckBox || element == PE_IndicatorItemViewItemCheck;
        if (!check && element != PE_IndicatorRadioButton) {
            QProxyStyle::drawPrimitive(element, option, painter, widget);
            return;
        }
        const bool dark = is_dark();
        const bool enabled = (option->state & State_Enabled) != 0;
        const bool on = (option->state & State_On) != 0;
        const bool partial = (option->state & State_NoChange) != 0;
        const QColor accent = option->palette.color(QPalette::Accent);
        const QColor edge = modern_colour(enabled ? "border_strong" : "border", dark);
        const QColor field = modern_colour("field", dark);
        QRectF box = QRectF(option->rect).adjusted(0.5, 0.5, -0.5, -0.5);
        const qreal side = std::min(box.width(), box.height());
        box = QRectF(box.center().x() - side / 2, box.center().y() - side / 2, side, side);
        painter->save();
        painter->setRenderHint(QPainter::Antialiasing, true);
        const bool filled = (on || partial) && enabled;
        painter->setPen(QPen(filled ? accent : edge, 1.0));
        painter->setBrush(filled ? accent : field);
        if (check) {
            painter->drawRoundedRect(box, 3, 3);
            if (on || partial) {
                const QColor mark = !enabled             ? modern_colour("disabled", dark)
                                    : in_contrast_theme() ? option->palette.color(QPalette::HighlightedText)
                                                          : text_on(accent);
                painter->setPen(QPen(mark, std::max<qreal>(1.6, side / 8), Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
                painter->setBrush(Qt::NoBrush);
                if (partial) {
                    painter->drawLine(QPointF(box.left() + side * 0.28, box.center().y()),
                                      QPointF(box.right() - side * 0.28, box.center().y()));
                } else {
                    QPainterPath tick;
                    tick.moveTo(box.left() + side * 0.24, box.top() + side * 0.52);
                    tick.lineTo(box.left() + side * 0.43, box.top() + side * 0.70);
                    tick.lineTo(box.left() + side * 0.77, box.top() + side * 0.32);
                    painter->drawPath(tick);
                }
            }
        } else {
            painter->setBrush(field);
            painter->setPen(QPen(on && enabled ? accent : edge, on ? 1.6 : 1.0));
            painter->drawEllipse(box);
            if (on) {
                painter->setPen(Qt::NoPen);
                painter->setBrush(enabled ? accent : modern_colour("disabled", dark));
                const qreal dot = side * 0.5;
                painter->drawEllipse(QRectF(box.center().x() - dot / 2, box.center().y() - dot / 2, dot, dot));
            }
        }
        painter->restore();
    }
};

}  // namespace

QStyle* make_modern_style() { return new ModernStyle; }

}  // namespace vml::app::theme
