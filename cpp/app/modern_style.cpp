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

// VML Modern's style: Fusion, with its tick boxes and radio buttons drawn in
// Modern's colours. Fusion draws their edge darker than the window, which
// all but vanishes on Modern's dark cards; a style sheet that drew them
// would draw them without their tick. The rest is Fusion's, under the
// application's style sheet.
class ModernStyle : public QProxyStyle {
public:
    // A spin box's text from its left edge: with the text box's own 2, the
    // sheet's border and padding (1 + 6), as a drop-down's text.
    static constexpr int spin_text_inset = 5;
    // The open list's distance from its field, less one (the border row).
    static constexpr int list_gap = 3;

    ModernStyle() : QProxyStyle(QStyleFactory::create(QStringLiteral("fusion"))) {}

    // A group box without a title is marked (vmlUntitled), so the sheet
    // leaves it no room for one: a style sheet's [title=""] matches none.
    void polish(QWidget* widget) override {
        QProxyStyle::polish(widget);
        if (auto* box = qobject_cast<QGroupBox*>(widget)) {
            box->setProperty("vmlUntitled", box->title().isEmpty());
        }
        // A spin box's text inset as a drop-down's (the sheet's padding):
        // Qt's style sheet places a spin box's text box at its left edge,
        // padding or not, and the text box takes the spin box's rules, so
        // the sheet cannot pad it. Issue #250.
        if (qobject_cast<QAbstractSpinBox*>(widget) != nullptr) {
            if (auto* edit = widget->findChild<QLineEdit*>(Qt::FindDirectChildrenOnly)) {
                edit->setTextMargins(spin_text_inset, 0, 0, 0);
            }
        }
    }

    using QProxyStyle::polish;

    // Tick boxes and radio buttons at the text's size (text_scale), as
    // their labels are: Fusion's are a fixed size.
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

    // A drop-down's open list (issue #250). QComboBox asks for this rect as
    // it opens the list, once the list exists and before it measures its
    // rows or makes its window: the list is made as the sheet draws it here,
    // when it is first opened, rather than for every drop-down as the
    // window is built (Qt makes a list only when it is needed).
    // - Its rows drawn by a QStyledItemDelegate: Qt's own row painters
    //   ignore the sheet's ::item rules (padding, a rounded hover and
    //   selection). Only Qt's own is replaced, not one the app set.
    // - Its window see-through, so that the list's rounded corners show, and
    //   without Windows' square shadow behind them: fixed when the window is
    //   made (setWindowFlags makes it again if it was, for a list opened
    //   before the style sheet came). Frameless too: only then does Qt make
    //   a Windows window see-through.
    // - At least as wide as its longest entry, as Fusion's was: a field
    //   narrower than an entry shows it in full when opened. QComboBox widens
    //   the list only for Fusion's kind of list (SH_ComboBox_Popup), and
    //   otherwise takes this rect's width, the field's.
    // - A little space between the field and the list, below it or above:
    //   QComboBox opens the list at this rect's bottom (or top), on the
    //   field's border row.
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

    // A left click on a slider jumps there, as in Windows' own style;
    // Fusion's pages toward it (by the page step, 10 frames on Video
    // Compare's timeline) and jumps only on a middle click. Issue #203.
    int styleHint(StyleHint hint, const QStyleOption* option, const QWidget* widget,
                  QStyleHintReturn* returned) const override {
        if (hint == SH_Slider_AbsoluteSetButtons) {
            return Qt::LeftButton;
        }
        if (hint == SH_Slider_PageSetButtons) {
            return Qt::NoButton;
        }
        // A drop-down's list opens below the field, which stays in view,
        // rather than over it (Fusion's, as on macOS). Issue #250.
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

bool is_modern_style(const QStyle* style) { return dynamic_cast<const ModernStyle*>(style) != nullptr; }

}  // namespace vml::app::theme
