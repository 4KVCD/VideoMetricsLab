#include "combo_behaviour.h"

#include <QApplication>
#include <QComboBox>
#include <QCursor>
#include <QEvent>
#include <QHelpEvent>
#include <QObject>
#include <QPalette>
#include <QPointer>
#include <QRect>
#include <QString>
#include <QStyle>
#include <QStyleOption>
#include <QStylePainter>
#include <QTextDocument>
#include <QToolTip>

#include <algorithm>

#include "theme.h"

namespace vml::app::theme {

namespace {

// A drop-down the pointer is over: marked (vmlHover), so that the style
// sheet lights its chevron wherever on it the pointer is. The sheet's own
// :hover on the arrow is only the arrow's, and a :hover on the box itself
// names the box's state, not the arrow's (Qt joins a selector's states).
// One box at a time. Its own Leave does not always come (its open list
// takes the mouse; seen on the test VM: a box chosen from stayed lit), so
// the mark also goes when the pointer enters any other widget and is not
// on the box, or the box is hidden.
class ComboHover : public QObject {
public:
    using QObject::QObject;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        // Every event in the app passes here: the type, the cheapest test, first.
        const QEvent::Type type = event->type();
        if (type == QEvent::Enter) {
            if (auto* combo = qobject_cast<QComboBox*>(watched)) {
                mark(combo);
            } else if (marked_ != nullptr && !pointer_on(*marked_)) {
                mark(nullptr);
            }
        } else if ((type == QEvent::Leave || type == QEvent::Hide) && watched == marked_) {
            mark(nullptr);
        }
        return QObject::eventFilter(watched, event);
    }

private:
    static bool pointer_on(const QComboBox& combo) {
        return combo.isVisible() && combo.rect().contains(combo.mapFromGlobal(QCursor::pos()));
    }
    static void set_mark(QComboBox* combo, bool over) {
        if (combo == nullptr || combo->property("vmlHover").toBool() == over) {
            return;
        }
        combo->setProperty("vmlHover", over);
        // A property selector is read when the box is polished.
        combo->style()->unpolish(combo);
        combo->style()->polish(combo);
        combo->update();
    }
    void mark(QComboBox* combo) {
        if (combo != marked_) {
            set_mark(marked_, false);
            marked_ = combo;
        }
        set_mark(combo, true);
    }

    QPointer<QComboBox> marked_;
};

// QComboBox::initStyleOption, which is protected: the option its own
// paintEvent draws with.
struct ComboOption : QComboBox {
    using QComboBox::initStyleOption;
};

QStyleOptionComboBox combo_option(const QComboBox& combo) {
    QStyleOptionComboBox option;
    const auto init = &ComboOption::initStyleOption;  // QComboBox's own member
    (combo.*init)(&option);
    return option;
}

// Whether `combo` shows its placeholder: nothing chosen.
bool shows_placeholder(const QComboBox& combo) {
    return combo.currentIndex() < 0 && !combo.placeholderText().isEmpty();
}

// The whole text `combo`'s field shows: its choice's, or its placeholder.
QString combo_whole_text(const QComboBox& combo, const QStyleOptionComboBox& option) {
    return shows_placeholder(combo) ? combo.placeholderText() : option.currentText;
}

// The room for a drop-down's text in its field, as Qt draws it there
// (CE_ComboBoxLabel): the edit field, less the icon before the text.
int combo_text_room(const QComboBox& combo, const QStyleOptionComboBox& option) {
    const QRect field =
        combo.style()->subControlRect(QStyle::CC_ComboBox, &option, QStyle::SC_ComboBoxEditField, &combo);
    return field.width() - (option.currentIcon.isNull() ? 0 : option.iconSize.width() + 4);
}

// The text `combo`'s field shows with `option`: cut with "…" to its room.
QString field_text(const QComboBox& combo, const QStyleOptionComboBox& option) {
    const QString whole = combo_whole_text(combo, option);
    if (combo.isEditable()) {
        return whole;
    }
    return combo.fontMetrics().elidedText(whole, Qt::ElideRight, std::max(0, combo_text_room(combo, option)));
}

// A drop-down too narrow for its text (a layout squeezed it below its own
// width, a longer language, a larger text size) shows it cut with "…", and
// whole in its tooltip, above the tooltip it has. Qt only clips it at the
// field's edge, with no sign that anything is missing. Only such a box is
// drawn here, as QComboBox::paintEvent draws it, with the shorter text;
// every other is left to Qt. An editable one's text is its line edit's.
class ComboText : public QObject {
public:
    using QObject::QObject;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        // Every event in the app passes here: the type, the cheapest test, first.
        const QEvent::Type type = event->type();
        if (type != QEvent::Paint && type != QEvent::ToolTip) {
            return QObject::eventFilter(watched, event);
        }
        auto* combo = qobject_cast<QComboBox*>(watched);
        if (combo == nullptr || combo->isEditable()) {
            return QObject::eventFilter(watched, event);
        }
        QStyleOptionComboBox option = combo_option(*combo);
        const QString whole = combo_whole_text(*combo, option);
        const QString shown = field_text(*combo, option);
        if (shown == whole) {
            return QObject::eventFilter(watched, event);
        }
        if (type == QEvent::ToolTip) {
            // Its own tooltip may be rich text (a long one is wrapped as it
            // is set): the whole text then joins it as a paragraph.
            const QString own = combo->toolTip();
            const QString tip = own.isEmpty()              ? whole
                                : Qt::mightBeRichText(own) ? Qt::convertFromPlainText(whole) + own
                                                           : whole + QStringLiteral("\n\n") + own;
            QToolTip::showText(static_cast<QHelpEvent*>(event)->globalPos(), tip, combo, QRect(),
                               combo->toolTipDuration());
            return true;
        }
        // QComboBox::paintEvent's steps, with the text cut.
        QStylePainter painter(combo);
        painter.setPen(combo->palette().color(QPalette::Text));
        painter.drawComplexControl(QStyle::CC_ComboBox, option);
        if (shows_placeholder(*combo)) {
            option.palette.setBrush(QPalette::ButtonText, option.palette.placeholderText());
        }
        option.currentText = shown;
        painter.drawControl(QStyle::CE_ComboBoxLabel, option);
        return true;
    }
};

}  // namespace

void install_combo_behaviour() {
    qApp->installEventFilter(new ComboHover(qApp));
    qApp->installEventFilter(new ComboText(qApp));
}

QString combo_field_text(const QComboBox& combo) { return field_text(combo, combo_option(combo)); }

}  // namespace vml::app::theme
