#include "label_widgets.h"

#include <QAbstractItemView>
#include <QAbstractSpinBox>
#include <QHelpEvent>
#include <QPalette>
#include <QSize>
#include <QStringList>
#include <QToolTip>
#include <QWheelEvent>
#include <QWidgetAction>
#include <QTextDocument>
#include <QApplication>
#include <QComboBox>
#include <QContextMenuEvent>
#include <QCursor>
#include <QCoreApplication>
#include <QDragEnterEvent>
#include <QDragLeaveEvent>
#include <QDragMoveEvent>
#include <QDropEvent>
#include <QFileInfo>
#include <QFocusEvent>
#include <QFrame>
#include <QHBoxLayout>
#include <QIcon>
#include <QImage>
#include <QItemSelectionModel>
#include <QKeyEvent>
#include <QMenu>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPointer>
#include <QAccessibleWidget>
#include <QPainterPath>
#include <QPaintEvent>
#include <QPixmap>
#include <QPen>
#include <QStyleOptionSlider>
#include <QResizeEvent>
#include <QScrollBar>
#include <QShowEvent>
#include <QSizePolicy>
#include <QStyle>
#include <QStandardItemModel>
#include <QStyleOption>
#include <QStyleOptionButton>
#include <QStyleOptionHeader>
#include <QTabBar>
#include <QTimer>
#include <QToolButton>
#include <QTableView>
#include <QUrl>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <utility>

#include "app_dialog.h"
#include "theme.h"

namespace vml::app {

WrappingLabel::WrappingLabel(QWidget* parent) : QLabel(parent) {
    setTextFormat(Qt::PlainText);
    setWordWrap(true);
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
    fit_height(true);
}

void WrappingLabel::set_text(const QString& text, const QString& tooltip) {
    if (text != QLabel::text()) {
        QLabel::setText(text);
        fit_height(false);
    }
    setToolTip(tooltip);
}

namespace {
constexpr char16_t no_break_space = 0x00A0;
constexpr char16_t word_joiner = 0x2060;  // invisible; no line break on either side
}  // namespace

QString WrappingLabel::unbroken(QString text) {
    return unhyphenated(text.replace(QLatin1Char(' '), QChar(no_break_space)));
}

QString WrappingLabel::unhyphenated(QString text) {
    return text.replace(QLatin1Char('-'), QString(QLatin1Char('-')) + QChar(word_joiner));
}

QString WrappingLabel::full_text() const {
    QString text = QLabel::text();
    if (textFormat() == Qt::RichText) {  // its words, without the markup
        QTextDocument document;
        document.setHtml(text);
        text = document.toPlainText();
    }
    return text.replace(QChar(no_break_space), QLatin1Char(' ')).remove(QChar(word_joiner));
}

void WrappingLabel::clear_text() {
    QLabel::clear();
    setToolTip(QString());
    fit_height(true);
}

void WrappingLabel::resizeEvent(QResizeEvent* event) {
    QLabel::resizeEvent(event);
    if (width() != fitted_width_) {  // not for the height it set itself
        fit_height(true);
    }
}

void WrappingLabel::showEvent(QShowEvent* event) {
    QLabel::showEvent(event);
    fit_height(true);
}

void WrappingLabel::changeEvent(QEvent* event) {
    QLabel::changeEvent(event);
    if (event->type() == QEvent::FontChange || event->type() == QEvent::StyleChange) {
        fit_height(true);
    }
}

void WrappingLabel::fit_height(bool may_shrink) {
    // Measured as QLabel draws it: a word-wrapped plain text as
    // QStyle::drawItemText with Qt::TextWordWrap does, rich text as a text
    // document at the label's width (its markup takes no room). Before it is
    // laid out the width is a placeholder: one line, until a real width comes.
    fitted_width_ = width();
    const int frame = height() - contentsRect().height();
    const int room = contentsRect().width();
    const int one_line = fontMetrics().height();
    const auto measured = [&] {
        if (textFormat() == Qt::RichText) {
            QTextDocument document;
            document.setDefaultFont(font());
            document.setDocumentMargin(0);
            document.setHtml(text());
            document.setTextWidth(room);
            return static_cast<int>(std::ceil(document.size().height()));
        }
        return fontMetrics().boundingRect(QRect(0, 0, room, 1 << 20), int(alignment()) | Qt::TextWordWrap, text()).height();
    };
    const int text_height = isVisible() && room > 0 && !text().isEmpty() ? measured() : one_line;
    const int wanted = std::max(one_line, text_height) + frame;
    if (wanted > height() || (may_shrink && wanted != height())) {
        setFixedHeight(wanted);
    }
}

ElidedLabel::ElidedLabel(QWidget* parent) : QLabel(parent) {
    setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
}

void ElidedLabel::set_text(const QString& text, const QString& tooltip) {
    full_ = text;
    shorter_.clear();
    tooltip_ = tooltip;
    fit();
}

void ElidedLabel::set_text_or_shorter(const QString& text, const QString& shorter) {
    full_ = text;
    shorter_ = shorter == text ? QString() : shorter;
    tooltip_.clear();
    fit();
}

void ElidedLabel::clear_text() {
    full_.clear();
    shorter_.clear();
    tooltip_.clear();
    QLabel::clear();
    setToolTip(QString());
}

QSize ElidedLabel::minimumSizeHint() const { return {0, QLabel::minimumSizeHint().height()}; }

void ElidedLabel::set_elide_mode(Qt::TextElideMode mode) {
    mode_ = mode;
    fit();
}

void ElidedLabel::resizeEvent(QResizeEvent* event) {
    QLabel::resizeEvent(event);
    fit();
}

void ElidedLabel::showEvent(QShowEvent* event) {
    QLabel::showEvent(event);
    fit();
}

void ElidedLabel::fit() {
    const int width = contentsRect().width();
    // Not cut until shown and laid out: before that the width is a
    // placeholder, not the room the line will have.
    // The whole text where it fits, else the shorter one, cut if need be.
    QString shown = full_;
    if (isVisible() && width > 0 && fontMetrics().horizontalAdvance(full_) > width) {
        shown = fontMetrics().elidedText(shorter_.isEmpty() ? full_ : shorter_, mode_, width);
    }
    QLabel::setText(shown);
    const bool cut = shown != full_;
    setToolTip(cut ? full_ + (tooltip_.isEmpty() ? QString() : "\n\n" + tooltip_) : tooltip_);
}

// ----------------------------------------------------------------- WarningNote

WarningGlyph::WarningGlyph(QWidget* parent) : QWidget(parent) {
    const int side = fontMetrics().height();
    setFixedSize(side, side);
    setAttribute(Qt::WA_TransparentForMouseEvents);  // its note's tooltip shows over it too
}

void WarningGlyph::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    painter.drawPixmap(0, 0, message_icon(MessageKind::warning, width(), devicePixelRatioF()));
}

WarningNote::WarningNote(QWidget* parent) : QWidget(parent) {
    auto* row = new QHBoxLayout(this);
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(6);
    glyph_ = new WarningGlyph(this);
    text_ = new ElidedLabel(this);
    text_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // cut, never widening the window
    // By its name: a label's sheet without a selector is its tooltip's too
    // (Qt gives a tooltip its widget's sheet), which came out amber and bold.
    text_->setObjectName("warningNoteText");
    theme::style(text_, "#warningNoteText { color: {stale}; font-weight: 600; } "
                        "#warningNoteText[plain=\"true\"] { color: {muted}; font-weight: 400; }");
    row->addWidget(glyph_, 0, Qt::AlignVCenter);
    row->addWidget(text_, 1, Qt::AlignVCenter);
    // Empty, it stays in its line, an empty space there: hidden, it left the
    // line's buttons (Calculate metrics, Pause, Cancel) to stretch across.
    glyph_->setVisible(false);
}

void WarningNote::set_text(const QString& text, const QString& tooltip, bool warning) {
    if (text.isEmpty()) {
        clear();
        return;
    }
    if (text_->property("plain").toBool() == warning) {
        text_->setProperty("plain", !warning);
        text_->style()->unpolish(text_);  // the sheet's [plain] rule, again
        text_->style()->polish(text_);
    }
    text_->set_text(text, tooltip);
    glyph_->setToolTip(text_->toolTip());
    glyph_->setVisible(warning);
}

void WarningNote::clear() {
    text_->clear_text();
    glyph_->setVisible(false);
}

// ---------------------------------------------------------------- ReadoutLabel

namespace {

// The colour set_readout_text chose.
ReadoutText& chosen_readout_text() {
    static ReadoutText chosen;
    return chosen;
}

// A text's line count and its longest line's length in characters.
std::pair<int, qsizetype> text_extent(const QString& text) {
    int lines = 1;
    qsizetype longest = 0;
    qsizetype start = 0;
    for (qsizetype at = 0; at <= text.size(); ++at) {
        if (at == text.size() || text[at] == QLatin1Char('\n')) {
            longest = std::max(longest, at - start);
            start = at + 1;
            lines += at < text.size() ? 1 : 0;
        }
    }
    return {lines, longest};
}

}  // namespace

ReadoutText readout_text_of(const std::string& choice, const std::string& custom) {
    if (choice == "accent") {
        return {.kind = ReadoutText::Kind::accent};
    }
    // As a typed accent is checked (theme::accent_of): "#rrggbb" alone.
    const QString hex = QString::fromStdString(custom);
    if (choice == "custom" && hex.size() == 7 && QColor::isValidColorName(hex) && hex.startsWith(QLatin1Char('#'))) {
        return {.kind = ReadoutText::Kind::custom, .custom = QColor(hex)};
    }
    return {};
}

void set_readout_text(const ReadoutText& text) {
    if (text == chosen_readout_text()) {
        return;
    }
    chosen_readout_text() = text;
    for (QWidget* widget : QApplication::allWidgets()) {
        if (auto* label = qobject_cast<ReadoutLabel*>(widget); label != nullptr && label->isVisible()) {
            label->update();
        }
    }
}

QColor readout_text_colour(const QPalette& palette) {
    // The accent read at each paint: a new accent, or the system's or the
    // look's changing, is followed as the rest of the window follows it.
    const ReadoutText& chosen = chosen_readout_text();
    if (chosen.kind == ReadoutText::Kind::standard || theme::in_contrast_theme()) {
        return palette.color(QPalette::WindowText);
    }
    return chosen.kind == ReadoutText::Kind::accent ? theme::accent_shown() : chosen.custom;
}

ReadoutLabel::ReadoutLabel(const QString& text, QWidget* parent) : QWidget(parent), text_(text) {
    // The tab's colour, which the pane it sits on is drawn in, and a label's
    // text colour.
    setBackgroundRole(QPalette::Base);
    setForegroundRole(QPalette::WindowText);
    setAutoFillBackground(true);
    right_to_left_ = text_.isRightToLeft();
}

void ReadoutLabel::set_text(const QString& text) {
    if (text == text_ && !hint_) {
        return;
    }
    hint_ = false;
    text_ = text;
    right_to_left_ = text_.isRightToLeft();
    text_size_.reset();
    // The text is not measured here: as QLabel measures it, a readout takes
    // 0.13 ms, and painting it measures it again. It is laid out again only
    // when it has more lines, or a longer one, than the text it was last
    // sized for (sizeHint): a readout's lines keep their lengths as the
    // values in them change.
    const auto [lines, longest] = text_extent(text_);
    if (lines > sized_for_.first || longest > sized_for_.second) {
        updateGeometry();
    }
    update(contentsRect());  // the text's room; its indent moves to the right for right-to-left text
}

void ReadoutLabel::set_hint(const QString& text) {
    const bool was_reading = !hint_;
    set_text(text);
    hint_ = true;  // drawn in the window's text colour (paintEvent)
    if (was_reading) {
        update(contentsRect());  // its colour changes even where its text does not
    }
}

void ReadoutLabel::set_indent(int indent, int trailing) {
    indent_ = indent;
    trailing_ = trailing;
    remeasure();
}

void ReadoutLabel::reserve_lines(int lines) {
    if (lines != reserved_lines_) {
        reserved_lines_ = lines;
        updateGeometry();
    }
}

QSize ReadoutLabel::sizeHint() const {
    // As QLabel sizes plain text that does not wrap (QLabelPrivate::
    // sizeForWidth): the text, the indent and the room after the text, the
    // margins. Measured only here, when the layout asks.
    if (!text_size_) {
        text_size_ = measure(text_);
        sized_for_ = text_extent(text_);
    }
    int height = text_size_->height();
    if (reserved_lines_ > 0) {
        QStringList lines;
        for (int line = 0; line < reserved_lines_; ++line) {
            lines.append(QStringLiteral("x"));
        }
        height = std::max(height, measure(lines.join('\n')).height());
    }
    const QMargins margins = contentsMargins();
    return QSize(text_size_->width() + indent_ + trailing_ + margins.left() + margins.right(),
                 height + indent_ + margins.top() + margins.bottom())
        .expandedTo(minimumSize());
}

QSize ReadoutLabel::minimumSizeHint() const {
    // As tall as the text, but no wider than its indent and margins: a long
    // line (a long file name in it) is cut at the edge, not made the least
    // width of the page. As QLabel's, it was the text's whole width, so a
    // readout over a long-named video widened the Metric Graphs tab past
    // the window: the tab scrolled sideways, and Worst frames' divider could
    // not be dragged, the chart's side being at its least width already.
    const QMargins margins = contentsMargins();
    return QSize(indent_ + trailing_ + margins.left() + margins.right(), sizeHint().height());
}

void ReadoutLabel::paintEvent(QPaintEvent* /*event*/) {
    // As QLabel paints plain text; the background is filled already.
    QPainter painter(this);
    QStyleOption option;
    option.initFrom(this);
    // A reading in the readouts' colour (set_readout_text).
    if (isEnabled() && !hint_) {
        option.palette.setColor(option.palette.currentColorGroup(), QPalette::WindowText,
                                readout_text_colour(option.palette));
    }
    const int flags = alignment() | (right_to_left_ ? Qt::TextForceRightToLeft : Qt::TextForceLeftToRight);
    style()->drawItemText(&painter, text_rect(), flags, option.palette, isEnabled(), text_, foregroundRole());
}

void ReadoutLabel::changeEvent(QEvent* event) {
    if (event->type() == QEvent::FontChange) {
        remeasure();
    }
    QWidget::changeEvent(event);
}

QSize ReadoutLabel::measure(const QString& text) const {
    // As QLabel measures it: laid out within 2000 pixels, less the indent,
    // the room after the text and the margins.
    const QMargins margins = contentsMargins();
    const int width = 2000 - (indent_ + trailing_ + margins.left() + margins.right());
    return fontMetrics().boundingRect(0, 0, width, 2000, alignment(), text).size();
}

int ReadoutLabel::alignment() const {
    // At the left and top, or at the right for right-to-left text.
    return static_cast<int>(QStyle::visualAlignment(right_to_left_ ? Qt::RightToLeft : Qt::LeftToRight,
                                                    Qt::AlignLeft | Qt::AlignTop));
}

QRect ReadoutLabel::text_rect() const {
    // The room for the text: the contents, less the indent on the side the
    // text starts and at the top (QLabelPrivate::documentRect), and the room
    // kept on the side it ends.
    QRect rect = contentsRect();
    if (right_to_left_) {
        rect.setRight(rect.right() - indent_);
        rect.setLeft(rect.left() + trailing_);
    } else {
        rect.setLeft(rect.left() + indent_);
        rect.setRight(rect.right() - trailing_);
    }
    rect.setTop(rect.top() + indent_);
    return rect;
}

void ReadoutLabel::remeasure() {
    text_size_.reset();
    sized_for_ = {0, 0};
    updateGeometry();
    update();
}


}  // namespace vml::app
