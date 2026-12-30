#include "label_widgets.h"

#include <QAbstractItemView>
#include <QPalette>
#include <QSize>
#include <QStringList>
#include <QTextDocument>
#include <QApplication>
#include <QCursor>
#include <QHBoxLayout>
#include <QIcon>
#include <QImage>
#include <QPainter>
#include <QPointer>
#include <QPaintEvent>
#include <QPixmap>
#include <QPen>
#include <QResizeEvent>
#include <QShowEvent>
#include <QSizePolicy>
#include <QStyle>
#include <QStyleOption>

#include <algorithm>
#include <cmath>
#include <utility>

#include "app_dialog.h"
#include "theme.h"

namespace vml::app {

QLabel* title_label(const QString& text) {
    auto* label = new QLabel(text);
    label->setTextFormat(Qt::PlainText);
    theme::set_role(label, "title");
    return label;
}

QLabel* muted_note(const QString& text) {
    auto* note = new QLabel(text);
    note->setWordWrap(true);
    theme::style(note, "color: {muted};");
    return note;
}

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
constexpr char16_t word_joiner = 0x2060;  // Zero-width no-break joiner.
}  // namespace

QString WrappingLabel::unbroken(QString text) {
    return unhyphenated(text.replace(QLatin1Char(' '), QChar(no_break_space)));
}

QString WrappingLabel::unhyphenated(QString text) {
    return text.replace(QLatin1Char('-'), QString(QLatin1Char('-')) + QChar(word_joiner));
}

QString WrappingLabel::full_text() const {
    QString text = QLabel::text();
    if (textFormat() == Qt::RichText) {  // Strip HTML markup.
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
    if (width() != fitted_width_) {  // Ignore height-only resizes caused by fit_height().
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
    // Measure wrapped height at the current width (using QTextDocument for rich text
    // and QFontMetrics for plain text); default to one line before first layout.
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
    setTextFormat(Qt::PlainText);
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

void ElidedLabel::changeEvent(QEvent* event) {
    QLabel::changeEvent(event);
    if (event->type() == QEvent::FontChange || event->type() == QEvent::StyleChange) fit();
}

void ElidedLabel::fit() {
    const int width = contentsRect().width();
    // Skip elision until visible and laid out; prefer full_, else shorter_ (elided if needed).
    QString shown = full_;
    if (isVisible() && width > 0 && fontMetrics().horizontalAdvance(full_) > width) {
        shown = fontMetrics().elidedText(shorter_.isEmpty() ? full_ : shorter_, mode_, width);
    }
    QLabel::setText(shown);
    const bool cut = shown != full_;
    setToolTip(cut ? full_ + (tooltip_.isEmpty() ? QString() : "\n\n" + tooltip_) : tooltip_);
}

// ----------------------------------------------------------------- WarningNote

WarningGlyph::WarningGlyph(QWidget* parent) : WarningGlyph(MessageKind::warning, parent) {}

WarningGlyph::WarningGlyph(MessageKind kind, QWidget* parent) : QWidget(parent), kind_(kind) {
    const int side = fontMetrics().height();
    setFixedSize(side, side);
    setAttribute(Qt::WA_TransparentForMouseEvents);  // Let hover events pass through for tooltips.
}

void WarningGlyph::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    painter.drawPixmap(0, 0, message_icon(kind_, width(), devicePixelRatioF()));
}

WarningNote::WarningNote(QWidget* parent) : QWidget(parent) {
    auto* row = new QHBoxLayout(this);
    row->setContentsMargins(0, 0, 0, 0);
    row->setSpacing(6);
    glyph_ = new WarningGlyph(this);
    text_ = new ElidedLabel(this);
    text_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);  // Elide rather than widen window.
    // Scope the stylesheet by objectName so Qt does not inherit it onto the tooltip popup.
    text_->setObjectName("warningNoteText");
    theme::style(text_, "#warningNoteText { color: {stale}; font-weight: 600; } "
                        "#warningNoteText[plain=\"true\"] { color: {muted}; font-weight: 400; }");
    row->addWidget(glyph_, 0, Qt::AlignVCenter);
    row->addWidget(text_, 1, Qt::AlignVCenter);
    // Keep WarningNote visible as an empty spacer when blank so neighboring buttons do not stretch.
    glyph_->setVisible(false);
}

void WarningNote::set_text(const QString& text, const QString& tooltip, bool warning) {
    if (text.isEmpty()) {
        clear();
        return;
    }
    if (text_->property("plain").toBool() == warning) {
        text_->setProperty("plain", !warning);
        text_->style()->unpolish(text_);  // Re-evaluate [plain] stylesheet selector.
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

// Active readout text color setting.
ReadoutText& chosen_readout_text() {
    static ReadoutText chosen;
    return chosen;
}

// Returns {line_count, longest_line_length} for `text`.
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
    // Accept only 6-digit "#rrggbb" hex strings (matching theme::accent_of).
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
    // Query theme::accent_shown() dynamically so live accent/theme switches apply immediately.
    const ReadoutText& chosen = chosen_readout_text();
    if (chosen.kind == ReadoutText::Kind::standard || theme::in_contrast_theme()) {
        return palette.color(QPalette::WindowText);
    }
    return chosen.kind == ReadoutText::Kind::accent ? theme::accent_shown() : chosen.custom;
}

ReadoutLabel::ReadoutLabel(const QString& text, QWidget* parent) : QWidget(parent), text_(text) {
    // Fill with tab pane base color so repaints do not dirty underlying widgets.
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
    // Avoid expensive fontMetrics measurement (~0.13 ms) on every hover move:
    // only notify the layout when line count or max line length increases.
    const auto [lines, longest] = text_extent(text_);
    if (lines > sized_for_.first || longest > sized_for_.second) {
        updateGeometry();
    }
    update(contentsRect());
}

void ReadoutLabel::set_hint(const QString& text) {
    const bool was_reading = !hint_;
    set_text(text);
    hint_ = true;  // Painted in WindowText rather than readout_text_colour().
    if (was_reading) {
        update(contentsRect());  // Repaint for color change even if text matched.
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
    // Lazily measure plain text bounds when queried by the layout.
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
    // Keep minimum width independent of text length so long video names clip
    // instead of widening the tab or locking the Worst Frames splitter.
    const QMargins margins = contentsMargins();
    return QSize(indent_ + trailing_ + margins.left() + margins.right(), sizeHint().height());
}

void ReadoutLabel::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    QStyleOption option;
    option.initFrom(this);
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
    // Match QLabel's 2000 px bounding box for unwrapped plain text measurement.
    const QMargins margins = contentsMargins();
    const int width = 2000 - (indent_ + trailing_ + margins.left() + margins.right());
    return fontMetrics().boundingRect(0, 0, width, 2000, alignment(), text).size();
}

int ReadoutLabel::alignment() const {
    return static_cast<int>(QStyle::visualAlignment(right_to_left_ ? Qt::RightToLeft : Qt::LeftToRight,
                                                    Qt::AlignLeft | Qt::AlignTop));
}

QRect ReadoutLabel::text_rect() const {
    // Contents rect inset by top/leading indent and trailing padding.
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
