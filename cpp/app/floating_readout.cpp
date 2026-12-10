#include "floating_readout.h"

#include <QEvent>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QMouseEvent>
#include <QPainter>
#include <QPalette>
#include <QPen>
#include <QStringList>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <vector>

#include "chart.h"
#include "export_image.h"
#include "i18n.h"
#include "label_widgets.h"
#include "readout_layout.h"
#include "theme.h"

namespace vml::app {

namespace {

// The room around the readout's text: its 6 px margins each side, and some.
constexpr int readout_padding = 28;
// The readout's panel's distance from the plot's edges.
constexpr int readout_margin = 8;
// The readout's place inside its panel, each side: its 1 px edge, and room
// that keeps the readout's square corners inside the edge's rounded ones
// (radius 6: the arc is 1.8 px in from the corner; 1 px in, the readout drew
// over it and broke the corners).
constexpr int readout_inset = 3;
// The panel's edge and that room, both sides.
constexpr int readout_edge = 2 * readout_inset;
// The panel's corners' radius.
constexpr qreal readout_radius = 6.0;

// The corner on the plot's other side: left for right, the same height.
ReadoutStyle::Corner across(ReadoutStyle::Corner corner) {
    using Corner = ReadoutStyle::Corner;
    switch (corner) {
        case Corner::upper_left:
            return Corner::upper_right;
        case Corner::upper_right:
            return Corner::upper_left;
        case Corner::lower_left:
            return Corner::lower_right;
        case Corner::lower_right:
            return Corner::lower_left;
    }
    return corner;
}
// The corner above or below: upper for lower, the same side.
ReadoutStyle::Corner above_or_below(ReadoutStyle::Corner corner) {
    using Corner = ReadoutStyle::Corner;
    switch (corner) {
        case Corner::upper_left:
            return Corner::lower_left;
        case Corner::upper_right:
            return Corner::lower_right;
        case Corner::lower_left:
            return Corner::upper_left;
        case Corner::lower_right:
            return Corner::upper_right;
    }
    return corner;
}
}  // namespace

ReadoutStyle readout_style(const std::string& readout, const std::string& corner, bool flip) {
    using Corner = ReadoutStyle::Corner;
    const Corner place = corner == "upper_right"   ? Corner::upper_right
                         : corner == "lower_left"  ? Corner::lower_left
                         : corner == "lower_right" ? Corner::lower_right
                                                   : Corner::upper_left;
    return {.compact = readout == "compact", .corner = place, .flip = flip};
}

FloatingReadout::FloatingReadout(ChartWidget* chart, const ReadoutLayout& layout)
    : QFrame(chart), chart_(chart), layout_(layout) {
    setObjectName("readoutPanel");
    setAttribute(Qt::WA_TransparentForMouseEvents);
    // Rewritten at each move of the pointer (ReadoutLabel), and monospaced,
    // so that its columns line up.
    label_ = new ReadoutLabel;
    font_ = QFont(QString::fromLatin1(number_font_family));
    font_.setStyleHint(QFont::Monospace);
    label_->setFont(font_);
    // The room around the readout's text: a 6 px margin, the text indented
    // by half an x where it starts and at the top, and room for a whole x.
    const int x = label_->fontMetrics().horizontalAdvance(QLatin1Char('x'));
    label_->set_indent(x / 2, x - x / 2);
    label_->setContentsMargins(6, 6, 6, 6);
    auto* hover_box = new QWidget;
    auto* hover_row = new QHBoxLayout(hover_box);
    hover_row->setContentsMargins(0, 0, 0, 0);
    hover_row->addWidget(label_, 0, Qt::AlignTop);
    hover_row->addStretch(1);
    // See-through, on the card's colour as the label is.
    hover_box->setObjectName("readoutBox");
    hover_box->setStyleSheet(QStringLiteral("QWidget#readoutBox { background: transparent; }"));
    hover_box->setAutoFillBackground(false);
    auto* panel_layout = new QVBoxLayout(this);
    panel_layout->setContentsMargins(readout_inset, readout_inset, readout_inset, readout_inset);
    // Its size is place's, never raised to the label's: a text taller than a
    // small plot is cut at the plot's edge, not drawn past it.
    panel_layout->setSizeConstraint(QLayout::SetNoConstraint);
    panel_layout->addWidget(hover_box);
    hide();
    chart_->installEventFilter(this);
}

void FloatingReadout::set_place(const ReadoutStyle& style) {
    corner_ = style.corner;
    flip_ = style.flip;
    flipped_ = false;
}

void FloatingReadout::fit() {
    const QFontMetrics metrics(font_);
    const QStringList lines = layout_.widest_text();
    int width = 0;
    for (const QString& line : lines) {
        width = std::max(width, metrics.horizontalAdvance(line));
    }
    // A maximum, not a fixed width: the label takes no more room than its
    // text needs, and can still shrink with the window.
    label_->setMaximumWidth(width + readout_padding);
    // The label as tall as the text it can show; place fits it to the text
    // it shows now.
    label_->setFixedHeight(static_cast<int>(lines.size()) * metrics.lineSpacing() + readout_padding);
    place();
}

void FloatingReadout::say(const QString& text, std::size_t videos) {
    // Dragging across one frame's pixels reports the same each time: not
    // drawn again.
    if (text != text_ || videos != videos_) {
        text_ = text;
        videos_ = videos;
        place();  // the text shown, and its size following it
    }
    if (!isVisible()) {
        if (flipped_ && !chart_->underMouse()) {
            flipped_ = false;  // the pointer left while the page was out of sight
        }
        place();
        show();
        raise();
    }
}

void FloatingReadout::clear() {
    text_.clear();
    videos_ = 0;
    hide();
}

int FloatingReadout::characters_in(int width) const {
    // Counted in the font's own advance, not one rounded to whole pixels:
    // Menlo's 7.22 px taken as 7 let rows run 20 px past the edge on macOS.
    const qreal char_width = std::max<qreal>(1.0, QFontMetricsF(font_).horizontalAdvance(QLatin1Char('x')));
    return static_cast<int>(std::floor((width - readout_padding) / char_width));
}

void FloatingReadout::place() {
    // In its corner of the plotting area, as large as the text it shows now
    // (it floats: its size moves nothing), up to the plot's size less a
    // margin. Where many videos, or the other metrics wrapped onto rows,
    // make it taller than that, the text is cut to fit (fitted_text).
    label_->set_text(fitted_text());  // for the plot's height now
    const QRect plot = chart_->plot_rect();
    // Its own text's height, not the most it could show: the label's sizeHint
    // is never below its minimum, which fit set to that most.
    label_->setMinimumHeight(0);
    const QSize text = label_->sizeHint();
    label_->setFixedHeight(text.height());
    const int room_height = std::max(0, plot.height() - 2 * readout_margin);
    const int width = std::min(std::min(text.width(), label_->maximumWidth()) + readout_edge,
                               std::max(0, plot.width() - 2 * readout_margin));
    const QSize size(width, std::min(text.height() + readout_edge, room_height));
    setGeometry(place_in(flipped_ ? flipped_corner(size) : corner_, size));
}

ReadoutStyle::Corner FloatingReadout::flipped_corner(QSize size) const {
    // The other side, at the same height; a panel too wide for its two
    // places to leave a gap between them (every metric, with many) would
    // still be under the pointer there, so it goes up or down instead.
    const int room = chart_->plot_rect().width();
    return 2 * size.width() + 3 * readout_margin <= room ? across(corner_) : above_or_below(corner_);
}

QRect FloatingReadout::place_in(ReadoutStyle::Corner corner, QSize size) const {
    using Corner = ReadoutStyle::Corner;
    const QRect plot = chart_->plot_rect();
    const bool right = corner == Corner::upper_right || corner == Corner::lower_right;
    const bool lower = corner == Corner::lower_left || corner == Corner::lower_right;
    const int x = right ? plot.x() + plot.width() - readout_margin - size.width() : plot.x() + readout_margin;
    const int y = lower ? plot.y() + plot.height() - readout_margin - size.height() : plot.y() + readout_margin;
    return {QPoint(x, y), size};
}

void FloatingReadout::follow_pointer(std::optional<QPoint> position) {
    // Over the panel's own place (not where it is now: once it has moved
    // away, the pointer would no longer be under it, and it would come back
    // at once) it goes to the other side; off that place, it comes back.
    bool flip = false;
    if (flip_ && position) {
        flip = place_in(corner_, this->size()).contains(*position);
    }
    if (flip != flipped_) {
        // Moved, never resized: measured again, the same text can come out a
        // pixel wider or narrower (fractional advances, as macOS draws them),
        // and the panel would not come back exactly where it was. Its size is
        // worked out when its text, its style or the chart changes.
        flipped_ = flip;
        const QSize size = this->size();
        setGeometry(place_in(flipped_ ? flipped_corner(size) : corner_, size));
    }
}

QString FloatingReadout::fitted_text() const {
    // The panel takes no wheel turns (the pointer over it still reads the
    // chart, and with "move out of the way" it leaves when the pointer
    // comes), so a readout taller than the plot could not be scrolled: the
    // rows past the bottom were out of reach. Cut instead, after the last
    // whole video that fits, the lines after the videos (Δ) with them.
    const QStringList lines = text_.split(QLatin1Char('\n'));
    QStringList rows;  // each line's rows, as shown
    std::vector<int> counts;
    int total = 0;
    for (const QString& line : lines) {
        rows.append(layout_.wrapped(line));
        counts.push_back(static_cast<int>(rows.back().count(QLatin1Char('\n'))) + 1);
        total += counts.back();
    }
    const auto videos = std::min<qsizetype>(static_cast<qsizetype>(videos_), lines.size() - 1);
    // The rows the plot has room for: its height less the panel's margin
    // and edge, the label's margins and the indent above its text, in the
    // font the label draws in.
    const QFontMetrics metrics = label_->fontMetrics();
    const QMargins margins = label_->contentsMargins();
    const int indent = metrics.horizontalAdvance(QLatin1Char('x')) / 2;
    const int room =
        chart_->plot_rect().height() - 2 * readout_margin - readout_edge - margins.top() - margins.bottom() - indent;
    const int fit = std::max(0, room) / std::max(1, metrics.lineSpacing());
    if (total <= fit || videos <= 0) {
        return rows.join(QLatin1Char('\n'));
    }
    int used = counts[0] + 1;  // the first line (the time or frame), and the line saying what is not shown
    qsizetype kept = 0;
    while (kept < videos && used + counts[static_cast<std::size_t>(1 + kept)] <= fit) {
        used += counts[static_cast<std::size_t>(1 + kept)];
        ++kept;
    }
    QStringList shown = rows.mid(0, 1 + kept);
    shown.append(app::ntr("{count} more video not shown", "{count} more videos not shown", videos - kept));
    return shown.join(QLatin1Char('\n'));
}

bool FloatingReadout::eventFilter(QObject* watched, QEvent* event) {
    if (watched == chart_ && event->type() == QEvent::Resize) {
        place();
    } else if (watched == chart_ && event->type() == QEvent::MouseMove) {
        follow_pointer(static_cast<QMouseEvent*>(event)->position().toPoint());
    } else if (watched == chart_ && event->type() == QEvent::Leave) {
        follow_pointer(std::nullopt);
    }
    return QFrame::eventFilter(watched, event);
}

void FloatingReadout::paintEvent(QPaintEvent* /*event*/) {
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    QColor edge = theme::chart_colours().axis;
    edge.setAlpha(150);
    painter.setPen(QPen(edge, 1.0));
    painter.setBrush(palette().color(QPalette::Base));
    painter.drawRoundedRect(QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5), readout_radius, readout_radius);
}

}  // namespace vml::app
