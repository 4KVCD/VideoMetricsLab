#include "graph_legend.h"

#include <QGridLayout>
#include <QLabel>
#include <QPainter>
#include <QPixmap>
#include <QScreen>
#include <QVBoxLayout>

#include <algorithm>
#include <functional>
#include <vector>

#include "i18n.h"
#include "theme.h"

namespace vml::app {
namespace {

constexpr int swatch_width = 32;
constexpr int swatch_height = 16;

// Renders a swatch pixmap at `ratio` DPR over `background`.
QPixmap swatch(qreal ratio, const QColor& background, const std::function<void(QPainter&)>& draw) {
    QPixmap pixmap(QSize(swatch_width, swatch_height) * ratio);
    pixmap.setDevicePixelRatio(ratio);
    pixmap.fill(background);
    QPainter painter(&pixmap);
    painter.setRenderHint(QPainter::Antialiasing);
    draw(painter);
    return pixmap;
}

// Draws a sample score curve matching ChartWidget::draw_series (including dashes).
void draw_line(QPainter& painter, const VideoLook& look) {
    QPen pen(look.color, 1.5);
    const std::vector<double> dashes = dash_pattern(look.dash);
    if (!dashes.empty()) {
        pen.setCapStyle(Qt::FlatCap);
        pen.setDashPattern(QList<qreal>(dashes.begin(), dashes.end()));
    }
    painter.setPen(pen);
    const QPointF points[] = {{2, 11}, {9, 5}, {15, 9}, {22, 4}, {30, 7}};
    painter.drawPolyline(points, static_cast<int>(std::size(points)));
}

// Draws a worst-frame marker dot.
void draw_dot(QPainter& painter, const QColor& colour, QPointF at) {
    painter.setPen(Qt::NoPen);
    painter.setBrush(colour);
    painter.drawEllipse(at, 3.0, 3.0);
}

}  // namespace

GraphLegend::GraphLegend(const LegendGraph& graph, QWidget* parent) : PopupPanel(parent) {
    setObjectName(QStringLiteral("graphLegend"));
    setAttribute(Qt::WA_DeleteOnClose);
    setAccessibleName(app::tr("Graph legend"));
    auto* layout = new QVBoxLayout(this);
    auto* title = new QLabel(app::tr("What the graph shows"));
    theme::set_role(title, "title");
    layout->addWidget(title);
    auto* rows = new QGridLayout;
    rows->setHorizontalSpacing(10);
    rows->setVerticalSpacing(6);
    layout->addLayout(rows);

    // Use the active chart theme colors for background, highlight, and crosshair.
    const theme::ChartColours colours = theme::chart_colours();
    const qreal ratio = devicePixelRatioF();
    const auto add = [&](const QPixmap& pixmap, const QString& text) {
        auto* picture = new QLabel;
        picture->setPixmap(pixmap);
        auto* words = new QLabel(text);
        words->setWordWrap(true);
        words->setObjectName(QStringLiteral("legendText"));
        const int row = rows->rowCount();
        rows->addWidget(picture, row, 0, Qt::AlignTop);
        rows->addWidget(words, row, 1);
    };
    add(swatch(ratio, colours.background, [&](QPainter& p) { draw_line(p, graph.line); }),
        graph.per_second ? app::tr("{metric} of each second of the video.", {{"metric", graph.metric}})
                         : app::tr("{metric} of each frame of the video.", {{"metric", graph.metric}}));
    add(swatch(ratio, colours.background,
               [&](QPainter& p) {
                   draw_line(p, graph.line);
                   draw_dot(p, graph.dot, {22, 4});
               }),
        app::tr("A dot: the worst frame of a dip, as Worst frames lists them."));
    add(swatch(ratio, colours.background,
               [&](QPainter& p) {
                   p.fillRect(QRectF(8, 0, 16, swatch_height), colours.highlight);
                   draw_line(p, graph.line);
               }),
        app::tr("Shaded: a weak segment, where the conditions hold."));
    add(swatch(ratio, colours.background,
               [&](QPainter& p) {
                   p.fillRect(QRectF(8, 0, 16, swatch_height), colours.highlight);
                   p.fillRect(QRectF(8, 0, 16, swatch_height), colours.highlight);  // Double-shaded like the graph.
                   draw_line(p, graph.line);
               }),
        app::tr("Shaded twice: the weak segment selected in Weak segments."));
    add(swatch(ratio, colours.background,
               [&](QPainter& p) {
                   // Selected frame dot on the vertical crosshair.
                   draw_line(p, graph.line);
                   draw_dot(p, graph.selected_dot, {16.5, 8});
                   p.setPen(QPen(colours.crosshair, 1));
                   p.drawLine(QPointF(16.5, 0), QPointF(16.5, swatch_height));
               }),
        app::tr("A line across: the frame selected in Worst frames, or the one under the pointer."));
    if (graph.lower_is_better) {
        auto* note = new QLabel(
            app::tr("Lower is better for {metric}: its graph is drawn upside down, so worse is still lower.",
                    {{"metric", graph.metric}}));
        note->setWordWrap(true);
        note->setObjectName(QStringLiteral("legendText"));
        theme::style(note, "color: {muted};");
        layout->addWidget(note);
    }
    setMaximumWidth(fontMetrics().averageCharWidth() * 56);  // Wrap descriptions to a readable width.
}

void GraphLegend::open_under(QWidget* anchor) {
    set_anchor(anchor);
    adjustSize();
    QPoint at = anchor->mapToGlobal(QPoint(anchor->width() - width(), anchor->height() + 2));
    if (const QScreen* screen = anchor->screen()) {
        const QRect room = screen->availableGeometry();
        at.setX(std::clamp(at.x(), room.left(), std::max(room.left(), room.right() - width())));
    }
    move(at);
    show();
}

QStringList GraphLegend::texts() const {
    QStringList texts;
    for (const QLabel* label : findChildren<QLabel*>(QStringLiteral("legendText"))) {
        texts << label->text();
    }
    return texts;
}

}  // namespace vml::app
