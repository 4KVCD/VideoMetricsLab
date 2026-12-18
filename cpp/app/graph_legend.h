// Legend popup for the Worst Frames graph (opened via the ⓘ button): lists each
// visual mark (score line, worst-frame dot, weak-segment shading, selected
// segment, selected frame) with live-colored swatches matching the active theme.
#pragma once

#include <QString>
#include <QStringList>

#include "popup_panel.h"
#include "series_colors.h"

class QWidget;

namespace vml::app {

// Visual properties of the graph described by a GraphLegend.
struct LegendGraph {
    QString metric;        // Metric display label.
    bool lower_is_better;  // Graph is inverted vertically (noted at the bottom).
    bool per_second;       // Scored per second (CVVDP) rather than per frame.
    VideoLook line;        // Score curve color and dash style.
    QColor dot;            // Worst-frame marker color.
    QColor selected_dot;   // Selected worst-frame marker color.
};

class GraphLegend : public PopupPanel {
    Q_OBJECT

public:
    explicit GraphLegend(const LegendGraph& graph, QWidget* parent = nullptr);

    // Opens right-aligned below `anchor`, clamped to the available screen area.
    void open_under(QWidget* anchor);

    // Returns all legend row descriptions in display order (used by tests).
    QStringList texts() const;
};

}  // namespace vml::app
