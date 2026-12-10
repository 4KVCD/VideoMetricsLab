// What Worst Frames' graph shows, opened by the ⓘ beside its save button: a
// row for each mark it draws (the scores' line, a worst frame's dot, a weak
// segment's shading, the segment selected, the frame selected), each with
// a swatch drawn in the colours the graph draws it in now (its tab gives
// them), so that it reads the same for every video and in every look.
#pragma once

#include <QString>
#include <QStringList>

#include "popup_panel.h"
#include "series_colors.h"

class QWidget;

namespace vml::app {

// The graph a legend is of.
struct LegendGraph {
    QString metric;        // the metric shown, by its label
    bool lower_is_better;  // its graph drawn upside down (said in a last row)
    bool per_second;       // scored each second (CVVDP), not each frame
    VideoLook line;        // the scores' line
    QColor dot;            // a worst frame's dot
    QColor selected_dot;   // the selected one's
};

class GraphLegend : public PopupPanel {
    Q_OBJECT

public:
    explicit GraphLegend(const LegendGraph& graph, QWidget* parent = nullptr);

    // Opens it under `anchor`, its right edge on the anchor's, kept on screen.
    void open_under(QWidget* anchor);

    // The rows' texts, in order, for the tests.
    QStringList texts() const;
};

}  // namespace vml::app
