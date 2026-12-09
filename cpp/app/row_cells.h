// What the Videos table's cells show (the window's test videos): its
// columns, and each kind of cell's look as a value, built from a row by the
// functions here and written to the cell's item by apply(), which makes the
// same calls in the same order the window made them before: a theme switch
// (theme::recolour) and a screen reader read the roles exactly as written.
#pragma once

#include <QColor>
#include <QString>

#include <optional>
#include <vector>

#include "row_state.h"
#include "rows_model.h"

class QTableWidgetItem;

namespace vml::app {

class RowMetrics;

// The test-video table's columns, by their stable physical index (the
// Python app's COL_* numbers): a new column goes last, so that every other
// keeps its index. The order they are shown in comes from metric_columns(),
// the order every list of metrics is in (shown_metrics, metric_order.h).
enum Column : int {
    col_check,
    col_path,
    col_info,
    col_black_bars,
    col_scaling,
    col_bitrate,
    col_psnr,
    col_ssim,
    col_vmaf,
    col_xpsnr,
    col_vmaf_neg,
    col_ssimulacra2,
    col_butteraugli,
    col_cvvdp,
    col_vmaf_v1,
    col_vmaf_hdr,
    col_psnr_yuv,
    col_psnr_yuv_mse,
    col_ssim_yuv,
    col_ms_ssim,
    col_ms_ssim_yuv,
    col_psnr_hvs,
    col_cambi,
    col_ciede2000,
    col_vmaf_yuv,
    // The planes of the metrics of the three planes (MetricDefinition::
    // plane_of), shown beside their metric with Add/remove metrics' "Y, U
    // and V of the YUV metrics".
    col_psnr_yuv_y,
    col_psnr_yuv_u,
    col_psnr_yuv_v,
    col_ssim_yuv_y,
    col_ssim_yuv_u,
    col_ssim_yuv_v,
    col_ms_ssim_yuv_y,
    col_ms_ssim_yuv_u,
    col_ms_ssim_yuv_v,
    col_psnr_hvs_y,
    col_psnr_hvs_u,
    col_psnr_hvs_v,
    col_vmaf_yuv_y,
    col_vmaf_yuv_u,
    col_vmaf_yuv_v,
    // A row's remove mark (RemoveMarkDelegate), shown first.
    col_remove,
    column_count,
};

// A table column bound to one metric.
struct MetricColumn {
    int column;
    const char* key;
};

// The metric columns, in the order the table shows them.
const std::vector<MetricColumn>& metric_columns();

// The metric column at `column`, or nothing for another column.
const MetricColumn* metric_column_of(int column);

// A metric cell's score, as compared by Highlight best/worst scores:
// nothing where it shows none to compare.
constexpr int score_role = Qt::UserRole;

// "1920x1080".
QString size_text(int width, int height);

// How a look sets a cell's text colour. theme::foreground stores a QColor
// (or clears the role), QTableWidgetItem::setForeground a QBrush; recolour
// reads both, and the cells keep the kind each one had.
struct CellForeground {
    enum class Write {
        keep,    // left as it is
        clear,   // theme::foreground(nullopt): the text's own colour
        colour,  // theme::foreground(colour)
        brush,   // setForeground(colour)
    };
    Write write = Write::keep;
    QColor colour;
};

// A metric cell: its score (bold, with the other implementation's or build's
// mark where it is on another scale), a plane's empty cell, "n/a" for a
// metric the row cannot have, or a tick box ("Failed" where it failed).
struct MetricCellLook {
    enum class Kind { score, plane, unavailable, tick };
    Kind kind = Kind::tick;
    QString text;
    QString tooltip;
    bool ticked = false;          // tick: the box's state
    std::optional<double> score;  // score: compared by best/worst (score_role); none on another scale
    CellForeground foreground;
};
// The cell of `metric` for `row_data`. `cvvdp_elsewhere`: the CVVDP scores
// saved for other displays (MainWindow::cvvdp_elsewhere_note), said in an
// empty CVVDP cell's tooltip.
MetricCellLook metric_cell_look(const RowData& row_data, const MetricColumn& metric, const RowMetrics& metrics,
                                const QString& cvvdp_elsewhere);
void apply(QTableWidgetItem& item, const MetricCellLook& look);

// The File name cell: the name, the full path then the row's state and any
// detail in the tooltip, the warning glyph where frames may be compared out
// of step, and a colour for the two states nothing else on the row shows.
struct NameLook {
    QString text;
    QString tooltip;
    bool warns = false;
    CellForeground foreground;
};
NameLook name_look(const RowData& row_data, RowState state);
void apply(QTableWidgetItem& item, const NameLook& look);

// The Black bars cell: whether the test video has black bars, with the
// crops in the tooltip; muted while it is not known yet or not checked.
struct BarsLook {
    QString text;
    QString tooltip;
    CellForeground foreground;
};
// `probe_failed`: the video could not be read.
BarsLook black_bars_look(const RowData& row_data, bool probe_failed);
void apply(QTableWidgetItem& item, const BarsLook& look);

// The Scaling cell: its short tag, the full explanation for its tooltip, and
// whether it warns (the app's warning glyph beside it).
struct ScalingNote {
    QString tag;
    QString explanation;
    bool warns = false;
};
// Which of the two videos is resized to match the other, when their sizes
// differ: before a run against `read_reference` (the reference as the
// window read it), after one as the run compared them; nothing before both
// are read.
ScalingNote resize_mismatch(const RowData& row_data, const std::optional<VideoInfo>& read_reference);
void apply(QTableWidgetItem& item, const ScalingNote& note);

// The Media info cell, as the window composes it (with the alignment and
// film grain notes): what is set, the rest left as it is.
struct InfoLook {
    std::optional<QString> text;
    std::optional<QString> tooltip;
    // The warning glyph, and the sign a screen reader reads before the
    // cell's text; none: left as they are.
    std::optional<bool> warns;
    CellForeground foreground;
};
void apply(QTableWidgetItem& item, const InfoLook& look);

}  // namespace vml::app
