// Column indices and cell presentation models for the Videos table.
// Pure functions here compute cell looks from RowData; VideosTable applies them to
// QTableWidgetItems using the exact Qt roles expected by theme::recolour and screen readers.
#pragma once

#include <QColor>
#include <QString>

#include <optional>
#include <vector>

#include "row_state.h"
#include "rows_model.h"

namespace vml::app {

class RowMetrics;

// Stable physical column indices for the Videos table (append new columns at the end).
// Visual display order of metric columns comes from metric_columns() / shown_metrics().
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
    // Per-plane columns (Y, U, V) for YUV metrics (MetricDefinition::plane_of),
    // toggled via Add/remove metrics > "Y, U and V of the YUV metrics".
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
    col_3ssim,
    col_hdr_psnr,
    col_hdr_ssim,
    col_hdr_ms_ssim,
    // Row remove button (RemoveMarkDelegate), visually moved to the first column.
    col_remove,
    column_count,
};

// Maps a table column index to its metric key.
struct MetricColumn {
    int column;
    const char* key;
};

// Returns metric columns in their current display order.
const std::vector<MetricColumn>& metric_columns();

// Returns the MetricColumn for `column`, or nullptr for non-metric columns.
const MetricColumn* metric_column_of(int column);

// Item data role storing a cell's numeric score for best/worst score highlighting
// (unset when the cell has no comparable score).
constexpr int score_role = Qt::UserRole;

// Formats dimensions as "WIDTHxHEIGHT" (e.g. "1920x1080").
QString size_text(int width, int height);

// Describes how a cell's foreground color should be written.
// theme::foreground stores a QColor (or clears the role) while setForeground stores a QBrush;
// theme::recolour inspects both, so each cell preserves the write mode it expects.
struct CellForeground {
    enum class Write {
        keep,    // Leave unchanged
        clear,   // Clear via theme::foreground(std::nullopt) to use default text color
        colour,  // Set QColor via theme::foreground(colour)
        brush,   // Set QBrush via item->setForeground(colour)
    };
    Write write = Write::keep;
    QColor colour;
};

// Presentation model for a metric cell: numeric score (with backend/build tag when on a
// different scale), empty plane cell, "n/a" when unavailable, or a checkbox ("Failed" on error).
struct MetricCellLook {
    enum class Kind { score, plane, unavailable, tick };
    Kind kind = Kind::tick;
    QString text;
    QString tooltip;
    bool ticked = false;          // Checkbox state when kind == Kind::tick
    std::optional<double> score;  // Comparable score for score_role (nullopt if on another scale/build)
    CellForeground foreground;
};
// Computes the presentation model for `metric` on `row_data`.
// `cvvdp_elsewhere` is appended to empty CVVDP tooltips to list scores saved for other displays.
MetricCellLook metric_cell_look(const RowData& row_data, const MetricColumn& metric, const RowMetrics& metrics,
                                const QString& cvvdp_elsewhere);

// Presentation model for the File name cell: basename, full path + status/warnings tooltip,
// out-of-sync warning glyph, and foreground color for failed or stale-result rows.
struct NameLook {
    QString text;
    QString tooltip;
    bool warns = false;
    CellForeground foreground;
};
NameLook name_look(const RowData& row_data, RowState state);

// Presentation model for the Black bars cell (status text, crop details tooltip, muted color when pending/off).
struct BarsLook {
    QString text;
    QString tooltip;
    CellForeground foreground;
};
// Computes the Black bars cell look (`probe_failed` is true if probing the video failed).
BarsLook black_bars_look(const RowData& row_data, bool probe_failed);

// Presentation model for the Scaling cell: short tag, tooltip explanation, and warning glyph flag.
struct ScalingNote {
    QString tag;
    QString explanation;
    bool warns = false;
};
// Determines which video is scaled to match the other (using actual run crops after a run,
// or row options against `read_reference` before a run). Empty if either video is not yet probed.
ScalingNote resize_mismatch(const RowData& row_data, const std::optional<VideoInfo>& read_reference);

// Partial update model for the Media info cell (only populated optional fields are written).
struct InfoLook {
    std::optional<QString> text;
    std::optional<QString> tooltip;
    // Warning glyph and screen-reader prefix flag; nullopt leaves unchanged.
    std::optional<bool> warns;
    CellForeground foreground;
};

}  // namespace vml::app
