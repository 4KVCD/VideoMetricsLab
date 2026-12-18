// Composes exported graph PNGs (Metric Graphs and Bitrate Viewer): adds a title, optional legend
// keys, and a colour-keyed statistics table beneath the rendered ChartWidget pixmap.
#pragma once

#include <QColor>
#include <QFont>
#include <QPixmap>
#include <QString>

#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "series_colors.h"
#include "theme.h"

namespace vml::app {

// Platform monospace font for aligned numeric tables/readouts (avoids Qt's ~100 ms font fallback).
#ifdef __APPLE__
inline constexpr const char* number_font_family = "Menlo";
#else
inline constexpr const char* number_font_family = "Consolas";
#endif

// Legend table beneath the chart: {column headers, rows of (label, VideoLook, cell strings)}.
using ExportTable = std::pair<std::vector<QString>, std::vector<std::tuple<QString, VideoLook, std::vector<QString>>>>;

// Extra coloured legend token placed after the title (e.g. Bitrate frame-type I/P/B dots).
struct ExportKey {
    QString text;
    QColor color;
};

// Renders `title` (plus `keys`), `chart`, and `table` at `chart`'s device pixel ratio in `colours`.
QPixmap export_image(QPixmap chart, const QString& title, const ExportTable& table, const QFont& font,
                     const theme::ChartColours& colours, std::span<const ExportKey> keys = {});

}  // namespace vml::app
