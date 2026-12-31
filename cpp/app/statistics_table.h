// Metric Graphs' statistics table: one row per series with a remove mark, swatch/checkbox/name,
// aggregate score for every metric, and detailed statistics for the selected metric.
#pragma once

#include <QString>
#include <QTableWidget>

#include <optional>
#include <utility>
#include <vector>

#include "line_statistics.h"
#include "series_colors.h"
#include "table_widgets.h"
#include "vml/metrics.h"

namespace vml::app {

class StatisticsTable final : public QTableWidget {
    Q_OBJECT

public:
    // Column schema configuration for the table.
    struct Columns {
        std::vector<const MetricDefinition*> metrics;  // Metric columns in display order
        const MetricDefinition* selected = nullptr;    // Metric whose detailed statistics follow
        std::optional<std::pair<int, int>> frames;     // Active frame range when filtered (nullopt = whole video)
        bool named = true;                             // Show header labels (hidden when nothing is scored)
        bool details_beside_metric = false;            // Place detail columns right after the selected metric
    };
    // One metric's summary value for a series row (mean or whole-video score).
    struct Figure {
        std::optional<double> value;
        long long identical = 0;        // Frames scoring +inf out of `frames`
        long long frames = 0;
        bool whole_video_only = false;  // True when the metric has no sub-range score (e.g. CVVDP)
    };
    struct Row {
        int line = 0;  // Series ID
        LineStatistics statistics;
        bool scored = false;            // True if the series has data for Columns::selected
        QString shown;                  // Display label (possibly shortened); statistics.label holds the full name
        bool ticked = true;
        bool removable = false;
        std::vector<Figure> figures{};  // Parallel to Columns::metrics
    };

    explicit StatisticsTable(QWidget* parent = nullptr);

    // Updates headers alone, or rebuilds headers and all rows (measuring column widths once).
    void show_columns(const Columns& columns);
    void show_rows(const Columns& columns, const std::vector<Row>& rows);
    // Updates the color/dash swatch and label foreground for `line` in place.
    void set_look(int line, const VideoLook& look);

    std::optional<int> line_at(int row) const;
    // Returns series IDs of all rows with any selected cell, in table order.
    std::vector<int> selected_lines() const;
    // Returns the first column index of the selected metric's detailed statistics.
    int details_column() const { return details_column_; }
    QSize sizeHint() const override;
    QSize minimumSizeHint() const override;

signals:
    // Emitted with the index into Columns::metrics when a metric header or cell is clicked.
    void metric_clicked(int index);
    void look_clicked(int line);
    void remove_clicked(int line);
    // Emitted when the user toggles a series visibility checkbox.
    void line_ticked(int line, bool ticked);

private:
    class Filling;

    void fill_columns(const Columns& columns);
    void scroll_to_selected(const Columns& columns);
    void show_name(int row, const Row& line);
    void set_look_of(QTableWidgetItem& name, const VideoLook& look) const;
    void on_cell_clicked(int row, int column);
    void on_column_clicked(int column);
    int height_for_rows(int rows) const;

    RemoveMarkDelegate* remove_marks_ = nullptr;  // Assigned to the trailing remove column (visually moved to 0)
    int details_column_ = 1;
    bool filling_ = false;  // Suppresses itemChanged during programmatic table updates
};

}  // namespace vml::app
