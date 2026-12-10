// Metric Graphs' table: the list of the lines, a row each, and their
// statistics. First the mark that removes a line, then its look, tick box and
// name in one, every metric's figure for its video, and the statistics of the
// metric selected.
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
    // What its columns are.
    struct Columns {
        std::vector<const MetricDefinition*> metrics;  // a column each, in this order
        const MetricDefinition* selected = nullptr;    // the one whose statistics follow
        std::optional<std::pair<int, int>> frames;     // a range's statistics, not the whole video's
        bool named = true;                             // headings shown, not while nothing is scored
    };
    // A metric's figure for a line's video: its mean or whole-video score.
    struct Figure {
        std::optional<double> value;
        long long identical = 0;  // its frames that score +inf, of `frames` scored
        long long frames = 0;
        bool whole_video_only = false;  // none for a range of frames
    };
    struct Row {
        int line = 0;  // its series' id
        LineStatistics statistics;
        bool scored = false;  // whether it has the metric selected: else no statistics
        QString shown;        // its name as shown, `statistics.label` its whole name
        bool ticked = true;
        bool removable = false;
        std::vector<Figure> figures{};  // of Columns::metrics
    };

    explicit StatisticsTable(QWidget* parent = nullptr);

    // The headings alone; or all of it, the columns sized to it once.
    void show_columns(const Columns& columns);
    void show_rows(const Columns& columns, const std::vector<Row>& rows);
    // `line`'s row in another look, the rest of it as it is.
    void set_look(int line, const VideoLook& look);

    std::optional<int> line_at(int row) const;
    // The lines of the rows with a cell selected, in the table's order.
    std::vector<int> selected_lines() const;
    // The first column of the selected metric's statistics.
    int details_column() const { return details_column_; }

signals:
    // The place in Columns::metrics of a metric clicked, in its heading or a cell.
    void metric_clicked(int index);
    void look_clicked(int line);
    void remove_clicked(int line);
    // The user ticked a line on or off.
    void line_ticked(int line, bool ticked);

private:
    class Filling;

    void fill_columns(const Columns& columns);
    void show_name(int row, const Row& line);
    void set_look_of(QTableWidgetItem& name, const VideoLook& look) const;
    void on_cell_clicked(int row, int column);
    void on_column_clicked(int column);
    void cap_height();

    RemoveMarkDelegate* remove_marks_ = nullptr;  // the remove column's, moved to it as columns change
    int details_column_ = 1;
    bool filling_ = false;  // its edits are not the user's
};

}  // namespace vml::app
