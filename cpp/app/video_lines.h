// Per-video progress rows shown below the Run button: aligned columns for
// name, progress bar, percentage, and ETA/status, plus up to `most_below`
// detail lines (CPU, GPU, decoders). Once a video shows detail lines, those
// slots stay reserved so rows below do not jump. Tooltips are suppressed.
#pragma once

#include <QString>
#include <QStringList>
#include <QWidget>

#include <map>
#include <memory>
#include <optional>
#include <vector>

class QGridLayout;

namespace vml::app {

// Display state for one active video's progress row.
struct VideoLine {
    QString name;
    std::optional<double> done{};  // progress [0, 1], or nullopt when frame count is unknown
    QString percent{};             // empty until first frame arrives
    QString beside{};              // ETA or status text
    QStringList below{};           // up to `most_below` detail lines
    bool operator==(const VideoLine&) const = default;
};

class VideoLines : public QWidget {
    Q_OBJECT

public:
    static constexpr int most_below = 3;  // CPU, GPU, and decoder detail lines

    // Pre-allocates slots for up to `most` concurrent videos.
    explicit VideoLines(int most, QWidget* parent = nullptr);
    ~VideoLines() override;

    // Updates video `index`'s progress row (displayed in ascending index order).
    void set(int index, VideoLine line);
    // Removes video `index`, shifting subsequent rows up.
    void close(int index);
    void clear();

protected:
    void resizeEvent(QResizeEvent* event) override;
    void changeEvent(QEvent* event) override;
    // Suppresses tooltips (including elided-label tooltips) on child labels.
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Row;

    // Assigns active lines to pre-allocated rows and hides unused rows.
    void show_lines();
    // Populates `row` from `line`, or hides it when `line` is nullptr.
    void show(Row& row, const VideoLine* line);
    // Sizes the name column (capped at 40% of widget width) and percent column.
    void fit_columns();

    QGridLayout* grid_;
    std::vector<std::unique_ptr<Row>> rows_;
    std::map<int, VideoLine> lines_;
};

}  // namespace vml::app
