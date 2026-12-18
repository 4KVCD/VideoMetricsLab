// Corner-docked floating readout overlay for Metric Graphs: displays hovered frame scores without
// taking mouse/wheel input and auto-flips away from the cursor when enabled.
#pragma once

#include <QFont>
#include <QFrame>
#include <QPoint>
#include <QRect>
#include <QSize>
#include <QString>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "readout_layout.h"

namespace vml::app {

class ChartWidget;
class ReadoutLabel;

// Readout display preferences (Settings > Appearance > Readout).
struct ReadoutStyle {
    enum class Corner { upper_left, upper_right, lower_left, lower_right };
    bool compact = false;  // Show only the active metric (omit secondary metrics and per-line times)
    Corner corner = Corner::upper_left;
    bool flip = false;     // Move to the opposite corner while the cursor is over the panel
    bool operator==(const ReadoutStyle&) const = default;
};
ReadoutStyle readout_style(const std::string& readout, const std::string& corner, bool flip);

// Click-through opaque card overlaid on a ChartWidget corner. Uses an opaque background so
// hover updates repaint only the panel rather than the underlying chart.
class FloatingReadout final : public QFrame {
    Q_OBJECT

public:
    FloatingReadout(ChartWidget* chart, ReadoutLayout& layout);

    void set_place(const ReadoutStyle& style);
    void fit();
    // Displays `lines` (header, `videos` video lines, and optional trailing lines like delta).
    void say(std::vector<ReadoutLine> lines, std::size_t videos = 0);
    void clear();

protected:
    void paintEvent(QPaintEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    friend class GraphPanelTest;

    void place();
    QRect place_in(ReadoutStyle::Corner corner, QSize size) const;
    ReadoutStyle::Corner flipped_corner(QSize size) const;
    void follow_pointer(std::optional<QPoint> position);
    // Formats `lines_` to fit plot height: drops secondary metric rows if >50% plot height, then
    // truncates excess video rows with a "+N more" summary line.
    QString fitted_text() const;

    ChartWidget* chart_;
    ReadoutLayout& layout_;
    ReadoutStyle::Corner corner_ = ReadoutStyle::Corner::upper_left;
    bool flip_ = false;
    bool flipped_ = false;
    std::vector<ReadoutLine> lines_;
    std::size_t videos_ = 0;
    ReadoutLabel* label_ = nullptr;
    // Reference 12 pt monospace font used by fit() alongside the label's scaled window font.
    QFont font_;
};

}  // namespace vml::app
