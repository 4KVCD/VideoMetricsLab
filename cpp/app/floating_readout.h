// The readout over a metric's graph: a panel in a corner of the plotting
// area, up while it reads a frame, as large as its text and no larger than
// the plot.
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

namespace vml::app {

class ChartWidget;
class ReadoutLabel;
class ReadoutLayout;

// How the readout over the graph is shown (Settings > Appearance > Readout:
// Settings' graph_readout, graph_readout_corner and graph_readout_flip).
struct ReadoutStyle {
    enum class Corner { upper_left, upper_right, lower_left, lower_right };
    // Only the metric shown: the time, and each line's frame and score,
    // without the line's other metrics or each line's own time.
    bool compact = false;
    Corner corner = Corner::upper_left;
    // While the pointer is over it, it moves to the plot's other side.
    bool flip = false;
    bool operator==(const ReadoutStyle&) const = default;
};
// The style the settings' values name; one not known, its default.
ReadoutStyle readout_style(const std::string& readout, const std::string& corner, bool flip);

// The panel: the readout's own background (the tab's colour, which it is
// opaque in, so that a new text repaints the text alone and not the chart
// under it) out to a rounded edge in the axes' colour, read at each paint (a
// theme or look changed live is followed). It takes no clicks or wheel
// turns: the pointer over it still reads, zooms and drags the chart under it.
class FloatingReadout final : public QFrame {
    Q_OBJECT

public:
    // Over `chart`, whose child it is; its text's rows are `layout`'s.
    FloatingReadout(ChartWidget* chart, const ReadoutLayout& layout);

    // The corner and the flip of `style`; back in its own corner, until the
    // pointer is over it again.
    void set_place(const ReadoutStyle& style);
    // Sized to the widest text there can be for the lines `layout` has now.
    void fit();
    // Shown saying `text`: its first line (the time or frame), then a line
    // for each of `videos` videos, then any others (the Δ line).
    void say(const QString& text, std::size_t videos = 0);
    // Hidden, and its text forgotten.
    void clear();

    // The room for text in a page `width` pixels wide, in characters.
    int characters_in(int width) const;

protected:
    void paintEvent(QPaintEvent* event) override;
    // The chart's: resized, the panel is placed again; the pointer on it.
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    friend class GraphPanelTest;  // the graph's tests (tests/app)

    // In its corner (or the other side's while flipped_), sized to its text.
    void place();
    // Where the panel goes in `corner`, `size` large: inside the plot by a margin.
    QRect place_in(ReadoutStyle::Corner corner, QSize size) const;
    // Where a panel `size` large goes while flipped: the other side, or above
    // or below where it is too wide to clear the pointer that way.
    ReadoutStyle::Corner flipped_corner(QSize size) const;
    // The pointer at `position` on the chart (none: it left): with flip_, the
    // panel moves to the other side while the pointer is over its own place.
    void follow_pointer(std::optional<QPoint> position);
    // text_ as shown: wrapped to the page's width, and, where it is taller
    // than the plot, cut after the last whole video that fits, with a line
    // that says how many more there are.
    QString fitted_text() const;

    ChartWidget* chart_;
    const ReadoutLayout& layout_;
    ReadoutStyle::Corner corner_ = ReadoutStyle::Corner::upper_left;
    bool flip_ = false;
    bool flipped_ = false;  // on the side opposite corner_'s (follow_pointer)
    QString text_;
    std::size_t videos_ = 0;  // the videos' lines in it
    ReadoutLabel* label_ = nullptr;
    // The readout's monospaced font. Its rows are counted, and the label's
    // most width is measured, in it as it is here, at Qt's 12 points; the
    // label draws it in the window's size (9 at 100 % text size), so that
    // the rows take three quarters of the page's width there.
    QFont font_;
};

}  // namespace vml::app
