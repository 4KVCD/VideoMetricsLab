// Frame and time navigation/range controls shared by Metric Graphs and Bitrate Viewer.
// Manages "Go to frame" / "Highlight range from frame ... to frame ..." spinboxes, and optional
// millisecond time boxes (enabled via set_timeline) kept in sync with frame numbers.
#pragma once

#include <QString>
#include <QWidget>

#include <functional>
#include <optional>
#include <utility>
#include <vector>

class QLineEdit;
class QPushButton;
class QSpinBox;

namespace vml::app {

class FrameControls : public QWidget {
    Q_OBJECT

public:
    explicit FrameControls(QWidget* parent = nullptr);

    // Bidirectional frame <-> time mapping provided by the host graph tab.
    struct Timeline {
        std::function<std::optional<double>(int frame)> time_of;
        std::function<std::optional<int>(double seconds, bool at_or_after)> frame_at;
    };
    void set_timeline(Timeline timeline);

    // Parses [[h:]m:]s[.fff] (dot or comma decimal) into seconds, or std::nullopt on invalid input.
    static std::optional<double> parse_time(const QString& text);
    // Formats seconds as h:mm:ss.mmm.
    static QString time_text(double seconds);

    // Ordered [start, end] frame range, or std::nullopt if incomplete or in seconds mode.
    std::optional<std::pair<int, int>> selected_frames() const;
    // Switches range selection to seconds (disabling frame range boxes with tooltip `why`) for
    // multi-fps comparisons. Clears any active range on mode switch.
    void set_range_in_seconds(bool on, const QString& why = {});
    bool range_in_seconds() const { return in_seconds_; }
    std::optional<std::pair<double, double>> selected_seconds() const;
    void set_dragged_seconds(double first, double last, bool finished);
    void set_bounds(int lo, int hi);
    void set_dragged_range(int first, int last, bool finished);
    // Clears range (`clear()` emits range_changed(true); `forget_range()` stays silent).
    void clear();
    void forget_range();

    // The boxes and the button, for the tests.
    QSpinBox* frame_spin = nullptr;
    QSpinBox* range_start_spin = nullptr;
    QSpinBox* range_end_spin = nullptr;
    QPushButton* clear_range_button = nullptr;
    // The time boxes, hidden until set_timeline.
    QLineEdit* time_edit = nullptr;
    QPushButton* time_go_button = nullptr;
    QLineEdit* range_start_time = nullptr;
    QLineEdit* range_end_time = nullptr;

signals:
    // Go to frame: the frame asked for.
    void frame_requested(int frame);
    // The range changed (selected_frames); `finished` is false while a drag
    // lasts, when a tab shades it but leaves its statistics until it ends.
    void range_changed(bool finished);

private:
    // A range box edited: the range is its two boxes' frames once both hold one.
    void on_range_box_changed();
    // Both range boxes back to "—" (no end), their signals held.
    void reset_range_boxes();
    // How refresh_range_boxes sets the boxes' bounds: exactly the graph's
    // frames and the range's ends, or, after a box's own step, left as they
    // are where they hold those already.
    enum class BoxBounds { exact, keep_wider };
    // The range boxes bounded by the graph's frames and the range's ends.
    void refresh_range_boxes(BoxBounds bounds = BoxBounds::exact);
    // Go to time: the frame shown at the time typed (the last at it or
    // before, else the first after it).
    void on_time_requested();
    // A range time box edited: from the first frame at the first time or
    // after to the last at the second or before, once both hold a time. With
    // a range chosen already only the end typed moves. The other keeps its
    // frame, never its time read back: a shown time can be another frame's
    // too (frames within one millisecond; the last of CVVDP's seconds, whose
    // frames are not each known), and that end moved.
    enum class RangeEnd { start, end };
    void on_range_time_edited(RangeEnd edited);
    // The time boxes showing the range's frames' times, and Go to time the
    // frame's, as the frames are chosen another way.
    void refresh_range_times();
    void show_frame_time(int frame);

    // Nothing (no range, the whole video) until both boxes hold a frame.
    // Each box's lowest value, shown as "—", is no end. The start boxes' end,
    // then the end boxes', either way round as they were typed: put in order
    // in the boxes, a start typed past the end became the end, and the end
    // typed next replaced it. selected_frames gives them in order.
    std::optional<std::pair<int, int>> range_;
    // The range while range_in_seconds, as range_ is otherwise.
    bool in_seconds_ = false;
    std::optional<std::pair<double, double>> seconds_;
    QString frame_range_tip_;  // the frame range boxes' own tooltip, given back after seconds
    int lo_ = 0;
    int hi_ = 0;
    std::optional<Timeline> timeline_;
    std::vector<QWidget*> time_row_;  // the time boxes and their labels
};

}  // namespace vml::app
