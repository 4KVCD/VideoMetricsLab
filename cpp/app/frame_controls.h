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

    // Test accessors for frame controls.
    QSpinBox* frame_spin = nullptr;
    QSpinBox* range_start_spin = nullptr;
    QSpinBox* range_end_spin = nullptr;
    QPushButton* clear_range_button = nullptr;
    // Time controls (hidden until set_timeline() is called).
    QLineEdit* time_edit = nullptr;
    QPushButton* time_go_button = nullptr;
    QLineEdit* range_start_time = nullptr;
    QLineEdit* range_end_time = nullptr;

signals:
    // Emitted when the user requests jumping to `frame`.
    void frame_requested(int frame);
    // Emitted when the highlighted range changes; `finished` is false during live drag updates
    // so tabs can shade the range immediately and defer statistics until release.
    void range_changed(bool finished);

private:
    // Updates `range_` once both start and end frame spinboxes hold valid values.
    void on_range_box_changed();
    // Resets both range spinboxes to their unset ("—") state with signals blocked.
    void reset_range_boxes();
    // Controls whether refresh_range_boxes() clamps bounds strictly or preserves wider bounds during stepping.
    enum class BoxBounds { exact, keep_wider };
    void refresh_range_boxes(BoxBounds bounds = BoxBounds::exact);
    // Jumps to the frame at or before the entered timestamp (or the first frame after it).
    void on_time_requested();
    // Updates the edited range endpoint from its timestamp box while keeping the opposite endpoint's
    // exact frame index (avoiding rounding drift when multiple frames share a millisecond).
    enum class RangeEnd { start, end };
    void on_range_time_edited(RangeEnd edited);
    // Syncs the time boxes to match the current frame range or frame number.
    void refresh_range_times();
    void show_frame_time(int frame);

    // Unset until both range spinboxes hold a frame (the minimum spinbox value displays as "—").
    // Stored in typed (start, end) order so typing a start past the end does not swap inputs mid-edit;
    // selected_frames() returns them ordered.
    std::optional<std::pair<int, int>> range_;
    // Active range in seconds mode (mirrors `range_` for multi-fps comparisons).
    bool in_seconds_ = false;
    std::optional<std::pair<double, double>> seconds_;
    QString frame_range_tip_;  // Saved frame-range tooltip restored when leaving seconds mode
    int lo_ = 0;
    int hi_ = 0;
    std::optional<Timeline> timeline_;
    std::vector<QWidget*> time_row_;  // Time input widgets and their labels
};

}  // namespace vml::app
