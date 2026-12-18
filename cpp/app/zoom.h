// Shared zoom and pan state for Video Compare views (still frames and playback)
// so switching between source and encodes preserves magnification and viewport
// center. Coordinates are in logical pixels; `ratio` is devicePixelRatio.
#pragma once

#include <QString>

#include <array>
#include <optional>
#include <utility>

namespace vml::app {

// Preset zoom factors (25% to 800%) for the Zoom dropdown and keyboard steps.
inline constexpr std::array zoom_steps{0.25, 0.5, 1.0, 2.0, 4.0, 8.0};

// Destination rectangle in logical view pixels (may extend beyond view bounds when zoomed).
struct Placement {
    double x = 0;
    double y = 0;
    double width = 0;
    double height = 0;
};

class Zoom {
public:
    using Extent = std::pair<double, double>;  // width, height

    // nullopt = fit to view; otherwise scale factor (1.0 = 1 source px per device px).
    std::optional<double> factor;
    // Normalized [0, 1] frame coordinates currently centered in the view.
    std::pair<double, double> centre{0.5, 0.5};

    // Computes where a `frame`-pixel image is drawn in `view`.
    Placement placement(Extent view, Extent frame, double ratio) const;
    // Visible sub-region of the frame as normalized fractions [left, top, right,
    // bottom] and its corresponding clipped rectangle in logical view pixels.
    struct Visible {
        std::array<double, 4> fractions{};
        Placement drawn;
    };
    Visible visible(Extent view, Extent frame, double ratio) const;
    // True if the zoomed frame exceeds the view in either dimension.
    bool can_drag(Extent view, Extent frame, double ratio) const;
    // Pans the frame by `(dx, dy)` logical pixels, clamped to frame edges; returns true if moved.
    bool drag(double dx, double dy, Extent view, Extent frame, double ratio);
};

// Formats a zoom factor as a percentage (e.g. 1.5 -> "150%", 0.125 -> "12.5%").
QString percent_text(double factor);

}  // namespace vml::app
