#include "zoom.h"

#include <algorithm>

#include "vml/number_format.h"

namespace vml::app {

namespace {

// Clamps normalized `centre` so an oversized frame always fills the viewport
// (or returns 0.5 to center a frame that fits inside `view`).
double centred(double centre, double view, double size) {
    if (size <= view) {
        return 0.5;
    }
    const double margin = view / (2 * size);
    return std::min(std::max(centre, margin), 1 - margin);
}

}  // namespace

Placement Zoom::placement(Extent view, Extent frame, double ratio) const {
    const auto [view_width, view_height] = view;
    const auto [frame_width, frame_height] = frame;
    const double scale =
        factor ? *factor / ratio : std::min(view_width / frame_width, view_height / frame_height);
    const double width = frame_width * scale;
    const double height = frame_height * scale;
    return {view_width / 2 - centred(centre.first, view_width, width) * width,
            view_height / 2 - centred(centre.second, view_height, height) * height, width, height};
}

Zoom::Visible Zoom::visible(Extent view, Extent frame, double ratio) const {
    const Placement place = placement(view, frame, ratio);
    const double left = std::max(0.0, place.x);
    const double top = std::max(0.0, place.y);
    const double right = std::min(view.first, place.x + place.width);
    const double bottom = std::min(view.second, place.y + place.height);
    return {{(left - place.x) / place.width, (top - place.y) / place.height, (right - place.x) / place.width,
             (bottom - place.y) / place.height},
            {left, top, right - left, bottom - top}};
}

bool Zoom::can_drag(Extent view, Extent frame, double ratio) const {
    const Placement place = placement(view, frame, ratio);
    return place.width > view.first + 0.5 || place.height > view.second + 0.5;
}

bool Zoom::drag(double dx, double dy, Extent view, Extent frame, double ratio) {
    if (!factor) {
        return false;
    }
    const Placement place = placement(view, frame, ratio);
    const std::pair<double, double> current{(view.first / 2 - place.x) / place.width,
                                            (view.second / 2 - place.y) / place.height};
    const std::pair<double, double> moved{centred(current.first - dx / place.width, view.first, place.width),
                                          centred(current.second - dy / place.height, view.second, place.height)};
    if (moved == current) {
        return false;
    }
    centre = moved;
    return true;
}

QString percent_text(double factor) {
    // Format to one decimal place, stripping trailing ".0".
    return QString::fromStdString(format_general(python_round(factor * 100, 1)) + "%");
}

}  // namespace vml::app
