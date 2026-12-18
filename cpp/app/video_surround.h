// Black surround color for Video Compare views and presenters (matching
// letterbox/pillarbox bars seamlessly). Empty states use the active theme
// palette instead (FrameView::show_empty).
#pragma once

#include <QColor>

#include <array>

namespace vml::app {

// Normalized RGBA float clear color for GPU presenters.
inline constexpr std::array<float, 4> video_surround_rgba{0.0f, 0.0f, 0.0f, 1.0f};

inline QColor video_surround() { return QColor(0, 0, 0); }

}  // namespace vml::app
