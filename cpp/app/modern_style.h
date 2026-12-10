// VML Modern's style: Fusion, with its tick boxes, radio buttons and
// drop-down lists drawn the app's way.
#pragma once

class QStyle;

namespace vml::app::theme {

// A new one; the application owns it once it is set (QApplication::setStyle).
QStyle* make_modern_style();
bool is_modern_style(const QStyle* style);

}  // namespace vml::app::theme
