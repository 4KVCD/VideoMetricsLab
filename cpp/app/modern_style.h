// VML Modern QProxyStyle over Fusion with custom checkboxes, radio buttons,
// and combo-box popups.
#pragma once

class QStyle;

namespace vml::app::theme {

// Caller transfers ownership to QApplication::setStyle().
QStyle* make_modern_style();

}  // namespace vml::app::theme
