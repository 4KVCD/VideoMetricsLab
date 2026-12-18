// Application-wide QComboBox enhancements: hover-highlight the chevron across the entire box,
// and elide overly long labels with "…" while showing the full text in the tooltip.
#pragma once

namespace vml::app::theme {

// Installs the global event filters on qApp (call once at startup).
void install_combo_behaviour();

}  // namespace vml::app::theme
