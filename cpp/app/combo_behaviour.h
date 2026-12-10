// What every drop-down in the app does beyond Qt's own: its chevron lit
// wherever on it the pointer is, and a text too long for its field cut with
// "…" and whole in its tooltip.
#pragma once

namespace vml::app::theme {

// Installed on the application, once, for every drop-down there will be.
void install_combo_behaviour();

}  // namespace vml::app::theme
