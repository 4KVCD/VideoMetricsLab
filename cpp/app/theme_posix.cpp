// macOS and Linux stubs for OS text scale and contrast theme (see theme.h).
#include "theme.h"

#include <optional>

namespace vml::app::theme {

double system_text_scale() { return 1.0; }

std::optional<SystemColours> system_contrast() { return std::nullopt; }

}  // namespace vml::app::theme
