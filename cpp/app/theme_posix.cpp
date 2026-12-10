// What macOS and Linux ask of the window's look (theme.h says why): nothing.
#include "theme.h"

#include <optional>

namespace vml::app::theme {

double system_text_scale() { return 1.0; }

std::optional<SystemColours> system_contrast() { return std::nullopt; }

}  // namespace vml::app::theme
