// Internal theme state shared between theme.cpp, theme_colours.cpp, and style_sheet.cpp.
#pragma once

#include <QColor>
#include <QString>

#include <map>
#include <optional>
#include <utility>

#include "theme.h"

namespace vml::app::theme {

// Semantic colors: name -> (light, dark).
extern const std::map<QString, std::pair<QString, QString>> colours;

// VML Modern palette/stylesheet colors: name -> (light, dark).
extern const std::map<QString, std::pair<QString, QString>> modern_colours;

// Non-look color inputs: user-chosen accent, cached OS accent, and active contrast theme.
struct ColourSource {
    std::optional<QColor> accent;
    // Last observed OS accent from QGuiApplication::palette() when no app accent was set.
    std::optional<QColor> system_accent;
    // Active OS contrast-theme colors, refreshed on apply_appearance() / refresh().
    std::optional<SystemColours> contrast;
};
ColourSource& colour_source();

// Combined "light/dark" look key for change detection.
QString looks_key();

// User-chosen accent, else active look's built-in accent, else nullopt (OS accent).
std::optional<QColor> accent_chosen(bool dark);

// Returns the OS accent color (cached before any app/look accent overrides the palette).
QColor system_accent();

// Effective accent for stylesheet generation: accent_chosen(), else palette Accent.
QColor accent_in_use(bool dark);

}  // namespace vml::app::theme
