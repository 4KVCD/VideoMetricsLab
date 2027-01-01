// Internal theme state shared between theme.cpp, theme_colours.cpp, and style_sheet.cpp.
#pragma once

#include <QColor>
#include <QString>

#include <map>
#include <optional>
#include <utility>

#include "theme.h"

namespace vml::app::theme {

bool scheme_is_dark();
#ifdef __linux__
SystemColours linux_contrast_colours(bool dark);
#endif

// Every token needs a contrast role as well as its light and dark defaults.
struct ColourToken {
    ColourToken(const char* day, const char* night, QColor SystemColours::*role)
        : light(day), dark(night), contrast(role) {}

    QString light;
    QString dark;
    QColor SystemColours::*contrast;
    QColor for_look(const QString& key, bool dark_mode) const;
};

extern const std::map<QString, ColourToken> colours;
extern const std::map<QString, ColourToken> modern_colours;

// Stylesheet-only placeholder tokens not defined in modern_colours.
inline constexpr std::pair<const char*, QColor SystemColours::*> sheet_roles[] = {
    {"accent", &SystemColours::highlight},
    {"accent_text", &SystemColours::highlight_text},
    {"accent_hover", &SystemColours::highlight},
    {"accent_pressed", &SystemColours::highlight},
    {"accent_tint", &SystemColours::highlight},
    {"danger_tint", &SystemColours::highlight},
    {"hover_text", &SystemColours::highlight_text},
    {"tint_text", &SystemColours::highlight_text},
    {"notice", &SystemColours::window},
    {"choice_tint", &SystemColours::window},
    {"button", &SystemColours::button},
    {"button_text", &SystemColours::button_text},
    {"danger_hover_text", &SystemColours::highlight_text},
};

// Non-look color inputs: user-chosen accent, cached OS accent, and active contrast theme.
struct ColourSource {
    // Qt's Linux plugins can ignore setColorScheme, including under WSLg.
    std::optional<bool> requested_dark;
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
