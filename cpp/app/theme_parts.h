// What the files of the theme (theme.h) share: theme.cpp, which applies it;
// theme_colours.cpp, its colours and looks; and style_sheet.cpp. Private to
// them.
#pragma once

#include <QColor>
#include <QString>

#include <map>
#include <optional>
#include <utility>

#include "theme.h"

namespace vml::app::theme {

// name -> (light, dark)
extern const std::map<QString, std::pair<QString, QString>> colours;

// name -> (light, dark): the VML Modern interface's colours, its palette's
// and its style sheet's (modern_style_sheet). The accent is the palette's.
extern const std::map<QString, std::pair<QString, QString>> modern_colours;

// What the window's colours are taken from besides its looks: the accent
// chosen, and what the system says.
struct ColourSource {
    std::optional<QColor> accent;
    // The system's accent as last seen in the palette while the app set
    // none there (system_accent()): Qt's, for the colour scheme then.
    std::optional<QColor> system_accent;
    // The contrast theme's colours while one is on, as last read
    // (system_contrast), once the appearance is applied.
    std::optional<SystemColours> contrast;
};
ColourSource& colour_source();

// The looks asked for, as one text: a change of either is a change.
QString looks_key();

// The accent chosen, else the look's own (Mocha's amber, Desert's burnt
// orange) while it is in use; none: the system's.
std::optional<QColor> accent_chosen(bool dark);

// The system's accent: the application palette's while the app sets none
// there (Qt's, for the colour scheme in use); while it has one of the app's
// (a look's, just after a switch away from it), as last seen so.
QColor system_accent();

// The accent in use: the one chosen, else the palette's (the system's).
QColor accent_in_use(bool dark);

}  // namespace vml::app::theme
