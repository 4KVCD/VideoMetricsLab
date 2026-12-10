// The window's colours by name, in each look, in light and dark and in a
// contrast theme, and the charts'; and which look is asked for.
#include "theme.h"

#include <QApplication>
#include <QBrush>
#include <QGuiApplication>
#include <QPainter>
#include <QPalette>
#include <QPen>
#include <QPixmap>
#include <QRectF>
#include <QSize>
#include <QString>
#include <QStyleHints>
#include <QTableWidgetItem>
#include <QVariant>

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "i18n.h"
#include "theme_parts.h"

namespace vml::app::theme {

const std::map<QString, std::pair<QString, QString>> colours = {
    {"muted", {"#666666", "#a6a6a6"}},      // hints and secondary text
    {"faint", {"#888888", "#8c8c8c"}},      // n/a cells
    {"dimmed", {"#999999", "#7a7a7a"}},     // a row's cells while it is not the one shown
    {"run_line", {"#444444", "#c8c8c8"}},   // the per-video progress lines
    {"failed", {"#a03030", "#ff8a80"}},
    {"stale", {"#8a6d00", "#e6c35c"}},
    {"good", {"#207020", "#81c784"}},
    {"error_border", {"#cc3333", "#ef6a6a"}},
    {"banner_background", {"#fff3cd", "#4d4012"}},
    {"banner_border", {"#ffe08a", "#8f7623"}},
    {"banner_text", {"#3d3000", "#fff0c2"}},
    {"link", {"#2a5db0", "#8ab4f8"}},       // a graph table heading that sorts
    {"link_selected", {"#12327a", "#c2d7ff"}},
    // Behind the graph statistics' means, and the selected metric's.
    {"mean_tint", {"#f4f6fa", "#262a31"}},
    {"mean_selected", {"#cfe0fa", "#27406a"}},
    // Behind a metric's best and worst score in the video table
    // (Highlight best/worst scores).
    {"best", {"#c8e6c9", "#1e4d2b"}},
    {"worst", {"#ffcdd2", "#5c2328"}},
};

const std::map<QString, std::pair<QString, QString>> modern_colours = {
    {"window", {"#f3f3f5", "#141416"}},         // the window behind the cards
    {"card", {"#ffffff", "#252528"}},           // a group box, a table, a menu
    {"card_alt", {"#f6f6f8", "#29292d"}},       // a table's every other row
    {"inset", {"#f5f5f7", "#2a2a2e"}},          // a box inside a card, without an edge
    {"raised", {"#ececf0", "#2e2e33"}},         // a button, a table's header, a toolbar
    {"hover", {"#e2e2e8", "#37373d"}},
    {"pressed", {"#d6d6dd", "#2a2a2f"}},
    {"field", {"#ffffff", "#1f1f22"}},          // a text box, a list to pick from
    {"border", {"#dedee3", "#34343a"}},
    {"border_strong", {"#c5c5cd", "#45454c"}},  // a control's own edge
    {"text", {"#1d1d21", "#e8e8ea"}},
    {"text_soft", {"#3c3c44", "#c4c4cc"}},      // headings of a table
    {"text_muted", {"#5f5f69", "#a9a9b0"}},     // a tab not shown
    {"disabled", {"#9a9aa3", "#75757d"}},
    {"scroll", {"#c0c0c8", "#4a4a52"}},
    {"danger", {"#b3261e", "#ff9a8f"}},
    {"danger_border", {"#e3a9a3", "#6b3530"}},
    {"tile_edge", {"transparent", "transparent"}},  // a tile's edge: none where it is raised off its card
};

ColourSource& colour_source() {
    static ColourSource source;
    return source;
}

namespace {

// A look, one of Light's or of Dark's: VML Modern's colours, in part
// replaced, and all there is to say of it (N_: translated where shown).
struct Look {
    QString id;  // Settings' light_look or dark_look
    bool dark;
    const char* name;
    const char* tip = nullptr;         // what it is like: its button's tooltip
    std::map<QString, QString> modern{};  // in place of modern_colours'
    std::map<QString, QString> window{};  // in place of some of `colours`'
    std::optional<ChartColours> chart{};
    std::optional<QColor> accent{};    // its own, used while no accent is chosen
    const char* accent_tip = nullptr;  // whose that is, with one
};

// Mocha, in place of Modern's dark colours: a dark chocolate
// brown behind lighter brown cards, cream text, after the Solar Dusk
// palette (shadcn), whose amber is Mocha's accent (mocha_accent). The window
// is a deep brown, not near-black, so that it reads as brown.
const std::map<QString, QString> mocha_colours = {
    {"window", "#1b130e"},
    {"card", "#251c16"},
    {"card_alt", "#291f18"},
    {"inset", "#2b2019"},
    {"raised", "#32261e"},
    {"hover", "#3f3128"},
    {"pressed", "#211812"},
    {"field", "#16100c"},
    {"border", "#382c24"},
    {"border_strong", "#4f4034"},
    {"text", "#fbf4ec"},
    {"text_soft", "#e6d8cb"},
    {"text_muted", "#b8a596"},
    {"disabled", "#877668"},
    {"scroll", "#67564a"},
    {"danger", "#f87171"},
    {"danger_border", "#7f2d2a"},
};

// name -> colour: Mocha's in place of a few of `colours`' dark ones, whose
// blue would clash with its amber: Metric Graphs' statistics and their
// sorting headings.
const std::map<QString, QString> mocha_window_colours = {
    {"mean_tint", "#30241c"},
    {"mean_selected", "#6a4419"},
    {"link", "#fbbf24"},
    {"link_selected", "#fde68a"},
};

// Dim: every one of Light's surfaces the same step darker (0.08 of OKLab's
// lightness), for less glare; its text as Light's.
const std::map<QString, QString> dim_colours = {
    {"window", "#d9d9db"}, {"card", "#e4e4e4"},  {"card_alt", "#dcdcde"}, {"inset", "#dbdbdd"},
    {"raised", "#d2d2d6"}, {"hover", "#c8c8ce"}, {"pressed", "#bcbcc3"},  {"field", "#e4e4e4"},
    {"border", "#c4c4c9"}, {"border_strong", "#acacb3"}, {"scroll", "#a7a7af"},
};
const std::map<QString, QString> dim_window_colours = {
    {"mean_tint", "#dadcdf"}, {"mean_selected", "#b5c6df"},     {"best", "#aeccb0"},
    {"worst", "#e4b3b8"},     {"banner_background", "#e4d9b3"}, {"banner_border", "#e4c670"},
};

// Paper: Dim's step, warmed a little, as unbleached paper is.
const std::map<QString, QString> paper_colours = {
    {"window", "#ddd8d2"}, {"card", "#e9e4dc"},  {"card_alt", "#e0dbd5"}, {"inset", "#dfdad4"},
    {"raised", "#d6d1cd"}, {"hover", "#ccc8c5"}, {"pressed", "#c0bcbb"},  {"field", "#e9e4dc"},
    {"border", "#c8c4c1"}, {"border_strong", "#b0abab"}, {"scroll", "#aba6a7"},
};
const std::map<QString, QString> paper_window_colours = {
    {"mean_tint", "#dedbd7"}, {"mean_selected", "#bac6d7"},     {"best", "#b3cba7"},
    {"worst", "#e8b3b0"},     {"banner_background", "#e9d8aa"}, {"banner_border", "#e8c564"},
};

// Desert: Windows 11's Desert contrast theme (hcwhite.theme), its
// background, text, gray text and link, with dark edges as contrast themes
// draw them, and its selection's burnt orange as the accent.
const std::map<QString, QString> desert_colours = {
    {"window", "#fffaef"},     {"card", "#fffaef"},          {"card_alt", "#f7efde"}, {"inset", "#faf3e4"},
    {"raised", "#fffaef"},     {"hover", "#f2e6cc"},         {"pressed", "#e8d8b6"},  {"field", "#ffffff"},
    {"border", "#808080"},     {"border_strong", "#3d3d3d"}, {"text", "#202020"},     {"text_soft", "#3d3d3d"},
    {"text_muted", "#676767"}, {"disabled", "#676767"},      {"scroll", "#808080"},   {"danger", "#a4262c"},
    {"danger_border", "#a4262c"},
    {"tile_edge", "#808080"},  // its tiles are its cards' colour: an edge, as a contrast theme draws one
};
const std::map<QString, QString> desert_window_colours = {
    {"muted", "#676767"},         {"faint", "#676767"},         {"dimmed", "#808080"},
    {"run_line", "#3d3d3d"},      {"link", "#1c5e75"},          {"link_selected", "#0e3442"},
    {"mean_tint", "#f7efde"},     {"mean_selected", "#f1d6c2"}, {"banner_background", "#fff0c8"},
    {"banner_border", "#903909"}, {"banner_text", "#202020"},
};

// Joker: plum surfaces, lavender-white text, a vivid green accent and
// purple links, after the Dracula palette (MIT), warmed toward plum.
const std::map<QString, QString> joker_colours = {
    {"window", "#1c1724"},        {"card", "#251e30"},       {"card_alt", "#2a2236"}, {"inset", "#2b2338"},
    {"raised", "#322940"},        {"hover", "#403552"},      {"pressed", "#201a29"},  {"field", "#18131f"},
    {"border", "#362c45"},        {"border_strong", "#4d405f"}, {"text", "#f6f2fa"},  {"text_soft", "#ddd4e8"},
    {"text_muted", "#ab9fbf"},    {"disabled", "#6f6385"},   {"scroll", "#57496b"},   {"danger", "#ff6b81"},
    {"danger_border", "#73304a"},
};
const std::map<QString, QString> joker_window_colours = {
    {"mean_tint", "#2d2539"}, {"mean_selected", "#3f3157"}, {"link", "#bd93f9"},
    {"link_selected", "#e0ccff"}, {"muted", "#ab9fbf"},     {"faint", "#ab9fbf"},
};

// Nitrate and Phosphor: sepia film noir, from one palette (cream #f8dbaf,
// gold #c2a269, khaki #b39966, umber #584625, green-black #0c130b). Nitrate's
// surfaces are the green-tinged black, cold shadow under warm cream text, as
// an old print; Phosphor's a neutral near-black with umber edges and brighter
// cream, for the most contrast. Both take the gold as their accent.
const std::map<QString, QString> nitrate_colours = {
    {"window", "#0a0f09"},        {"card", "#121810"},       {"card_alt", "#161c13"}, {"inset", "#171d14"},
    {"raised", "#1e2419"},        {"hover", "#2a2f22"},      {"pressed", "#0e130c"},  {"field", "#080c07"},
    {"border", "#232a1e"},        {"border_strong", "#3a3f2c"}, {"text", "#f8dbaf"},  {"text_soft", "#e6c896"},
    {"text_muted", "#b39966"},    {"disabled", "#6e6448"},   {"scroll", "#474530"},   {"danger", "#e07a5f"},
    {"danger_border", "#6a3324"},
};
const std::map<QString, QString> nitrate_window_colours = {
    {"mean_tint", "#1b2117"}, {"mean_selected", "#3b3420"}, {"link", "#c2a269"},
    {"link_selected", "#f8dbaf"}, {"muted", "#b39966"},     {"faint", "#b39966"},
};
const std::map<QString, QString> phosphor_colours = {
    {"window", "#080808"},        {"card", "#111110"},       {"card_alt", "#151513"}, {"inset", "#161614"},
    {"raised", "#1c1b18"},        {"hover", "#2a2720"},      {"pressed", "#0c0c0b"},  {"field", "#050505"},
    {"border", "#584625"},        {"border_strong", "#b39966"}, {"text", "#fbe6c6"},  {"text_soft", "#f8dbaf"},
    {"text_muted", "#c2a269"},    {"disabled", "#7a6b50"},   {"scroll", "#584625"},   {"danger", "#ff8a70"},
    {"danger_border", "#8a3b2a"},
};
const std::map<QString, QString> phosphor_window_colours = {
    {"mean_tint", "#1a1814"}, {"mean_selected", "#3f331e"}, {"link", "#f8dbaf"},
    {"link_selected", "#ffffff"}, {"muted", "#c2a269"},     {"faint", "#c2a269"},
};

// The system colour each of Modern's colours is drawn in, in a contrast
// theme (contrast_colour): modern_colours', colours' and the sheet's own
// names. Surfaces are the background, edges and text the text, as Windows'
// own controls draw them; what is disabled is gray text; what is pointed at
// or selected the highlight with its text; links the link. The tints
// (Metric Graphs' means, a video's best and worst scores, a banner, a
// notice) are the background: a contrast theme has no tints.
using SystemColour = QColor SystemColours::*;
const std::map<QString, SystemColour>& contrast_table() {
    static const std::map<QString, SystemColour> table = {
        // modern_colours
        {"window", &SystemColours::window},
        {"card", &SystemColours::window},
        {"card_alt", &SystemColours::window},
        {"inset", &SystemColours::window},
        {"raised", &SystemColours::window},
        {"hover", &SystemColours::highlight},
        {"pressed", &SystemColours::highlight},
        {"field", &SystemColours::window},
        {"border", &SystemColours::window_text},
        {"border_strong", &SystemColours::window_text},
        {"text", &SystemColours::window_text},
        {"text_soft", &SystemColours::window_text},
        {"text_muted", &SystemColours::window_text},
        {"disabled", &SystemColours::gray_text},
        {"scroll", &SystemColours::window_text},
        {"danger", &SystemColours::window_text},
        {"danger_border", &SystemColours::window_text},
        {"tile_edge", &SystemColours::window_text},
        // colours
        {"muted", &SystemColours::window_text},
        {"faint", &SystemColours::gray_text},
        {"dimmed", &SystemColours::gray_text},
        {"run_line", &SystemColours::window_text},
        {"failed", &SystemColours::window_text},
        {"stale", &SystemColours::window_text},
        {"good", &SystemColours::window_text},
        {"error_border", &SystemColours::window_text},
        {"banner_background", &SystemColours::window},
        {"banner_border", &SystemColours::window_text},
        {"banner_text", &SystemColours::window_text},
        {"link", &SystemColours::link},
        {"link_selected", &SystemColours::link},
        {"mean_tint", &SystemColours::window},
        {"mean_selected", &SystemColours::window},
        {"best", &SystemColours::window},
        {"worst", &SystemColours::window},
        // the sheet's own (sheet_own_names)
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
    return table;
}

// Light's chart on `card`: its lines and text as Light's.
ChartColours light_chart_on(const QColor& card) {
    return {card, QColor(40, 40, 40), QColor(90, 90, 90), QColor(0, 0, 0, 40), QColor(120, 120, 120),
            QColor(120, 60, 200), QColor(40, 110, 230, 40)};
}

// The looks, Light's and then Dark's, in the order they are offered. Light
// and Dark themselves replace nothing: Modern's own colours.
const std::vector<Look>& looks() {
    static const std::vector<Look> all = {
        {.id = "light", .dark = false, .name = N_("Light")},
        {.id = "dim",
         .dark = false,
         .name = N_("Dim"),
         .tip = N_("Light, a step darker throughout, for less glare."),
         .modern = dim_colours,
         .window = dim_window_colours,
         .chart = light_chart_on(QColor("#e4e4e4"))},
        {.id = "paper",
         .dark = false,
         .name = N_("Paper"),
         .tip = N_("Dim, warmed a little, like unbleached paper."),
         .modern = paper_colours,
         .window = paper_window_colours,
         .chart = light_chart_on(QColor("#e9e4dc"))},
        {.id = "desert",
         .dark = false,
         .name = N_("Desert"),
         .tip = N_("Warm cream with dark text and edges and a burnt-orange accent, after Windows' Desert contrast "
                   "theme."),
         .modern = desert_colours,
         .window = desert_window_colours,
         .chart = ChartColours{QColor("#fffaef"), QColor("#3d3d3d"), QColor("#676767"), QColor(0, 0, 0, 40),
                               QColor("#676767"), QColor(120, 60, 200), QColor(144, 57, 9, 40)},
         .accent = QColor("#903909"),
         .accent_tip = N_("The theme's own accent: Desert's burnt orange.")},
        {.id = "dark", .dark = true, .name = N_("Dark")},
        {.id = "mocha",
         .dark = true,
         .name = N_("Mocha"),
         .tip = N_("Dark chocolate browns with an amber accent."),
         .modern = mocha_colours,
         .window = mocha_window_colours,
         // its card and cream text
         .chart = ChartColours{QColor("#251c16"), QColor("#ece0d4"), QColor("#b8a596"), QColor(255, 247, 237, 34),
                               QColor("#b8a596"), QColor(253, 186, 116), QColor(245, 158, 11, 48)},
         .accent = QColor("#d97706"),
         .accent_tip = N_("The theme's own accent: Mocha's amber.")},
        {.id = "joker",
         .dark = true,
         .name = N_("Joker"),
         .tip = N_("Plum purples with a vivid green accent."),
         .modern = joker_colours,
         .window = joker_window_colours,
         .chart = ChartColours{QColor("#251e30"), QColor("#f6f2fa"), QColor("#ab9fbf"), QColor(246, 242, 250, 28),
                               QColor("#ab9fbf"), QColor("#ff79c6"), QColor(80, 250, 123, 40)},
         .accent = QColor("#50fa7b"),
         .accent_tip = N_("The theme's own accent: Joker's green.")},
        {.id = "nitrate",
         .dark = true,
         .name = N_("Nitrate"),
         .tip = N_("Green-black shadows with cream text and a gold accent, like an old film print."),
         .modern = nitrate_colours,
         .window = nitrate_window_colours,
         .chart = ChartColours{QColor("#121810"), QColor("#f8dbaf"), QColor("#b39966"), QColor(248, 219, 175, 26),
                               QColor("#b39966"), QColor("#f8dbaf"), QColor(194, 162, 105, 44)},
         .accent = QColor("#c2a269"),
         .accent_tip = N_("The theme's own accent: Nitrate's gold.")},
        {.id = "phosphor",
         .dark = true,
         .name = N_("Phosphor"),
         .tip = N_("Near-black with umber edges, bright cream text and a gold accent, for the most contrast."),
         .modern = phosphor_colours,
         .window = phosphor_window_colours,
         .chart = ChartColours{QColor("#111110"), QColor("#fbe6c6"), QColor("#c2a269"), QColor(248, 219, 175, 34),
                               QColor("#c2a269"), QColor("#f8dbaf"), QColor(194, 162, 105, 50)},
         .accent = QColor("#c2a269"),
         .accent_tip = N_("The theme's own accent: Phosphor's gold.")},
    };
    return all;
}

// The look called `id`; none where there is none.
const Look* look_called(const QString& id) {
    const auto found = std::ranges::find(looks(), id, &Look::id);
    return found == looks().end() ? nullptr : &*found;
}

// `id` where it is one of Light's looks, or of Dark's, else Light or Dark
// itself: a dark look for light would draw light in dark colours.
QString look_of(bool dark, const QString& id) {
    const Look* look = look_called(id);
    return look != nullptr && look->dark == dark ? id : dark ? QStringLiteral("dark") : QStringLiteral("light");
}

// The looks Settings asks for (apply_theme).
struct LooksAsked {
    QString light = QStringLiteral("light");
    QString dark = QStringLiteral("dark");
};
LooksAsked& looks_asked() {
    static LooksAsked asked;
    return asked;
}

// The look in use for `dark` (Settings' dark or light look).
const Look& look_for(bool dark) { return *look_called(dark ? looks_asked().dark : looks_asked().light); }

}  // namespace

QString looks_key() { return looks_asked().light + '/' + looks_asked().dark; }

std::optional<QColor> accent_chosen(bool dark) {
    if (colour_source().accent) {
        return colour_source().accent;
    }
    return look_for(dark).accent;
}

QColor system_accent() {
    std::optional<QColor>& system = colour_source().system_accent;
    const QPalette palette = QGuiApplication::palette();
    if (!palette.isBrushSet(QPalette::Active, QPalette::Accent) || !system) {
        system = palette.color(QPalette::Accent);
    }
    return *system;
}

QColor accent_in_use(bool dark) {
    return accent_chosen(dark).value_or(QGuiApplication::palette().color(QPalette::Accent));
}

bool is_dark() {
    if (QGuiApplication::instance() == nullptr) {
        return false;
    }
    if (const std::optional<SystemColours>& system = colour_source().contrast) {
        return system->window.lightness() < 128;  // the contrast theme's, whatever Settings asks for
    }
    const Qt::ColorScheme scheme = QGuiApplication::styleHints()->colorScheme();
    if (scheme == Qt::ColorScheme::Dark) {
        return true;
    }
    if (scheme == Qt::ColorScheme::Light) {
        return false;
    }
    return QGuiApplication::palette().window().color().lightness() < 128;
}

QColor accent_shown() {
    if (const std::optional<SystemColours>& system = colour_source().contrast) {
        return system->highlight;
    }
    if (const std::optional<QColor> chosen = accent_chosen(is_dark())) {
        return *chosen;
    }
    return system_accent();  // not the palette's alone: it may still have a look's
}

QString look() {
    if (in_contrast_theme()) {
        return QStringLiteral("contrast");  // its colours alone, whichever looks are asked for
    }
    return is_dark() ? looks_asked().dark : looks_asked().light;
}

bool is_mocha() { return look() == "mocha"; }

QColor mocha_accent() { return *look_accent("mocha"); }

std::optional<QColor> look_accent(const QString& name) {
    const Look* look = look_called(name);
    return look != nullptr ? look->accent : std::nullopt;
}

QString look_tip(const QString& name) {
    const Look* look = look_called(name);
    return look != nullptr && look->tip != nullptr ? app::tr(look->tip) : QString();
}

QString look_accent_tip(const QString& name) {
    const Look* look = look_called(name);
    return look != nullptr && look->accent_tip != nullptr ? app::tr(look->accent_tip) : QString();
}

QPixmap look_swatch(const QString& name, int size) {
    const Look* look = look_called(name);
    const auto colour = [look](const char* key) {
        if (look != nullptr) {
            if (const auto own = look->modern.find(QString::fromLatin1(key)); own != look->modern.end()) {
                return QColor(own->second);
            }
        }
        const auto& pair = modern_colours.at(QString::fromLatin1(key));
        return QColor(look != nullptr && look->dark ? pair.second : pair.first);
    };
    // The square at the left, a gap after it for the text beside it.
    const int gap = std::max(4, size / 3);
    const qreal ratio = qApp != nullptr ? qApp->devicePixelRatio() : 1.0;
    QPixmap swatch(QSize(size + gap, size) * ratio);
    swatch.setDevicePixelRatio(ratio);
    swatch.fill(Qt::transparent);
    QPainter painter(&swatch);
    painter.setRenderHint(QPainter::Antialiasing);
    const QRectF card(0.5, 0.5, size - 1.0, size - 1.0);
    painter.setPen(QPen(colour("border_strong"), 1.0));
    painter.setBrush(colour("card"));
    painter.drawRoundedRect(card, 3.0, 3.0);
    painter.setPen(Qt::NoPen);
    painter.setBrush(colour("text"));
    const qreal bar = std::max(2.0, size / 8.0);
    painter.drawRoundedRect(QRectF(size * 0.22, size * 0.28, size * 0.56, bar), bar / 2, bar / 2);
    painter.setBrush(look_accent(name).value_or(colour("text_muted")));
    painter.drawRoundedRect(QRectF(size * 0.22, size * 0.58, size * 0.34, bar), bar / 2, bar / 2);
    return swatch;
}

QColor color(const char* name, std::optional<bool> dark) {
    const QString key = QString::fromUtf8(name);
    if (!dark) {  // the window's own colours, in its look
        if (const std::optional<SystemColours>& system = colour_source().contrast) {
            (void)colours.at(key);  // a name only colours has, as without a contrast theme
            return contrast_colour(name, *system);
        }
        const Look& look = look_for(is_dark());
        if (const auto found = look.window.find(key); found != look.window.end()) {
            return QColor(found->second);
        }
    }
    const auto& pair = colours.at(key);
    return QColor(dark.value_or(is_dark()) ? pair.second : pair.first);
}

QColor readable(const QColor& series_colour) {
    if (is_dark()) {
        return series_colour.lighter(150);
    }
    // A pale colour (the color-blind palette's yellow) darkened on a light
    // background, where it hardly reads as text.
    const int luma = (299 * series_colour.red() + 587 * series_colour.green() + 114 * series_colour.blue()) / 1000;
    return luma > 170 ? series_colour.darker(170) : series_colour;
}

QColor selected_column() {
    if (in_contrast_theme()) {
        return color("mean_selected");
    }
    // As the style sheet's accent_tint (26% dark, 20% light), laid on the
    // mean columns' tint so that the cell stays opaque.
    const QColor base = color("mean_tint");
    const QColor accent = accent_shown();
    const double share = is_dark() ? 0.30 : 0.24;
    const auto mix = [share](int under, int over) {
        return static_cast<int>(std::lround(under + (over - under) * share));
    };
    return {mix(base.red(), accent.red()), mix(base.green(), accent.green()), mix(base.blue(), accent.blue())};
}

ChartColours chart_colours(std::optional<bool> dark) {
    if (!dark) {  // the window's own colours, in its look
        if (const std::optional<SystemColours>& system = colour_source().contrast) {
            return contrast_chart_colours(*system);
        }
        if (const std::optional<ChartColours>& chart = look_for(is_dark()).chart) {
            return *chart;
        }
    }
    if (dark.value_or(is_dark())) {
        return {QColor(30, 30, 30), QColor(220, 220, 220), QColor(150, 150, 150), QColor(255, 255, 255, 38),
                QColor(170, 170, 170), QColor(200, 160, 255), QColor(120, 170, 255, 48)};
    }
    return light_chart_on(QColor("white"));
}

ChartColours export_chart_colours(const std::string& palette, const std::string& background, const std::string& text) {
    ChartColours exported = chart_colours(palette == "dark"     ? std::optional<bool>(true)
                                          : palette == "window" ? std::nullopt
                                                                : std::optional<bool>(false));
    const QColor chosen_background(QString::fromStdString(background));
    const QColor chosen_text(QString::fromStdString(text));
    if (!chosen_background.isValid() && !chosen_text.isValid()) {
        return exported;
    }
    if (chosen_background.isValid()) {
        exported.background = chosen_background;
    }
    if (chosen_text.isValid()) {
        exported.text = chosen_text;
    }
    // The axes part way from the background to the text, as the palettes'
    // are; the grid the text, faint, as theirs is.
    const auto mix = [](const QColor& from, const QColor& to, double share) {
        return QColor::fromRgbF(static_cast<float>(from.redF() + (to.redF() - from.redF()) * share),
                                static_cast<float>(from.greenF() + (to.greenF() - from.greenF()) * share),
                                static_cast<float>(from.blueF() + (to.blueF() - from.blueF()) * share));
    };
    exported.axis = mix(exported.background, exported.text, 0.6);
    exported.grid = exported.text;
    exported.grid.setAlpha(40);
    return exported;
}

void foreground(QTableWidgetItem* item, std::optional<QColor> colour) {
    item->setData(Qt::ForegroundRole, colour ? QVariant(*colour) : QVariant());
}

void recolour(QTableWidgetItem* item) {
    const QVariant data = item->data(Qt::ForegroundRole);
    if (!data.isValid()) {
        return;
    }
    const QColor current = data.canConvert<QBrush>() ? data.value<QBrush>().color() : data.value<QColor>();
    const QString name = current.name().toLower();
    for (const auto& [key, pair] : colours) {
        const bool look_match = std::ranges::any_of(looks(), [&key, &name](const Look& look) {
            const auto found = look.window.find(key);
            return found != look.window.end() && found->second.toLower() == name;
        });
        if (pair.first.toLower() == name || pair.second.toLower() == name || look_match) {
            item->setData(Qt::ForegroundRole, color(key.toUtf8().constData()));
            return;
        }
    }
}

std::optional<QColor> accent_of(const std::string& colour) {
    const QColor chosen(QString::fromStdString(colour));
    if (colour.size() != 7 || colour.front() != '#' || !chosen.isValid()) {
        return std::nullopt;
    }
    return chosen;
}

QColor text_on(const QColor& colour) {
    // WCAG's relative luminance; the text that contrasts more.
    const auto linear = [](float channel) {
        return channel <= 0.04045F ? channel / 12.92F : std::pow((channel + 0.055F) / 1.055F, 2.4F);
    };
    const float luminance = 0.2126F * linear(colour.redF()) + 0.7152F * linear(colour.greenF()) +
                            0.0722F * linear(colour.blueF());
    const float with_black = (luminance + 0.05F) / 0.05F;
    const float with_white = 1.05F / (luminance + 0.05F);
    return with_black >= with_white ? QColor("#141416") : QColor("#ffffff");
}

QColor modern_colour(const char* name, bool dark) {
    const QString key = QString::fromUtf8(name);
    if (const std::optional<SystemColours>& system = colour_source().contrast) {
        (void)modern_colours.at(key);  // a name only modern_colours has, as without a contrast theme
        return contrast_colour(name, *system);
    }
    const Look& look = look_for(dark);
    if (const auto found = look.modern.find(key); found != look.modern.end()) {
        return QColor(found->second);
    }
    const auto& pair = modern_colours.at(key);
    return QColor(dark ? pair.second : pair.first);
}

bool in_contrast_theme() { return colour_source().contrast.has_value(); }

QColor contrast_colour(const char* name, const SystemColours& system) {
    return system.*contrast_table().at(QString::fromUtf8(name));
}

ChartColours contrast_chart_colours(const SystemColours& system) {
    // The grid gray text, faint; Metric Graphs' frame range the highlight,
    // faint; the difference of two lines the link colour.
    QColor grid = system.gray_text;
    grid.setAlpha(110);
    QColor range = system.highlight;
    range.setAlpha(70);
    return {system.window, system.window_text, system.window_text, grid, system.window_text, system.link, range};
}

std::vector<std::pair<QString, QString>> theme_choices() {
    return {
#ifdef __APPLE__
        {app::tr("Same as macOS"), ""},
#else
        {app::tr("Same as Windows"), ""},
#endif
        {app::tr("Light"), "light"},
        {app::tr("Dark"), "dark"},
    };
}

std::vector<std::pair<QString, QString>> look_choices(bool dark) {
    std::vector<std::pair<QString, QString>> choices;
    for (const Look& look : looks()) {
        if (look.dark == dark) {
            choices.emplace_back(app::tr(look.name), look.id);
        }
    }
    return choices;
}

void apply_theme(const QString& theme, const QString& light_look, const QString& dark_look) {
    if (QGuiApplication::instance() == nullptr) {
        return;
    }
    // "mocha", from before there were looks, is Dark in Mocha's look.
    const Qt::ColorScheme scheme = theme == "light"                     ? Qt::ColorScheme::Light
                                   : theme == "dark" || theme == "mocha" ? Qt::ColorScheme::Dark
                                                                        : Qt::ColorScheme::Unknown;
    const QString looks_before = looks_key();
    looks_asked().light = look_of(false, light_look);
    looks_asked().dark = look_of(true, theme == "mocha" ? theme : dark_look);
    QGuiApplication::styleHints()->setColorScheme(scheme);
    // A look for another is no change of scheme, so nothing tells the
    // window: its palette and sheet are set here.
    if (looks_key() != looks_before) {
        refresh();
    }
}

}  // namespace vml::app::theme
