// Named semantic, VML Modern, look, chart, and contrast-theme color tables.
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

const std::map<QString, ColourToken> colours = {
    {"muted", {"#666666", "#a6a6a6", &SystemColours::window_text}},          // hints and secondary text
    {"faint", {"#888888", "#8c8c8c", &SystemColours::gray_text}},            // n/a cells
    {"dimmed", {"#999999", "#7a7a7a", &SystemColours::gray_text}},           // unselected/inactive row cells
    {"run_line", {"#444444", "#c8c8c8", &SystemColours::window_text}},       // per-video progress lines
    {"failed", {"#a03030", "#ff8a80", &SystemColours::window_text}},
    {"stale", {"#8a6d00", "#e6c35c", &SystemColours::window_text}},
    {"good", {"#207020", "#81c784", &SystemColours::window_text}},
    {"error_border", {"#cc3333", "#ef6a6a", &SystemColours::window_text}},
    {"banner_background", {"#fff3cd", "#4d4012", &SystemColours::window}},
    {"banner_border", {"#ffe08a", "#8f7623", &SystemColours::window_text}},
    {"banner_text", {"#3d3000", "#fff0c2", &SystemColours::window_text}},
    {"link", {"#2a5db0", "#8ab4f8", &SystemColours::link}},                  // sortable graph table header
    {"link_selected", {"#12327a", "#c2d7ff", &SystemColours::link}},
    // Statistics table mean column backgrounds (normal and selected metric).
    {"mean_tint", {"#f4f6fa", "#262a31", &SystemColours::window}},
    {"mean_selected", {"#cfe0fa", "#27406a", &SystemColours::window}},
    // Best/worst score cell highlights in the Videos table.
    {"best", {"#c8e6c9", "#1e4d2b", &SystemColours::window}},
    {"worst", {"#ffcdd2", "#5c2328", &SystemColours::window}},
};

const std::map<QString, ColourToken> modern_colours = {
    {"window", {"#f3f3f5", "#141416", &SystemColours::window}},              // window background behind cards
    {"card", {"#ffffff", "#252528", &SystemColours::window}},                // group boxes, tables, menus
    {"card_alt", {"#f6f6f8", "#29292d", &SystemColours::window}},            // alternating table rows
    {"inset", {"#f5f5f7", "#2a2a2e", &SystemColours::window}},               // borderless inner box inside a card
    {"raised", {"#ececf0", "#2e2e33", &SystemColours::window}},              // buttons, table headers, toolbars
    {"hover", {"#e2e2e8", "#37373d", &SystemColours::highlight}},
    {"pressed", {"#d6d6dd", "#2a2a2f", &SystemColours::highlight}},
    {"field", {"#ffffff", "#1f1f22", &SystemColours::window}},               // text inputs and combo boxes
    {"border", {"#dedee3", "#34343a", &SystemColours::window_text}},
    {"border_strong", {"#c5c5cd", "#45454c", &SystemColours::window_text}},  // control borders
    {"text", {"#1d1d21", "#e8e8ea", &SystemColours::window_text}},
    {"text_soft", {"#3c3c44", "#c4c4cc", &SystemColours::window_text}},      // table headings
    {"text_muted", {"#5f5f69", "#a9a9b0", &SystemColours::window_text}},     // inactive tabs
    {"disabled", {"#9a9aa3", "#75757d", &SystemColours::gray_text}},
    {"scroll", {"#c0c0c8", "#4a4a52", &SystemColours::window_text}},
    {"danger", {"#b3261e", "#ff9a8f", &SystemColours::window_text}},
    {"danger_border", {"#e3a9a3", "#6b3530", &SystemColours::window_text}},
    {"tile_edge", {"transparent", "transparent", &SystemColours::window_text}},  // tile border when fill matches card
};

ColourSource& colour_source() {
    static ColourSource source;
    return source;
}

namespace {

const std::map<QString, QString> no_overrides;

// Color override pack for a light or dark look (N_ strings translated at display time).
struct Look {
    QString id;  // Settings light_look or dark_look value
    bool dark;
    const char* name;
    const char* tip = nullptr;            // look button tooltip
    const std::map<QString, QString>& overrides = no_overrides;
    std::optional<ChartColours> chart{};
    std::optional<QColor> accent{};       // default accent when user chose none
    const char* accent_tip = nullptr;     // tooltip for the look's default accent
};

// Mocha (dark): chocolate brown surfaces with cream text and amber accent,
// inspired by the shadcn Solar Dusk palette.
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
    // Warm graph links and statistics to match the amber accent.
    {"mean_tint", "#30241c"},
    {"mean_selected", "#6a4419"},
    {"link", "#fbbf24"},
    {"link_selected", "#fde68a"},
};

// Dim (light): Light surfaces lowered by 0.08 OKLab lightness to reduce glare.
const std::map<QString, QString> dim_colours = {
    {"window", "#d9d9db"}, {"card", "#e4e4e4"},  {"card_alt", "#dcdcde"}, {"inset", "#dbdbdd"},
    {"raised", "#d2d2d6"}, {"hover", "#c8c8ce"}, {"pressed", "#bcbcc3"},  {"field", "#e4e4e4"},
    {"border", "#c4c4c9"}, {"border_strong", "#acacb3"}, {"scroll", "#a7a7af"},
    {"mean_tint", "#dadcdf"}, {"mean_selected", "#b5c6df"},     {"best", "#aeccb0"},
    {"worst", "#e4b3b8"},     {"banner_background", "#e4d9b3"}, {"banner_border", "#e4c670"},
};

// Paper (light): Dim warmed slightly toward unbleached paper.
const std::map<QString, QString> paper_colours = {
    {"window", "#ddd8d2"}, {"card", "#e9e4dc"},  {"card_alt", "#e0dbd5"}, {"inset", "#dfdad4"},
    {"raised", "#d6d1cd"}, {"hover", "#ccc8c5"}, {"pressed", "#c0bcbb"},  {"field", "#e9e4dc"},
    {"border", "#c8c4c1"}, {"border_strong", "#b0abab"}, {"scroll", "#aba6a7"},
    {"mean_tint", "#dedbd7"}, {"mean_selected", "#bac6d7"},     {"best", "#b3cba7"},
    {"worst", "#e8b3b0"},     {"banner_background", "#e9d8aa"}, {"banner_border", "#e8c564"},
};

// Desert (light): warm cream with high-contrast borders and burnt-orange accent,
// modeled after Windows 11's Desert contrast theme (hcwhite.theme).
const std::map<QString, QString> desert_colours = {
    {"window", "#fffaef"},     {"card", "#fffaef"},          {"card_alt", "#f7efde"}, {"inset", "#faf3e4"},
    {"raised", "#fffaef"},     {"hover", "#f2e6cc"},         {"pressed", "#e8d8b6"},  {"field", "#ffffff"},
    {"border", "#808080"},     {"border_strong", "#3d3d3d"}, {"text", "#202020"},     {"text_soft", "#3d3d3d"},
    {"text_muted", "#676767"}, {"disabled", "#676767"},      {"scroll", "#808080"},   {"danger", "#a4262c"},
    {"danger_border", "#a4262c"},
    {"tile_edge", "#808080"},  // visible tile border since tiles share the card fill
    {"muted", "#676767"},         {"faint", "#676767"},         {"dimmed", "#808080"},
    {"run_line", "#3d3d3d"},      {"link", "#1c5e75"},          {"link_selected", "#0e3442"},
    {"mean_tint", "#f7efde"},     {"mean_selected", "#f1d6c2"}, {"banner_background", "#fff0c8"},
    {"banner_border", "#903909"}, {"banner_text", "#202020"},
};

// Joker (dark): warm plum surfaces, lavender-white text, vivid green accent,
// and purple links, adapted from the MIT Dracula palette.
const std::map<QString, QString> joker_colours = {
    {"window", "#1c1724"},        {"card", "#251e30"},       {"card_alt", "#2a2236"}, {"inset", "#2b2338"},
    {"raised", "#322940"},        {"hover", "#403552"},      {"pressed", "#201a29"},  {"field", "#18131f"},
    {"border", "#362c45"},        {"border_strong", "#4d405f"}, {"text", "#f6f2fa"},  {"text_soft", "#ddd4e8"},
    {"text_muted", "#ab9fbf"},    {"disabled", "#6f6385"},   {"scroll", "#57496b"},   {"danger", "#ff6b81"},
    {"danger_border", "#73304a"},
    {"mean_tint", "#2d2539"}, {"mean_selected", "#3f3157"}, {"link", "#bd93f9"},
    {"link_selected", "#e0ccff"}, {"muted", "#ab9fbf"},     {"faint", "#ab9fbf"},
};

// Nitrate and Phosphor (dark): sepia film-noir looks sharing a cream/gold
// palette. Nitrate uses green-black shadows; Phosphor uses neutral near-black
// with umber borders and brighter cream text for higher contrast.
const std::map<QString, QString> nitrate_colours = {
    {"window", "#0a0f09"},        {"card", "#121810"},       {"card_alt", "#161c13"}, {"inset", "#171d14"},
    {"raised", "#1e2419"},        {"hover", "#2a2f22"},      {"pressed", "#0e130c"},  {"field", "#080c07"},
    {"border", "#232a1e"},        {"border_strong", "#3a3f2c"}, {"text", "#f8dbaf"},  {"text_soft", "#e6c896"},
    {"text_muted", "#b39966"},    {"disabled", "#6e6448"},   {"scroll", "#474530"},   {"danger", "#e07a5f"},
    {"danger_border", "#6a3324"},
    {"mean_tint", "#1b2117"}, {"mean_selected", "#3b3420"}, {"link", "#c2a269"},
    {"link_selected", "#f8dbaf"}, {"muted", "#b39966"},     {"faint", "#b39966"},
};
const std::map<QString, QString> phosphor_colours = {
    {"window", "#080808"},        {"card", "#111110"},       {"card_alt", "#151513"}, {"inset", "#161614"},
    {"raised", "#1c1b18"},        {"hover", "#2a2720"},      {"pressed", "#0c0c0b"},  {"field", "#050505"},
    {"border", "#584625"},        {"border_strong", "#b39966"}, {"text", "#fbe6c6"},  {"text_soft", "#f8dbaf"},
    {"text_muted", "#c2a269"},    {"disabled", "#7a6b50"},   {"scroll", "#584625"},   {"danger", "#ff8a70"},
    {"danger_border", "#8a3b2a"},
    {"mean_tint", "#1a1814"}, {"mean_selected", "#3f331e"}, {"link", "#f8dbaf"},
    {"link_selected", "#ffffff"}, {"muted", "#c2a269"},     {"faint", "#c2a269"},
};

// Standard light chart palette on a custom card background color.
ChartColours light_chart_on(const QColor& card) {
    return {card, QColor(40, 40, 40), QColor(90, 90, 90), QColor(0, 0, 0, 40), QColor(120, 120, 120),
            QColor(120, 60, 200), QColor(40, 110, 230, 40)};
}

// All available looks (light looks first, then dark looks). Plain "light" and
// "dark" use modern_colours without overrides.
const std::vector<Look>& looks() {
    static const std::vector<Look> all = {
        {.id = "light", .dark = false, .name = N_("Light")},
        {.id = "dim",
         .dark = false,
         .name = N_("Dim"),
         .tip = N_("Light, a step darker throughout, for less glare."),
         .overrides = dim_colours,
         .chart = light_chart_on(QColor("#e4e4e4"))},
        {.id = "paper",
         .dark = false,
         .name = N_("Paper"),
         .tip = N_("Dim, warmed a little, like unbleached paper."),
         .overrides = paper_colours,
         .chart = light_chart_on(QColor("#e9e4dc"))},
        {.id = "desert",
         .dark = false,
         .name = N_("Desert"),
         .tip = N_("Warm cream with dark text and edges and a burnt-orange accent, after Windows' Desert contrast "
                   "theme."),
         .overrides = desert_colours,
         .chart = ChartColours{QColor("#fffaef"), QColor("#3d3d3d"), QColor("#676767"), QColor(0, 0, 0, 40),
                               QColor("#676767"), QColor(120, 60, 200), QColor(144, 57, 9, 40)},
         .accent = QColor("#903909"),
         .accent_tip = N_("Built-in accent for Desert: burnt orange.")},
        {.id = "dark", .dark = true, .name = N_("Dark")},
        {.id = "mocha",
         .dark = true,
         .name = N_("Mocha"),
         .tip = N_("Dark chocolate browns with an amber accent."),
         .overrides = mocha_colours,
         // its card and cream text
         .chart = ChartColours{QColor("#251c16"), QColor("#ece0d4"), QColor("#b8a596"), QColor(255, 247, 237, 34),
                               QColor("#b8a596"), QColor(253, 186, 116), QColor(245, 158, 11, 48)},
         .accent = QColor("#d97706"),
         .accent_tip = N_("Built-in accent for Mocha: amber.")},
        {.id = "joker",
         .dark = true,
         .name = N_("Joker"),
         .tip = N_("Plum purples with a vivid green accent."),
         .overrides = joker_colours,
         .chart = ChartColours{QColor("#251e30"), QColor("#f6f2fa"), QColor("#ab9fbf"), QColor(246, 242, 250, 28),
                               QColor("#ab9fbf"), QColor("#ff79c6"), QColor(80, 250, 123, 40)},
         .accent = QColor("#50fa7b"),
         .accent_tip = N_("Built-in accent for Joker: green.")},
        {.id = "nitrate",
         .dark = true,
         .name = N_("Nitrate"),
         .tip = N_("Green-black shadows with cream text and a gold accent, like an old film print."),
         .overrides = nitrate_colours,
         .chart = ChartColours{QColor("#121810"), QColor("#f8dbaf"), QColor("#b39966"), QColor(248, 219, 175, 26),
                               QColor("#b39966"), QColor("#f8dbaf"), QColor(194, 162, 105, 44)},
         .accent = QColor("#c2a269"),
         .accent_tip = N_("Built-in accent for Nitrate: gold.")},
        {.id = "phosphor",
         .dark = true,
         .name = N_("Phosphor"),
         .tip = N_("Near-black with umber edges, bright cream text and a gold accent, for the most contrast."),
         .overrides = phosphor_colours,
         .chart = ChartColours{QColor("#111110"), QColor("#fbe6c6"), QColor("#c2a269"), QColor(248, 219, 175, 34),
                               QColor("#c2a269"), QColor("#f8dbaf"), QColor(194, 162, 105, 50)},
         .accent = QColor("#c2a269"),
         .accent_tip = N_("Built-in accent for Phosphor: gold.")},
    };
    return all;
}

// Finds a look by ID, or returns nullptr.
const Look* look_called(const QString& id) {
    const auto found = std::ranges::find(looks(), id, &Look::id);
    return found == looks().end() ? nullptr : &*found;
}

// Validates that `id` matches `dark`, falling back to plain "light" or "dark".
QString look_of(bool dark, const QString& id) {
    const Look* look = look_called(id);
    return look != nullptr && look->dark == dark ? id : dark ? QStringLiteral("dark") : QStringLiteral("light");
}

// Currently configured light and dark look IDs.
struct LooksAsked {
    QString light = QStringLiteral("light");
    QString dark = QStringLiteral("dark");
};
LooksAsked& looks_asked() {
    static LooksAsked asked;
    return asked;
}

// Active Look for the given dark-mode state.
const Look& look_for(bool dark) { return *look_called(dark ? looks_asked().dark : looks_asked().light); }

}  // namespace

QColor ColourToken::for_look(const QString& key, bool dark_mode) const {
    const auto& overrides = look_for(dark_mode).overrides;
    const auto found = overrides.find(key);
    if (found != overrides.end()) return QColor(found->second);
    return QColor(dark_mode ? dark : light);
}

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
    if (auto accent = accent_chosen(dark)) return *accent;
    return QGuiApplication::palette().color(QPalette::Accent);
}

bool is_dark() {
    if (QGuiApplication::instance() == nullptr) {
        return false;
    }
    if (const std::optional<SystemColours>& system = colour_source().contrast) {
        return system->window.lightness() < 128;  // contrast theme dictates light/dark
    }
    if (const auto requested = colour_source().requested_dark) return *requested;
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
    return system_accent();  // palette may still hold a previous look's accent
}

QString look() {
    if (in_contrast_theme()) {
        return QStringLiteral("contrast");  // contrast theme overrides any selected look
    }
    return is_dark() ? looks_asked().dark : looks_asked().light;
}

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
    const auto colour = [look](const QString& key) {
        if (look) {
            const auto own = look->overrides.find(key);
            if (own != look->overrides.end()) return QColor(own->second);
        }
        const auto& token = modern_colours.at(key);
        return QColor(look && look->dark ? token.dark : token.light);
    };
    // Draw the square card on the left, leaving a trailing gap before the label.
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
    const auto accent = look ? look->accent : std::nullopt;
    painter.setBrush(accent ? *accent : colour("text_muted"));
    painter.drawRoundedRect(QRectF(size * 0.22, size * 0.58, size * 0.34, bar), bar / 2, bar / 2);
    return swatch;
}

QColor color(const char* name, std::optional<bool> dark) {
    const QString key = QString::fromUtf8(name);
    const auto& token = colours.at(key);
    if (dark) return QColor(*dark ? token.dark : token.light);
    if (const auto& system = colour_source().contrast) return (*system).*token.contrast;
    return token.for_look(key, is_dark());
}

QColor readable(const QColor& series_colour) {
    if (is_dark()) {
        return series_colour.lighter(150);
    }
    // Darken pale series colors (such as yellow) so they stay legible on light cards.
    const int luma = (299 * series_colour.red() + 587 * series_colour.green() + 114 * series_colour.blue()) / 1000;
    return luma > 170 ? series_colour.darker(170) : series_colour;
}

QColor selected_column() {
    if (in_contrast_theme()) {
        return color("mean_selected");
    }
    // Blend accent over `mean_tint` (30% dark, 24% light) so the cell stays opaque.
    const QColor base = color("mean_tint");
    const QColor accent = accent_shown();
    const double share = is_dark() ? 0.30 : 0.24;
    const auto mix = [share](int under, int over) {
        return static_cast<int>(std::lround(under + (over - under) * share));
    };
    return {mix(base.red(), accent.red()), mix(base.green(), accent.green()), mix(base.blue(), accent.blue())};
}

ChartColours chart_colours(std::optional<bool> dark) {
    if (!dark) {  // resolve using active contrast theme or look
        if (const std::optional<SystemColours>& system = colour_source().contrast) {
            return contrast_chart_colours(*system);
        }
        dark = is_dark();
        if (const auto& chart = look_for(*dark).chart) {
            return *chart;
        }
    }
    if (*dark) {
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
    // Derive axis (60% blend toward text) and faint grid from custom colors.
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
    if (const auto updated = recoloured(current)) item->setData(Qt::ForegroundRole, *updated);
}

std::optional<QColor> recoloured(const QColor& current) {
    // Several tokens can share a colour. Keep the first semantic key in map order.
    static const auto names = [] {
        std::map<QString, QString> keys;
        for (const auto& [key, token] : colours) {
            keys.try_emplace(token.light.toLower(), key);
            keys.try_emplace(token.dark.toLower(), key);
            for (const auto& look : looks()) {
                const auto found = look.overrides.find(key);
                if (found != look.overrides.end()) keys.try_emplace(found->second.toLower(), key);
            }
        }
        return keys;
    }();
    if (const auto found = names.find(current.name().toLower()); found != names.end()) {
        return color(found->second.toUtf8().constData());
    }
    return std::nullopt;
}

std::optional<QColor> accent_of(const std::string& colour) {
    const QColor chosen(QString::fromStdString(colour));
    if (colour.size() != 7 || colour.front() != '#' || !chosen.isValid()) {
        return std::nullopt;
    }
    return chosen;
}

QColor text_on(const QColor& colour) {
    // Pick whichever text color has the higher WCAG 2.x contrast ratio.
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
    const auto& token = modern_colours.at(key);
    if (const auto& system = colour_source().contrast) return (*system).*token.contrast;
    return token.for_look(key, dark);
}

bool in_contrast_theme() { return colour_source().contrast.has_value(); }

ChartColours contrast_chart_colours(const SystemColours& system) {
    // Faint gray grid, faint highlight range, and link color for difference bands.
    QColor grid = system.gray_text;
    grid.setAlpha(110);
    QColor range = system.highlight;
    range.setAlpha(70);
    return {system.window, system.window_text, system.window_text, grid, system.window_text, system.link, range};
}

#ifdef _WIN32
QString same_as_os() { return app::tr("Same as Windows"); }
QString same_as_os_language(const QString& language) {
    return app::tr("Same as Windows ({language})", {{"language", language}});
}
#elif defined(__APPLE__)
QString same_as_os() { return app::tr("Same as macOS"); }
QString same_as_os_language(const QString& language) {
    return app::tr("Same as macOS ({language})", {{"language", language}});
}
#else
QString same_as_os() { return app::tr("Same as system"); }
QString same_as_os_language(const QString& language) {
    return app::tr("Same as system ({language})", {{"language", language}});
}
#endif

std::vector<std::pair<QString, QString>> theme_choices() {
    return {
        {same_as_os(), ""},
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
    // Legacy "mocha" theme maps to dark mode with the Mocha look.
    const Qt::ColorScheme scheme = theme == "light"                     ? Qt::ColorScheme::Light
                                   : theme == "dark" || theme == "mocha" ? Qt::ColorScheme::Dark
                                                                        : Qt::ColorScheme::Unknown;
    const QString looks_before = looks_key();
    looks_asked().light = look_of(false, light_look);
    looks_asked().dark = look_of(true, theme == "mocha" ? theme : dark_look);
    auto& requested = colour_source().requested_dark;
    const auto before = requested;
#ifdef __linux__
    if (scheme == Qt::ColorScheme::Unknown) requested.reset();
    else requested = scheme == Qt::ColorScheme::Dark;
#endif
    QGuiApplication::styleHints()->setColorScheme(scheme);
    // Switching looks within the same light/dark scheme does not emit a Qt
    // colorScheme change, so refresh explicitly.
    if (before != requested || looks_key() != looks_before) {
        refresh();
    }
}

}  // namespace vml::app::theme
