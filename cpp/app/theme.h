// Window theming, named color palettes, looks, contrast-theme support, and
// OS text-size scaling for the VML Modern interface (Qt Fusion + custom
// palette and stylesheet).
//
// color(name) resolves theme-aware semantic colors; style(widget, template)
// substitutes `{name}` placeholders and re-applies on theme changes via
// refresh(). Exported charts use export_chart_colours() (light by default).
#pragma once

#include <QColor>
#include <QString>

#include <optional>
#include <string>
#include <utility>
#include <vector>

class QBoxLayout;
class QComboBox;
class QPixmap;
class QFrame;
class QMargins;
class QTableWidgetItem;
class QWidget;

namespace vml::app::theme {

// Colors used to render a metric chart.
struct ChartColours {
    QColor background;
    QColor text;
    QColor axis;
    QColor grid;
    QColor crosshair;
    QColor difference;  // shaded difference band between two series (ChartWidget::set_band)
    QColor highlight;   // shaded frame range under the lines (ChartWidget::set_highlight)
};

// Returns true if the active theme/contrast theme is dark.
bool is_dark();

// Active look ID: light_look ("light", "dim", "paper", "desert") or dark_look
// ("dark", "mocha", "joker", "nitrate", "phosphor"), or "contrast" when an OS
// contrast theme is active.
QString look();

// Built-in accent color for looks that define one (e.g. Mocha amber, Joker
// green, Nitrate/Phosphor gold, Desert burnt orange), or nullopt if the look
// uses the OS accent.
std::optional<QColor> look_accent(const QString& look);
// Translated tooltip describing a look or its built-in accent (empty if none).
QString look_tip(const QString& look);
QString look_accent_tip(const QString& look);

// Effective accent color for the current theme/look: user-chosen accent, else
// look's built-in accent, else OS accent (or contrast highlight). Reflects
// apply_theme() immediately before the Qt palette finishes updating.
QColor accent_shown();

// Renders a `size`x`size` preview swatch (plus trailing gap) for Settings look buttons.
QPixmap look_swatch(const QString& look, int size);

// Resolves a named semantic color for the active theme (or forced `dark` mode).
QColor color(const char* name, std::optional<bool> dark = std::nullopt);

// Adjusts a series color for text readability: lightens on dark themes and
// darkens pale colors (high luma) on light themes.
QColor readable(const QColor& series_colour);
// Opaque background color for the selected statistics column in Metric Graphs
// (accent blended over `mean_tint`, or contrast highlight color).
QColor selected_column();

// Resolves chart colors for the active theme (or forced `dark` mode).
ChartColours chart_colours(std::optional<bool> dark = std::nullopt);

// Resolves chart colors for graph export: `palette` is "dark", "window"
// (current theme), or light (default), with optional `#rrggbb` overrides for
// `background` and `text` (deriving matching axis and grid colors when overridden).
ChartColours export_chart_colours(const std::string& palette, const std::string& background, const std::string& text);

// Applies `template_text` as `widget`'s stylesheet after expanding `{name}`
// color tokens, and registers `widget` for re-application on refresh().
void style(QWidget* widget, const QString& template_text);

// Sets a table cell's foreground color, or clears it to inherit the palette.
void foreground(QTableWidgetItem* item, std::optional<QColor> colour);

// Resolves a previously applied theme color after a palette change.
std::optional<QColor> recoloured(const QColor& current);

// Updates a table cell's foreground color to match the active theme if it uses
// a known color from this module.
void recolour(QTableWidgetItem* item);

// Re-applies the VML Modern palette/stylesheet, resets stale widget palettes,
// and re-expands all registered style() templates for the current theme.
void refresh();

// Applies Settings.theme ("light", "dark", or "" for OS default) with the
// chosen light/dark looks. Legacy "mocha" maps to dark mode with the Mocha look.
void apply_theme(const QString& theme, const QString& light_look = QStringLiteral("light"),
                 const QString& dark_look = QStringLiteral("dark"));

// Ordered list of (translated label, Settings.theme value) choices: OS default
// (""), "light", and "dark".
std::vector<std::pair<QString, QString>> theme_choices();

// Translated platform-default labels ("Same as Windows" / "Same as macOS" / "Same as system").
QString same_as_os();
QString same_as_os_language(const QString& language);

// Ordered list of (translated label, look ID) choices for light or dark mode.
std::vector<std::pair<QString, QString>> look_choices(bool dark);

// Parses a `#rrggbb` accent color string, or returns nullopt for OS default.
std::optional<QColor> accent_of(const std::string& colour);

// Installs VML Modern (Fusion proxy style, custom palette, and application
// stylesheet) with `accent` (or OS accent if nullopt).
void apply_appearance(std::optional<QColor> accent);

// Returns true after apply_appearance() has run (false in standalone widget tests).
bool appearance_applied();

// RAII guard that temporarily suppresses applying the application stylesheet
// while building the main window. Without it, Qt re-matches ~1100 widgets
// roughly four times each as subtrees are reparented; deferring until the
// window is built matches each widget once (followed by MainWindow::fit_to_style).
class SheetHeld {
public:
    SheetHeld();
    ~SheetHeld();
    SheetHeld(const SheetHeld&) = delete;
    SheetHeld& operator=(const SheetHeld&) = delete;
};

// Assigns the `vmlRole` stylesheet property (e.g. "primary", "danger", "quiet",
// "card", "tile", "toolbar", "segmented", "notice") and re-polishes `widget`.
void set_role(QWidget* widget, const char* role);

// Returns the displayed text of a combo box (elided with "…" when narrower than
// the field, or full text if editable).
QString combo_field_text(const QComboBox& combo);

// Creates a thin vertical toolbar separator styled with the "separator" role.
QFrame* separator();

// Registers `widget` to be visible only while an OS contrast theme is active.
void contrast_only(QWidget* widget);

// Applies `margins` (at 100% text scale) to `widget`'s layout and updates them
// automatically when `text_scale()` changes.
void modern_margins(QWidget* widget, const QMargins& margins);
// Creates a container widget with `role` ("card", "toolbar", "footer", or
// "padding"), a horizontal or vertical box layout, and role-scaled margins.
QWidget* container(const char* role, bool horizontal, QBoxLayout** layout = nullptr);

// Returns near-black or white, whichever gives higher WCAG contrast on `colour`.
QColor text_on(const QColor& colour);

// OS text-size scale factor (Windows Accessibility > Text size: 1.0–2.25; 1.0
// on macOS/Linux). Qt does not apply Windows' Text size setting automatically.
double system_text_scale();

// Scales QApplication's default and per-class fonts by system_text_scale().
void apply_text_size();

// Ratio of the current application font size to the initial OS font (>= 1.0),
// used to scale stylesheet dimensions, margins, icons, and custom-painted controls.
double text_scale();

// Scales `pixels` or `margins` by text_scale(), rounded to nearest int.
int scaled(int pixels);
QMargins scaled(const QMargins& margins);

// Scales `Npx` values >= 3px in `sheet` by `scale`, leaving 1px and 2px lines
// (borders, underlines) unscaled.
QString scaled_sheet(const QString& sheet, double scale);

// Resolves a named VML Modern palette/stylesheet color for light or dark mode
// (or the OS contrast theme when active).
QColor modern_colour(const char* name, bool dark);

// Builds the VML Modern application stylesheet (or contrast_style_sheet when a
// contrast theme is active).
QString modern_style_sheet(bool dark, const QColor& accent);

// Windows high-contrast theme system colors (GetSysColor).
struct SystemColours {
    QColor window;          // COLOR_WINDOW
    QColor window_text;     // COLOR_WINDOWTEXT
    QColor gray_text;       // COLOR_GRAYTEXT (disabled)
    QColor highlight;       // COLOR_HIGHLIGHT
    QColor highlight_text;  // COLOR_HIGHLIGHTTEXT
    QColor link;            // COLOR_HOTLIGHT
    QColor button;          // COLOR_BTNFACE
    QColor button_text;     // COLOR_BTNTEXT
    bool operator==(const SystemColours&) const = default;
};

// Reads active Windows contrast-theme colors, or nullopt if none is active
// (always nullopt on macOS/Linux).
std::optional<SystemColours> system_contrast();

// Returns true if an OS contrast theme was active when the window was last styled.
bool in_contrast_theme();

// Maps a named VML Modern, semantic, or stylesheet color to its contrast-theme
// system color. Throws std::out_of_range for unknown names.
QColor contrast_colour(const char* name, const SystemColours& system);

// Returns all color names recognized by contrast_colour().
std::vector<QString> contrast_names();

// Builds contrast-theme chart colors from `system`.
ChartColours contrast_chart_colours(const SystemColours& system);

// Builds the VML Modern stylesheet using only `system` contrast-theme colors.
QString contrast_style_sheet(const SystemColours& system);

}  // namespace vml::app::theme
