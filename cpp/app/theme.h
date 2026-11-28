// The window's colours, for a light or a dark theme (the Python app's
// vmaf_app/ui/theme.py).
//
// Qt's windows11 style draws the window in Windows' light or dark colours
// (or the ones Settings > Window > Theme asks for: apply_theme), or, in the
// VML Modern interface, Fusion in the app's own (apply_appearance), and every
// widget that takes its colours from the palette follows. What the app
// colours itself (a muted hint, a failed score, a chart) is named here once,
// with a value for each theme.
//
// color(name) is the colour for the theme in use. A widget styled with
// style(widget, "color: {muted};") is styled again when the theme changes
// (refresh), as the palette's own colours are. Painted things (the charts,
// the table's cells) ask for their colours when they draw. An exported
// graph is drawn in the colours Settings' Exported graphs asks for
// (export_chart_colours): light unless the user chose otherwise.
#pragma once

#include <QColor>
#include <QString>

#include <optional>
#include <string>
#include <utility>
#include <vector>

class QBoxLayout;
class QPixmap;
class QFrame;
class QGroupBox;
class QMargins;
class QTableWidgetItem;
class QWidget;

namespace vml::app::theme {

// The colours a chart is drawn in.
struct ChartColours {
    QColor background;
    QColor text;
    QColor axis;
    QColor grid;
    QColor crosshair;
    QColor difference;  // Metric Graphs' difference of two lines (ChartWidget::set_band)
    QColor highlight;   // Metric Graphs' frame range, shaded under the lines (ChartWidget::set_highlight)
};

// Whether the window is drawn in dark colours now (Mocha's too).
bool is_dark();

// The look the window is drawn in now: Settings' light_look or dark_look
// ("light", "dim", "paper" or "desert"; "dark", "mocha", "joker", "nitrate" or
// "phosphor"), whichever its
// light or dark asks for, in VML Modern; "contrast" in a contrast theme
// (in_contrast_theme). Classic has no looks: "light" or "dark".
QString look();

// Whether the window is drawn in Mocha's colours now (look() "mocha").
bool is_mocha();

// Mocha's accent, used while no accent is chosen (Solar Dusk's amber).
QColor mocha_accent();

// A look's own accent, used while no accent is chosen (Mocha's amber,
// Joker's green, Nitrate's and Phosphor's gold, Desert's burnt orange); none
// for a look that takes the
// system's.
std::optional<QColor> look_accent(const QString& look);

// The accent the window shows for the theme and looks asked for now: the
// one chosen, else the look's own, else the system's. Right at once after
// apply_theme, before the palette catches up with a change between light and
// dark (it follows the window's change event).
QColor accent_shown();

// A small picture of a look for Settings' look buttons: a card of its,
// `size` pixels square, with a line of its text and one of its accent (or
// muted text), and a gap after it for the button's text.
QPixmap look_swatch(const QString& look, int size);

// A named colour for the theme in use (or for dark or light, if given).
QColor color(const char* name, std::optional<bool> dark = std::nullopt);

// A series' colour as text: lighter on a dark window, where the palette's
// darker blues and reds read poorly; as it is on a light one.
QColor readable(const QColor& series_colour);

// The chart colours for the theme in use (or for dark or light, if given).
ChartColours chart_colours(std::optional<bool> dark = std::nullopt);

// The colours an exported graph is drawn in (Settings' Exported graphs):
// `palette` "dark" or "window" (the theme in use) for those charts' colours,
// anything else the light ones; then `background` and `text` ("#rrggbb"),
// where given, in place of the palette's. With either given, the axes and
// the grid are worked out from the two, so that they read on any
// background; the lines, the difference and the frame range keep theirs.
ChartColours export_chart_colours(const std::string& palette, const std::string& background, const std::string& text);

// widget->setStyleSheet(template) with {name}s filled in from this theme's
// colours, done again by refresh() when the theme changes. {hint_style} is
// a hint's font-style: italic in Classic, upright in VML Modern.
void style(QWidget* widget, const QString& template_text);

// style(), in VML Classic only: in Modern the widget has no sheet of its
// own, and Modern's draws it (a role, say).
void style_classic(QWidget* widget, const QString& template_text);

// A TabPills' look in VML Classic, where the native look can make the
// current tab hard to tell from the others: framed buttons, the current one
// filled and underlined. VML Modern's sheet has its own pills.
void style_pills(QWidget* pills);

// A table cell's text colour; none for the table's own, which follows the
// palette as the theme changes.
void foreground(QTableWidgetItem* item, std::optional<QColor> colour);

// A table cell coloured from this module, in its colour's value for the
// theme now in use; a cell without a colour of its own is left alone.
void recolour(QTableWidgetItem* item);

// Restyles every widget style() styled, for the theme now in use, and
// applies every other style sheet again: Qt resolves a sheet's palette()
// colours when the sheet is applied.
void refresh();

// Asks Qt for Settings.theme's colours, "light", "dark" or "" for Windows'
// own, and, in VML Modern, draws light in `light_look`'s and dark in
// `dark_look`'s (look()); an unknown look is Light's or Dark's own. "mocha"
// (a theme before there were looks) is dark in Mocha's look.
void apply_theme(const QString& theme, const QString& light_look = QStringLiteral("light"),
                 const QString& dark_look = QStringLiteral("dark"));

// The themes to choose from, in order, each as its name (translated) and its
// Settings.theme value: the system's (""), "light", "dark" and "mocha".
// Settings > Appearance and the title bar's theme menu both offer these.
std::vector<std::pair<QString, QString>> theme_choices();

// The looks for light (`dark` false) or for dark, as Settings > Appearance
// and the title bar's theme menu offer them: each one's name and its value
// in Settings' light_look or dark_look.
std::vector<std::pair<QString, QString>> look_choices(bool dark);

// The window's interface (Settings > Window > Interface).
//
// Classic is the window as it has always been: the system's style
// (windows11 on Windows, Fusion on macOS), its palette, no style sheet of
// the app's own.
//
// VML Modern is Qt's Fusion style, which draws every control from the
// palette and takes a style sheet as written, with the palette and one
// application style sheet made from modern_colours: cards for group boxes,
// a strip for a toolbar, and buttons by their role (set_role). Both follow
// light and dark (refresh applies Modern's again). Modern takes the accent
// chosen; Classic keeps the system's (apply_palette says why).
enum class Interface { classic, modern };

// Settings.interface's interface: "modern" is Modern, anything else Classic.
Interface interface_of(const std::string& name);

// The accent colour: Settings.accent_colour ("#rrggbb"), or none for the
// system's, as the palette has it.
std::optional<QColor> accent_of(const std::string& colour);

// Applies `ui` and, in Modern, `accent` (none: the system's) to the
// application, at once: the style, the palette and the style sheet. Classic
// is the window as it was before either existed; asked for while Modern is
// shown, it is left for the next start (the system's style does not come
// back whole once the app has set a palette).
void apply_appearance(Interface ui, std::optional<QColor> accent);

// The interface applied last (Classic until apply_appearance).
Interface current_interface();

// While one is alive, VML Modern's style sheet is not set on the
// application (one set already is taken off); when the last goes, the sheet
// of the interface and colours applied meanwhile is. Not for while a window
// is shown, which would be drawn without it meanwhile.
//
// main holds it while the window is built. With the sheet set, Qt matched
// each of the window's ~1100 widgets against it about four times as they
// were built and added to their parents (a new parent polishes a polished
// widget's subtree again); set once the window is built, it matches each
// once. Sizes taken from size hints while the window is built are taken
// again then (MainWindow::fit_to_style).
class SheetHeld {
public:
    SheetHeld();
    ~SheetHeld();
    SheetHeld(const SheetHeld&) = delete;
    SheetHeld& operator=(const SheetHeld&) = delete;
};

// A widget's role in the Modern interface's style sheet: "primary" (the
// one action a tab is for, in the accent), "danger" (one that removes
// something), "quiet" (a lesser one, as text), "card" (a box of its own),
// "tile" (a figure in a card, such as a saved score) or "toolbar" (a strip
// of controls). On a tab bar, "segmented": its tabs a row of pills, the
// current one in the accent (and its QTabWidget's too: no frame). On a
// label, "notice": a note set apart, a tinted strip. Classic draws every
// role alike.
void set_role(QWidget* widget, const char* role);

// A gap between a toolbar's groups of controls: in Classic `classic_gap`
// pixels of nothing, as the layout had (none: not there at all); in VML
// Modern a thin upright line of its border colour (the "separator" role).
QFrame* separator(int classic_gap = 12);

// Layout that is VML Modern's alone, Classic staying as it has always been.
//
// A widget shown in one interface only (a card's title, a label one layout
// has and the other has not): its visibility follows the interface applied.
// Only for widgets nothing else shows or hides.
void modern_only(QWidget* widget);
void classic_only(QWidget* widget);
// A widget shown only while a contrast theme is on (in_contrast_theme).
void contrast_only(QWidget* widget);
// A group box Classic frames, titled `title`, and Modern leaves unboxed and
// untitled (role "unboxed"): the cards inside it are Modern's boxes.
void classic_box(QGroupBox* box, const QString& title);

// `widget`'s layout has `modern` margins in VML Modern and, in Classic, the
// ones it has now (its style's), set again whenever the interface changes:
// a layout given Modern's margins only when built keeps Classic's after a
// switch to Modern while the app runs.
void modern_margins(QWidget* widget, const QMargins& modern);
// A widget for a role (a "card", a "toolbar", a "footer", or "padding": room
// alone) that groups controls in Modern: its layout's margins are Modern's
// room inside the role, none in Classic, where the role is not drawn, so the
// controls sit as they did; they follow the interface applied. Its layout
// runs across (horizontal) or down.
QWidget* container(const char* role, bool horizontal, QBoxLayout** layout = nullptr);

// Black or white, whichever reads better on `colour` (text on an accent
// button).
QColor text_on(const QColor& colour);

// Windows' Text size (Settings > Accessibility > Text size) as a factor: 1
// at 100 %, up to 2.25; 1 on macOS. Windows does not enlarge the system font
// Qt gives the application with it (only WinUI apps follow it), so the app
// reads it itself.
double system_text_scale();

// The application font at system_text_scale(): the font Qt gave the app,
// its point size multiplied. Before the window is built (main), and again
// when Windows says its settings changed (apply_appearance watches), so
// every widget's text, Qt's own too, follows Windows' Text size.
void apply_text_size();

// How much larger the window's text is than the system's own font, as Qt
// gave it to the app at the start (apply_text_size), never less than 1.
// VML Modern's own sizes, which Qt's widgets would not otherwise take from
// the font, are multiplied by it: the style sheet's, a container's room,
// the tick boxes, the title bar, a row's mark. The display's scale is
// Qt's own (device pixels) and is not in it.
double text_scale();

// `pixels` at text_scale(), rounded; `margins` likewise.
int scaled(int pixels);
QMargins scaled(const QMargins& margins);

// `sheet` with each size of 3 pixels or more multiplied by `scale`, rounded:
// paddings, margins, radii, minimum sizes. 1 and 2 pixels (edges, a tab's
// underline) are kept, as Windows keeps its own lines thin at any text size.
QString scaled_sheet(const QString& sheet, double scale);

// The Modern interface's colours by name, for dark or light: the palette's
// and the style sheet's. In a contrast theme, the system's (contrast_colour),
// whatever `dark`.
QColor modern_colour(const char* name, bool dark);

// The Modern interface's style sheet for dark or light and `accent`; in a
// contrast theme, the system's colours alone (contrast_style_sheet).
QString modern_style_sheet(bool dark, const QColor& accent);

// A contrast theme's colours (Windows' Aquatic, Desert, Dusk, Night Sky or
// one of the user's own), as Windows has them: the ones its contrast
// themes' editor sets.
struct SystemColours {
    QColor window;          // COLOR_WINDOW: the background
    QColor window_text;     // COLOR_WINDOWTEXT: text, and edges
    QColor gray_text;       // COLOR_GRAYTEXT: what is disabled
    QColor highlight;       // COLOR_HIGHLIGHT: what is selected or pointed at
    QColor highlight_text;  // COLOR_HIGHLIGHTTEXT: text on it
    QColor link;            // COLOR_HOTLIGHT: a link
    QColor button;          // COLOR_BTNFACE: a button
    QColor button_text;     // COLOR_BTNTEXT: its text
    bool operator==(const SystemColours&) const = default;
};

// The contrast theme's colours while one is on (Windows' Settings >
// Accessibility > Contrast themes); none while none is, and on macOS, whose
// "Increase contrast" keeps an app's colours.
std::optional<SystemColours> system_contrast();

// While a contrast theme is on (as system_contrast found it when the window
// was last styled), VML Modern draws in its colours alone: every name of
// modern_colour, color and chart_colours is one of `system`'s, and
// Settings' theme, looks and accent do not apply. Classic is the system's
// anyway.
bool in_contrast_theme();

// The system colour Modern's colour `name` is drawn in, in a contrast
// theme: `name` one of modern_colour's, color's or the sheet's own
// ("accent", "accent_text"). Throws for an unknown name.
QColor contrast_colour(const char* name, const SystemColours& system);

// The names contrast_colour knows: every modern_colour and color name, and
// the sheet's own.
std::vector<QString> contrast_names();

// The chart's colours in a contrast theme.
ChartColours contrast_chart_colours(const SystemColours& system);

// Modern's style sheet in `system`'s colours.
QString contrast_style_sheet(const SystemColours& system);

}  // namespace vml::app::theme
