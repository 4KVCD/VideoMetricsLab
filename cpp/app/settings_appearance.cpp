// Settings > Appearance: the accent (the system's, a preset, or a colour of
// one's own), and light or dark and their looks (theme.h); Readout: how
// Metric Graphs' readout is shown (graph_panel.h, ReadoutStyle) and every
// readout's text colour (label_widgets.h, ReadoutText); and Graphs: the videos'
// lines.
#include <QAbstractButton>
#include <QApplication>
#include <QButtonGroup>
#include <QCheckBox>
#include <QColor>
#include <QFont>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPainter>
#include <QPalette>
#include <QPixmap>
#include <QPushButton>
#include <QRadioButton>
#include <QRegularExpression>
#include <QRegularExpressionValidator>
#include <QSignalBlocker>
#include <QStyle>
#include <QTimer>
#include <QVBoxLayout>

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "i18n.h"
#include "app_dialog.h"
#include "label_widgets.h"
#include "settings_panel.h"
#include "theme.h"

namespace vml::app {

namespace {

// Modern's accent presets: their names and colours.
constexpr std::pair<const char*, const char*> accent_presets[] = {
    {N_("Lilac"), "#c38fe8"}, {N_("Blue"), "#4f8fe8"},  {N_("Teal"), "#2fa9b2"},
    {N_("Green"), "#3fa66b"}, {N_("Amber"), "#d98a2b"}, {N_("Rose"), "#e0607e"},
};

// The page's rows, each named on the left in a column of its own.
void lay_out_named_rows(QGridLayout* grid) {
    grid->setHorizontalSpacing(20);
    grid->setVerticalSpacing(14);
    grid->setColumnMinimumWidth(0, 180);
    grid->setColumnStretch(1, 1);
}

// A row's name, on its left.
QLabel* row_name(const QString& name) {
    auto* title = new QLabel(name);
    QFont bold = title->font();
    bold.setWeight(QFont::DemiBold);
    title->setFont(bold);
    return title;
}

// A note under a group's rows, in the muted text colour.
QLabel* muted_note(const QString& text) {
    auto* note = new QLabel(text);
    note->setWordWrap(true);
    theme::style(note, "color: {muted};");
    return note;
}

// Calls `chosen` with the button newly ticked in `group`, however it was
// ticked: a click, the keyboard, or a screen reader's toggle action
// (VoiceOver's AXPress, Narrator's Toggle), which emits no buttonClicked.
// The code's own ticks are made with the group's signals blocked.
template <typename Chosen>
void on_chosen(QButtonGroup* group, QObject* context, Chosen chosen) {
    QObject::connect(group, &QButtonGroup::buttonToggled, context,
                     [chosen = std::move(chosen)](QAbstractButton* button, bool checked) {
                         if (checked) {
                             chosen(button);
                         }
                     });
}

// One of a segmented row's choices: its button's text, the setting's value
// it stands for, and its tooltip.
struct Choice {
    QString name;
    QString value;
    QString tip;
};

// A row of segments, one per choice, the one `current` names ticked (else
// the first), in `group`, made here and owned by `owner`. With `swatches`,
// each button shows its look's swatch.
QHBoxLayout* segments(QObject* owner, const char* object_name, QButtonGroup*& group, const std::vector<Choice>& choices,
                      const std::string& current, bool swatches, const QString& accessible_name = {}) {
    auto* row = new QWidget;
    row->setObjectName(object_name);
    row->setAccessibleName(accessible_name);  // a screen reader's name for the row: what its choice is of
    theme::set_role(row, "segments");
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(3, 3, 3, 3);
    layout->setSpacing(2);
    group = new QButtonGroup(owner);
    for (const Choice& choice : choices) {
        auto* button = new QPushButton(choice.name);
        button->setCheckable(true);
        button->setProperty("value", choice.value);
        button->setChecked(QString::fromStdString(current) == choice.value);
        button->setToolTip(choice.tip);
        button->setAccessibleDescription(accessible_name);  // what the choice is of, read with the button
        if (swatches) {
            const QPixmap swatch = theme::look_swatch(choice.value, 18);
            button->setIcon(QIcon(swatch));
            button->setIconSize(swatch.deviceIndependentSize().toSize());
        }
        group->addButton(button);
        layout->addWidget(button);
    }
    if (group->checkedButton() == nullptr) {
        group->buttons().front()->setChecked(true);  // an unknown setting: the first
    }
    auto* line = new QHBoxLayout;
    line->addWidget(row);
    line->addStretch(1);
    return line;
}

// Each look's description, for its button's tooltip.
QString look_tip(const QString& look) {
    return look == "dim"     ? app::tr("Light, a step darker throughout, for less glare.")
           : look == "paper" ? app::tr("Dim, warmed a little, like unbleached paper.")
           : look == "desert"
               ? app::tr("Warm cream with dark text and edges and a burnt-orange accent, after Windows' Desert "
                         "contrast theme.")
           : look == "mocha" ? app::tr("Dark chocolate browns with an amber accent.")
           : look == "joker" ? app::tr("Plum purples with a vivid green accent.")
           : look == "nitrate"
               ? app::tr("Green-black shadows with cream text and a gold accent, like an old film print.")
           : look == "phosphor"
               ? app::tr("Near-black with umber edges, bright cream text and a gold accent, for the most "
                         "contrast.")
               : QString();
}

// The light looks' choices, or the dark ones'.
std::vector<Choice> looks_of(bool dark) {
    std::vector<Choice> choices;
    for (const auto& [name, value] : theme::look_choices(dark)) {
        choices.push_back({name, value, look_tip(value)});
    }
    return choices;
}

}  // namespace

QWidget* SettingsPanel::build_appearance_page() {
    auto* page = new QWidget;
    auto* page_layout = new QVBoxLayout(page);

    // In a contrast theme, VML Modern takes its colors alone.
    auto* contrast_note = new QLabel(app::tr("Windows' contrast theme sets the colors while it is on. The accent, "
                                             "theme and looks chosen here apply once it is off."));
    contrast_note->setObjectName("contrastNote");
    contrast_note->setWordWrap(true);
    theme::set_role(contrast_note, "notice");
    theme::contrast_only(contrast_note);
    page_layout->addWidget(contrast_note);
    page_layout->addWidget(build_look_box());
    page_layout->addWidget(build_readout_box());
    page_layout->addWidget(build_graphs_box());
    page_layout->addStretch(1);

    set_accent(QString::fromStdString(settings_.accent_colour).toLower());
    return page;
}

QGroupBox* SettingsPanel::build_look_box() {
    // The accent, and the theme: a row each, named on the left.
    auto* look_box = new QGroupBox(app::tr("Theme and accent"));
    look_box->setObjectName("lookBox");
    auto* grid = new QGridLayout(look_box);
    lay_out_named_rows(grid);
    grid->addWidget(row_name(app::tr("Accent")), 0, 0);
    grid->addWidget(build_accent_row(), 0, 1);

    // The theme: light, dark or the system's, each drawn in VML Modern in
    // the look picked for it below.
    grid->addWidget(row_name(app::tr("Theme")), 1, 0);
    grid->addLayout(segments(this, "themeModes", theme_buttons,
                             {
#ifdef __APPLE__
                                 {app::tr("Same as macOS"), "", QString()},
#else
                                 {app::tr("Same as Windows"), "", QString()},
#endif
                                 {app::tr("Light"), "light", QString()},
                                 {app::tr("Dark"), "dark", QString()},
                             },
                             settings_.theme, false),
                    1, 1);
    look_controls = new QWidget;
    auto* looks_grid = new QGridLayout(look_controls);
    looks_grid->setContentsMargins(0, 0, 0, 0);
    lay_out_named_rows(looks_grid);
    looks_grid->addWidget(row_name(app::tr("Light look")), 0, 0);
    looks_grid->addLayout(segments(this, "lightLooks", light_look_buttons, looks_of(false), settings_.light_look, true),
                          0, 1);
    looks_grid->addWidget(row_name(app::tr("Dark look")), 1, 0);
    looks_grid->addLayout(segments(this, "darkLooks", dark_look_buttons, looks_of(true), settings_.dark_look, true), 1,
                          1);
    grid->addWidget(look_controls, 2, 0, 1, 2);
    name_system_accent();
    for (QButtonGroup* group : {theme_buttons, light_look_buttons, dark_look_buttons}) {
        on_chosen(group, this, [this](QAbstractButton* /*button*/) {
            name_system_accent();
            on_edited();
        });
    }

    grid->addWidget(muted_note(app::tr("Text on an accent button is dark or light, whichever reads on it. Exported "
                                       "graphs' background and text: Storage > Exported graphs.")),
                    3, 1);
    return look_box;
}

QWidget* SettingsPanel::build_accent_row() {
    // The system's accent (or the look's), the presets' swatches, and a
    // colour of one's own, picked or typed.
    accent_controls = new QWidget;
    auto* accent_row = new QHBoxLayout(accent_controls);
    accent_row->setContentsMargins(0, 0, 0, 0);
    accent_row->setSpacing(10);
    accent_buttons = new QButtonGroup(this);
#ifdef __APPLE__
    system_accent = new QRadioButton(app::tr("Same as macOS"));
#else
    system_accent = new QRadioButton(app::tr("Same as Windows"));
#endif
    system_accent->setObjectName("systemAccent");
    accent_buttons->addButton(system_accent);
    accent_row->addWidget(system_accent);
    for (const auto& [name, hex] : accent_presets) {
        auto* swatch = new QPushButton;
        swatch->setCheckable(true);
        swatch->setFixedSize(theme::scaled(28), theme::scaled(28));
        swatch->setToolTip(app::tr(name));
        swatch->setAccessibleName(app::tr(name));
        swatch->setProperty("hex", QString::fromLatin1(hex));
        swatch->setCursor(Qt::PointingHandCursor);
        // A disc of its colour, ringed when chosen.
        theme::style(swatch, QStringLiteral("QPushButton {{ background: %1; border: 2px solid transparent; "
                                            "border-radius: 14px; padding: 0; min-height: 0; }} "
                                            "QPushButton:checked {{ border-color: palette(window-text); }} "
                                            "QPushButton:disabled {{ background: {faint}; }}")
                                 .arg(QString::fromLatin1(hex)));
        accent_buttons->addButton(swatch);
        accent_row->addWidget(swatch);
    }
    accent_row->addWidget(theme::separator());
    auto* custom = new QPushButton(app::tr("Custom..."));
    custom->setObjectName("customAccent");
    connect(custom, &QPushButton::clicked, this, [this] { choose_custom_accent(); });
    accent_row->addWidget(custom);
    accent_hex = new QLineEdit;
    accent_hex->setObjectName("accentHex");
    accent_hex->setAccessibleName(app::tr("Accent color"));
    accent_hex->setToolTip(app::tr("The accent's color as #RRGGBB: type one of your own."));
    accent_hex->setValidator(
        new QRegularExpressionValidator(QRegularExpression(QStringLiteral("#?[0-9A-Fa-f]{0,6}")), accent_hex));
    accent_hex->setFixedWidth(accent_hex->fontMetrics().horizontalAdvance(QStringLiteral("#MMMMMM")) + 24);
    connect(accent_hex, &QLineEdit::editingFinished, this, [this] {
        // Only what was typed: the box shows the system's or the look's
        // accent where none is chosen, which tabbing through (focus out) or
        // Enter would otherwise save as a colour of one's own.
        if (!accent_hex->isModified()) {
            return;
        }
        QString typed = accent_hex->text().trimmed().toLower();
        if (!typed.startsWith('#')) {
            typed.prepend('#');
        }
        if (theme::accent_of(typed.toStdString())) {
            set_accent(typed);
            on_edited();
        } else {
            set_accent(accent_value);  // not a colour: what it was
        }
    });
    accent_row->addWidget(accent_hex);
    accent_row->addStretch(1);
    on_chosen(accent_buttons, this, [this](QAbstractButton* button) {
        set_accent(button->property("hex").toString());
        on_edited();
    });
    return accent_controls;
}

QGroupBox* SettingsPanel::build_readout_box() {
    // Readout: Metric Graphs' readout, the panel over the graph that reads
    // the frame under the pointer, and the colour of every readout's text
    // (the Bitrate Viewer's too).
    auto* readout_box = new QGroupBox(app::tr("Readout"));
    readout_box->setObjectName("readoutGroup");
    auto* readout_grid = new QGridLayout(readout_box);
    lay_out_named_rows(readout_grid);
    readout_grid->addWidget(row_name(app::tr("Shows")), 0, 0);
    readout_grid->addLayout(
        segments(this, "readoutModes", readout_mode_buttons,
                 {
                     {app::tr("Every metric"), "full",
                      app::tr("Each video's frame, its time, and every metric it has at that frame.")},
                     {app::tr("Chosen metric"), "compact",
                      app::tr("The time, then each video's frame and its score in the metric shown, alone.")},
                 },
                 settings_.graph_readout, false, app::tr("Metric Graphs' readout")),
        0, 1);
    readout_grid->addWidget(row_name(app::tr("Corner")), 1, 0);
    readout_grid->addLayout(segments(this, "readoutCorners", readout_corner_buttons,
                                     {
                                         {app::tr("Upper left"), "upper_left", QString()},
                                         {app::tr("Upper right"), "upper_right", QString()},
                                         {app::tr("Lower left"), "lower_left", QString()},
                                         {app::tr("Lower right"), "lower_right", QString()},
                                     },
                                     settings_.graph_readout_corner, false, app::tr("The readout's corner")),
                            1, 1);
    readout_flip = new QCheckBox(app::tr("Move out of the way while the pointer is over it"));
    readout_flip->setObjectName("readoutFlip");
    readout_flip->setToolTip(app::tr("While the pointer is over the readout, it moves to the graph's other side, or "
                                     "above or below where the graph is too narrow, so that the lines under it can "
                                     "be read. It comes back when the pointer leaves."));
    readout_flip->setChecked(settings_.graph_readout_flip);
    connect(readout_flip, &QCheckBox::toggled, this, [this] { on_edited(); });
    readout_grid->addWidget(readout_flip, 2, 1);
    // The text's colour: the window's text colour, the accent in use, or one
    // picked on the button beside the choices (kept while another is chosen).
    readout_grid->addWidget(row_name(app::tr("Text color")), 3, 0);
    QBoxLayout* text_line =
        segments(this, "readoutTextColors", readout_text_buttons,
                 {
                     {app::tr("Default"), "default", app::tr("The window's text color.")},
                     {app::tr("Accent"), "accent", app::tr("The accent in use, as Theme and accent sets it.")},
                     {app::tr("Custom"), "custom", app::tr("A color of your own, picked on the button beside.")},
                 },
                 readout_text_of(settings_.readout_text, settings_.readout_text_custom).kind ==
                         ReadoutText::Kind::standard
                     ? std::string("default")
                     : settings_.readout_text,
                 false, app::tr("The readouts' text color"));
    readout_custom_value = QString::fromStdString(settings_.readout_text_custom).toLower();
    readout_custom_button = new QPushButton;
    readout_custom_button->setObjectName("readoutCustomColor");
    readout_custom_button->setAccessibleName(app::tr("The readouts' own text color"));
    readout_custom_button->setToolTip(app::tr("Pick the readouts' own text color: Custom uses it."));
    connect(readout_custom_button, &QPushButton::clicked, this, [this] { choose_readout_colour(false); });
    text_line->insertSpacing(1, theme::scaled(8));  // apart from the choices: not a fourth one
    text_line->insertWidget(2, readout_custom_button);
    show_readout_custom();
    readout_grid->addLayout(text_line, 3, 1);
    readout_grid->addWidget(muted_note(app::tr("The text color is every readout's: Metric Graphs' and the Bitrate "
                                               "Viewer's. Windows' contrast theme keeps its own colors.")),
                            4, 1);
    on_chosen(readout_text_buttons, this, [this](QAbstractButton* button) {
        // Custom with no colour picked yet (or none that reads): one picked now.
        if (button->property("value").toString() == "custom" &&
            readout_text_of("custom", readout_custom_value.toStdString()).kind != ReadoutText::Kind::custom) {
            choose_readout_colour(true);
            return;
        }
        on_edited();
    });
    for (QButtonGroup* group : {readout_mode_buttons, readout_corner_buttons}) {
        on_chosen(group, this, [this](QAbstractButton* /*button*/) { on_edited(); });
    }
    return readout_box;
}

QGroupBox* SettingsPanel::build_graphs_box() {
    // Graphs: the videos' lines: their colours, given in the Videos list's
    // order and dashed past the palette's, and their width. Each video's own,
    // picked on its square in Metric Graphs or the Bitrate Viewer, wins.
    auto* graphs_box = new QGroupBox(app::tr("Graphs"));
    graphs_box->setObjectName("graphsBox");
    auto* graphs_grid = new QGridLayout(graphs_box);
    lay_out_named_rows(graphs_grid);
    graphs_grid->addWidget(row_name(app::tr("Colors")), 0, 0);
    graphs_grid->addLayout(
        segments(this, "graphPalettes", palette_buttons,
                 {
                     {app::tr("Standard"), "standard",
                      app::tr("Ten colors, in the Videos list's order; the reference is gray. From the 11th video, "
                              "the same colors dashed, then dotted, then dash-dotted.")},
                     {app::tr("Color-blind safe"), "colorblind",
                      app::tr("Okabe and Ito's seven colors, told apart with the commonest kinds of color "
                              "blindness. From the 8th video, the same colors dashed, then dotted, then "
                              "dash-dotted.")},
                 },
                 settings_.graph_palette, false, app::tr("The videos' colors")),
        0, 1);
    graphs_grid->addWidget(row_name(app::tr("Line width")), 1, 0);
    graphs_grid->addLayout(segments(this, "graphLineWidths", line_width_buttons,
                                    {
                                        {app::tr("Thin"), "thin", QString()},
                                        {app::tr("Medium"), "medium", QString()},
                                        {app::tr("Thick"), "thick", QString()},
                                    },
                                    settings_.graph_line_width, false, app::tr("The lines' width")),
                           1, 1);
    graphs_grid->addWidget(muted_note(app::tr("Exported graphs draw their lines as set here; they have no readout. "
                                              "A video's own color or line: click its square in Metric Graphs or the "
                                              "Bitrate Viewer.")),
                           2, 1);
    for (QButtonGroup* group : {palette_buttons, line_width_buttons}) {
        on_chosen(group, this, [this](QAbstractButton* /*button*/) { on_edited(); });
    }
    return graphs_box;
}

void SettingsPanel::show_readout_settings() {
    // Settings changed elsewhere (a settings file read in): the controls
    // ticked as they now are, the groups' signals blocked: nothing is saved
    // again.
    const auto tick = [](QButtonGroup* group, const std::string& value) {
        QAbstractButton* match = group->buttons().front();  // an unknown value: the first, the default
        for (QAbstractButton* button : group->buttons()) {
            if (button->property("value").toString().toStdString() == value) {
                match = button;
            }
        }
        const QSignalBlocker quiet(group);
        match->setChecked(true);
    };
    tick(readout_mode_buttons, settings_.graph_readout);
    tick(readout_corner_buttons, settings_.graph_readout_corner);
    tick(palette_buttons, settings_.graph_palette);
    tick(line_width_buttons, settings_.graph_line_width);
    // "custom" with no colour is the default, as the readouts take it.
    const bool known = readout_text_of(settings_.readout_text, settings_.readout_text_custom).kind !=
                       ReadoutText::Kind::standard;
    tick(readout_text_buttons, known ? settings_.readout_text : std::string("default"));
    readout_custom_value = QString::fromStdString(settings_.readout_text_custom).toLower();
    show_readout_custom();
    const QSignalBlocker quiet(readout_flip);
    readout_flip->setChecked(settings_.graph_readout_flip);
}

void SettingsPanel::show_readout_custom() {
    // Its swatch and code, or, with none picked yet, what it does.
    const ReadoutText custom = readout_text_of("custom", readout_custom_value.toStdString());
    if (custom.kind != ReadoutText::Kind::custom) {
        readout_custom_button->setIcon(QIcon());
        readout_custom_button->setText(app::tr("Pick a color..."));
        readout_custom_button->setAccessibleDescription(QString());
        return;
    }
    const int side = theme::scaled(14);
    QPixmap swatch(side, side);
    swatch.fill(custom.custom);
    QPainter painter(&swatch);
    painter.setPen(QColor(128, 128, 128));
    painter.drawRect(0, 0, side - 1, side - 1);
    painter.end();
    readout_custom_button->setIcon(QIcon(swatch));
    readout_custom_button->setText(custom.custom.name().toUpper());
    readout_custom_button->setAccessibleDescription(custom.custom.name().toUpper());  // its name replaces the text
}

void SettingsPanel::choose_readout_colour(bool from_choice) {
    // Starts at the colour picked before, else the readouts' colour now.
    const ReadoutText picked = readout_text_of("custom", readout_custom_value.toStdString());
    const QColor start =
        picked.kind == ReadoutText::Kind::custom ? picked.custom : readout_text_colour(readout_custom_button->palette());
    const ColorChoice choice = choose_color(this, app::tr("Readout text color"), start);
    if (choice.outcome != ColorChoice::Outcome::chosen) {
        if (from_choice) {
            show_readout_settings();  // Custom left unticked: the choice before it
            // The focus with the tick: on the unticked Custom, the arrows
            // would only move it, not choose. Queued: the window takes its
            // focus back as the dialog's close is handled, after this.
            QTimer::singleShot(0, this, [this] {
                if (QAbstractButton* ticked = readout_text_buttons->checkedButton()) {
                    ticked->setFocus(Qt::OtherFocusReason);
                }
            });
        }
        return;
    }
    readout_custom_value = choice.color.name();
    show_readout_custom();
    {
        const QSignalBlocker quiet(readout_text_buttons);  // saved once, below
        for (QAbstractButton* button : readout_text_buttons->buttons()) {
            if (button->property("value").toString() == "custom") {
                button->setChecked(true);  // the colour picked is the one used
            }
        }
    }
    on_edited();
}

void SettingsPanel::name_system_accent() {
    // The accent's first choice names what no accent gives: the system's,
    // or, in a look with an accent of its own (Mocha's amber, Joker's green,
    // Nitrate's and Phosphor's gold, Desert's burnt orange), the look's.
    // The look is the one the theme picked shows; for
    // the system's, the one the window shows now.
    const QString mode = theme_buttons->checkedButton()->property("value").toString();
    const bool dark = mode == "dark" || (mode.isEmpty() && theme::is_dark());
    const QString look = (dark ? dark_look_buttons : light_look_buttons)->checkedButton()->property("value").toString();
    if (theme::look_accent(look)) {
        system_accent->setText(app::tr("Theme default"));
        system_accent->setToolTip(look == "mocha"   ? app::tr("The theme's own accent: Mocha's amber.")
                                  : look == "joker" ? app::tr("The theme's own accent: Joker's green.")
                                  : look == "nitrate" ? app::tr("The theme's own accent: Nitrate's gold.")
                                  : look == "phosphor" ? app::tr("The theme's own accent: Phosphor's gold.")
                                                    : app::tr("The theme's own accent: Desert's burnt orange."));
    } else {
#ifdef __APPLE__
        system_accent->setText(app::tr("Same as macOS"));
#else
        system_accent->setText(app::tr("Same as Windows"));
#endif
        system_accent->setToolTip(QString());
    }
}

void SettingsPanel::refresh_theme() {
    // Text alone: no palette or style is set here, so the window's palette
    // change that calls this causes none of its own (issue #312).
    name_system_accent();
    if (accent_value.isEmpty()) {
        set_accent(QString());  // the box shows the accent the window paints now
    }
}

void SettingsPanel::choose_theme(const QString& value) {
    for (QAbstractButton* button : theme_buttons->buttons()) {
        if (button->property("value").toString() == value) {
            // A click, as choose_look's: as a click in Settings, saved,
            // applied, and the accent's first choice named (Theme default
            // for Mocha's amber, say).
            button->click();
            return;
        }
    }
}

void SettingsPanel::choose_look(bool dark, const QString& value) {
    for (QAbstractButton* button : (dark ? dark_look_buttons : light_look_buttons)->buttons()) {
        if (button->property("value").toString() == value) {
            button->click();  // as a click in Settings: saved, applied, the accent's first choice named
            return;
        }
    }
}

void SettingsPanel::set_accent(const QString& hex) {
    // The system's (""), a preset's colour, or one of one's own: the
    // matching choice ticked, none for one's own, and its code shown.
    accent_value = theme::accent_of(hex.toStdString()) ? hex.toLower() : QString();
    QAbstractButton* match = nullptr;
    for (QAbstractButton* button : accent_buttons->buttons()) {
        if (button->property("hex").toString() == accent_value) {
            match = button;
        }
    }
    {
        // Signals blocked: set_accent runs from the group's own choice, which
        // would otherwise run again and save twice.
        const QSignalBlocker quiet(accent_buttons);
        accent_buttons->setExclusive(false);
        for (QAbstractButton* button : accent_buttons->buttons()) {
            button->setChecked(button == match);
        }
        accent_buttons->setExclusive(true);
    }
    const std::optional<QColor> colour = theme::accent_of(accent_value.toStdString());
    // None chosen: the one the window shows, the look's or the system's,
    // even before the palette has followed a change between light and dark.
    accent_hex->setText(colour ? accent_value.toUpper() : theme::accent_shown().name().toUpper());
    accent_hex->setPlaceholderText(QString());
}

void SettingsPanel::choose_custom_accent() {
    // Starts at the accent in use: the chosen one, else the one shown.
    const std::optional<QColor> current = theme::accent_of(accent_value.toStdString());
    const ColorChoice choice = choose_color(this, app::tr("Accent color"), current.value_or(theme::accent_shown()));
    if (choice.outcome != ColorChoice::Outcome::chosen) {
        return;
    }
    set_accent(choice.color.name());
    on_edited();
}

}  // namespace vml::app
