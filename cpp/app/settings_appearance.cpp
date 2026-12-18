// Settings > Appearance page: theme/look/accent selection, graph readout options,
// and graph line palette/width settings.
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
#include "setting_controls.h"
#include "settings_panel.h"
#include "theme.h"

namespace vml::app {

namespace {

// Built-in accent color presets (localized label, #RRGGBB hex).
constexpr std::pair<const char*, const char*> accent_presets[] = {
    {N_("Lilac"), "#c38fe8"}, {N_("Blue"), "#4f8fe8"},  {N_("Teal"), "#2fa9b2"},
    {N_("Green"), "#3fa66b"}, {N_("Amber"), "#d98a2b"}, {N_("Rose"), "#e0607e"},
};

// Configures a two-column form grid with a fixed minimum label column width.
void lay_out_named_rows(QGridLayout* grid) {
    grid->setHorizontalSpacing(20);
    grid->setVerticalSpacing(14);
    grid->setColumnMinimumWidth(0, 180);
    grid->setColumnStretch(1, 1);
}

// Creates a semi-bold row label for the left column.
QLabel* row_name(const QString& name) {
    auto* title = new QLabel(name);
    QFont bold = title->font();
    bold.setWeight(QFont::DemiBold);
    title->setFont(bold);
    return title;
}

// Descriptor for one button in a segmented-control row.
struct Choice {
    QString name;
    QString value;
    QString tip;
};

// Builds a segmented button row inside a new QButtonGroup owned by `owner`.
// When `swatches` is true, each button displays its theme::look_swatch() preview icon.
QHBoxLayout* segments(QObject* owner, const char* object_name, QButtonGroup*& group, const std::vector<Choice>& choices,
                      bool swatches, const QString& accessible_name = {}) {
    auto* row = new QWidget;
    row->setObjectName(object_name);
    row->setAccessibleName(accessible_name);  // Screen-reader group label
    theme::set_role(row, "segments");
    auto* layout = new QHBoxLayout(row);
    layout->setContentsMargins(3, 3, 3, 3);
    layout->setSpacing(2);
    group = new QButtonGroup(owner);
    for (const Choice& choice : choices) {
        auto* button = new QPushButton(choice.name);
        button->setCheckable(true);
        button->setProperty("value", choice.value);
        button->setToolTip(choice.tip);
        button->setAccessibleDescription(accessible_name);  // Read alongside the button label
        if (swatches) {
            const QPixmap swatch = theme::look_swatch(choice.value, 18);
            button->setIcon(QIcon(swatch));
            button->setIconSize(swatch.deviceIndependentSize().toSize());
        }
        group->addButton(button);
        layout->addWidget(button);
    }
    auto* line = new QHBoxLayout;
    line->addWidget(row);
    line->addStretch(1);
    return line;
}

// Returns segmented-row choices for either light or dark theme looks.
std::vector<Choice> looks_of(bool dark) {
    std::vector<Choice> choices;
    for (const auto& [name, value] : theme::look_choices(dark)) {
        choices.push_back({name, value, theme::look_tip(value)});
    }
    return choices;
}

}  // namespace

QWidget* SettingsPanel::build_appearance_page() {
    auto* page = new QWidget;
    auto* page_layout = new QVBoxLayout(page);

    // Shown only when Windows High Contrast mode overrides custom theme colors.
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

    set_accent(QString::fromStdString(settings_.accent_colour));
    return page;
}

QGroupBox* SettingsPanel::build_look_box() {
    // Theme mode (System / Light / Dark), light/dark look pickers, and accent color.
    auto* look_box = new QGroupBox(app::tr("Theme and accent"));
    look_box->setObjectName("lookBox");
    auto* grid = new QGridLayout(look_box);
    lay_out_named_rows(grid);
    grid->addWidget(row_name(app::tr("Accent")), 0, 0);
    grid->addWidget(build_accent_row(), 0, 1);

    // Theme mode selector (each mode renders in the corresponding look chosen below).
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
                             false),
                    1, 1);
    look_controls = new QWidget;
    auto* looks_grid = new QGridLayout(look_controls);
    looks_grid->setContentsMargins(0, 0, 0, 0);
    lay_out_named_rows(looks_grid);
    looks_grid->addWidget(row_name(app::tr("Light look")), 0, 0);
    looks_grid->addLayout(segments(this, "lightLooks", light_look_buttons, looks_of(false), true), 0, 1);
    looks_grid->addWidget(row_name(app::tr("Dark look")), 1, 0);
    looks_grid->addLayout(segments(this, "darkLooks", dark_look_buttons, looks_of(true), true), 1, 1);
    grid->addWidget(look_controls, 2, 0, 1, 2);
    bind(theme_buttons, &Settings::theme);
    bind(light_look_buttons, &Settings::light_look);
    bind(dark_look_buttons, &Settings::dark_look);
    name_system_accent();
    for (QButtonGroup* group : {theme_buttons, light_look_buttons, dark_look_buttons}) {
        on_chosen(group, this, [this](QAbstractButton* /*button*/) { name_system_accent(); });
    }

    grid->addWidget(muted_note(app::tr("Text on an accent button is dark or light, whichever reads on it. Exported "
                                       "graphs' background and text: Storage > Exported graphs.")),
                    3, 1);
    return look_box;
}

QWidget* SettingsPanel::build_accent_row() {
    // System/theme default radio, preset color discs, Custom color picker, and #RRGGBB hex input.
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
        // Circular color swatch with a contrasting ring when selected.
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
        // Ignore focus-out unless the user actually edited the field (otherwise tabbing
        // past the displayed system/theme accent would save it as a custom override).
        if (!accent_hex->isModified()) {
            return;
        }
        QString typed = accent_hex->text().trimmed().toLower();
        if (!typed.startsWith('#')) {
            typed.prepend('#');
        }
        if (theme::accent_of(typed.toStdString())) {
            choose_accent(typed);
        } else {
            set_accent(accent_value);  // Revert invalid input
        }
    });
    accent_row->addWidget(accent_hex);
    accent_row->addStretch(1);
    on_chosen(accent_buttons, this, [this](QAbstractButton* button) {
        choose_accent(button->property("hex").toString());
    });
    return accent_controls;
}

QGroupBox* SettingsPanel::build_readout_box() {
    // Readout overlay settings for Metric Graphs and shared text color for all readouts.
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
                 false, app::tr("Metric Graphs' readout")),
        0, 1);
    readout_grid->addWidget(row_name(app::tr("Corner")), 1, 0);
    readout_grid->addLayout(segments(this, "readoutCorners", readout_corner_buttons,
                                     {
                                         {app::tr("Upper left"), "upper_left", QString()},
                                         {app::tr("Upper right"), "upper_right", QString()},
                                         {app::tr("Lower left"), "lower_left", QString()},
                                         {app::tr("Lower right"), "lower_right", QString()},
                                     },
                                     false, app::tr("The readout's corner")),
                            1, 1);
    readout_flip = new QCheckBox(app::tr("Move out of the way while the pointer is over it"));
    readout_flip->setObjectName("readoutFlip");
    readout_flip->setToolTip(app::tr("While the pointer is over the readout, it moves to the graph's other side, or "
                                     "above or below where the graph is too narrow, so that the lines under it can "
                                     "be read. It comes back when the pointer leaves."));
    bind(readout_flip, &Settings::graph_readout_flip);
    readout_grid->addWidget(readout_flip, 2, 1);
    // Readout text color mode (Default / Accent / Custom) plus a swatch picker button.
    readout_grid->addWidget(row_name(app::tr("Text color")), 3, 0);
    QBoxLayout* text_line =
        segments(this, "readoutTextColors", readout_text_buttons,
                 {
                     {app::tr("Default"), "default", app::tr("The window's text color.")},
                     {app::tr("Accent"), "accent", app::tr("The accent in use, as Theme and accent sets it.")},
                     {app::tr("Custom"), "custom", app::tr("A color of your own, picked on the button beside.")},
                 },
                 false, app::tr("The readouts' text color"));
    readout_custom_button = new QPushButton;
    readout_custom_button->setObjectName("readoutCustomColor");
    readout_custom_button->setAccessibleName(app::tr("The readouts' own text color"));
    readout_custom_button->setToolTip(app::tr("Pick the readouts' own text color: Custom uses it."));
    connect(readout_custom_button, &QPushButton::clicked, this, [this] { choose_readout_colour(false); });
    text_line->insertSpacing(1, theme::scaled(8));  // Visually separate custom swatch button from the segmented control
    text_line->insertWidget(2, readout_custom_button);
    show_readout_text();
    readout_grid->addLayout(text_line, 3, 1);
    readout_grid->addWidget(muted_note(app::tr("The text color is every readout's: Metric Graphs' and the Bitrate "
                                               "Viewer's. Windows' contrast theme keeps its own colors.")),
                            4, 1);
    on_chosen(readout_text_buttons, this, [this](QAbstractButton* button) {
        // Prompt for a color immediately if Custom is chosen with no valid saved color yet.
        const std::string value = button->property("value").toString().toStdString();
        if (value == "custom" &&
            readout_text_of("custom", settings_.readout_text_custom).kind != ReadoutText::Kind::custom) {
            choose_readout_colour(true);
            return;
        }
        on_edited([this, &value] { settings_.readout_text = value; });
    });
    bind(readout_mode_buttons, &Settings::graph_readout);
    bind(readout_corner_buttons, &Settings::graph_readout_corner);
    return readout_box;
}

QGroupBox* SettingsPanel::build_graphs_box() {
    // Graph palette and line width settings (per-video overrides take precedence).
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
                 false, app::tr("The videos' colors")),
        0, 1);
    graphs_grid->addWidget(row_name(app::tr("Line width")), 1, 0);
    graphs_grid->addLayout(segments(this, "graphLineWidths", line_width_buttons,
                                    {
                                        {app::tr("Thin"), "thin", QString()},
                                        {app::tr("Medium"), "medium", QString()},
                                        {app::tr("Thick"), "thick", QString()},
                                    },
                                    false, app::tr("The lines' width")),
                           1, 1);
    graphs_grid->addWidget(muted_note(app::tr("Exported graphs draw their lines as set here; they have no readout. "
                                              "A video's own color or line: click its square in Metric Graphs or the "
                                              "Bitrate Viewer.")),
                           2, 1);
    bind(palette_buttons, &Settings::graph_palette);
    bind(line_width_buttons, &Settings::graph_line_width);
    return graphs_box;
}

void SettingsPanel::show_readout_settings() {
    show_value(readout_mode_buttons, settings_.graph_readout);
    show_value(readout_corner_buttons, settings_.graph_readout_corner);
    show_value(readout_flip, settings_.graph_readout_flip);
    show_value(palette_buttons, settings_.graph_palette);
    show_value(line_width_buttons, settings_.graph_line_width);
    show_readout_text();
}

void SettingsPanel::show_readout_text() {
    // Fall back to "default" if "custom" is stored without a valid custom color.
    const bool no_colour = settings_.readout_text == "custom" &&
                           readout_text_of("custom", settings_.readout_text_custom).kind != ReadoutText::Kind::custom;
    show_value(readout_text_buttons, no_colour ? std::string("default") : settings_.readout_text);
    show_readout_custom();
}

void SettingsPanel::show_readout_custom() {
    // Display the chosen color swatch + hex code, or "Pick a color..." when unset.
    const ReadoutText custom = readout_text_of("custom", settings_.readout_text_custom);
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
    readout_custom_button->setAccessibleDescription(custom.custom.name().toUpper());  // Expose hex code to screen readers
}

void SettingsPanel::choose_readout_colour(bool from_choice) {
    // Pre-populate the color dialog with the saved custom color, or the current readout color.
    const ReadoutText picked = readout_text_of("custom", settings_.readout_text_custom);
    const QColor start =
        picked.kind == ReadoutText::Kind::custom ? picked.custom : readout_text_colour(readout_custom_button->palette());
    const ColorChoice choice = choose_color(this, app::tr("Readout text color"), start);
    if (choice.outcome != ColorChoice::Outcome::chosen) {
        if (from_choice) {
            show_readout_text();  // Revert selection away from Custom when cancelled
            // Defer focus restoration until after the modal color dialog closes so arrow
            // keys remain anchored on the active segmented button.
            QTimer::singleShot(0, this, [this] {
                if (QAbstractButton* ticked = readout_text_buttons->checkedButton()) {
                    ticked->setFocus(Qt::OtherFocusReason);
                }
            });
        }
        return;
    }
    on_edited([this, &choice] {
        settings_.readout_text = "custom";  // Activate the newly picked custom color
        settings_.readout_text_custom = choice.color.name().toStdString();
    });
    show_readout_text();
}

void SettingsPanel::name_system_accent() {
    // Label the default accent radio as "Theme default" when the active look defines its own
    // accent (e.g. Mocha), or "Same as Windows/macOS" otherwise.
    const QString mode = theme_buttons->checkedButton()->property("value").toString();
    const bool dark = mode == "dark" || (mode != "light" && theme::is_dark());
    const QString look = (dark ? dark_look_buttons : light_look_buttons)->checkedButton()->property("value").toString();
    if (theme::look_accent(look)) {
        system_accent->setText(app::tr("Theme default"));
        system_accent->setToolTip(theme::look_accent_tip(look));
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
    // Update labels only (no palette/style writes) to avoid re-entering PaletteChange (issue #312).
    name_system_accent();
    if (accent_value.isEmpty()) {
        set_accent(QString());  // Refresh displayed hex for the active system/theme accent
    }
}

void SettingsPanel::choose_theme(const QString& value) {
    for (QAbstractButton* button : theme_buttons->buttons()) {
        if (button->property("value").toString() == value) {
            // Trigger click() so saving, theme application, and accent relabeling all run.
            button->click();
            return;
        }
    }
}

void SettingsPanel::choose_look(bool dark, const QString& value) {
    for (QAbstractButton* button : (dark ? dark_look_buttons : light_look_buttons)->buttons()) {
        if (button->property("value").toString() == value) {
            button->click();  // Reuse click path for saving, applying, and accent relabeling
            return;
        }
    }
}

void SettingsPanel::set_accent(const QString& hex) {
    // Sync preset buttons (none checked for custom colors) and hex input to `hex`.
    accent_value = hex.toLower();
    QAbstractButton* match = nullptr;
    for (QAbstractButton* button : accent_buttons->buttons()) {
        if (button->property("hex").toString() == accent_value) {
            match = button;
        }
    }
    {
        // Block group signals so calling set_accent() from a button click does not re-save.
        const QSignalBlocker quiet(accent_buttons);
        accent_buttons->setExclusive(false);
        for (QAbstractButton* button : accent_buttons->buttons()) {
            button->setChecked(button == match);
        }
        accent_buttons->setExclusive(true);
    }
    // When unset, display the active system/look accent hex; invalid strings display verbatim.
    accent_hex->setText(accent_value.isEmpty() ? theme::accent_shown().name().toUpper() : accent_value.toUpper());
    accent_hex->setPlaceholderText(QString());
}

void SettingsPanel::choose_custom_accent() {
    // Seed the color picker with the current custom accent, or the active system/theme accent.
    const std::optional<QColor> current = theme::accent_of(accent_value.toStdString());
    const ColorChoice choice = choose_color(this, app::tr("Accent color"), current.value_or(theme::accent_shown()));
    if (choice.outcome != ColorChoice::Outcome::chosen) {
        return;
    }
    choose_accent(choice.color.name());
}

void SettingsPanel::choose_accent(const QString& hex) {
    set_accent(hex);
    on_edited([this] { settings_.accent_colour = accent_value.toStdString(); });
}

}  // namespace vml::app
