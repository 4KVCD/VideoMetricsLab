// Builds the VML Modern Qt stylesheet from theme tokens or Windows High Contrast colors.
#include "theme.h"

#include <QColor>
#include <QString>

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "theme_parts.h"

namespace vml::app::theme {

namespace {

// Stylesheet-only placeholder tokens not defined in modern_colours.
constexpr std::pair<const char*, QColor SystemColours::*> sheet_roles[] = {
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

// Formats `colour` with `alpha` (0..1) as CSS rgba(...).
QString rgba(const QColor& colour, double alpha) {
    return QStringLiteral("rgba(%1, %2, %3, %4)")
        .arg(colour.red())
        .arg(colour.green())
        .arg(colour.blue())
        .arg(alpha, 0, 'f', 2);
}

// Resource URL handled by ChevronIconEngine (chevron_icons.cpp) to draw colored combo/spin
// arrows without hitting the filesystem during stylesheet evaluation.
QString chevron_icon(bool up, const QColor& colour) {
    return QStringLiteral(":/chevron-%1-%2.vmlchevron").arg(up ? "up" : "down", colour.name(QColor::HexRgb).mid(1));
}

// Substitutes `{token}` placeholders in the VML Modern QSS template using `values`
// (sheet_roles) and `colour` (modern_colours).
QString filled_sheet(const std::vector<std::pair<QString, QString>>& values, const QColor& accent, const auto& colour) {
    QString sheet = QStringLiteral(R"(
QGroupBox { background: {card}; border: 1px solid {border}; border-radius: 10px; margin-top: 0; padding: 36px 12px 12px 12px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: padding; subcontrol-position: top left; left: 14px; top: 11px; padding: 0; color: {text}; }
QGroupBox[vmlUntitled="true"] { padding-top: 12px; }
QGroupBox QGroupBox { background: {inset}; border: 0; border-radius: 8px; padding: 32px 10px 10px 10px; }
QGroupBox QGroupBox::title { left: 10px; top: 9px; color: {text_soft}; }
QGroupBox QGroupBox[vmlUntitled="true"] { padding-top: 10px; }
QTabBar[vmlRole="segmented"] { qproperty-drawBase: 0; }
QTabBar[vmlRole="segmented"] { outline: 0; }
QTabBar[vmlRole="segmented"]::tab { background: transparent; color: {text_soft}; border: 0; border-radius: 6px; padding: 5px 12px; margin: 2px 2px 6px 0; min-height: 18px; }
QTabBar[vmlRole="segmented"]::tab:hover:!selected { color: {hover_text}; background: {hover}; }
QTabBar[vmlRole="segmented"]::tab:selected { background: {accent}; color: {accent_text}; font-weight: 600; }
QTabWidget[vmlRole="segmented"]::pane { border: 0; top: 0; }
QToolButton[vmlRole="pill"] { background: transparent; color: {text_soft}; border: 0; border-radius: 6px; padding: 5px 12px; min-height: 18px; }
QToolButton[vmlRole="pill"]:hover:!checked { color: {hover_text}; background: {hover}; }
QToolButton[vmlRole="pill"]:checked { background: {accent}; color: {accent_text}; font-weight: 600; }
QTabWidget[vmlRole="segmented"]::tab-bar { left: 0; }
QFrame[vmlRole="separator"] { background: {border_strong}; border: 0; min-width: 1px; max-width: 1px; margin: 4px 6px; }
QWidget[vmlRole="padding"] { background: transparent; }
QGroupBox[vmlRole="unboxed"] { background: transparent; border: 0; border-radius: 0; margin: 0; padding: 0; }
QGroupBox QGroupBox[vmlRole="unboxed"] { padding: 0; }
QWidget[vmlRole="footer"] { background: {card_alt}; border: 0; border-top: 1px solid {border}; border-bottom-left-radius: 8px; border-bottom-right-radius: 8px; }
QLabel[vmlRole="title"] { font-weight: 600; color: {text}; }
QLabel[vmlRole="hint"] { color: {text_muted}; }
QFrame[vmlRole="choice"] { background: {raised}; border: 1px solid {border_strong}; border-radius: 10px; }
QFrame[vmlRole="choice"][checked="true"] { background: {choice_tint}; border: 2px solid {accent}; }
QWidget[vmlRole="segments"] { background: {field}; border: 1px solid {border}; border-radius: 8px; }
QWidget[vmlRole="segments"] QPushButton { background: transparent; color: {text_soft}; border: 0; border-radius: 5px; padding: 4px 12px; min-height: 18px; }
QWidget[vmlRole="segments"] QPushButton:hover:!checked { background: {hover}; color: {hover_text}; }
QWidget[vmlRole="segments"] QPushButton:checked { background: {hover}; color: {hover_text}; font-weight: 600; }
QLabel[vmlRole="notice"] { background: {notice}; color: {text}; border: 1px solid {border}; border-radius: 8px; padding: 8px 12px; }
QPushButton { background: {button}; color: {button_text}; border: 1px solid {border_strong}; border-radius: 6px; padding: 4px 12px; min-height: 18px; }
QPushButton:hover { background: {hover}; color: {hover_text}; }
QPushButton:pressed { background: {pressed}; color: {hover_text}; }
QPushButton:checked { background: {accent_tint}; color: {tint_text}; border-color: {accent}; }
QPushButton:disabled { background: {card}; color: {disabled}; border-color: {border}; }
QPushButton[vmlRole="primary"] { background: {accent}; color: {accent_text}; border: 1px solid {accent}; font-weight: 600; padding: 4px 16px; }
QPushButton[vmlRole="primary"]:hover { background: {accent_hover}; border-color: {accent_hover}; }
QPushButton[vmlRole="primary"]:pressed { background: {accent_pressed}; }
QPushButton[vmlRole="primary"]:disabled { background: {raised}; color: {disabled}; border-color: {border}; font-weight: 400; }
QPushButton[vmlRole="danger"] { background: transparent; color: {danger}; border-color: {danger_border}; }
QPushButton[vmlRole="danger"]:hover { background: {danger_tint}; color: {danger_hover_text}; }
QPushButton[vmlRole="danger"]:disabled { color: {disabled}; border-color: {border}; }
QPushButton[vmlRole="quiet"] { background: transparent; border-color: transparent; }
QPushButton[vmlRole="quiet"]:hover { background: {hover}; }
QPushButton[vmlRole="quiet"]:disabled { color: {disabled}; }
QPushButton[vmlRole="icon"] { padding: 4px 6px; min-width: 16px; margin-left: 4px; }
QPushButton::menu-indicator { subcontrol-origin: padding; subcontrol-position: right center; right: 4px; }
QLineEdit, QComboBox, QAbstractSpinBox { background: {field}; color: {text}; border: 1px solid {border_strong}; border-radius: 5px; padding: 2px 6px; min-height: 18px; selection-background-color: {accent}; selection-color: {accent_text}; }
QLineEdit:focus, QComboBox:editable:focus, QAbstractSpinBox:focus { border-color: {accent}; }
QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled { color: {disabled}; background: {card}; border-color: {border}; }
/* ModernStyle already insets the editor. Older Qt styles also add the
   outer padding to the editor geometry, doubling the left margin. */
QAbstractSpinBox { padding-left: 0; padding-right: 0; }
QAbstractSpinBox > QLineEdit, QComboBox > QLineEdit { border: 0; background: transparent; padding: 0; min-height: 0; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 16px; border: 0; background: transparent; }
QComboBox::down-arrow { image: url("{chevron_down}"); width: 10px; height: 6px; }
QComboBox::down-arrow:hover, QComboBox[vmlHover="true"]::down-arrow, QComboBox::down-arrow:on { image: url("{chevron_down_accent}"); }
QComboBox::down-arrow:disabled { image: url("{chevron_down_disabled}"); }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: padding; width: 16px; border: 0; background: transparent; }
QAbstractSpinBox::up-button { subcontrol-position: top right; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; }
QAbstractSpinBox::up-arrow { image: url("{chevron_up}"); width: 8px; height: 5px; }
QAbstractSpinBox::down-arrow { image: url("{chevron_down}"); width: 8px; height: 5px; }
QAbstractSpinBox::up-arrow:hover { image: url("{chevron_up_accent}"); }
QAbstractSpinBox::down-arrow:hover { image: url("{chevron_down_accent}"); }
QAbstractSpinBox::up-arrow:off, QAbstractSpinBox::up-arrow:disabled { image: url("{chevron_up_disabled}"); }
QAbstractSpinBox::down-arrow:off, QAbstractSpinBox::down-arrow:disabled { image: url("{chevron_down_disabled}"); }
QComboBoxPrivateContainer { background: transparent; border: 0; padding: 0; margin: 0; }
QComboBox QAbstractItemView { background: {card}; color: {text}; border: 1px solid {border_strong}; border-radius: 8px; padding: 4px; selection-background-color: {accent_tint}; selection-color: {tint_text}; outline: 0; }
QComboBox QAbstractItemView::item { padding: 4px 6px; border-radius: 4px; min-height: 18px; }
QComboBox QAbstractItemView::item:hover { background: {hover}; color: {hover_text}; }
QComboBox QAbstractItemView::item:selected { background: {accent_tint}; color: {tint_text}; }
QComboBox QAbstractItemView::item:disabled { color: {disabled}; }
QTabWidget::pane { border: 0; border-top: 1px solid {border}; top: -1px; }
QTabBar { qproperty-drawBase: 0; }
QTabBar::tab { background: transparent; color: {text_muted}; border: 0; border-bottom: 2px solid transparent; padding: 6px 12px; margin-right: 2px; }
QTabBar::tab:selected { color: {text}; font-weight: 600; border-bottom: 2px solid {accent}; }
QTabBar::tab:hover:!selected { color: {text}; border-bottom: 2px solid {border_strong}; }
QTabBar::tab:disabled { color: {disabled}; }
QHeaderView::section { background: {raised}; color: {text_soft}; border: 0; border-right: 1px solid {border}; border-bottom: 1px solid {border}; padding: 4px 6px; font-weight: 600; }
QTableView, QTableWidget, QListView, QTreeView { background: {card}; alternate-background-color: {card_alt}; color: {text}; border: 1px solid {border}; border-radius: 6px; gridline-color: {border}; selection-background-color: {accent_tint}; selection-color: {tint_text}; }
QTableView, QTableWidget, QTreeView { border-radius: 0px; }
QTableView#frozenColumns { border: none; border-radius: 0px; }
QTableCornerButton::section { background: {raised}; border: 0; }
QSplitter::handle:vertical { background: transparent; border-top: 1px solid {border}; margin: 3px 36% 3px 36%; }
QSplitter::handle:vertical:hover, QSplitter::handle:vertical:pressed { border-top: 2px solid {border_strong}; }
QMenu { background: {card}; color: {text}; border: 1px solid {border_strong}; border-radius: 6px; padding: 4px; }
QMenu::item { padding: 5px 24px 5px 20px; border-radius: 4px; }
QMenu::item:selected { background: {accent_tint}; color: {tint_text}; }
QMenu::item:disabled { color: {disabled}; }
QMenu::separator { height: 1px; background: {border}; margin: 4px 6px; }
QToolTip { background: {raised}; color: {text}; border: 1px solid {border_strong}; padding: 4px; }
QProgressBar { background: {field}; border: 1px solid {border}; border-radius: 4px; text-align: center; color: {text}; }
QProgressBar::chunk { background: {accent}; border-radius: 3px; }
QScrollBar:vertical { background: transparent; width: 11px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 11px; margin: 0; }
QScrollBar::handle { background: {scroll}; border-radius: 4px; min-height: 28px; min-width: 28px; margin: 2px; }
QScrollBar::handle:hover { background: {text_muted}; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QWidget[vmlRole="card"] { background: {card}; border: 1px solid {border}; border-radius: 8px; }
QFrame[vmlRole="separator"] { background: {border_strong}; border: 0; min-width: 1px; max-width: 1px; margin: 4px 6px; }
QWidget[vmlRole="tile"] { background: {raised}; border: 1px solid {tile_edge}; border-radius: 8px; }
QWidget[vmlRole="toolbar"] { background: {raised}; border: 1px solid {border}; border-radius: 8px; }
)");
    // Braces delimit the whole token, so similarly named colours can be replaced in any order.
    const auto replace = [&sheet](const QString& name, const QString& value) { sheet.replace("{" + name + "}", value); };
    for (const auto& [name, value] : values) replace(name, value);
    for (const auto& [name, token] : modern_colours) {
        const QColor value = colour(name, token);
        replace(name, value.name(value.alpha() == 255 ? QColor::HexRgb : QColor::HexArgb));
        if (name == "text_muted" || name == "disabled") {
            const QString suffix = name == "disabled" ? QStringLiteral("_disabled") : QString();
            replace("chevron_up" + suffix, chevron_icon(true, value));
            replace("chevron_down" + suffix, chevron_icon(false, value));
        }
    }
    replace("chevron_up_accent", chevron_icon(true, accent));
    replace("chevron_down_accent", chevron_icon(false, accent));
    return sheet.trimmed();
}

}  // namespace

QString modern_style_sheet(bool dark, const QColor& accent) {
    if (const std::optional<SystemColours>& system = colour_source().contrast) {
        return contrast_style_sheet(*system);
    }
    const QColor accent_hover = dark ? accent.lighter(112) : accent.darker(108);
    const QColor accent_pressed = dark ? accent.darker(108) : accent.darker(118);
    const QString text = modern_colour("text", dark).name();
    const QColor danger = modern_colour("danger", dark);
    const QString tint = rgba(accent, dark ? 0.26 : 0.20);
    // Populate all sheet_roles tokens for standard (non-contrast) light/dark themes.
    return filled_sheet(
        {
            {"accent", accent.name()},
            {"accent_text", text_on(accent).name()},
            {"accent_hover", accent_hover.name()},
            {"accent_pressed", accent_pressed.name()},
            {"accent_tint", tint},
            {"danger_tint", rgba(danger, 0.12)},
            {"hover_text", text},
            {"tint_text", text},
            {"notice", tint},
            {"choice_tint", tint},
            {"button", modern_colour("raised", dark).name()},
            {"button_text", text},
            {"danger_hover_text", danger.name()},
        },
        accent, [dark](const QString& key, const ColourToken& token) { return token.for_look(key, dark); });
}

QString contrast_style_sheet(const SystemColours& system) {
    std::vector<std::pair<QString, QString>> values;
    for (const auto& [name, role] : sheet_roles) {
        values.emplace_back(QString::fromLatin1(name), (system.*role).name());
    }
    return filled_sheet(values, system.highlight,
                        [&system](const QString&, const ColourToken& token) { return system.*token.contrast; });
}

QColor contrast_colour(const char* name, const SystemColours& system) {
    const QString key = QString::fromUtf8(name);
    if (const auto it = modern_colours.find(key); it != modern_colours.end()) return system.*it->second.contrast;
    if (const auto it = colours.find(key); it != colours.end()) return system.*it->second.contrast;
    for (const auto& [token, role] : sheet_roles) {
        if (key == token) return system.*role;
    }
    throw std::out_of_range("Unknown theme colour");
}

std::vector<QString> contrast_names() {
    std::vector<QString> names;
    for (const auto& [name, token] : modern_colours) {
        names.push_back(name);
    }
    for (const auto& [name, token] : colours) {
        names.push_back(name);
    }
    for (const auto& [name, role] : sheet_roles) {
        names.push_back(QString::fromLatin1(name));
    }
    return names;
}

}  // namespace vml::app::theme
