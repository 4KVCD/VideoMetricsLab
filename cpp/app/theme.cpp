#include "theme.h"

#include <QApplication>
#include <QEvent>
#include <QFrame>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QHash>
#include <QPalette>
#include <QMargins>
#include <QPointer>
#include <QString>
#include <QStyle>
#include <QStyleHints>
#include <QTimer>
#include <QtPlugin>
#include <QVBoxLayout>
#include <QWidget>

#include <optional>
#include <vector>

#include "combo_behaviour.h"
#include "modern_style.h"
#include "theme_parts.h"

// Import static icon plugin for VML Modern's combo-box and spin-box chevrons.
Q_IMPORT_PLUGIN(VmlChevronIconPlugin)

namespace vml::app::theme {

namespace {

// Tracks the last applied palette and stylesheet so refresh() only reapplies
// what actually changed.
struct Appearance {
    bool applied = false;
    double text_scale = 1.0;  // text_scale() when container margins were last applied
    QString sheet;
    std::optional<bool> dark;
    std::optional<QString> looks;  // looks_key() when the palette was last set
    std::optional<std::optional<SystemColours>> contrast_applied;  // contrast state when palette was set
};

Appearance& appearance() {
    static Appearance applied;
    return applied;
}

// Builds and applies the application QPalette for `dark` (or contrast theme),
// skipping QApplication::setPalette() if unchanged.
void apply_palette(bool dark) {
    QPalette palette;  // unset roles inherit from the style
    if (const std::optional<SystemColours>& system = colour_source().contrast) {
        // Contrast theme overrides every role, including accent/highlight.
        palette.setColor(QPalette::Window, system->window);
        palette.setColor(QPalette::WindowText, system->window_text);
        palette.setColor(QPalette::Base, system->window);
        palette.setColor(QPalette::AlternateBase, system->window);
        palette.setColor(QPalette::Button, system->button);
        palette.setColor(QPalette::ButtonText, system->button_text);
        palette.setColor(QPalette::Text, system->window_text);
        palette.setColor(QPalette::BrightText, system->window_text);
        palette.setColor(QPalette::PlaceholderText, system->gray_text);
        palette.setColor(QPalette::ToolTipBase, system->window);
        palette.setColor(QPalette::ToolTipText, system->window_text);
        for (const QPalette::ColorRole role : {QPalette::Light, QPalette::Midlight, QPalette::Mid, QPalette::Dark,
                                               QPalette::Shadow}) {
            palette.setColor(role, system->window_text);
        }
        palette.setColor(QPalette::Link, system->link);
        palette.setColor(QPalette::LinkVisited, system->link);
        palette.setColor(QPalette::Accent, system->highlight);
        palette.setColor(QPalette::Highlight, system->highlight);
        palette.setColor(QPalette::HighlightedText, system->highlight_text);
        for (const QPalette::ColorRole role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText}) {
            palette.setColor(QPalette::Disabled, role, system->gray_text);
        }
        if (palette != QApplication::palette() || palette.resolveMask() != QApplication::palette().resolveMask()) {
            QApplication::setPalette(palette);
        }
        return;
    }
    {
        const auto colour = [dark](const char* name) { return modern_colour(name, dark); };
        palette.setColor(QPalette::Window, colour("window"));
        palette.setColor(QPalette::WindowText, colour("text"));
        palette.setColor(QPalette::Base, colour("card"));
        palette.setColor(QPalette::AlternateBase, colour("card_alt"));
        palette.setColor(QPalette::Button, colour("raised"));
        palette.setColor(QPalette::ButtonText, colour("text"));
        palette.setColor(QPalette::Text, colour("text"));
        palette.setColor(QPalette::BrightText, colour("danger"));
        palette.setColor(QPalette::PlaceholderText, colour("disabled"));
        palette.setColor(QPalette::ToolTipBase, colour("raised"));
        palette.setColor(QPalette::ToolTipText, colour("text"));
        palette.setColor(QPalette::Light, colour("hover"));
        palette.setColor(QPalette::Midlight, colour("raised"));
        palette.setColor(QPalette::Mid, colour("border_strong"));
        palette.setColor(QPalette::Dark, colour("border"));
        palette.setColor(QPalette::Shadow, dark ? QColor(0, 0, 0) : QColor(160, 160, 168));
        palette.setColor(QPalette::Link, dark ? QColor("#8ab4f8") : QColor("#2a5db0"));
        for (const QPalette::ColorRole role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText}) {
            palette.setColor(QPalette::Disabled, role, colour("disabled"));
        }
    }
    // Only set Accent/Highlight explicitly when a user or look accent is active.
    // Leaving them unset lets Qt supply the OS accent for the current scheme
    // without triggering an endless palette-change loop on scheme switch (#312).
    if (const std::optional<QColor> accent = accent_chosen(dark)) {
        palette.setColor(QPalette::Accent, *accent);
        palette.setColor(QPalette::Highlight, *accent);
        palette.setColor(QPalette::HighlightedText, text_on(*accent));
    }
    if (palette != QApplication::palette() || palette.resolveMask() != QApplication::palette().resolveMask()) {
        QApplication::setPalette(palette);
    }
    system_accent();  // cache Qt's OS accent while none is overridden
}

// Active SheetHeld nesting depth.
int& sheet_holds() {
    static int holds = 0;
    return holds;
}

void show_for_appearance();  // defined below alongside widget registries

// Applies the text-scaled VML Modern stylesheet if it changed (or defers it
// while SheetHeld is active).
void apply_sheet(bool dark) {
    Appearance& applied = appearance();
    const QString sheet = scaled_sheet(modern_style_sheet(dark, accent_in_use(dark)), text_scale());
    if (applied.text_scale != text_scale()) {
        show_for_appearance();
    }
    if (sheet_holds() > 0) {
        applied.sheet = sheet;  // applied when the last SheetHeld exits
        return;
    }
    if (sheet != applied.sheet || qApp->styleSheet() != sheet) {
        applied.sheet = sheet;
        qApp->setStyleSheet(sheet);
        apply_text_size();  // setting a stylesheet can reset Windows per-class fonts
    }
}

}  // namespace

// Determines dark mode from Qt's colorScheme(), falling back to the style's
// standardPalette() when unknown (avoiding our own modified QApplication palette).
bool scheme_is_dark() {
    if (const auto requested = colour_source().requested_dark) return *requested;
    const Qt::ColorScheme scheme = QGuiApplication::styleHints()->colorScheme();
    if (scheme != Qt::ColorScheme::Unknown) {
        return scheme == Qt::ColorScheme::Dark;
    }
    return QApplication::style()->standardPalette().window().color().lightness() < 128;
}

namespace {

// Watches for OS theme changes (to re-read Windows Text size) and application
// font changes (to rescale VML Modern sizes), coalescing bursts via singleShot(0).
class FontWatch : public QObject {
public:
    using QObject::QObject;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        // Check event type first since this filter sees every app event.
        if (event->type() == QEvent::ApplicationFontChange && watched == qApp && !due_) {
            due_ = true;
            QTimer::singleShot(0, this, [this] {
                due_ = false;
                refresh();
            });
        } else if (event->type() == QEvent::ThemeChange && !size_due_) {
            size_due_ = true;
            QTimer::singleShot(0, this, [this] {
                size_due_ = false;
                apply_text_size();
            });
        }
        return QObject::eventFilter(watched, event);
    }

private:
    bool due_ = false;
    bool size_due_ = false;
};
// Registry of widgets styled via style() and their template strings.
QHash<QWidget*, QString>& styled() {
    static QHash<QWidget*, QString> widgets;
    return widgets;
}

// Expands `{name}` color placeholders in `template_text` using color(); doubled
// braces (`{{`, `}}`) produce literal braces.
QString filled(const QString& template_text) {
    QString result;
    qsizetype at = 0;
    while (at < template_text.size()) {
        const QChar c = template_text[at];
        if ((c == '{' || c == '}') && at + 1 < template_text.size() && template_text[at + 1] == c) {
            result += c;
            at += 2;
            continue;
        }
        if (c == '{') {
            const qsizetype close = template_text.indexOf('}', at + 1);
            const QString name = close < 0 ? QString() : template_text.mid(at + 1, close - at - 1);
            if (colours.contains(name)) {
                result += color(name.toUtf8().constData()).name();
                at = close + 1;
                continue;
            }
        }
        result += c;
        ++at;
    }
    return result;
}

}  // namespace

void style(QWidget* widget, const QString& template_text) {
    QHash<QWidget*, QString>& widgets = styled();
    if (!widgets.contains(widget)) {
        QObject::connect(widget, &QObject::destroyed, [widget] { styled().remove(widget); });
    }
    widgets.insert(widget, template_text);
    widget->setStyleSheet(filled(template_text));
}

void refresh() {
    // Update palette and stylesheet if dark mode, look, or contrast state changed.
    if (appearance().applied && QApplication::instance() != nullptr) {
        const bool dark = scheme_is_dark();
        Appearance& applied = appearance();
        colour_source().contrast = system_contrast();
        if (applied.dark != dark || applied.looks != looks_key() ||
            applied.contrast_applied != colour_source().contrast) {
            applied.dark = dark;
            applied.looks = looks_key();
            const bool contrast_changed = applied.contrast_applied.has_value() &&
                                          applied.contrast_applied->has_value() != in_contrast_theme();
            applied.contrast_applied = colour_source().contrast;
            apply_palette(dark);
            if (contrast_changed) {
                show_for_appearance();  // toggle contrast_only widgets
            }
        }
        apply_sheet(dark);
    }
    const QWidgetList widgets = QApplication::allWidgets();
    // Reset stale per-widget palettes left over from a previous theme (widgets
    // with styled children can miss Qt's palette propagation) unless opted out
    // via `keeps_its_palette`.
    const QColor window = QApplication::palette().window().color();
    const bool sheet_applied = appearance().applied;
    for (QWidget* widget : widgets) {
        if (widget->property("keeps_its_palette").toBool()) {
            continue;
        }
        if (widget->testAttribute(Qt::WA_SetPalette) || widget->palette().window().color() != window) {
            widget->setPalette(QPalette());
            // Re-polish so stylesheet palette overrides (e.g. table selection
            // tint and checkbox styling) are restored after clearing the palette.
            if (sheet_applied) {
                widget->style()->polish(widget);
            }
        }
    }
    const QHash<QWidget*, QString>& templates = styled();
    for (auto item = templates.constBegin(); item != templates.constEnd(); ++item) {
        item.key()->setStyleSheet(filled(item.value()));
    }
    for (QWidget* widget : widgets) {
        if (!templates.contains(widget) && !widget->styleSheet().isEmpty()) {
            widget->setStyleSheet(widget->styleSheet());
        }
    }
}

void apply_appearance(std::optional<QColor> accent) {
    if (QApplication::instance() == nullptr) {
        return;
    }
    Appearance& applied = appearance();
    if (!applied.applied) {
        qApp->installEventFilter(new FontWatch(qApp));
        install_combo_behaviour();
        system_accent();  // snapshot OS accent before any custom accent is set
        applied.applied = true;
    }
    colour_source().accent = accent;
    // Install the proxy style once (before applying our palette over its default
    // palette). Keep a QPointer because QApplication::style() returns Qt's
    // stylesheet wrapper once a stylesheet is set.
    static QPointer<QStyle> modern;
    if (!modern) {
        modern = make_modern_style();
        QApplication::setStyle(modern);
        // Disable combo-box rollout animation: on Windows it snapshots the popup
        // into an opaque rectangular window, leaving black corners on rounded popups.
        QApplication::setEffectEnabled(Qt::UI_AnimateCombo, false);
    }
    const bool dark = scheme_is_dark();
    applied.dark = dark;
    applied.looks = looks_key();
    colour_source().contrast = system_contrast();
    applied.contrast_applied = colour_source().contrast;
    apply_palette(dark);
    apply_sheet(dark);
    show_for_appearance();
}

bool appearance_applied() { return appearance().applied; }

SheetHeld::SheetHeld() {
    // Temporarily clear any existing stylesheet while building widgets.
    if (++sheet_holds() == 1 && QApplication::instance() != nullptr && !qApp->styleSheet().isEmpty()) {
        qApp->setStyleSheet(QString());
        apply_text_size();
    }
}

SheetHeld::~SheetHeld() {
    if (--sheet_holds() == 0 && appearance().applied && QApplication::instance() != nullptr &&
        qApp->styleSheet() != appearance().sheet) {
        qApp->setStyleSheet(appearance().sheet);
        apply_text_size();  // restore scaled class fonts after setting stylesheet
    }
}

void set_role(QWidget* widget, const char* role) {
    widget->setProperty("vmlRole", QString::fromUtf8(role));
    // Re-polish so stylesheet selectors matching `vmlRole` take effect immediately.
    widget->style()->unpolish(widget);
    widget->style()->polish(widget);
}

namespace {

// Registries for contrast-only widgets and text-scale-aware container margins.
std::vector<QPointer<QWidget>>& contrast_widgets() {
    static std::vector<QPointer<QWidget>> widgets;
    return widgets;
}
struct Margins {
    QPointer<QWidget> widget;
    QMargins margins;  // unscaled (100% text size)
};
std::vector<Margins>& containers() {
    static std::vector<Margins> widgets;
    return widgets;
}

// Updates visibility of contrast-only widgets and rescales container margins.
void show_for_appearance() {
    appearance().text_scale = text_scale();
    auto& contrast = contrast_widgets();
    std::erase_if(contrast, [](const QPointer<QWidget>& widget) { return widget.isNull(); });
    for (const QPointer<QWidget>& widget : contrast) {
        widget->setVisible(in_contrast_theme());
    }
    auto& padded = containers();
    std::erase_if(padded, [](const Margins& item) { return item.widget.isNull(); });
    for (const Margins& item : padded) {
        item.widget->layout()->setContentsMargins(scaled(item.margins));
    }
}

}  // namespace

void contrast_only(QWidget* widget) {
    contrast_widgets().emplace_back(widget);
    if (!in_contrast_theme()) {
        widget->hide();
    }
}

void modern_margins(QWidget* widget, const QMargins& margins) {
    containers().push_back({widget, margins});
    widget->layout()->setContentsMargins(scaled(margins));
}

QWidget* container(const char* role, bool horizontal, QBoxLayout** layout) {
    auto* widget = new QWidget;
    set_role(widget, role);
    auto* box = horizontal ? static_cast<QBoxLayout*>(new QHBoxLayout(widget))
                           : static_cast<QBoxLayout*>(new QVBoxLayout(widget));
    // Default unscaled inner margins per container role.
    const QString name = QString::fromUtf8(role);
    const QMargins margins = name == "card" || name == "padding" ? QMargins(14, 12, 14, 12)
                             : name == "footer"                  ? QMargins(14, 8, 14, 8)
                             : name == "toolbar"                 ? QMargins(10, 6, 10, 6)
                                                                 : QMargins();
    modern_margins(widget, margins);
    if (layout != nullptr) {
        *layout = box;
    }
    return widget;
}

QFrame* separator() {
    // Empty frame styled as a 1px vertical line via the "separator" role.
    auto* line = new QFrame;
    line->setFrameShape(QFrame::NoFrame);
    set_role(line, "separator");
    return line;
}

}  // namespace vml::app::theme
