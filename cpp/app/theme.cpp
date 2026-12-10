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

// VML Modern's drop-down and spin box arrows (chevron_icons.cpp).
Q_IMPORT_PLUGIN(VmlChevronIconPlugin)

namespace vml::app::theme {

namespace {

// What apply_appearance applied: the sheet and palette last set, so that
// refresh sets them again only when they change.
struct Appearance {
    bool applied = false;
    double text_scale = 1.0;  // text_scale() when the containers' room was last set
    QString sheet;
    std::optional<bool> dark;
    std::optional<QString> looks;  // looks_key()'s, when the palette was set
    std::optional<std::optional<SystemColours>> contrast_applied;  // when the palette was set
};

Appearance& appearance() {
    static Appearance applied;
    return applied;
}

// The application's palette: Modern's colours for `dark` (a contrast
// theme's while one is on), and the accent where one is chosen. Set only
// when it changes.
void apply_palette(bool dark) {
    QPalette palette;  // nothing set: what is not set below is the style's
    if (const std::optional<SystemColours>& system = colour_source().contrast) {
        // The contrast theme's colours, every one: Settings' accent too is
        // the system's highlight.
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
    // The accent chosen or the look's. Else none is set: Qt gives the
    // system's, for the colour scheme in use (Windows' shade differs between
    // light and dark), in place of a look's left in the copy (Mocha's amber
    // after a switch to Dark). One set here would be fought by Qt's at each
    // change of scheme, and the window restyled without end (issue #312).
    if (const std::optional<QColor> accent = accent_chosen(dark)) {
        palette.setColor(QPalette::Accent, *accent);
        palette.setColor(QPalette::Highlight, *accent);
        palette.setColor(QPalette::HighlightedText, text_on(*accent));
    }
    if (palette != QApplication::palette() || palette.resolveMask() != QApplication::palette().resolveMask()) {
        QApplication::setPalette(palette);
    }
    system_accent();  // Qt's for this scheme, while the app sets none
}

// How many SheetHeld are alive.
int& sheet_holds() {
    static int holds = 0;
    return holds;
}

void show_for_appearance();  // below, with the widgets it lays out

// Modern's sheet for `dark`, set on the application if it changed; at the
// text's size (text_scale), made again when it changes, with the
// containers' room.
void apply_sheet(bool dark) {
    Appearance& applied = appearance();
    const QString sheet = scaled_sheet(modern_style_sheet(dark, accent_in_use(dark)), text_scale());
    if (applied.text_scale != text_scale()) {
        show_for_appearance();
    }
    if (sheet_holds() > 0) {
        applied.sheet = sheet;  // set when the last SheetHeld goes
        return;
    }
    if (sheet != applied.sheet || qApp->styleSheet() != sheet) {
        applied.sheet = sheet;
        qApp->setStyleSheet(sheet);
        apply_text_size();  // a style sheet set reads Windows' fonts for some kinds of widget again
    }
}

// Whether the system asks for dark colours; else, with none asked, whether
// the style's own window is dark (Modern's palette is set from this, so it
// cannot be asked).
bool scheme_is_dark() {
    const Qt::ColorScheme scheme = QGuiApplication::styleHints()->colorScheme();
    if (scheme != Qt::ColorScheme::Unknown) {
        return scheme == Qt::ColorScheme::Dark;
    }
    return QApplication::style()->standardPalette().window().color().lightness() < 128;
}

// Windows' settings changed (a ThemeChange, sent to every window): the
// application font at Windows' Text size again (apply_text_size). A new
// application font: Modern's sizes made again for it (text_scale). Each
// once for a burst of them.
class FontWatch : public QObject {
public:
    using QObject::QObject;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override {
        // Every event in the app passes here: the type, the cheapest test, first.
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
// The widgets style() styled, and their templates. A widget leaves when it
// is destroyed.
QHash<QWidget*, QString>& styled() {
    static QHash<QWidget*, QString> widgets;
    return widgets;
}

// `template_text` with each {name} the window's colour of that name (color:
// the look's, or the contrast theme's), as str.format(**colours) fills it: a
// doubled brace is a brace.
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
    // Modern's palette and sheet for the colours now asked for (light or
    // dark), and the accent; set only where they change.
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
                show_for_appearance();  // contrast_only's
            }
        }
        apply_sheet(dark);
    }
    const QWidgetList widgets = QApplication::allWidgets();
    // A palette left from before the switch follows the application's again:
    // a widget whose child has a style sheet can miss Qt's update. The sheets
    // below set what they need anew; the app sets no palette of its own but
    // for a widget that says it keeps one.
    const QColor window = QApplication::palette().window().color();
    const bool sheet_applied = appearance().applied;  // Modern's sheet set (apply_appearance)
    for (QWidget* widget : widgets) {
        if (widget->property("keeps_its_palette").toBool()) {
            continue;
        }
        if (widget->testAttribute(Qt::WA_SetPalette) || widget->palette().window().color() != window) {
            widget->setPalette(QPalette());
            // The reset also drops what Modern's sheet set in the palette, a
            // table's selection tint: polished again, the widget takes it
            // anew. Without, a selected row was the accent itself after a
            // switch between light and dark, and a ticked box a bare tick.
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
        qApp->installEventFilter(new FontWatch(qApp));  // the application owns it
        install_combo_behaviour();
        system_accent();  // seen before the app may set one of its own
        applied.applied = true;
    }
    colour_source().accent = accent;
    // The style first: setting it sets the style's own palette, which the
    // app's is laid over. Kept for later accents: QApplication::style() is
    // not it but Qt's style around it, where a style sheet is set.
    static QPointer<QStyle> modern;  // null again where another style replaced it
    if (!modern) {
        modern = make_modern_style();
        QApplication::setStyle(modern);  // the application owns it
        // A drop-down's list shown at once, as Fusion's was: Qt rolls a list
        // that opens below its field (Windows' "animate combo boxes") as a
        // picture of it in a plain window, its rounded corners black.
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
    // A sheet set already is taken off meanwhile: before a window is built
    // there are few widgets to restyle.
    if (++sheet_holds() == 1 && QApplication::instance() != nullptr && !qApp->styleSheet().isEmpty()) {
        qApp->setStyleSheet(QString());
        apply_text_size();
    }
}

SheetHeld::~SheetHeld() {
    if (--sheet_holds() == 0 && appearance().applied && QApplication::instance() != nullptr &&
        qApp->styleSheet() != appearance().sheet) {
        qApp->setStyleSheet(appearance().sheet);
        apply_text_size();  // as apply_sheet
    }
}

void set_role(QWidget* widget, const char* role) {
    widget->setProperty("vmlRole", QString::fromUtf8(role));
    // A role set after the widget was polished is drawn as it once it is
    // polished again.
    widget->style()->unpolish(widget);
    widget->style()->polish(widget);
}

namespace {

// Widgets shown only in a contrast theme (contrast_only), and the
// widgets whose layout's room follows the text size (modern_margins,
// container).
std::vector<QPointer<QWidget>>& contrast_widgets() {
    static std::vector<QPointer<QWidget>> widgets;
    return widgets;
}
struct Margins {
    QPointer<QWidget> widget;
    QMargins margins;  // at 100 % text size
};
std::vector<Margins>& containers() {
    static std::vector<Margins> widgets;
    return widgets;
}

// Each contrast_only widget shown or hidden, and each container's room set,
// for the contrast theme and text size now in use.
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
    // The room inside it, by role.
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
    // An empty frame; the sheet draws it a line and sets its width.
    auto* line = new QFrame;
    line->setFrameShape(QFrame::NoFrame);
    set_role(line, "separator");
    return line;
}

}  // namespace vml::app::theme
