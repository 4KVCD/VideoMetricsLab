#include "theme_parts.h"

#if defined(__linux__) && QT_VERSION >= QT_VERSION_CHECK(6, 10, 0)
#include <QAccessibilityHints>
#include <QGuiApplication>
#include <QStyleHints>
#endif

namespace vml::app::theme {

double system_text_scale() { return 1.0; }

#ifdef __linux__
// Qt reports a contrast preference, not desktop contrast colours. Match
// the requested scheme without sampling our own styled palette.
SystemColours linux_contrast_colours(bool dark) {
    const QColor background = dark ? Qt::black : Qt::white;
    const QColor text = dark ? Qt::white : Qt::black;
    const QColor muted = dark ? QColor("#bdbdbd") : QColor("#505050");
    const QColor selection = dark ? QColor("#ffeb3b") : QColor("#000080");
    const QColor link = dark ? QColor("#66ffff") : QColor("#0000aa");
    return {background, text, muted, selection, background, link, background, text};
}
#endif

std::optional<SystemColours> system_contrast() {
#if defined(__linux__) && QT_VERSION >= QT_VERSION_CHECK(6, 10, 0)
    if (QGuiApplication::instance()) {
        const auto* hints = QGuiApplication::styleHints()->accessibility();
        if (hints && hints->contrastPreference() == Qt::ContrastPreference::HighContrast) {
            return linux_contrast_colours(scheme_is_dark());
        }
    }
#endif
    return std::nullopt;
}

}  // namespace vml::app::theme
