// Scales Qt application fonts and VML Modern stylesheet sizes to match the OS text scale.
#include "theme.h"

#include <QApplication>
#include <QFont>
#include <QGuiApplication>
#include <QMargins>
#include <QRegularExpression>
#include <QString>

#include <cmath>
#include <cstddef>
#include <iterator>
#include <vector>

namespace vml::app::theme {

namespace {

// Captures the original OS application font before apply_text_size() scales it.
const QFont& system_font() {
    static const QFont font = QApplication::font();
    return font;
}

}  // namespace

void apply_text_size() {
    if (QApplication::instance() == nullptr) {
        return;
    }
#ifdef __linux__
    // Qt applies desktop font changes itself. Keep the baseline for layout
    // scaling, but never restore it over a newer application or class font.
    (void)system_font();
#else
    // Capture Qt's initial per-class system fonts before scaling. Several widget
    // classes (item views, headers, menus, tooltips) have their own system font
    // entries that do not inherit QApplication::setFont() without explicit updates.
    static const char* const classes[] = {"QAbstractItemView", "QListView", "QHeaderView", "QMenu", "QMenuBar",
                                          "QTipLabel", "QToolButton", "QComboMenuItem", "QMessageBoxLabel",
                                          "QStatusBar", "QDockWidgetTitle", "QMdiSubWindowTitleBar", "QMenuItem",
                                          "QComboLineEdit"};
    static const std::vector<QFont> system_class_fonts = [] {
        std::vector<QFont> fonts;
        for (const char* name : classes) {
            fonts.push_back(QApplication::font(name));
        }
        return fonts;
    }();
    const double scale = system_text_scale();
    const auto at_scale = [scale](QFont font) {
        if (font.pointSizeF() > 0) {
            font.setPointSizeF(font.pointSizeF() * scale);
        } else if (font.pixelSize() > 0) {  // some Windows widget class fonts use pixel sizes
            font.setPixelSize(static_cast<int>(std::lround(font.pixelSize() * scale)));
        }
        return font;
    };
    // Only apply fonts that differ; style changes can reload system class fonts.
    if (const QFont font = at_scale(system_font()); font != QApplication::font()) {
        QApplication::setFont(font);  // triggers FontWatch to rescale VML Modern sizes
    }
    for (std::size_t i = 0; i < std::size(classes); ++i) {
        if (const QFont font = at_scale(system_class_fonts[i]); font != QApplication::font(classes[i])) {
            QApplication::setFont(font, classes[i]);
        }
    }
#endif
}

double text_scale() {
    if (QGuiApplication::instance() == nullptr) {
        return 1.0;
    }
    // Ratio relative to the unscaled OS font so 100% matches the system default.
    const double system_points = system_font().pointSizeF();
    const double points = QGuiApplication::font().pointSizeF();
    return system_points > 0 && points > system_points ? points / system_points : 1.0;
}

int scaled(int pixels) { return static_cast<int>(std::lround(pixels * text_scale())); }

QMargins scaled(const QMargins& margins) {
    return {scaled(margins.left()), scaled(margins.top()), scaled(margins.right()), scaled(margins.bottom())};
}

QString scaled_sheet(const QString& sheet, double scale) {
    if (scale == 1.0) {
        return sheet;
    }
    static const QRegularExpression size(QStringLiteral(R"re((?<![\w.#-])(\d+)px)re"));
    QString result;
    qsizetype at = 0;
    for (const QRegularExpressionMatch& match : size.globalMatch(sheet)) {
        result += sheet.mid(at, match.capturedStart() - at);
        const int pixels = match.captured(1).toInt();
        result += QString::number(pixels < 3 ? pixels : static_cast<int>(std::lround(pixels * scale))) +
                  QStringLiteral("px");
        at = match.capturedEnd();
    }
    return result + sheet.mid(at);
}

}  // namespace vml::app::theme
