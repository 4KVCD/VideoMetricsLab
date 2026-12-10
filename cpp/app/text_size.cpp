// The window's text at the system's Text size, and VML Modern's sizes with it.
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

// The font Qt gave the app (the system's), kept from the first call, which
// is before apply_text_size sets one: the font it sets is not the system's
// any more. The system's size at 100 % Text size, whatever it is.
const QFont& system_font() {
    static const QFont font = QApplication::font();
    return font;
}

}  // namespace

void apply_text_size() {
    if (QApplication::instance() == nullptr) {
        return;
    }
    // The fonts Qt gave the app (the system's), kept from the first call:
    // the ones set here are not the system's any more. Qt gives some kinds
    // of widget a font of their own from the system (a table's cells and
    // headings, menus, tooltips), which the application font does not
    // reach: each of those too.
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
        } else if (font.pixelSize() > 0) {  // Windows' own fonts for some kinds of widget are in pixels
            font.setPixelSize(static_cast<int>(std::lround(font.pixelSize() * scale)));
        }
        return font;
    };
    // Each set only where it differs: setting the application's style reads
    // the system's class fonts again.
    if (const QFont font = at_scale(system_font()); font != QApplication::font()) {
        QApplication::setFont(font);  // every widget's FontChange; Modern's sizes follow (FontWatch)
    }
    for (std::size_t i = 0; i < std::size(classes); ++i) {
        if (const QFont font = at_scale(system_class_fonts[i]); font != QApplication::font(classes[i])) {
            QApplication::setFont(font, classes[i]);
        }
    }
}

double text_scale() {
    if (QGuiApplication::instance() == nullptr) {
        return 1.0;
    }
    // Against the system's own font (system_font), not a size of its own:
    // 100 % is whatever the system uses.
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
