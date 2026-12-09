// The app's own icons drawn in code rather than loaded from a file (the
// Export and save buttons' glyphs in quick_save.cpp, the style sheet's
// chevrons in chevron_icons.cpp): their engines derive from DrawnIconEngine
// and give only paint().
#pragma once

#include <QIcon>
#include <QIconEngine>
#include <QPainter>
#include <QPixmap>
#include <QPoint>
#include <QRect>
#include <QSize>

namespace vml::app {

// An icon engine whose pictures (QIcon::pixmap) are its paint() at the
// screen's own pixels, sharp at any display scaling, on a clear background:
// Qt's own pixmap() would leave the background unset.
class DrawnIconEngine : public QIconEngine {
public:
    QPixmap pixmap(const QSize& size, QIcon::Mode mode, QIcon::State state) override {
        return scaledPixmap(size, mode, state, 1.0);
    }

    QPixmap scaledPixmap(const QSize& size, QIcon::Mode mode, QIcon::State state, qreal scale) override {
        QPixmap drawn(size * scale);
        drawn.setDevicePixelRatio(scale);
        drawn.fill(Qt::transparent);
        QPainter painter(&drawn);
        paint(&painter, QRect(QPoint(0, 0), size), mode, state);
        return drawn;
    }
};

}  // namespace vml::app
