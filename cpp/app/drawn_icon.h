// Base QIconEngine for procedurally painted icons (e.g. quick_save.cpp, chevron_icons.cpp).
// Subclasses only need to implement paint().
#pragma once

#include <QIcon>
#include <QIconEngine>
#include <QPainter>
#include <QPixmap>
#include <QPoint>
#include <QRect>
#include <QSize>

namespace vml::app {

// Implements pixmap() and scaledPixmap() on a transparent high-DPI backing pixmap via paint().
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
