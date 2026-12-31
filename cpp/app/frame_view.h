// Still-frame viewer widget supporting shared Zoom, mouse pan, and empty/status overlays.
#pragma once

#include <QImage>
#include <QPixmap>
#include <QString>

#include "frame_drag.h"

class QLabel;
class QPaintEvent;
class QResizeEvent;
class QWidget;

namespace vml::app {

class KeyGuide;
class Zoom;

class FrameView : public PannableFrame {
    Q_OBJECT

public:
    explicit FrameView(Zoom& zoom, QWidget* parent = nullptr);

    void set_message(const QString& message, bool with_keys = true);
    void show_empty(const QString& message);
    void set_image(const QImage& image);
    void zoom_changed();
    const QImage& image() const { return image_; }

protected:
    void paintEvent(QPaintEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private:
    void fit_screen_text();
    void show_look();

    Zoom& zoom_;
    QWidget* screen_text_ = nullptr;
    QLabel* label_ = nullptr;
    KeyGuide* key_guide_ = nullptr;
    bool empty_ = false;
    QImage image_;
    QPixmap scaled_;  // Cached smoothly-scaled pixmap at last paint size for fast panning
};

}  // namespace vml::app
