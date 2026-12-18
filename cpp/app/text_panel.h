// Popup panel displaying selectable plain text with a title and a Copy button
// (used for Video Compare's Advanced info so users can select and copy it).
#pragma once

#include <QString>

#include "popup_panel.h"

class QLabel;
class QPushButton;
class QTimer;

namespace vml::app {

class TextPanel : public PopupPanel {
    Q_OBJECT

public:
    explicit TextPanel(const QString& title, QWidget* parent = nullptr);

    // Replaces the plain text immediately (clearing any active text selection).
    void set_text(const QString& text);
    QString text() const;

    QPushButton* copy_button() const { return copy_; }

private:
    QLabel* text_ = nullptr;
    QPushButton* copy_ = nullptr;
    QTimer* copied_ = nullptr;  // reverts the Copy button label after a brief confirmation
};

}  // namespace vml::app
