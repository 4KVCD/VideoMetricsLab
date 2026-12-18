// Accent-tinted inline status strip with a spinning ring shown next to a button
// when an action is queued to start automatically (e.g. Calculate clicked while
// videos are still probing; #239). Animates only while visible and announces
// text updates to assistive tech.
#pragma once

#include <QString>
#include <QWidget>

class QLabel;
class QTimer;

namespace vml::app {

class WaitingNote : public QWidget {
    Q_OBJECT

public:
    explicit WaitingNote(QWidget* parent = nullptr);

    // Shows the strip with `text` (or updates it in place if already visible).
    void show_text(const QString& text);
    QString text() const;

protected:
    void changeEvent(QEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void paintEvent(QPaintEvent* event) override;
    void showEvent(QShowEvent* event) override;

private:
    void apply_colours();

    QLabel* label_ = nullptr;
    QTimer* turn_ = nullptr;
    int angle_ = 0;  // spinner arc angle in degrees
};

}  // namespace vml::app
