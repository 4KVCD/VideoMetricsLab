// A line beside a button saying that what it was asked to do will start by
// itself (issue #239's "Can't start yet", pattern 3): Calculate metrics
// clicked while its videos are still being read. A turning ring in the
// accent and the line, on a strip tinted with the accent. It turns only
// while shown; a screen reader is told each new line.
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

    // Shows it with `text`, or keeps it shown with a new one.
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
    int angle_ = 0;  // the ring's arc, in degrees
};

}  // namespace vml::app
