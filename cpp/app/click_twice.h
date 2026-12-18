// Two-click inline confirmation helper (replaces modal confirmation dialogs for destructive
// actions). First click arms the button in the danger role and exposes a confirmation hint line;
// second click within the timeout confirms. Disarms automatically on timeout, arming another
// button, or explicit disarm().
#pragma once

#include <QObject>
#include <QPointer>
#include <QString>

class QLabel;
class QPushButton;
class QTimer;

namespace vml::app {

class ClickTwice : public QObject {
    Q_OBJECT

public:
    // `hold_ms`: timeout before an armed button automatically disarms.
    explicit ClickTwice(QObject* parent, int hold_ms = 6000);

    // Returns true if `button` was already armed (confirming and disarming); otherwise arms it with `line`.
    bool click(QPushButton* button, const QString& line);
    void disarm();

    QPushButton* armed() const { return armed_; }
    const QString& line() const { return line_; }

    // Binds `label` to display the armed confirmation line with fixed height and ignored horizontal size.
    void show_line_in(QLabel* label);
    // Applies or clears the armed error-bold styling on a shared status label.
    static void style_as_armed(QLabel* label, bool armed);

signals:
    void changed();

private:
    void arm(QPushButton* button, const QString& line);

    QTimer* timer_ = nullptr;
    QPointer<QPushButton> armed_;
    QString armed_role_;  // Original button role restored on disarm
    QString line_;
};

}  // namespace vml::app
