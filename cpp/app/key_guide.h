// Large keycap cheat-sheet shown beneath the status message on Video Compare's
// empty/overlay screen (FrameView, frame_compare_panel.h).
#pragma once

#include <QFrame>
#include <QSize>
#include <QString>

#include <vector>

class QGridLayout;
class QLabel;

namespace vml::app {

// One shortcut entry (one or more keycaps and their action description).
struct KeyRow {
    std::vector<QString> keys;
    QString action;
};

// Returns primary Video Compare shortcuts currently bound (omitting unbound actions).
std::vector<KeyRow> video_compare_keys();

class KeyGuide : public QFrame {
    Q_OBJECT

public:
    explicit KeyGuide(QWidget* parent = nullptr);
    // Picks the largest preset font scale that fits within `room`.
    void fit(QSize room);
    // Uses theme palette colors when true (empty tab), or light-on-dark when false (over video surround).
    void set_themed(bool themed);

protected:
    void changeEvent(QEvent* event) override;

private:
    // Rebuilds keycap rows from the current key bindings.
    void build_rows();
    void add_row(int row, const std::vector<QString>& keys, const QString& action);
    void set_scale(double scale);
    void show_look();

    QGridLayout* grid_ = nullptr;
    std::vector<QLabel*> keys_;
    std::vector<QLabel*> actions_;
    QSize room_;
    double scale_ = 0;  // Current font scale factor relative to parent font.
    bool themed_ = false;
    bool restyling_ = false;  // Re-entrancy guard during show_look() palette updates.
};

}  // namespace vml::app
