// A run's end told to the notification services (Settings > Notifications,
// notifications.h): the run as its message tells it, and the sending, with
// what failed said on the status line's indicator and in the log.
#pragma once

#include <QObject>
#include <QString>

#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "row_state.h"
#include "vml/notifications.h"

namespace vml::app {

class ExportIndicator;
class Notifier;
struct RowData;
class WindowRun;

// The run as its message tells it: how it ended (`outcome`, its text), how
// long it took, and each test video asked for that is still listed
// (`listed`: rows removed during the run left out), by the row's state
// (`state_of`: MainWindow::row_state), with its scores where it has them;
// `not_started`, those a cancelled run never reached. `reference`: the
// reference's file name.
NotifiedRun notified_run(const WindowRun& book, const std::function<bool(const RowData*)>& listed,
                         const std::function<RowState(const RowData&)>& state_of,
                         const std::set<const RowData*>& not_started, RunOutcome outcome, double seconds,
                         const std::string& reference, const std::vector<std::string>& metric_order);

class RunNotifications : public QObject {
public:
    // What the notifications need of their window.
    struct Window {
        QWidget& window;              // the Notifier's parent
        ExportIndicator& indicator;   // a service's earlier failure taken away once it sends
        // A failure said on the indicator (MainWindow::notify_failed): the
        // line, and whose note it is (note_from).
        std::function<void(const QString& line, const QString& from)> notify_failed;
    };

    explicit RunNotifications(Window window);

    // Says the plan's problems (a service on without its keys), then sends
    // its requests, if any.
    void send(const NotificationPlan& plan);
    // The notifications still being sent (a close waits for them).
    int pending() const;

private:
    Window window_;
    Notifier* notifier_ = nullptr;  // made at the first run-end notification
};

}  // namespace vml::app
