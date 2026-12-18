// Builds run-end notification payloads and dispatches them via Notifier
// (Settings > Notifications), reporting configuration or delivery failures
// on the status indicator and in the log.
#pragma once

#include <QObject>
#include <QString>

#include <functional>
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

// Assembles a NotifiedRun summary from the finished `book`, including each checked row
// still present in `listed`, its RowState, scores, and `not_started` status after cancellation.
NotifiedRun notified_run(const WindowRun& book, const std::function<bool(const RowData*)>& listed,
                         const std::function<RowState(const RowData&)>& state_of,
                         const std::set<const RowData*>& not_started, RunOutcome outcome, double seconds,
                         const std::string& reference, const std::vector<std::string>& metric_order);

class RunNotifications : public QObject {
public:
    // MainWindow hooks needed to send notifications and surface delivery errors.
    struct Window {
        QWidget& window;              // Parent widget for the lazy-created Notifier
        ExportIndicator& indicator;   // Dismisses prior service failure notes once a send succeeds
        // Reports a notification failure on the indicator (MainWindow::notify_failed).
        std::function<void(const QString& line, const QString& from)> notify_failed;
    };

    explicit RunNotifications(Window window);

    // Reports any configuration problems in `plan`, then dispatches its HTTP requests.
    void send(const NotificationPlan& plan);
    // Returns the number of in-flight notification requests (waited on during window close).
    int pending() const;

private:
    Window window_;
    Notifier* notifier_ = nullptr;  // Created lazily on the first notification send
};

}  // namespace vml::app
