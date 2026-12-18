// Background notification dispatcher (notifications.h) for run-end alerts and
// Settings > Notifications test sends. Failures never interrupt runs; secrets
// are never logged.
#pragma once

#include <QObject>
#include <QString>
#include <QStringList>

#include <atomic>
#include <list>
#include <optional>
#include <vector>

#include "vml/joining_thread.h"
#include "vml/notifications.h"

namespace vml::app {

// Synthetic 2-video run for Settings > Notifications template preview and Send test.
NotifiedRun sample_notified_run(const QString& outcome);

// Built-in notification message presets (Status only, Standard, Detailed).
struct NotificationPreset {
    QString name;
    std::string title;
    std::string message;
    std::string video_line;
};
std::vector<NotificationPreset> notification_presets();

// Localized error lines describing configuration problems in `plan`.
QStringList notification_problems(const NotificationPlan& plan);

class Notifier : public QObject {
    Q_OBJECT

public:
    explicit Notifier(QObject* parent = nullptr);
    // Cancel in-flight requests/retries and join all worker threads.
    ~Notifier() override;
    Notifier(const Notifier&) = delete;
    Notifier& operator=(const Notifier&) = delete;

    // Dispatch each request on its own thread; emits sent() when finished.
    void send(const std::vector<NotificationRequest>& requests);

    // Count of in-flight requests (checked by MainWindow::hold_close()).
    int pending() const { return pending_; }

signals:
    // Emitted per completed request: `error` is empty on success, otherwise
    // localized failure text; `logged` is the English equivalent for the log.
    void sent(const QString& service, const QString& error, const QString& logged);

private:
    void finish(const NotificationRequest& item, const NotificationAnswer& answer);

    struct Sending {
        std::atomic<bool> done = false;
        std::optional<JoiningThread> thread;
    };
    std::atomic<bool> stopping_ = false;
    std::list<Sending> sending_;  // Stable element addresses for worker threads.
    int pending_ = 0;
};

}  // namespace vml::app
