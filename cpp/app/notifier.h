// Sends notifications (notifications.h's requests) in the background, as the
// command line does (send_notification), and says how each went: the
// window's run-end message and Settings' Send test. A failure stops
// nothing; the keys are never written anywhere.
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

// A run to show a message's templates with, before there is one (Settings'
// preview and Send test): two encodes scored, its outcome `outcome`.
NotifiedRun sample_notified_run(const QString& outcome);

// The messages Settings > Notifications can start from, in the window's
// language: Status only (no file name or score), Standard (the default) and
// Detailed.
struct NotificationPreset {
    QString name;
    std::string title;
    std::string message;
    std::string video_line;
};
std::vector<NotificationPreset> notification_presets();

// What a plan could not send, in the window's language, one line each.
QStringList notification_problems(const NotificationPlan& plan);

class Notifier : public QObject {
    Q_OBJECT

public:
    explicit Notifier(QObject* parent = nullptr);
    // Stops the requests still being sent, a retry's wait included, and
    // waits for their threads (a tenth of a second or so).
    ~Notifier() override;
    Notifier(const Notifier&) = delete;
    Notifier& operator=(const Notifier&) = delete;

    // Sends each request, on a thread of its own; `sent` follows for each.
    void send(const std::vector<NotificationRequest>& requests);

    // The requests sent and not answered yet, a retry waiting for its turn
    // included: the window's close waits a moment for them.
    int pending() const { return pending_; }

signals:
    // How one request went: `error` empty when the service took it, else
    // why not (the service's own answer where it gave one), in the window's
    // language; `logged`, the same in English, for the log.
    void sent(const QString& service, const QString& error, const QString& logged);

private:
    // Ends one of the pending requests, saying how it went, in the window's
    // language.
    void finish(const NotificationRequest& item, const NotificationAnswer& answer);

    // A request's thread; `done` once it has nothing left to do, so that it
    // is joined at once.
    struct Sending {
        std::atomic<bool> done = false;
        std::optional<JoiningThread> thread;
    };
    std::atomic<bool> stopping_ = false;  // the threads' `stop`, set as this goes
    std::list<Sending> sending_;          // a list: each thread keeps its own element
    int pending_ = 0;
};

}  // namespace vml::app
