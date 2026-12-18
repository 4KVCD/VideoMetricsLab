// Run-end notification payload builder and dispatcher (run_notifications.h).
#include "run_notifications.h"

#include <QDateTime>
#include <QLocale>

#include <memory>
#include <utility>

#include "export_indicator.h"
#include "i18n.h"
#include "notifier.h"
#include "row_state.h"
#include "window_run.h"
#include "vml/app_log.h"

namespace vml::app {

namespace {

const app_log::Logger logger("vml.main_window");

}  // namespace

NotifiedRun notified_run(const WindowRun& book, const std::function<bool(const RowData*)>& listed,
                         const std::function<RowState(const RowData&)>& state_of,
                         const std::set<const RowData*>& not_started, RunOutcome outcome, double seconds,
                         const std::string& reference, const std::vector<std::string>& metric_order) {
    NotifiedRun run;
    run.outcome = outcome;
    run.outcome_text = (outcome == RunOutcome::cancelled                ? app::tr("Canceled")
                        : outcome == RunOutcome::finished_with_failures ? app::tr("Finished with failures")
                                                                        : app::tr("Finished"))
                           .toStdString();
    run.seconds = seconds;
    run.reference = reference;
    run.finished_at = QLocale().toString(QDateTime::currentDateTime(), QLocale::ShortFormat).toStdString();
    run.app = "VideoMetricsLab " VML_VERSION;
    for (const std::shared_ptr<RowData>& row_data : book.checked()) {
        if (!listed(row_data.get())) {
            continue;
        }
        const RowState state = state_of(*row_data);
        NotifiedVideo video;
        const CompletedRun* completed = row_data->completed_run.get();
        video.name = completed != nullptr && !completed->label.isEmpty()
                         ? completed->label.toStdString()
                         : QString::fromStdU16String(row_data->path.filename().u16string()).toStdString();
        if (not_started.contains(row_data.get())) {
            // Do not report pre-existing scores from earlier runs as part of this run.
            video.result = app::tr("Not started").toStdString();
            run.videos.push_back(std::move(video));
            continue;
        }
        QString result = row_state_shown(state);
        if (state == RowState::failed && !row_data->status_detail.isEmpty()) {
            result += ": " + row_data->status_detail.section('\n', 0, 0);
        }
        video.result = result.toStdString();
        video.failed = state == RowState::failed;
        video.scored = completed != nullptr && state != RowState::failed && state != RowState::cancelled;
        if (video.scored) {
            video.frames = scored_frame_count(completed->result);
            video.metrics = notified_metrics(completed->result, metric_order);
        }
        run.videos.push_back(std::move(video));
    }
    return run;
}

RunNotifications::RunNotifications(Window window) : window_(std::move(window)) {}

void RunNotifications::send(const NotificationPlan& plan) {
    if (const QStringList problems = notification_problems(plan); !problems.isEmpty()) {
        window_.notify_failed(problems.join(' '), note_from::notifications);
        const InEnglish english;  // Always log in English regardless of UI locale
        for (const QString& problem : notification_problems(plan)) {
            logger.warning("Notification not sent: " + problem.toStdString());
        }
    }
    if (plan.requests.empty()) {
        return;
    }
    if (notifier_ == nullptr) {
        notifier_ = new Notifier(&window_.window);
        connect(notifier_, &Notifier::sent, this,
                [this](const QString& service, const QString& error, const QString& logged) {
            if (error.isEmpty()) {
                logger.info("Notification sent to " + service.toStdString());
                // Clear any previous failure notice for this service while leaving the status bar alone.
                window_.indicator.dismiss_from(note_from::notification(service));
                return;
            }
            window_.notify_failed(app::tr("Couldn't send the notification to {service}: {error}",
                                          {{"service", service}, {"error", error}}),
                                  note_from::notification(service));
            logger.warning("Notification to " + service.toStdString() + " failed: " + logged.toStdString());
        });
    }
    notifier_->send(plan.requests);
}

int RunNotifications::pending() const { return notifier_ != nullptr ? notifier_->pending() : 0; }

}  // namespace vml::app
