#include "notify.h"

#include <optional>
#include <string>

#include "report.h"

namespace vml::cli {

NotifiedVideo notified_video(const TestVideo& video, bool cancelled, const std::vector<std::string>& order) {
    NotifiedVideo notified;
    notified.name = video.name();
    const std::string status = video_status(video, cancelled);
    const std::string why = !video.error.empty()         ? video.error
                            : !video.failures.empty() ? video.failures.front().first + ": " +
                                                            video.failures.front().second
                                                      : std::string();
    notified.result = status == "ok"          ? "Scored"
                      : status == "cancelled" ? "Cancelled"
                      : status == "partial"   ? "Partly failed" + (why.empty() ? "" : ": " + why)
                                              : "Failed" + (why.empty() ? "" : ": " + why);
    notified.scored = video.result && (status == "ok" || status == "partial");
    notified.failed = status == "failed";
    if (notified.scored) {
        notified.frames = scored_frame_count(*video.result);
        notified.metrics = notified_metrics(*video.result, order);
    }
    return notified;
}

std::vector<NotifyLine> notify_run_end(const Settings& settings, const NotifiedRun& run,
                                       const std::string& utc_timestamp, const NotificationPost& post) {
    if (const std::optional<NotificationSkip> skipped = notification_skipped(settings, run.outcome, run.seconds)) {
        switch (*skipped) {
        case NotificationSkip::no_service:
            return {{true, "No notification sent: no service is on in the app's Settings > Notifications"}};
        case NotificationSkip::outcome_off:
            return {{false,
                     "No notification: Settings > Notifications sends none for a run that ends " + run.outcome_text}};
        case NotificationSkip::too_short:
            return {{false, "No notification: the run was shorter than the " +
                                std::to_string(settings.notify_min_minutes) +
                                " minutes Settings > Notifications asks for"}};
        }
    }
    // Services with missing, unreadable, or invalid credentials are reported individually below via `plan_notification`.
    const NotificationPlan plan = plan_notification(settings, run, utc_timestamp);
    std::vector<NotifyLine> lines;
    for (const std::string& name : plan.unreadable) {
        lines.push_back({true, "No notification sent to " + name +
                                   ": its keys were saved by another Windows user or on another PC; enter them again "
                                   "in the app's Settings > Notifications"});
    }
    for (const std::string& name : plan.incomplete) {
        lines.push_back({true, "No notification sent to " + name +
                                   ": it has no keys yet; enter them in the app's Settings > Notifications"});
    }
    for (const std::string& name : plan.bad_address) {
        lines.push_back({true, "No notification sent to " + name +
                                   ": its address isn't one it takes; check it in the app's Settings > Notifications"});
    }
    for (const NotificationRequest& request : plan.requests) {
        const NotificationAnswer answer = send_notification(request, nullptr, post);
        lines.push_back(answer.sent ? NotifyLine{false, "Notification sent to " + request.service}
                                    : NotifyLine{true, "The notification to " + request.service +
                                                           " could not be sent: " + answer.error});
    }
    return lines;
}

}  // namespace vml::cli
