#include "notifier.h"

#include <QDateTime>
#include <QLocale>
#include <QMetaObject>

#include <algorithm>

#include "i18n.h"
#include "row_state.h"

namespace vml::app {

namespace {

ScoreStats sample_stats(double mean, double minimum, double worst_1) {
    ScoreStats stats;
    stats.count = 1440;
    stats.mean = mean;
    stats.median = mean;
    stats.minimum = minimum;
    stats.maximum = std::max(mean, 99.0);
    stats.worst_10_percent = (mean + worst_1) / 2;
    stats.worst_5_percent = (mean + 2 * worst_1) / 3;
    stats.worst_1_percent = worst_1;
    stats.worst_0_1_percent = (worst_1 + minimum) / 2;
    return stats;
}

}  // namespace

NotifiedRun sample_notified_run(const QString& outcome) {
    NotifiedRun run;
    run.outcome = RunOutcome::finished;
    run.outcome_text = outcome.toStdString();
    run.seconds = 2 * 3600 + 14 * 60 + 9;
    run.reference = "reference.mkv";
    run.finished_at = QLocale().toString(QDateTime::currentDateTime(), QLocale::ShortFormat).toStdString();
    run.app = "VideoMetricsLab " VML_VERSION;
    const QString scored = row_state_shown(RowState::complete);
    NotifiedVideo first{"encode-crf18.mkv", scored.toStdString(), true, 1440, {}};
    first.metrics = {{"vmaf", sample_stats(96.84, 88.12, 91.37)}, {"ssimulacra2", sample_stats(84.21, 70.55, 76.02)}};
    NotifiedVideo second{"encode-crf24.mkv", scored.toStdString(), true, 1440, {}};
    second.metrics = {{"vmaf", sample_stats(93.07, 79.40, 84.66)}, {"ssimulacra2", sample_stats(78.93, 61.20, 68.48)}};
    run.videos = {first, second};
    return run;
}

std::vector<NotificationPreset> notification_presets() {
    return {
        {app::tr("Status only"), "{app}: {outcome}", "{duration}", ""},
        {app::tr("Standard"), std::string(standard_notification_title), std::string(standard_notification_message),
         std::string(standard_notification_video_line)},
        {app::tr("Detailed"), "{app}: {outcome} ({scored_count}/{video_count})",
         app::tr("Reference: {reference}\nEnded {finished}, after {duration}\n\n{videos}").toStdString(),
         app::tr("{name}: {status}, {frames} frames\nMean: {scores}\nMinimum: {scores.min}\nWorst 1%: "
                 "{scores.worst_1}")
             .toStdString()},
    };
}

QStringList notification_problems(const NotificationPlan& plan) {
    QStringList lines;
    for (const std::string& service : plan.unreadable) {
        lines << app::tr("{service}'s keys were saved by another Windows user or on another PC: enter them again in "
                         "Settings > Notifications.",
                         {{"service", QString::fromStdString(service)}});
    }
    for (const std::string& service : plan.incomplete) {
        lines << app::tr("{service} has no keys yet: enter them in Settings > Notifications.",
                         {{"service", QString::fromStdString(service)}});
    }
    for (const std::string& service : plan.bad_address) {
        lines << (service == "Discord"
                      ? app::tr("The Discord webhook URL isn't a Discord webhook's: copy it from the channel's "
                                "settings, Integrations > Webhooks.")
                  : service == "Slack"
                      ? app::tr("The Slack webhook URL isn't an incoming webhook's: copy it from the app's Incoming "
                                "Webhooks page (https://hooks.slack.com/...).")
                      : app::tr("{service}'s address isn't one it takes: check it in Settings > Notifications.",
                                {{"service", QString::fromStdString(service)}}));
    }
    return lines;
}

Notifier::Notifier(QObject* parent) : QObject(parent) {}

Notifier::~Notifier() {
    stopping_ = true;
    sending_.clear();  // joins each thread; an answer they still post is dropped with this object
}

void Notifier::send(const std::vector<NotificationRequest>& requests) {
    sending_.remove_if([](const Sending& one) { return one.done.load(); });
    for (const NotificationRequest& item : requests) {
        ++pending_;
        Sending& one = sending_.emplace_back();
        one.thread.emplace([this, item, &one] {
            const NotificationAnswer answer = send_notification(item, [this] { return stopping_.load(); });
            if (!answer.stopped) {
                QMetaObject::invokeMethod(this, [this, item, answer] { finish(item, answer); }, Qt::QueuedConnection);
            }
            one.done = true;
        });
    }
}

void Notifier::finish(const NotificationRequest& item, const NotificationAnswer& answer) {
    --pending_;
    const auto error_text = [&item, &answer] {
        return answer.sent           ? QString()
               : !answer.refused_url ? QString::fromStdString(answer.error)
               : item.plain_http     ? app::tr("its address isn't an http or https URL")
                                     : app::tr("its address isn't an https URL");
    };
    const QString error = error_text();
    QString logged;
    {
        const InEnglish english;  // the log is always in English
        logged = error_text();
    }
    emit sent(QString::fromStdString(item.service), error, logged);
}

}  // namespace vml::app
