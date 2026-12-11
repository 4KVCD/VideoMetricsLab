#include "run_badge.h"

#include "i18n.h"

#include <QStringList>

#include <algorithm>

namespace vml::app {

void RunBadge::start() {
    phase_ = Phase::running;
    counts_ = {};
    tooltip_.clear();
    ticks_.clear();
}

void RunBadge::end(bool cancelled, RunCounts counts, QString tooltip, RunTicks ticks) {
    phase_ = cancelled ? Phase::cancelled : Phase::done;
    counts_ = counts;
    tooltip_ = std::move(tooltip);
    ticks_ = std::move(ticks);
}

bool RunBadge::ticks_now(const RunTicks& ticks) {
    if ((phase_ != Phase::done && phase_ != Phase::cancelled) || ticks == ticks_) {
        return false;
    }
    phase_ = Phase::ready;
    return true;
}

BadgeLook badge_look(RunBadge::Phase phase, bool paused, const RunCounts& counts, bool cancelling) {
    QStringList parts;
    BadgeLook look;
    switch (phase) {
    case RunBadge::Phase::ready:
        parts = {app::tr("Ready")};
        break;
    case RunBadge::Phase::running: {
        if (cancelling) {
            // As the status line says, paused or not (Cancel ends a paused
            // run too), the bar where the run was at the click: not the
            // progress of videos the cancel cut short.
            look.fraction = std::clamp(counts.fraction, 0.0, 1.0);
            parts = {app::tr("Canceling...")};
            look.tone = BadgeLook::Tone::muted;
            break;
        }
        // The number of the video being worked on, "Video 1 of 1", not of
        // those finished, which reads as if nothing were under way; the range
        // of those being worked on when several run at once.
        const int first = std::min(counts.finished + 1, counts.total);
        const int last = std::min(counts.finished + std::max(1, counts.in_progress), counts.total);
        const QString working =
            first >= last ? app::tr("Video {number} of {total}", {{"number", first}, {"total", counts.total}})
                          : app::tr("Videos {first}\xE2\x80\x93{last} of {total}",
                                    {{"first", first}, {"last", last}, {"total", counts.total}});
        look.fraction = std::clamp(counts.fraction, 0.0, 1.0);
        parts = {working, app::tr("{percent}%", {{"percent", static_cast<int>(look.fraction * 100)}})};
        if (paused) {
            parts.prepend(app::tr("Paused"));
        }
        break;
    }
    case RunBadge::Phase::done:
        look.fraction = 1.0;  // every video is over, failed or not
        // "Finished", as the run's end message and its notification say it
        if (counts.failed > 0) {
            parts = {app::tr("Finished"), app::tr("{count} failed", {{"count", counts.failed}})};
            look.tone = BadgeLook::Tone::error;
        } else {
            parts = {app::tr("Finished"),
                     app::tr("{done} of {total}", {{"done", counts.finished}, {"total", counts.total}})};
        }
        break;
    case RunBadge::Phase::cancelled:
        look.fraction = std::clamp(counts.fraction, 0.0, 1.0);  // where it stopped
        parts = {app::tr("Canceled"),
                 app::tr("{done} of {total} finished", {{"done", counts.finished}, {"total", counts.total}})};
        look.tone = BadgeLook::Tone::muted;
        break;
    }
    look.text = parts.join(QStringLiteral(" · "));
    look.state = parts.join(app::tr(", "));
    return look;
}

QString ready_tooltip(const RunTicks& ticks) {
    if (ticks.empty()) {
        return app::tr("Ready: no test videos ticked.");
    }
    const auto [fewest, most] = std::minmax_element(
        ticks.begin(), ticks.end(), [](const auto& a, const auto& b) { return a.second.size() < b.second.size(); });
    const auto low = static_cast<long long>(fewest->second.size());
    const auto high = static_cast<long long>(most->second.size());
    const auto videos = static_cast<long long>(ticks.size());
    const QString metrics = low != high      ? app::tr("{low} to {high} metrics", {{"low", low}, {"high", high}})
                            : videos == 1    ? ntr("{count} metric", "{count} metrics", low)
                                             : ntr("{count} metric each", "{count} metrics each", low);
    return app::tr("Ready: {videos}, {metrics}.",
                   {{"videos", ntr("{count} test video ticked", "{count} test videos ticked", videos)},
                    {"metrics", metrics}});
}

}  // namespace vml::app
