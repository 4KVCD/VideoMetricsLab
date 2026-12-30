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

BadgeDisplay format_badge(RunBadge::Phase phase, bool paused, const RunCounts& counts, bool cancelling,
                     bool counting_saved) {
    QStringList parts;
    BadgeDisplay look;
    switch (phase) {
    case RunBadge::Phase::ready:
        parts = {app::tr("Ready")};
        break;
    case RunBadge::Phase::running: {
        if (cancelling) {
            // Show "Canceling…" even if paused, holding the progress bar where Cancel was clicked.
            look.fraction = std::clamp(counts.fraction, 0.0, 1.0);
            parts = {app::tr("Canceling\xE2\x80\xA6")};
            look.tone = BadgeDisplay::Tone::muted;
            break;
        }
        if (counting_saved) {
            look.fraction = 1.0;
            parts = {app::tr("Counting frames\xE2\x80\xA6")};
            if (paused) {
                parts.prepend(app::tr("Paused"));
            }
            break;
        }
        // Show 1-based index (or range when multiple videos run concurrently) of active videos.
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
        look.fraction = 1.0;  // Full bar once all videos have finished (including failures)
        // Use "Finished" to match the status line and run-end notification wording.
        if (counts.failed > 0) {
            parts = {app::tr("Finished"), app::tr("{count} failed", {{"count", counts.failed}})};
            look.tone = BadgeDisplay::Tone::error;
        } else {
            parts = {app::tr("Finished"),
                     app::tr("{done} of {total}", {{"done", counts.finished}, {"total", counts.total}})};
        }
        break;
    case RunBadge::Phase::cancelled:
        look.fraction = std::clamp(counts.fraction, 0.0, 1.0);  // Hold bar where the run stopped
        parts = {app::tr("Canceled"),
                 app::tr("{done} of {total} finished", {{"done", counts.finished}, {"total", counts.total}})};
        look.tone = BadgeDisplay::Tone::muted;
        break;
    }
    look.text = parts.join(QStringLiteral(" · "));
    look.state = parts.join(app::tr(", "));
    return look;
}

QString ready_tooltip(const RunTicks& ticks) {
    if (ticks.empty()) {
        return app::tr("Ready: no test videos checked.");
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
                   {{"videos", ntr("{count} test video checked", "{count} test videos checked", videos)},
                    {"metrics", metrics}});
}

}  // namespace vml::app
