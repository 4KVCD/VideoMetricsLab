#include "video_progress.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "typical_speeds.h"

namespace vml::job_parts {

namespace {

constexpr double pace_seconds = 10.0;      // Rolling window for measuring a pass's current speed
constexpr double settled_seconds = 2.0;    // Minimum elapsed time before trusting a pass's own pace
constexpr double first_fps_seconds = 0.5;  // Minimum elapsed time before displaying measured FPS
constexpr double most_until_done = 99.9;   // Cap displayed percent below 100% until finished

std::vector<Device> places_of(const PassState& pass) {
    std::vector<Device> places;
    for (const MetricState& metric : pass.metrics) {
        places.push_back(metric.place);
    }
    return places;
}

}  // namespace

VideoProgress::VideoProgress(RecordedSpeed recorded, long long pixels, long long length)
    : recorded_(std::move(recorded)), pixels_(pixels), length_(length) {}

void VideoProgress::note_counts(const VideoState& state, double now) {
    for (const PassState& pass : state.passes) {
        Played& played = played_[pass.id];
        if (played.attempt != pass.attempt || pass.frames < played.told) {
            const std::vector<Device> places = places_of(pass);
            played = {.attempt = pass.attempt,
                      .places = places,
                      .told = 0,
                      .first = {},
                      .counts = {},
                      .pace_before = places == played.places ? own_pace(pass) : std::nullopt};
        }
        if (pass.frames == played.told) {
            continue;
        }
        scored_ = true;
        if (std::exchange(played.told, pass.frames) == 0) {
            continue;
        }
        if (played.counts.empty()) {
            played.first = {now, pass.frames};
        }
        played.counts.push_back({now, pass.frames});
        // Keep one sample just before the window start so the full pace_seconds span is covered.
        while (played.counts.size() > 2 && played.counts[1].at <= now - pace_seconds) {
            played.counts.pop_front();
        }
    }
}

std::optional<double> VideoProgress::own_pace(const PassState& pass) const {
    const auto found = played_.find(pass.id);
    if (found == played_.end() || found->second.counts.size() < 2) {
        return found != played_.end() ? found->second.pace_before : std::nullopt;
    }
    const Count& first = found->second.counts.front();
    const Count& last = found->second.counts.back();
    if (last.at - first.at < settled_seconds) {
        return found->second.pace_before;
    }
    return (last.at - first.at) / static_cast<double>(last.frames - first.frames);
}

double VideoProgress::fps_to_show(const PassState& pass) const {
    if (const std::optional<double> pace = own_pace(pass)) {
        return 1.0 / *pace;
    }
    const auto found = played_.find(pass.id);
    if (found == played_.end() || found->second.counts.size() < 2) {
        return 0.0;
    }
    const Count& first = found->second.counts.front();
    const Count& last = found->second.counts.back();
    if (const double seconds = last.at - first.at; seconds >= first_fps_seconds) {
        return static_cast<double>(last.frames - first.frames) / seconds;
    }
    return 0.0;
}

std::optional<double> VideoProgress::average_pace(const PassState& pass) const {
    const auto found = played_.find(pass.id);
    if (found == played_.end() || found->second.counts.empty()) {
        return std::nullopt;
    }
    const Count& first = found->second.first;
    const Count& last = found->second.counts.back();
    return last.at - first.at < settled_seconds
               ? std::nullopt
               : std::optional((last.at - first.at) / static_cast<double>(last.frames - first.frames));
}

std::optional<VideoProgress::Rest> VideoProgress::remaining(const VideoState& state, bool& playing_timed) const {
    const auto& passes = state.passes;
    auto length = length_;
    if (length <= 0) {
        // A completed pass can establish the frame count for the remaining passes.
        for (const auto& pass : passes) {
            if (pass.phase == PassPhase::ended && pass.length == pass.frames && pass.frames > 0) {
                length = pass.frames;
                break;
            }
        }
    }

    struct Ratio {
        double now = 0, baseline = 0;
        double value() const { return baseline > 0 ? now / baseline : 1.0; }
    };
    struct Queue {
        bool needs_history = false, needs_typical = false;
        Ratio recorded, typical;
    } cpu, gpu;
    const auto queue = [&](const PassState& pass) -> Queue& { return pass.queue == Device::gpu ? gpu : cpu; };

    // History can arrive asynchronously. Look up each missing pace only once per update.
    std::vector<Forecast> work(passes.size());
    for (std::size_t i = 0; i < passes.size(); ++i) {
        const auto& pass = passes[i];
        if (pass.phase == PassPhase::ended || pass.phase == PassPhase::finishing) continue;
        if (pass.past_length || (!pass.length && length <= 0)) return {};
        auto& item = work[i];
        item.frames = static_cast<double>(std::max(0LL, pass.length.value_or(length) - pass.frames));
        if (const auto pace = own_pace(pass)) {
            item.left.seconds = item.left.timed = item.frames * *pace;
            continue;
        }
        item.predict = true;
        if (recorded_) item.history = recorded_(pass, pixels_);
        if (item.history) {
            queue(pass).needs_history = true;
        } else {
            queue(pass).needs_typical = true;
            if (pass.phase == PassPhase::playing) playing_timed = false;
        }
    }

    // Calibrate each queue from whole attempts, including completed passes.
    // A rolling pace carried over from a retry never calibrates other passes.
    for (std::size_t i = 0; i < passes.size(); ++i) {
        const auto& pass = passes[i];
        auto& q = queue(pass);
        if (!q.needs_history && !q.needs_typical) continue;
        const auto average = average_pace(pass);
        const auto& item = work[i];
        auto prior = item.history;
        if (!item.predict && recorded_ && (average ? q.needs_history : q.needs_typical))
            prior = recorded_(pass, pixels_);
        if (average && prior) {
            q.recorded.now += *average;
            q.recorded.baseline += *prior;
        }
        const auto here = average ? average : prior;
        if (q.needs_typical && here) {
            q.typical.now += *here;
            q.typical.baseline += typical_seconds_per_frame(pass, pixels_);
        }
    }
    for (std::size_t i = 0; i < passes.size(); ++i) {
        auto& item = work[i];
        const auto& pass = passes[i];
        const auto& q = queue(pass);
        if (item.history) {
            item.left.seconds = item.left.timed = item.frames * (*item.history * q.recorded.value());
        } else if (item.predict) {
            item.left.seconds = item.frames * typical_seconds_per_frame(pass, pixels_) * q.typical.value();
        }
        item.chain = item.left;
    }

    return longest_chain(passes, work);
}

VideoProgress::Rest VideoProgress::longest_chain(const std::vector<PassState>& passes, std::vector<Forecast>& work) {
    // Dependencies can point forward. Stop once both independent maxima settle.
    for (std::size_t round = 0; round < passes.size(); ++round) {
        bool changed = false;
        for (std::size_t i = 0; i < passes.size(); ++i) {
            if (!passes[i].wait) continue;
            Rest before;
            for (const int id : passes[i].wait->passes) {
                const auto other = std::ranges::find(passes, id, &PassState::id);
                if (other == passes.end()) continue;
                const auto& held = work[static_cast<std::size_t>(other - passes.begin())].chain;
                before.seconds = std::max(before.seconds, held.seconds);
                before.timed = std::max(before.timed, held.timed);
            }
            auto& item = work[i];
            const Rest next{item.left.seconds + before.seconds, item.left.timed + before.timed};
            if (next.seconds != item.chain.seconds || next.timed != item.chain.timed) changed = true;
            item.chain = next;
        }
        if (!changed) break;
    }
    Rest longest;
    for (const auto& item : work) {
        longest.seconds = std::max(longest.seconds, item.chain.seconds);
        longest.timed = std::max(longest.timed, item.chain.timed);
    }
    return longest;
}

void VideoProgress::work_out(VideoState& state, double now) {
    if (last_ && under_way_) {
        worked_ += std::max(0.0, now - *last_);
    }
    last_ = now;
    under_way_ = std::any_of(state.passes.begin(), state.passes.end(),
                             [](const PassState& pass) { return pass.under_way(); });
    note_counts(state, now);
    for (PassState& pass : state.passes) {
        if (pass.under_way()) {
            pass.fps = fps_to_show(pass);  // An ended pass keeps its timing's (StateWriter::timed).
        }
    }
    bool playing_timed = true;
    const auto rest = remaining(state, playing_timed);
    if (rest && scored_) {
        percent_ = percent_.value_or(0.0);
        if (worked_ > shown_at_.worked && (rest->timed >= rest->seconds || playing_timed)) {
            const auto from = [this, &rest](const Mark& mark) {
                const double since = worked_ - mark.worked;
                return mark.percent + (100.0 - mark.percent) * since / (since + rest->seconds);
            };
            if (from(counted_from_) < *percent_) {
                counted_from_ = shown_at_;
            }
            percent_ = std::min(from(counted_from_), most_until_done);
            shown_at_ = {worked_, *percent_};
        }
    }
    const bool calculated = state.end == VideoEnd::finished || state.end == VideoEnd::some_failed;
    state.percent = calculated ? std::optional(100.0) : percent_;
    state.seconds_left.reset();
    const bool held_up = std::any_of(state.passes.begin(), state.passes.end(),
                                     [](const PassState& pass) { return pass.wait && pass.wait->others; });
    if (rest && rest->timed > 0 && rest->timed >= rest->seconds && !held_up && state.end == VideoEnd::none) {
        state.seconds_left = rest->timed;
    }
}

}  // namespace vml::job_parts
