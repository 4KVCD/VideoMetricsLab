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

std::optional<long long> VideoProgress::length_of(const VideoState& state, const PassState& pass) const {
    if (pass.past_length) {
        return std::nullopt;
    }
    if (pass.length) {
        return pass.length;
    }
    if (length_ > 0) {
        return length_;
    }
    // Fall back to the exact frame count of any already-finished pass.
    for (const PassState& other : state.passes) {
        if (other.phase == PassPhase::ended && other.length == other.frames && other.frames > 0) {
            return other.frames;
        }
    }
    return std::nullopt;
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

std::optional<double> VideoProgress::recorded_pace(const PassState& pass) const {
    return recorded_ ? recorded_(pass, pixels_) : std::nullopt;
}

double VideoProgress::against_recorded(const VideoState& state, Device queue) const {
    double now = 0.0;
    double recorded = 0.0;
    for (const PassState& pass : state.passes) {
        const std::optional<double> own = average_pace(pass);
        const std::optional<double> before = recorded_pace(pass);
        if (own && before && pass.queue == queue) {
            now += *own;
            recorded += *before;
        }
    }
    return recorded > 0 ? now / recorded : 1.0;
}

double VideoProgress::against_typical(const VideoState& state, Device queue) const {
    double here = 0.0;
    double typical = 0.0;
    for (const PassState& pass : state.passes) {
        const std::optional<double> own = average_pace(pass);
        const std::optional<double> seconds = own ? own : recorded_pace(pass);
        if (seconds && pass.queue == queue) {
            here += *seconds;
            typical += typical_seconds_per_frame(pass, pixels_);
        }
    }
    return typical > 0 ? here / typical : 1.0;
}

std::optional<VideoProgress::Rest> VideoProgress::rest_of(const VideoState& state, const PassState& pass) const {
    if (pass.phase == PassPhase::ended || pass.phase == PassPhase::finishing) {
        return Rest{};
    }
    const std::optional<long long> length = length_of(state, pass);
    if (!length) {
        return std::nullopt;
    }
    const auto frames = static_cast<double>(std::max(0LL, *length - pass.frames));
    std::optional<double> timed = own_pace(pass);
    if (!timed) {
        timed = recorded_pace(pass);
        if (timed) {
            *timed *= against_recorded(state, pass.queue);
        }
    }
    if (timed) {
        return Rest{frames * *timed, frames * *timed};
    }
    return Rest{frames * typical_seconds_per_frame(pass, pixels_) * against_typical(state, pass.queue), 0.0};
}

std::optional<VideoProgress::Rest> VideoProgress::longest_chain(const VideoState& state) const {
    // Propagate remaining time along pass wait chains (Bellman-Ford relaxation over passes
    // since a pass may wait on another that appears later in state.passes).
    std::vector<Rest> own;
    for (const PassState& pass : state.passes) {
        const std::optional<Rest> rest = rest_of(state, pass);
        if (!rest) {
            return std::nullopt;
        }
        own.push_back(*rest);
    }
    std::vector<Rest> until_end = own;
    for (std::size_t round = 0; round < state.passes.size(); ++round) {
        for (std::size_t index = 0; index < state.passes.size(); ++index) {
            Rest before;
            for (const int id : state.passes[index].wait ? state.passes[index].wait->passes : std::vector<int>()) {
                const auto other = std::find_if(state.passes.begin(), state.passes.end(),
                                                [id](const PassState& pass) { return pass.id == id; });
                if (other != state.passes.end()) {
                    const Rest& held = until_end[static_cast<std::size_t>(other - state.passes.begin())];
                    before = {std::max(before.seconds, held.seconds), std::max(before.timed, held.timed)};
                }
            }
            until_end[index] = {own[index].seconds + before.seconds, own[index].timed + before.timed};
        }
    }
    Rest longest;
    for (const Rest& rest : until_end) {
        longest = {std::max(longest.seconds, rest.seconds), std::max(longest.timed, rest.timed)};
    }
    return longest;
}

bool VideoProgress::speeds_known(const VideoState& state) const {
    return std::all_of(state.passes.begin(), state.passes.end(), [this](const PassState& pass) {
        return pass.phase != PassPhase::playing || own_pace(pass) || recorded_pace(pass);
    });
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
            pass.fps = fps_to_show(pass);
            if (pass.fps > 0.0) {
                played_[pass.id].last_fps = pass.fps;
            }
        } else if (pass.phase == PassPhase::ended) {
            if (const auto found = played_.find(pass.id); found != played_.end()) {
                double fps = found->second.last_fps;
                if (fps == 0.0 && found->second.counts.size() >= 2) {
                    const Count& first = found->second.counts.front();
                    const Count& last = found->second.counts.back();
                    if (last.at > first.at) {
                        fps = static_cast<double>(last.frames - first.frames) / (last.at - first.at);
                    }
                }
                pass.fps = fps;
            }
        }
    }
    const std::optional<Rest> rest = longest_chain(state);
    if (rest && scored_) {
        percent_ = percent_.value_or(0.0);
        if (worked_ > shown_at_.worked && (rest->timed >= rest->seconds || speeds_known(state))) {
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
