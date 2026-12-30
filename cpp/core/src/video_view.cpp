#include "vml/video_view.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "vml/metrics.h"

namespace vml {

namespace {

using job_parts::contains;
using job_parts::name_as_asked;
using State = MetricGroup::State;

bool counts(const PassState& pass) { return pass.phase == PassPhase::playing || pass.phase == PassPhase::finishing; }

std::string shown_name(const std::string& key, const std::vector<std::string>& asked) {
    return std::string(metric_definition(name_as_asked(key, asked)).short_label);
}

void add_name(std::vector<std::string>& names, const std::string& name) {
    if (!contains(names, name)) {
        names.push_back(name);
    }
}

// ------------------------------------------------------------ Per-device status

// Metric grouped by display name (combining planes), taking the pass/device of its
// least-complete component.
struct Metric {
    std::string name;
    Device place;
    MetricPhase phase;
    const PassState* pass;
    bool starts_over;
    bool to_cpu;
};

int still_to_come(MetricPhase phase) {
    switch (phase) {
    case MetricPhase::done:
        return 0;
    case MetricPhase::canceled:
        return 1;
    case MetricPhase::failed:
        return 2;
    case MetricPhase::to_do:
        return 3;
    case MetricPhase::running:
        return 4;
    }
    return 0;
}

// Collects metrics ordered by when their pass began (queued passes last), matching display numbering.
std::vector<Metric> metrics_of(const VideoState& state) {
    std::vector<Metric> metrics;
    for (const PassState& pass : state.passes) {
        for (const MetricState& part : pass.metrics) {
            const bool starts_over = pass.restart != Restart::none && contains(pass.restarting, part.key);
            Metric metric{shown_name(part.key, state.asked), part.place, part.phase, &pass, starts_over,
                          contains(pass.to_cpu, part.key)};
            const auto same = std::find_if(metrics.begin(), metrics.end(),
                                           [&metric](const Metric& other) { return other.name == metric.name; });
            if (same == metrics.end()) {
                metrics.push_back(std::move(metric));
            } else if (still_to_come(metric.phase) > still_to_come(same->phase)) {
                *same = std::move(metric);
            }
        }
    }
    std::stable_sort(metrics.begin(), metrics.end(), [](const Metric& one, const Metric& other) {
        return one.pass->began != 0 && (other.pass->began == 0 || one.pass->began < other.pass->began);
    });
    return metrics;
}

// Maps a running metric to its current display activity.
State state_of(const Metric& metric) {
    if (metric.starts_over) {
        return State::starts_over;
    }
    return metric.pass->phase == PassPhase::black_bars ? State::checks_black_bars
           : counts(*metric.pass)                      ? State::running
                                                       : State::starts;
}

// Computes aggregate percent, FPS, and remaining time for concurrent passes in a MetricGroup.
// Finishing passes contribute no remaining time; starting passes hold percent at 0 and hide ETA.
void add_figures(MetricGroup& group, const std::vector<const PassState*>& passes, double since) {
    double least = 100.0;
    bool percent_known = true;
    bool all_timed = true;
    std::optional<double> longest;
    for (const PassState* pass : passes) {
        if (pass->phase == PassPhase::finishing) {
            continue;
        }
        const bool length_known = pass->length && *pass->length > 0 && !pass->past_length;
        if (pass->phase != PassPhase::playing) {
            least = 0.0;
            all_timed = false;
            continue;
        }
        percent_known = percent_known && length_known;
        if (length_known) {
            least = std::min(least, 100.0 * static_cast<double>(pass->frames) / static_cast<double>(*pass->length));
        }
        if (pass->fps <= 0) {
            all_timed = false;
            continue;
        }
        const double left = length_known ? static_cast<double>(*pass->length - pass->frames) / pass->fps : 0.0;
        if (!longest || left > *longest || (left == *longest && pass->fps < group.fps)) {
            longest = left;
            group.fps = pass->fps;
        }
    }
    if (percent_known) {
        group.percent = least;
    }
    if (!all_timed) {
        group.fps = 0.0;
    } else if (percent_known && longest) {
        group.seconds_left = std::max(0.0, *longest - since);
    }
}

// Finds an existing MetricGroup with compatible activity (merging `plays` and `starts`) and restart state.
MetricGroup* find_matching_group(std::vector<MetricGroup>& groups, State doing, const std::optional<RestartInfo>& over) {
    const auto goes_on = [](State one) { return one == State::running || one == State::starts; };
    const auto found = std::find_if(groups.begin(), groups.end(), [&](const MetricGroup& group) {
        return (group.doing == doing || (goes_on(group.doing) && goes_on(doing))) && group.start_over == over;
    });
    return found != groups.end() ? &*found : nullptr;
}

// Builds a DeviceSummary for one device (CPU or GPU) from its ordered metrics.
class DeviceGroupBuilder {
public:
    DeviceGroupBuilder(const VideoState& state, std::vector<const Metric*> numbered, double since)
        : state_(state), numbered_(std::move(numbered)), since_(since) {}

    DeviceSummary view(Device place) const {
        DeviceSummary view{.place = place, .metrics = static_cast<int>(numbered_.size()), .sequential = sequential()};
        view.groups = active_groups();
        if (view.groups.empty()) {
            view.groups = first_waiting();
        }
        const std::vector<const Metric*> failed = those(MetricPhase::failed);
        if (view.groups.empty() && !failed.empty()) {
            view.groups = {group_of(failed, State::failed)};
        } else {
            for (const Metric* metric : failed) {
                view.failed.push_back(metric->name);
            }
        }
        return view;
    }

private:
    std::vector<const Metric*> those(MetricPhase phase) const {
        std::vector<const Metric*> found;
        std::copy_if(numbered_.begin(), numbered_.end(), std::back_inserter(found),
                     [phase](const Metric* metric) { return metric->phase == phase; });
        return found;
    }

    // Uses recorded pass ordering (`after`) so sequential/parallel display stays stable as passes finish.
    bool sequential() const {
        return std::any_of(numbered_.begin(), numbered_.end(), [this](const Metric* metric) {
            return std::any_of(numbered_.begin(), numbered_.end(), [metric](const Metric* other) {
                const std::vector<int>& after = metric->pass->after;
                return std::find(after.begin(), after.end(), other->pass->id) != after.end();
            });
        });
    }

    void add(MetricGroup& group, const Metric* metric) const {
        group.names.push_back(metric->name);
        group.numbers.push_back(
            static_cast<int>(std::find(numbered_.begin(), numbered_.end(), metric) - numbered_.begin()) + 1);
    }

    MetricGroup group_of(const std::vector<const Metric*>& metrics, State doing) const {
        MetricGroup group{.names = {}, .numbers = {}, .doing = doing};
        for (const Metric* metric : metrics) {
            add(group, metric);
        }
        return group;
    }

    std::vector<MetricGroup> active_groups() const {
        std::vector<MetricGroup> groups;
        for (const Metric* metric : those(MetricPhase::running)) {
            const State doing = state_of(*metric);
            const std::optional<RestartInfo> over =
                doing == State::starts_over ? std::optional(RestartInfo{metric->pass->restart, metric->to_cpu})
                                            : std::nullopt;
            MetricGroup* group = find_matching_group(groups, doing, over);
            if (group == nullptr) {
                groups.push_back({.names = {}, .numbers = {}, .doing = doing, .start_over = over});
                group = &groups.back();
            }
            add(*group, metric);
            group->doing = doing == State::running ? doing : group->doing;
        }
        for (MetricGroup& group : groups) {
            if (group.doing == State::running) {
                add_figures(group, passes_of(group), since_);
            }
        }
        return groups;
    }

    std::vector<const PassState*> passes_of(const MetricGroup& group) const {
        std::vector<const PassState*> passes;
        for (const int number : group.numbers) {
            const PassState* const pass = numbered_[static_cast<std::size_t>(number) - 1]->pass;
            if (std::find(passes.begin(), passes.end(), pass) == passes.end()) {
                passes.push_back(pass);
            }
        }
        return passes;
    }

    MetricGroup waiting_for_the_others(MetricGroup group) const {
        for (const PassState& pass : state_.passes) {
            if (pass.under_way()) {
                for (const std::string& name : shown_names(pass.left(), state_.asked)) {
                    add_name(group.waits_for, name);
                }
            }
        }
        group.doing = group.waits_for.empty() ? State::starts : State::waits_for_video;
        return group;
    }

    // Returns the first waiting pass's metrics and wait reason, or all waiting metrics if blocked on another video.
    std::vector<MetricGroup> first_waiting() const {
        std::vector<const Metric*> waiting = those(MetricPhase::to_do);
        if (waiting.empty()) {
            return {};
        }
        const auto queued = std::find_if(waiting.begin(), waiting.end(), [](const Metric* metric) {
            return metric->pass->phase == PassPhase::queued;
        });
        const PassState& pass = *(queued != waiting.end() ? *queued : waiting.front())->pass;
        std::erase_if(waiting, [&pass](const Metric* metric) { return metric->pass != &pass; });
        MetricGroup group = group_of(waiting, State::starts);
        if (pass.phase == PassPhase::ended) {  // Ended without scores; pending retry after sibling passes finish.
            return {waiting_for_the_others(std::move(group))};
        }
        if (!pass.wait) {
            return {std::move(group)};
        }
        for (const PassState& other : state_.passes) {
            if (std::find(pass.wait->passes.begin(), pass.wait->passes.end(), other.id) != pass.wait->passes.end()) {
                for (const std::string& name : shown_names(other.left(), state_.asked)) {
                    add_name(group.waits_for, name);
                }
            }
        }
        if (!group.waits_for.empty()) {
            group.doing = State::waits_for_video;
        } else if (pass.wait->others) {
            const bool needs_gpu =
                pass.queue == Device::gpu &&
                std::any_of(pass.metrics.begin(), pass.metrics.end(),
                            [](const MetricState& metric) { return metric.place == Device::gpu; });
            return {group_of(those(MetricPhase::to_do), needs_gpu ? State::waits_for_gpu : State::waits_for_cpu)};
        }
        return {std::move(group)};
    }

    const VideoState& state_;
    std::vector<const Metric*> numbered_;
    double since_;
};

std::vector<DeviceSummary> places_of(const VideoState& state, double since) {
    const std::vector<Metric> metrics = metrics_of(state);
    std::vector<DeviceSummary> places;
    for (const Device place : {Device::cpu, Device::gpu}) {
        std::vector<const Metric*> there;
        for (const Metric& metric : metrics) {
            if (metric.place == place) {
                there.push_back(&metric);
            }
        }
        if (!there.empty()) {
            places.push_back(DeviceGroupBuilder(state, std::move(there), since).view(place));
        }
    }
    return places;
}

// ------------------------------------------------------------ Decoder locations

void add_decoding(std::vector<DecodingView>& views, const VideoState& state, const PassState& pass) {
    const bool reference = pass.decoding->source.has_value();
    const bool test_video = pass.decoding->distorted.has_value();
    auto same = std::find_if(views.begin(), views.end(), [&](const DecodingView& view) {
        return view.reference_on_gpu == reference && view.test_video_on_gpu == test_video;
    });
    if (same == views.end()) {
        views.push_back({{}, reference, test_video});
        same = std::prev(views.end());
    }
    for (const MetricState& metric : pass.metrics) {
        add_name(same->metrics, shown_name(metric.key, state.asked));
    }
}

// Returns decoder locations for active passes, or the most recent finished pass between
// passes to prevent UI flicker (suppressed while a pass is restarting).
std::vector<DecodingView> decoding_of(const VideoState& state) {
    std::vector<DecodingView> views;
    bool starts_over = false;
    for (const PassState& pass : state.passes) {
        starts_over = starts_over || (pass.under_way() && pass.restart != Restart::none);
        if (pass.under_way() && pass.decoding) {
            add_decoding(views, state, pass);
        }
    }
    if (!views.empty() || starts_over) {
        return views;
    }
    const auto before = std::find_if(state.passes.rbegin(), state.passes.rend(), [](const PassState& pass) {
        return pass.phase == PassPhase::ended && pass.decoding;
    });
    if (before != state.passes.rend()) {
        add_decoding(views, state, *before);
    }
    return views;
}

// ------------------------------------------------------------ Headline status

// Returns the furthest-along active black-bar detection progress (passes share one check).
std::optional<StepProgress> furthest_check(const VideoState& state) {
    std::optional<StepProgress> furthest;
    for (const PassState& pass : state.passes) {
        if (pass.check && pass.check->total > 0 &&
            (!furthest || pass.check->done * furthest->total > furthest->done * pass.check->total)) {
            furthest = pass.check;
        }
    }
    return furthest;
}

// Returns the restart reason of the first restarting active pass, if any.
std::optional<RestartInfo> start_over_of(const VideoState& state) {
    const auto pass = std::find_if(state.passes.begin(), state.passes.end(), [](const PassState& one) {
        return one.under_way() && one.restart != Restart::none;
    });
    return pass != state.passes.end() ? std::optional(RestartInfo{pass->restart, !pass->to_cpu.empty()}) : std::nullopt;
}

// Between passes, keep showing the overall ETA rather than flashing "Starting".
VideoStatus starting_of(const VideoState& state) {
    return state.percent && state.seconds_left ? VideoStatus::time_left : VideoStatus::starts;
}

// Determines headline status when no pass of this video is currently running.
VideoStatus waiting_of(const VideoState& state) {
    const auto first = std::find_if(state.passes.begin(), state.passes.end(),
                                    [](const PassState& pass) { return pass.phase == PassPhase::queued; });
    if (first == state.passes.end()) {
        return VideoStatus::finishes;
    }
    if (!first->wait || !first->wait->others) {
        return starting_of(state);
    }
    if (!state.percent) {
        return VideoStatus::waits_first;
    }
    return first->queue == Device::gpu ? VideoStatus::waits_for_gpu : VideoStatus::waits_for_cpu;
}

// Determines the overall headline status for the video.
VideoStatus happening_of(const VideoState& state) {
    if (state.step == VideoStep::counting_frames) {
        return VideoStatus::counts_frames;
    }
    if (state.end != VideoEnd::none || state.step != VideoStep::none) {
        return VideoStatus::finishes;
    }
    std::vector<const PassState*> now;
    bool more_to_come = false;
    for (const PassState& pass : state.passes) {
        more_to_come = more_to_come || pass.phase == PassPhase::queued;
        if (pass.under_way()) {
            now.push_back(&pass);
        }
    }
    const auto any = [&now](const auto& is) {
        return std::any_of(now.begin(), now.end(), [&is](const PassState* pass) { return is(*pass); });
    };
    if (now.empty()) {
        return waiting_of(state);
    }
    if (!more_to_come && !any([](const PassState& pass) { return pass.phase != PassPhase::finishing; })) {
        return VideoStatus::finishes;
    }
    if (any([](const PassState& pass) { return pass.past_length; })) {
        return VideoStatus::goes_on_longer;
    }
    if (any(counts)) {
        return VideoStatus::time_left;
    }
    if (any([](const PassState& pass) { return pass.restart != Restart::none; })) {
        return VideoStatus::starts_over;
    }
    if (any([](const PassState& pass) { return pass.phase == PassPhase::black_bars; })) {
        return VideoStatus::checks_black_bars;
    }
    return starting_of(state);
}

// Clears live FPS and ETA while paused so stale numbers aren't shown as active.
void take_out_speeds(std::vector<DeviceSummary>& places) {
    for (DeviceSummary& place : places) {
        for (MetricGroup& group : place.groups) {
            group.fps = 0.0;
            group.seconds_left.reset();
        }
    }
}

std::optional<long long> frames_done(const VideoState& state) {
    std::optional<long long> most;
    for (const PassState& pass : state.passes) {
        if (pass.under_way() && pass.frames > 0) {
            most = std::max(most.value_or(0), pass.frames);
        }
    }
    return most;
}

}  // namespace

std::vector<std::string> shown_names(const std::vector<std::string>& keys, const std::vector<std::string>& asked) {
    std::vector<std::string> names;
    for (const std::string& key : keys) {
        add_name(names, shown_name(key, asked));
    }
    return names;
}

VideoView view_of(const VideoState& state, Hold hold, double since) {
    VideoView view;
    view.percent = state.percent;
    if (!view.percent) {
        view.frames_done = frames_done(state);
    }
    if (hold == Hold::canceling) {
        view.happens = VideoStatus::is_canceled;
        return view;
    }
    view.places = places_of(state, since);
    view.decoding = decoding_of(state);
    if (hold == Hold::paused) {
        view.happens = VideoStatus::is_paused;
        take_out_speeds(view.places);
        return view;
    }
    view.happens = happening_of(state);
    if (view.happens == VideoStatus::time_left && state.seconds_left) {
        view.seconds_left = std::max(0.0, *state.seconds_left - since);
    } else if (view.happens == VideoStatus::starts_over) {
        view.start_over = start_over_of(state);
    } else if (view.happens == VideoStatus::checks_black_bars) {
        view.check = furthest_check(state);
    } else if (view.happens == VideoStatus::counts_frames) {
        view.counting_seconds = since;
    }
    return view;
}

bool same_but_figures(const VideoView& a, const VideoView& b) {
    const auto without = [](auto& figure) {
        if (figure) {
            figure.emplace();
        }
    };
    const auto words = [&without](VideoView view) {
        without(view.percent);
        without(view.frames_done);
        without(view.seconds_left);
        without(view.check);
        view.counting_seconds = 0.0;
        for (DeviceSummary& place : view.places) {
            for (MetricGroup& group : place.groups) {
                without(group.percent);
                without(group.seconds_left);
                group.fps = 0.0;
            }
        }
        return view;
    };
    return words(a) == words(b);
}

}  // namespace vml
