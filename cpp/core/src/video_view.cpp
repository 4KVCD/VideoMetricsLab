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
using Doing = MetricGroup::Doing;

bool counts(const PassState& pass) { return pass.phase == PassPhase::playing || pass.phase == PassPhase::finishing; }

std::string shown_name(const std::string& key, const std::vector<std::string>& asked) {
    return std::string(metric_definition(name_as_asked(key, asked)).short_label);
}

void add_name(std::vector<std::string>& names, const std::string& name) {
    if (!contains(names, name)) {
        names.push_back(name);
    }
}

// ------------------------------------------------------------ what each place does

// A metric by the name it is shown with, its planes as one: in the pass and the place of the part of it with the most
// still to come.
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

// The video's metrics in the order their passes began, then those to come: the order they are numbered in.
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

// What a metric under way does. One whose decoders still start is as one that plays, at 0, beside others that do.
Doing doing_of(const Metric& metric) {
    if (metric.starts_over) {
        return Doing::starts_over;
    }
    return metric.pass->phase == PassPhase::black_bars ? Doing::checks_black_bars
           : counts(*metric.pass)                      ? Doing::plays
                                                       : Doing::starts;
}

// The percent, speed and time left of passes side by side (MetricGroup). A pass's last frames may still be put together
// while others play: it has no time left of its own. One that only starts has the whole of it, and nobody knows how long.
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

// The group that says the same of what it does as `metric`: those that play or start are one.
MetricGroup* group_like(std::vector<MetricGroup>& groups, Doing doing, const std::optional<StartOver>& over) {
    const auto goes_on = [](Doing one) { return one == Doing::plays || one == Doing::starts; };
    const auto found = std::find_if(groups.begin(), groups.end(), [&](const MetricGroup& group) {
        return (group.doing == doing || (goes_on(group.doing) && goes_on(doing))) && group.start_over == over;
    });
    return found != groups.end() ? &*found : nullptr;
}

// A place's metrics and its line, made from them: `numbered` are all of them, in their order.
class PlaceLine {
public:
    PlaceLine(const VideoState& state, std::vector<const Metric*> numbered, double since)
        : state_(state), numbered_(std::move(numbered)), since_(since) {}

    PlaceView view(Device place) const {
        PlaceView view{.place = place, .metrics = static_cast<int>(numbered_.size()), .in_turns = in_turns()};
        view.groups = under_way_now();
        if (view.groups.empty()) {
            view.groups = first_waiting();
        }
        const std::vector<const Metric*> failed = those(MetricPhase::failed);
        if (view.groups.empty() && !failed.empty()) {
            view.groups = {group_of(failed, Doing::failed)};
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

    // From the passes' order, which stays as they end: what is said of the place does not come and go with it.
    bool in_turns() const {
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

    MetricGroup group_of(const std::vector<const Metric*>& metrics, Doing doing) const {
        MetricGroup group{.names = {}, .numbers = {}, .doing = doing};
        for (const Metric* metric : metrics) {
            add(group, metric);
        }
        return group;
    }

    std::vector<MetricGroup> under_way_now() const {
        std::vector<MetricGroup> groups;
        for (const Metric* metric : those(MetricPhase::running)) {
            const Doing doing = doing_of(*metric);
            const std::optional<StartOver> over =
                doing == Doing::starts_over ? std::optional(StartOver{metric->pass->restart, metric->to_cpu})
                                            : std::nullopt;
            MetricGroup* group = group_like(groups, doing, over);
            if (group == nullptr) {
                groups.push_back({.names = {}, .numbers = {}, .doing = doing, .start_over = over});
                group = &groups.back();
            }
            add(*group, metric);
            group->doing = doing == Doing::plays ? doing : group->doing;
        }
        for (MetricGroup& group : groups) {
            if (group.doing == Doing::plays) {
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
        group.doing = group.waits_for.empty() ? Doing::starts : Doing::waits_for_video;
        return group;
    }

    // The metrics of the first pass that waits, and for what; with all the others where that is another video.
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
        MetricGroup group = group_of(waiting, Doing::starts);
        if (pass.phase == PassPhase::ended) {  // without scores of them: tried again, or not, once the others are done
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
            group.doing = Doing::waits_for_video;
        } else if (pass.wait->others) {
            const bool needs_gpu =
                pass.queue == Device::gpu &&
                std::any_of(pass.metrics.begin(), pass.metrics.end(),
                            [](const MetricState& metric) { return metric.place == Device::gpu; });
            return {group_of(those(MetricPhase::to_do), needs_gpu ? Doing::waits_for_gpu : Doing::waits_for_cpu)};
        }
        return {std::move(group)};
    }

    const VideoState& state_;
    std::vector<const Metric*> numbered_;
    double since_;
};

std::vector<PlaceView> places_of(const VideoState& state, double since) {
    const std::vector<Metric> metrics = metrics_of(state);
    std::vector<PlaceView> places;
    for (const Device place : {Device::cpu, Device::gpu}) {
        std::vector<const Metric*> there;
        for (const Metric& metric : metrics) {
            if (metric.place == place) {
                there.push_back(&metric);
            }
        }
        if (!there.empty()) {
            places.push_back(PlaceLine(state, std::move(there), since).view(place));
        }
    }
    return places;
}

// ------------------------------------------------------------ where the videos are decoded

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

// Of the passes under way that have said so. Between two passes, that of the one before: the line does not come and go.
// Not while one starts over, as its decoder may be the reason.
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

// ------------------------------------------------------------ what stands beside the percent

// The furthest of the checks for black bars under way: they wait for one and the same.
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

// Why a pass under way starts over.
std::optional<StartOver> start_over_of(const VideoState& state) {
    const auto pass = std::find_if(state.passes.begin(), state.passes.end(), [](const PassState& one) {
        return one.under_way() && one.restart != Restart::none;
    });
    return pass != state.passes.end() ? std::optional(StartOver{pass->restart, !pass->to_cpu.empty()}) : std::nullopt;
}

// Between two passes the time goes on: that the next one starts says nothing of the video.
Happens starting_of(const VideoState& state) {
    return state.percent && state.seconds_left ? Happens::time_left : Happens::starts;
}

// Nothing of the video runs: what it waits for, or that its next pass starts in a moment.
Happens waiting_of(const VideoState& state) {
    const auto first = std::find_if(state.passes.begin(), state.passes.end(),
                                    [](const PassState& pass) { return pass.phase == PassPhase::queued; });
    if (first == state.passes.end()) {
        return Happens::finishes;
    }
    if (!first->wait || !first->wait->others) {
        return starting_of(state);
    }
    if (!state.percent) {
        return Happens::waits_first;
    }
    return first->queue == Device::gpu ? Happens::waits_for_gpu : Happens::waits_for_cpu;
}

// What the video as a whole does: what one of its passes does besides stands on its place's line.
Happens happening_of(const VideoState& state) {
    if (state.step == VideoStep::counting_frames) {
        return Happens::counts_frames;
    }
    if (state.end != VideoEnd::none || state.step != VideoStep::none) {
        return Happens::finishes;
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
        return Happens::finishes;
    }
    if (any([](const PassState& pass) { return pass.past_length; })) {
        return Happens::goes_on_longer;
    }
    if (any(counts)) {
        return Happens::time_left;
    }
    if (any([](const PassState& pass) { return pass.restart != Restart::none; })) {
        return Happens::starts_over;
    }
    if (any([](const PassState& pass) { return pass.phase == PassPhase::black_bars; })) {
        return Happens::checks_black_bars;
    }
    return starting_of(state);
}

// While it is paused, the last speed and time left would read as if it were still running.
void take_out_speeds(std::vector<PlaceView>& places) {
    for (PlaceView& place : places) {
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
        view.happens = Happens::is_canceled;
        return view;
    }
    view.places = places_of(state, since);
    view.decoding = decoding_of(state);
    if (hold == Hold::paused) {
        view.happens = Happens::is_paused;
        take_out_speeds(view.places);
        return view;
    }
    view.happens = happening_of(state);
    if (view.happens == Happens::time_left && state.seconds_left) {
        view.seconds_left = std::max(0.0, *state.seconds_left - since);
    } else if (view.happens == Happens::starts_over) {
        view.start_over = start_over_of(state);
    } else if (view.happens == Happens::checks_black_bars) {
        view.check = furthest_check(state);
    } else if (view.happens == Happens::counts_frames) {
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
        for (PlaceView& place : view.places) {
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
