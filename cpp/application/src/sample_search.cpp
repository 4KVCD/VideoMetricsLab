#include "sample_search.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <optional>
#include <utility>
#include <vector>

#include "vml/time_format.h"

namespace vml {

namespace {

using Progress = std::function<void(double)>;

bool lines_up(const Alignment& found) {
    return found.outcome == Alignment::Outcome::aligned || found.outcome == Alignment::Outcome::offset;
}

// The reference's frame a test starts on at `offset`.
long long starts_at(long long offset) { return std::max(0LL, -offset); }

// Whether a window looks like the reference at two offsets, as like at the one as at the other.
bool as_like_twice(const WindowMatch& match, double good) {
    return match.verdict == WindowMatch::Verdict::ambiguous && match.runner_up >= good;
}

// The two places, `apart` frames or more from each other, that one look found as like as each other (a loop, a shot
// that comes again soon), as frames of the reference; else none.
std::vector<long long> found_twice(const Alignment& look, double good, long long apart) {
    for (const WindowMatch& match : look.windows) {
        const long long one = starts_at(match.offset);
        const long long other = starts_at(match.runner_up_offset);
        if (as_like_twice(match, good) && std::llabs(one - other) >= apart) {
            return {std::min(one, other), std::max(one, other)};
        }
    }
    return {};
}

// align_sample: its inputs and its steps.
class SampleSearch {
public:
    SampleSearch(const PairAlignmentRequest& request, const FindPlaces& find, const AlignAt& align_at,
                 const std::function<void(const std::string&)>& say, const Progress& progress)
        : request_(request),
          find_(find),
          align_at_(align_at),
          say_(say),
          progress_(progress),
          fps_(request.reference.fps > 0 ? request.reference.fps : request.test.fps),
          test_frames_(request.test.estimated_frame_count()) {}

    Alignment run() {
        Alignment found = look();
        found.searched_whole = true;
        return found;
    }

private:
    Alignment look() {
        if (say_) {
            say_("Looking for it in the whole reference, by the reference's keyframes");
        }
        // Its start, then, where that isn't found (an opening of its own), its middle
        const long long first = frames_of(90.0);
        const long long middle = frames_of(60.0);
        std::vector<FrameSpan> parts{{0, std::min(test_frames_, first)}};
        if (test_frames_ > first) {
            parts.push_back({(test_frames_ - middle) / 2, middle});
        }
        bool all_judged = true;
        bool no_index = false;
        double done = 0.0;
        for (const FrameSpan& part : parts) {
            const double share = done == 0.0 ? 0.6 : 0.2;
            const SamplePlaces places = find_(part, part_progress(done, share / 2));
            all_judged = all_judged && places.all_judged;
            no_index = no_index || places.no_index;
            if (const std::optional<Alignment> found = prove(places.offsets, done + share / 2, share / 2)) {
                return *found;
            }
            done += share;
        }
        // Near the start last, and always before a no: there a test is also found by what no keyframe shows.
        Alignment near = align_at_(0, part_progress(done, 1.0 - done));
        if (lines_up(near)) {
            return near;
        }
        if (refused_) {
            std::rethrow_exception(refused_);
        }
        if (!found_no_place(near)) {
            return near;
        }
        if (unsure_) {
            return *unsure_;
        }
        // Its absence is said only where every place is ruled out; at a rate that varies, a keyframe's time does not
        // say which frame it is.
        const bool frames_known =
            !request_.reference.is_variable_frame_rate() && !request_.test.is_variable_frame_rate();
        near.outcome = all_judged && frames_known ? Alignment::Outcome::no_match : Alignment::Outcome::uncertain;
        if (near.outcome == Alignment::Outcome::uncertain) {
            // Keyframes are some 5 to 10 seconds apart: a shorter test seldom holds the two that tell.
            const bool too_short = frames_known && test_frames_ < frames_of(30.0);
            near.not_ruled_out = no_index    ? Alignment::NotRuledOut::no_index
                                 : too_short ? Alignment::NotRuledOut::too_short
                                             : Alignment::NotRuledOut::other;
        }
        return near;
    }

    // Every one of `offsets` proven: the place it lines up at, or not sure where there are two. Nothing where none
    // does.
    std::optional<Alignment> prove(const std::vector<long long>& offsets, double from, double share) {
        if (offsets.empty()) {
            return std::nullopt;
        }
        std::vector<Alignment> found;
        try {
            const double each = share / static_cast<double>(offsets.size());
            for (std::size_t i = 0; i < offsets.size(); ++i) {
                if (say_) {
                    say_("It may start at " + format_hms(static_cast<double>(starts_at(offsets[i])) / fps_) +
                         " in the reference: looking there frame by frame");
                }
                Alignment there = align_at_(offsets[i], part_progress(from + each * static_cast<double>(i), each));
                if (!lines_up(there)) {
                    there.found_at = found_twice(there, request_.options.good, frames_of(1.0));
                    if (!there.found_at.empty()) {
                        there.outcome = Alignment::Outcome::uncertain;
                        return there;
                    }
                    const bool like_it = std::ranges::any_of(there.windows, [this](const WindowMatch& match) {
                        return as_like_twice(match, request_.options.good);  // within a second: which frame, unknown
                    });
                    if ((like_it || !found_no_place(there)) && !unsure_) {
                        unsure_ = std::move(there);
                    }
                } else if (std::ranges::none_of(found, [&there](const Alignment& other) {
                               return other.offset == there.offset;
                           })) {
                    found.push_back(std::move(there));
                }
            }
        } catch (const WholeReadNeeded&) {
            refused_ = std::current_exception();  // thrown if it isn't found near the start either
            return std::nullopt;
        }
        if (found.empty()) {
            return std::nullopt;
        }
        if (found.size() > 1) {
            found.front().outcome = Alignment::Outcome::uncertain;
            found.front().common_frames = 0;
            for (const Alignment& place : found) {
                found.front().found_at.push_back(starts_at(place.offset));
            }
        }
        return std::move(found.front());
    }

    long long frames_of(double seconds) const { return std::max(1LL, std::llround(seconds * fps_)); }
    Progress part_progress(double from, double share) const {
        return [this, from, share](double done) {
            if (progress_) {
                progress_(from + share * done);
            }
        };
    }

    const PairAlignmentRequest& request_;
    const FindPlaces& find_;
    const AlignAt& align_at_;
    const std::function<void(const std::string&)>& say_;
    const Progress& progress_;
    const double fps_;
    const long long test_frames_;
    std::optional<Alignment> unsure_;  // the first place proven to be a drift, or near one
    std::exception_ptr refused_;       // WholeReadNeeded
};

}  // namespace

Alignment align_sample(const PairAlignmentRequest& request, const FindPlaces& find, const AlignAt& align_at,
                       const std::function<void(const std::string&)>& say, const Progress& progress) {
    return SampleSearch(request, find, align_at, say, progress).run();
}

}  // namespace vml
