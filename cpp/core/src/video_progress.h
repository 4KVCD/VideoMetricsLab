// How far a video is and how long it takes yet: one number each, worked out here alone from its state, whenever that
// changes (vml/video_state.h's percent and seconds_left).
//
//   left    = the longest chain of passes that wait for one another, in seconds
//   worked  = the seconds in which a pass of this video was under way: no pauses, no waiting for others
//   percent = worked / (worked + left), 99.9 at most until the end
//
// Where `left` turns out longer than it was thought, that would fall. The percent then goes on from the one shown, over
// the rest up to 100, by the same rule with the work since: more slowly, but it neither falls nor waits.
//
// A pass's seconds a frame are its own over its last 10 seconds, once it has played 2, or those of its attempt before in
// the same places; else this PC's record of the same metrics there (speed_history.h), times how much faster or slower
// the video's other passes are now than their own records, as the PC may have been busy then; else what a typical PC takes
// (typical_speeds.h), times how much faster or slower this one is at the video's passes that it has timed. The percent
// needs that guess, and with it stands until the passes that play have a speed of their own or a recorded one, as it
// does not come back down from a guess too high. No time left is said while any of the guess is in it, nor while a pass
// waits for another video, whose time nobody here knows. Private to vml_core.
#pragma once

#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <vector>

#include "vml/video_state.h"

namespace vml::job_parts {

// This PC's seconds a frame for a pass of those metrics in those places, for a video of so many pixels; none: never
// timed here.
using RecordedSpeed = std::function<std::optional<double>(const PassState& pass, long long pixels)>;

class VideoProgress {
public:
    // `length`: the frames the video's files promise each of its passes; 0: not known. `pixels`: of a frame.
    VideoProgress(RecordedSpeed recorded, long long pixels, long long length);

    // Fills in `state`'s percent and seconds left, and each playing pass's fps over its last seconds. `now`: the run's clock
    // without its pauses.
    void work_out(VideoState& state, double now);

private:
    struct Count {
        double at;
        long long frames;
    };
    // The counts of a pass's attempt, over its last seconds.
    struct Played {
        int attempt = 0;
        std::vector<Device> places;  // of its metrics
        long long told = 0;          // its last count
        double first_told_at = 0.0;  // when its very first came
        bool waited = false;         // for the next, as the GPU's programs were made: seconds in a first run
        Count first{};               // of those after its very first, which its decoders' start is in
        std::deque<Count> counts;
        std::optional<double> pace_before;  // seconds a frame, of the attempt before
    };
    // What is left of one pass, or of a chain of them.
    struct Rest {
        double seconds = 0.0;  // of all of it
        double timed = 0.0;    // of what was ever timed on this PC
    };

    void note_counts(const VideoState& state, double now);
    // The pass's seconds a frame over its last seconds, or before it started over; none: it has not played long enough.
    std::optional<double> own_pace(const PassState& pass) const;
    // Its fps: by that pace, else over the moments since its second count. Before that its scorer's own, but 0, none, where
    // it waited after its first frame: the scorer's has that wait in it.
    double fps_to_show(const PassState& pass) const;
    // Its pace over all it has played: what it says of the other passes, as a moment's stall says nothing of them.
    std::optional<double> average_pace(const PassState& pass) const;
    std::optional<double> recorded_pace(const PassState& pass) const;
    // Whether each pass that plays has a speed, its own or a recorded one.
    bool speeds_known(const VideoState& state) const;
    // How many times their recorded seconds the passes of `queue` take now; 1: none can be told yet.
    double against_recorded(const VideoState& state, Device queue) const;
    // How many times a typical PC's seconds this one takes for the passes of `queue` it has timed; 1: none yet.
    double against_typical(const VideoState& state, Device queue) const;
    // The frames the pass has to go through; none: not known.
    std::optional<long long> length_of(const VideoState& state, const PassState& pass) const;
    // None: its length is not known.
    std::optional<Rest> rest_of(const VideoState& state, const PassState& pass) const;
    // The longest chain of passes; none: the length of one is not known.
    std::optional<Rest> longest_chain(const VideoState& state) const;

    RecordedSpeed recorded_;
    long long pixels_;
    long long length_;
    std::map<int, Played> played_;  // by the pass's id
    bool scored_ = false;           // whether any pass has counted a frame
    bool under_way_ = false;        // whether a pass was under way at `last_`
    std::optional<double> last_;
    double worked_ = 0.0;
    std::optional<double> percent_;
    struct Mark {
        double worked = 0.0;
        double percent = 0.0;
    };
    Mark counted_from_;  // where the percent is counted from: the beginning, until `left` grows
    Mark shown_at_;      // as the percent last went on
};

}  // namespace vml::job_parts
