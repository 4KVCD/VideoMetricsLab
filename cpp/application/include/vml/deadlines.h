// When a run, and each video's run, is due to be stopped: the command line's
// --timeout and --video-timeout (run_comparisons watches the videos'). The
// times are seconds on any clock that only goes forward (the watchers give
// the run's clock; the tests their own), so that this keeps no time of its
// own.
#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <vector>

namespace vml {

class Deadlines {
public:
    // `run`: the whole run's limit, counted from `start`; `video`: each
    // video's, counted from when it starts (started()). None: no limit.
    Deadlines(double start, std::optional<double> run, std::optional<double> video);

    // Job `job` (a video, or one of its further CVVDP displays) started at
    // `now`, or ended: an ended one is due no more.
    void started(std::size_t job, double now);
    void ended(std::size_t job);

    // What is due at `now` that was not said before: each once.
    struct Due {
        bool run = false;
        std::vector<std::size_t> jobs;  // in order
    };
    Due due(double now);

private:
    double run_ends_;  // when the run is due; infinity without a limit
    std::optional<double> video_;
    bool run_said_ = false;
    std::map<std::size_t, double> running_;  // each running job's end
};

}  // namespace vml
