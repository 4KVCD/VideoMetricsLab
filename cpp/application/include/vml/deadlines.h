// Tracks run-wide (--timeout) and per-video (--video-timeout) expiration
// deadlines using caller-supplied monotonic timestamps (seconds) so unit tests
// can drive it with a fake clock.
#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <vector>

namespace vml {

class Deadlines {
public:
    // `run`: overall timeout in seconds from `start`.
    // `video`: per-video timeout in seconds from each job's started() call.
    Deadlines(double start, std::optional<double> run, std::optional<double> video);

    // Records job start/completion (ended jobs are no longer tracked).
    void started(std::size_t job, double now);
    void ended(std::size_t job);

    // Returns deadlines that expired at or before `now` and have not yet been reported.
    struct Due {
        bool run = false;
        std::vector<std::size_t> jobs;  // Sorted by job index.
    };
    Due due(double now);

private:
    double run_ends_;  // Expiration timestamp (infinity if unlimited).
    std::optional<double> video_;
    bool run_said_ = false;
    std::map<std::size_t, double> running_;  // Active job index -> expiration timestamp.
};

}  // namespace vml
