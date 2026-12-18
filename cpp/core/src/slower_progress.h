// Progress and status aggregation for metrics scored in parallel parts (plan_routing.cpp).
// Private to vml_core.
#pragma once

#include <cstddef>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/cancel.h"
#include "vml/run_status.h"

namespace vml::run_parts {

// Aggregates progress from parallel scoring parts into a single stream, reporting
// the slowest active part overall while emitting per-part counts via StatusKind::part_counts.
class SlowerProgress {
public:
    SlowerProgress(ProgressCallback on_progress, std::size_t parts)
        : on_progress_(std::move(on_progress)), parts_(parts) {}

    // Returns the progress callback for part `index`.
    ProgressCallback part(std::size_t index) {
        if (!on_progress_) {
            return nullptr;
        }
        return [this, index](long long done, long long whole, double fps) {
            const std::lock_guard lock(mutex_);
            Part& part = parts_[index];
            part.latest = Progress{done, whole, fps};
            tell_own_count(part);
            report();
        };
    }

    // Returns the status callback for the primary part `index` (whose statuses apply to
    // the whole run). On restart, clears that part's cached progress until it reports again
    // and tags the restart with its metric `keys`.
    StatusCallback statuses(std::size_t index, std::vector<std::string> keys, const StatusCallback& on_status) {
        if (!on_status) {
            return nullptr;
        }
        parts_[index].keys = keys;
        parts_[index].on_status = on_status;
        return [this, index, keys = std::move(keys), on_status](const RunStatus& status) {
            if (status.restart == Restart::none) {
                on_status(status);
                return;
            }
            RunStatus of_this_part = status;
            if (of_this_part.restarting.empty()) {
                of_this_part.restarting = keys;
            }
            const std::lock_guard lock(mutex_);
            parts_[index].latest.reset();
            on_status(of_this_part);
            // Re-emit each part's own count; a part that already finished won't emit another.
            for (const Part& part : parts_) {
                tell_own_count(part);
            }
        };
    }

    // Returns a status callback for a secondary part: forwards only restarts (and why),
    // leaving its other statuses to the log.
    StatusCallback restarts(std::size_t index, std::vector<std::string> keys, const StatusCallback& on_status) {
        const StatusCallback all = statuses(index, std::move(keys), on_status);
        if (!all) {
            return nullptr;
        }
        return [all](const RunStatus& status) {
            if (status.restart != Restart::none) {
                all({.text = status.text,
                     .restart = status.restart,
                     .restarting = status.restarting,
                     .to_cpu = status.to_cpu});
            }
        };
    }

    // Wraps part `index` so its completion (or failure) removes it from the slowest-part tracking.
    template <class Run>
    auto ending(std::size_t index, Run run) {
        return [this, index, run = std::move(run)](const CancelToken& stop) {
            try {
                auto scores = run(stop);
                end(index);
                return scores;
            } catch (...) {
                end(index);
                throw;
            }
        };
    }

private:
    struct Progress {
        long long done = 0;
        long long whole = 0;
        double fps = 0;
    };
    struct Part {
        std::vector<std::string> keys{};  // Metrics in this part, used when reporting part counts.
        StatusCallback on_status{};
        std::optional<Progress> latest{};  // Empty until the first report (or after a restart).
        bool ended = false;
    };

    void end(std::size_t index) {
        const std::lock_guard lock(mutex_);
        parts_[index].ended = true;
        report();
    }

    static void tell_own_count(const Part& part) {
        if (part.on_status && part.latest) {
            part.on_status({.text = {},
                            .kind = StatusKind::part_counts,
                            .progress = StepProgress{part.latest->done, part.latest->whole},
                            .counting = part.keys});
        }
    }

    // Reports the slowest active part once all running parts have reported at least once.
    // Must be called with mutex_ held so pre-restart counts cannot overtake a restart notice.
    void report() {
        std::optional<Progress> behind;
        // Treat a part that has reached its final frame as ahead of any part still in progress.
        const auto order = [](const Progress& run) { return std::pair(run.done == run.whole, run.done); };
        for (const Part& part : parts_) {
            if (part.ended) {
                continue;
            }
            if (!part.latest) {
                return;
            }
            if (!behind || order(*part.latest) < order(*behind)) {
                behind = part.latest;
            }
        }
        if (behind && on_progress_) {
            on_progress_(behind->done, behind->whole, behind->fps);
        }
    }

    ProgressCallback on_progress_;
    std::mutex mutex_;
    std::vector<Part> parts_;
};

}  // namespace vml::run_parts
