// The progress and statuses of a run whose metrics are scored in parts side by side (plan_routing.cpp). Private to
// vml_core.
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

// Reports the progress of runs side by side, a run's parts, as one: that of
// whichever is behind (the Python app's _Progress), of those still going. And
// each part's own, as a status (StatusKind::part_counts), where it has one.
class SlowerProgress {
public:
    SlowerProgress(ProgressCallback on_progress, std::size_t parts)
        : on_progress_(std::move(on_progress)), parts_(parts) {}

    // The progress callback of run number `index`.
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

    // The status callback of run number `index`, the one whose statuses are the whole's. Once it starts again, what
    // it had reached says nothing: they are not reported until it counts. A start over is of its metrics, `keys`.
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
            // Until now the others were as far as the one behind; one that has counted its last says nothing more
            for (const Part& part : parts_) {
                tell_own_count(part);
            }
        };
    }

    // That of a run beside it: only that its metrics start over, and why. The rest of what it says is the log's.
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

    // `run`, run number `index`, after whose end, by a failure too, the progress is the others'.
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
        std::vector<std::string> keys{};  // its metrics, and whom their count is told
        StatusCallback on_status{};
        std::optional<Progress> latest{};  // none until it counts, or counts again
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

    // Reports the one behind, once all that go on have counted. With mutex_ held, as a start over is told: a count from
    // before it never comes after it.
    void report() {
        std::optional<Progress> behind;
        // One whose last frame is in is over: another is behind, whatever their counts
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
