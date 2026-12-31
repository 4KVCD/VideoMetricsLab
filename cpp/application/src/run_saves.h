#pragma once

#include <condition_variable>
#include <map>
#include <mutex>

#include "vml/comparison_run.h"
#include "vml/metric_cache.h"
#include "vml/write_queue.h"

namespace vml {

// Delivers `event` to `on_event` without letting exceptions escape (used on the
// write-queue and background-run boundaries).
void tell_safely(const RunEventSink& on_event, RunEvent event);

// Serializes a run's score saves on Session's WriteQueue so subsequent tasks do
// not block on disk writes (and so multi-display CVVDP runs safely share one
// context.json). Tracks pending writes so the run waits for its own saves before
// returning, and tracks which files this run wrote so withdrawn scores are only
// deleted from files it created.
class RunSaves {
public:
    RunSaves(WriteQueue& writes, const RunEventSink& on_event) : writes_(writes), on_event_(on_event) {}
    RunSaves(const RunSaves&) = delete;
    RunSaves& operator=(const RunSaves&) = delete;
    ~RunSaves() { end(); }

    // Queues a save of `result` for `job` to `target`, then emits ScoresSaved
    // or SaveFailed. Shares the immutable result pointer without copying.
    void save(std::size_t job, const SaveTarget& target, std::shared_ptr<const ComparisonResult> result);

    // Queues a silent save of `result` to `target` without emitting events; logs warnings on failure.
    void save_quietly(const SaveTarget& target, std::shared_ptr<const ComparisonResult> result);

    // Deletes invalidated `scores` for `job` from the files this run wrote.
    void take_back(std::size_t job, const MetricResultSet& scores);

    // Waits for all queued writes and callbacks to finish, then reports SaveFailed
    // for any withdrawn score files that could not be deleted (checked only at the
    // end because a later recalculation of the same metric overwrites the file).
    void end();

private:
    // Tracks score files written by this run for a job, plus any withdrawn files
    // that failed to delete and may still contain stale scores.
    struct JobFiles {
        WrittenScores written;
        WrittenScores wrong;
    };

    static std::filesystem::path store(const SaveTarget& target, const ComparisonResult& result,
                                       WrittenScores* written);
    // Stores results for `job` and records every file written, including files
    // written before an exception is thrown partway through.
    std::filesystem::path store(std::size_t job, const SaveTarget& target, const ComparisonResult& result);

    // Blocks until all submitted writes and their completion callbacks finish.
    void wait();

    // Submits `work` to the WriteQueue followed by `told(error)` (empty error on
    // success). Keeps `pending_` incremented until both finish, or decrements
    // immediately if submission throws.
    void write(std::size_t bytes, std::function<void()> work, std::function<void(const std::string& error)> told);

    // Marks one queued write complete and wakes waiters.
    void done(std::size_t bytes);

    WriteQueue& writes_;
    const RunEventSink& on_event_;
    std::mutex mutex_;
    std::condition_variable written_;
    std::size_t pending_ = 0;
    std::size_t pending_bytes_ = 0;
    std::map<std::size_t, JobFiles> files_;  // Accessed only on the write queue until wait() returns.
};

}  // namespace vml
