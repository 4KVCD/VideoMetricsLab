// Tracks in-flight saved-score lookups and guards against stale callbacks landing on
// rows that changed since the lookup started. Query construction and result handling
// stay in MainWindow (main_window_saved_scores.cpp).
//
// Manages at most one primary lookup and one follow-up stream-hash check (for remuxed
// files flagged as "due" by the primary lookup). Every started task delivers its
// `finished` callback even when cancelled.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

#include "vml/cancel.h"
#include "window_reads.h"

namespace vml::app {

class SavedLookups {
public:
    // Launches `lookup` with `answers`; `finished` runs on the UI thread after the last answer.
    using Start =
        std::function<CancelToken(SavedScoresLookup lookup, LookupAnswers answers, std::function<void()> finished)>;
    // Invoked on completion after internal state is cleared (so it may start the next lookup);
    // `was_current` is false if the task was superseded by interrupt() or cancel_stream_check().
    using Ended = std::function<void(bool was_current)>;

    explicit SavedLookups(Start start);

    // Cancels any active lookup and stream check and bumps the generation so any queued
    // answers from earlier tasks are discarded (even if nothing is currently running).
    // Returns the row paths whose in-flight lookups were cancelled; `due_` paths are preserved.
    std::vector<std::filesystem::path> interrupt();

    // Starts a primary saved-score lookup for `paths` (call interrupt() first if one is active).
    // Collects rows needing stream-hash verification into `due_` for take_stream_check_due().
    void look_up(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths, LookupAnswers answers,
                 Ended ended);
    bool looking_up() const { return lookup_.has_value(); }

    bool stream_check_due() const { return !due_.empty(); }
    std::vector<std::filesystem::path> take_stream_check_due();
    // Starts the follow-up stream-hash check for `paths` under the current generation.
    void check_streams(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths, LookupAnswers answers,
                       Ended ended);
    bool stream_checking() const { return stream_check_.has_value(); }
    // Cancels any active stream check and clears queued `due_` paths (e.g. when a run starts).
    void cancel_stream_check();

private:
    // Metadata for an active lookup or stream-check task.
    struct Running {
        int number = 0;
        CancelToken cancel;
        std::vector<std::filesystem::path> paths;
    };

    // Wraps `answers` callbacks so they are ignored once `generation_` advances.
    LookupAnswers current_only(LookupAnswers answers);
    Running start(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths, LookupAnswers answers,
                  std::function<void(int number)> finished);
    // Handles task completion for `running`, matching `number` against the active slot.
    void finished(std::optional<Running>& running, int number, const Ended& ended);

    Start start_;
    std::optional<Running> lookup_;
    std::optional<Running> stream_check_;
    std::vector<std::filesystem::path> due_;
    int next_number_ = 0;
    int generation_ = 0;  // Incremented by interrupt(); guards against stale queued answers
};

}  // namespace vml::app
