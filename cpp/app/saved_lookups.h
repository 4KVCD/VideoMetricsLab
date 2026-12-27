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
#include <memory>
#include <optional>
#include <vector>

#include "vml/cancel.h"
#include "window_reads.h"

namespace vml::app {

class SavedLookups {
public:
    using Request = std::shared_ptr<const SavedScoresLookup>;
    using Start = std::function<CancelToken(Request, LookupAnswers, std::function<void()> finished)>;
    // Even a cancelled task reports completion so that the lane can retire it.
    using Ended = std::function<void(bool was_current)>;

    explicit SavedLookups(Start start);

    // Return all unfinished rows, including deferred remux checks, for rescheduling.
    std::vector<std::filesystem::path> interrupt();
    void look_up(SavedScoresLookup lookup, LookupAnswers answers, Ended ended);
    bool looking_up() const { return lookup_.request != nullptr; }
    bool stream_checking() const { return stream_check_.request != nullptr; }
    bool stream_check_due() const { return !due_.empty(); }
    std::vector<std::filesystem::path> take_stream_check_due();
    void cancel_stream_check();

private:
    struct Running {
        Request request;
        std::optional<CancelToken> cancel;
    };
    Start start_;
    Running lookup_;
    Running stream_check_;
    std::vector<std::filesystem::path> due_;
};

}  // namespace vml::app
