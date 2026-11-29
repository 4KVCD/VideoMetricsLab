// The window's lookups of saved scores, as far as which are under way and
// whose answers still apply: the rules that keep a lookup's answers from
// landing on rows that have since changed. The window builds each lookup's
// queries (they read the rows and settings) and acts on its answers
// (main_window_saved_scores.cpp).
//
// Two kinds of lookup, at most one of each under way: the rows' lookup, and
// the stream check, which reads whole test streams for the rows only that
// can tell for a remux of a saved encode (those the lookup said are "due"),
// once the lookup has ended. Each is a task whose end comes even when it is
// cancelled.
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
    // Starts `lookup` as a task with `answers`; `finished` runs on the
    // window's thread after its last answer, cancelled or not.
    using Start =
        std::function<CancelToken(SavedScoresLookup lookup, LookupAnswers answers, std::function<void()> finished)>;
    // A lookup's end: `was_current` when it is the lookup (or stream check)
    // under way, not one interrupted. Called after this class has taken the
    // end in, so it may start the next lookup.
    using Ended = std::function<void(bool was_current)>;

    explicit SavedLookups(Start start);

    // Cancels the lookup and the stream check under way, and refuses every
    // answer still to come from the lookups started until now, even with
    // nothing under way (a row's saved scores just forgotten must not come
    // back). Returns the rows whose
    // answers it refused, to be asked again: those the lookup was asked
    // about and those the stream check reads. The rows due a stream check
    // stay due.
    std::vector<std::filesystem::path> interrupt();

    // Starts the lookup of the rows `paths` (those `lookup` was built from);
    // none may be under way (interrupt() first). The rows it says are due a
    // stream check are kept for take_stream_check_due().
    void look_up(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths, LookupAnswers answers,
                 Ended ended);
    bool looking_up() const { return lookup_.has_value(); }

    bool stream_check_due() const { return !due_.empty(); }
    std::vector<std::filesystem::path> take_stream_check_due();
    // Starts the stream check of the rows `paths`. Its answers complete the
    // lookup's, and are refused after the next interrupt() as theirs are.
    void check_streams(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths, LookupAnswers answers,
                       Ended ended);
    bool stream_checking() const { return stream_check_.has_value(); }
    // Stops the stream check under way, and forgets the rows due one: a run
    // calculates them instead.
    void cancel_stream_check();

private:
    // A lookup under way: its number, by which its end is known, its cancel,
    // and the rows it was asked about.
    struct Running {
        int number = 0;
        CancelToken cancel;
        std::vector<std::filesystem::path> paths;
    };

    // `answers` passed on only while no interrupt() has come since.
    LookupAnswers current_only(LookupAnswers answers);
    Running start(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths, LookupAnswers answers,
                  std::function<void(int number)> finished);
    // The end of the lookup numbered `number`, of the kind `running` holds.
    void finished(std::optional<Running>& running, int number, const Ended& ended);

    Start start_;
    std::optional<Running> lookup_;
    std::optional<Running> stream_check_;
    std::vector<std::filesystem::path> due_;
    int next_number_ = 0;
    int generation_ = 0;  // raised by each interrupt(); answers carry the one they were asked under
};

}  // namespace vml::app
