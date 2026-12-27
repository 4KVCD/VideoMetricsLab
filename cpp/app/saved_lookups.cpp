#include "saved_lookups.h"

#include <utility>

#include "window_helpers.h"

namespace vml::app {

SavedLookups::SavedLookups(Start start) : start_(std::move(start)) {}

std::vector<std::filesystem::path> SavedLookups::interrupt() {
    ++generation_;
    std::vector<std::filesystem::path> asked;
    for (std::optional<Running>* running : {&lookup_, &stream_check_}) {
        if (*running) {
            (*running)->cancel.cancel();  // Completion callback will arrive later and be ignored as stale
            asked.insert(asked.end(), (*running)->paths.begin(), (*running)->paths.end());
            running->reset();
        }
    }
    return asked;
}

void SavedLookups::look_up(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths, LookupAnswers answers,
                           Ended ended) {
    answers.stream_check_wanted = [this, generation = generation_](const QString& path) {
        if (generation == generation_) {
            due_.push_back(path_of(path));
        }
    };
    lookup_ = start(std::move(lookup), std::move(paths), std::move(answers),
                    [this, ended = std::move(ended)](int number) { finished(lookup_, number, ended); });
}

std::vector<std::filesystem::path> SavedLookups::take_stream_check_due() { return std::exchange(due_, {}); }

void SavedLookups::check_streams(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths,
                                 LookupAnswers answers, Ended ended) {
    stream_check_ = start(std::move(lookup), std::move(paths), std::move(answers),
                          [this, ended = std::move(ended)](int number) { finished(stream_check_, number, ended); });
}

void SavedLookups::cancel_stream_check() {
    if (stream_check_) {
        stream_check_->cancel.cancel();  // Completion callback will arrive later and be ignored as stale
        stream_check_.reset();
    }
    due_.clear();
}

LookupAnswers SavedLookups::current_only(LookupAnswers answers) {
    // Gate each answer callback on the generation active when the lookup was started.
    const auto only_current = [this, generation = generation_](auto answer) -> decltype(answer) {
        if (!answer) {
            return answer;
        }
        return [this, generation, answer = std::move(answer)](auto&& given) {
            if (generation == generation_) {
                answer(std::forward<decltype(given)>(given));
            }
        };
    };
    answers.saved_found = only_current(std::move(answers.saved_found));
    answers.other_displays_found = only_current(std::move(answers.other_displays_found));
    answers.stream_check_started = only_current(std::move(answers.stream_check_started));
    return answers;
}

SavedLookups::Running SavedLookups::start(SavedScoresLookup lookup, std::vector<std::filesystem::path> paths,
                                          LookupAnswers answers, std::function<void(int number)> finished) {
    const int number = next_number_++;
    CancelToken cancel = start_(std::move(lookup), current_only(std::move(answers)),
                                [finished = std::move(finished), number] { finished(number); });
    return {number, std::move(cancel), std::move(paths)};
}

void SavedLookups::finished(std::optional<Running>& running, int number, const Ended& ended) {
    // Clear active state before invoking `ended` (which may start a new lookup).
    const bool current = running && running->number == number;
    if (current) {
        running.reset();
    }
    ended(current);
}

}  // namespace vml::app
