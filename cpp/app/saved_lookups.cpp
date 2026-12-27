#include "saved_lookups.h"

#include <utility>

namespace vml::app {

SavedLookups::SavedLookups(Start start) : start_(std::move(start)) {}

std::vector<std::filesystem::path> SavedLookups::interrupt() {
    // Retire both requests before cancellation can deliver a completion.
    auto primary = std::exchange(lookup_, {});
    auto stream = std::exchange(stream_check_, {});
    auto asked = take_stream_check_due();
    for (auto* running : {&primary, &stream}) {
        if (running->request) {
            for (const auto& row : running->request->rows) asked.push_back(row.path);
        }
        if (running->cancel) running->cancel->cancel();
    }
    return asked;
}

std::vector<std::filesystem::path> SavedLookups::take_stream_check_due() { return std::exchange(due_, {}); }

void SavedLookups::cancel_stream_check() {
    due_.clear();
    auto stream = std::exchange(stream_check_, {});
    if (stream.cancel) stream.cancel->cancel();
}

void SavedLookups::look_up(SavedScoresLookup lookup, LookupAnswers answers, Ended ended) {
    auto& active = lookup.whole_streams ? stream_check_ : lookup_;
    if (!lookup.whole_streams) {
        answers.stream_check_wanted = [this](const std::filesystem::path& path) { due_.push_back(path); };
    }
    auto request = std::make_shared<const SavedScoresLookup>(std::move(lookup));
    const auto current = [&active, request] { return active.request == request; };
    const auto guard = [current](auto& answer) {
        if (answer) {
            answer = [current, call = std::move(answer)](auto&& value) {
                if (current()) call(std::forward<decltype(value)>(value));
            };
        }
    };
    guard(answers.saved_found);
    guard(answers.other_displays_found);
    guard(answers.stream_check_started);
    guard(answers.stream_check_wanted);

    // A synchronous answer or completion may already have started the next lookup.
    active = {request, std::nullopt};
    try {
        auto cancel = start_(request, std::move(answers), [&active, current, ended = std::move(ended)]() mutable {
            const bool accepted = current();
            if (accepted) active = {};
            if (auto once = std::exchange(ended, {})) once(accepted);
        });
        if (current()) active.cancel = std::move(cancel);
        else cancel.cancel();
    } catch (...) {
        if (current()) active = {};
        throw;
    }
}

}  // namespace vml::app
