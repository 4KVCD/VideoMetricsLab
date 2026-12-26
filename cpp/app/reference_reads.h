#pragma once

#include "window_reads.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <utility>

namespace vml::app {

// Only the current request may change the window, even when the same file is selected twice.
class ReferenceReads {
public:
    struct Read {
        std::filesystem::path path;
        std::optional<int> batch{};
        bool read = false;
        bool lane_done = false;
    };
    using Ticket = std::shared_ptr<Read>;

    Ticket begin(const std::filesystem::path& path) {
        current_ = std::make_shared<Read>(Read{path});
        return current_;
    }
    Ticket retire() { return std::exchange(current_, {}); }
    bool owns(const Ticket& ticket) const { return ticket && ticket == current_; }
    // Invalidate before invoking cancellation. A synchronous completion from
    // the cancelled reader must not be able to publish its old reference.
    template<class Cancel>
    void cancel(Cancel stop) {
        if (auto previous = retire()) stop(previous->batch);
    }

    template<class Start, class Cancel>
    void replace(const std::filesystem::path& path, Start start, Cancel stop, ReadAnswers handlers,
                 std::function<void()> retired_lane) {
        cancel(stop);
        const auto ticket = begin(path);
        try {
            const int batch = start(ReadAnswers{
                .probed = [this, ticket, publish = std::move(handlers.probed)](const Probed& result) {
                    if (!owns(ticket) || ticket->read) return;
                    ticket->read = true;
                    publish(result);
                },
                .lane_probed = [this, ticket, finish = std::move(handlers.lane_probed),
                                stale = std::move(retired_lane)] {
                    if (ticket->lane_done) return;
                    ticket->lane_done = true;
                    ticket->read = true;
                    if (owns(ticket)) finish();
                    else stale();
                },
                .rate_estimated = [this, ticket, update = std::move(handlers.rate_estimated)](const RateEstimated& rate) {
                    if (owns(ticket) && update) update(rate);
                },
                .finished = std::move(handlers.finished)});
            if (owns(ticket)) ticket->batch = batch;
            else stop(batch);  // A synchronous handler reselected the source.
        } catch (...) {
            if (owns(ticket)) retire();
            throw;
        }
    }

    bool reading() const { return current_ && !current_->read; }
    const Ticket& current() const { return current_; }

private:
    Ticket current_;
};

}  // namespace vml::app
