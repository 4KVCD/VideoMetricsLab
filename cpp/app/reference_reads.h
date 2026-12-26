#pragma once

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
    };
    using Ticket = std::shared_ptr<Read>;

    Ticket begin(const std::filesystem::path& path) {
        current_ = std::make_shared<Read>(Read{path});
        return current_;
    }
    Ticket retire() { return std::exchange(current_, {}); }
    bool owns(const Ticket& ticket) const { return ticket && ticket == current_; }
    bool accept(const Ticket& ticket) const {
        if (!owns(ticket)) return false;
        ticket->read = true;
        return true;
    }
    bool reading() const { return current_ && !current_->read; }
    const Ticket& current() const { return current_; }

private:
    Ticket current_;
};

}  // namespace vml::app
