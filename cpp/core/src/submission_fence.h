#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

namespace vml {

// A decoder owns its ordinary output slots. If it writes into our Vulkan
// buffers, the fence owns the pair until the GPU has finished reading it.
template<class Stream>
struct SubmissionFence {
    Stream* source = nullptr;
    Stream* test = nullptr;

    explicit operator bool() const { return active_.has_value(); }

    void redirect(std::uint64_t front, std::uint64_t back, std::uint64_t offset, std::uint64_t bytes) {
        if (!source || !test || binding_ != Binding::copied || !front || !back || !offset || bytes <= offset)
            throw std::logic_error("Invalid decoder slot binding");
        // Even a partial bind must stop both feeders before freeing either import.
        binding_ = Binding::redirecting;
        source->set_output_slots(front, back, offset);
        test->set_output_slots(front + offset, back + offset, bytes - offset);
        binding_ = Binding::shared;
    }

    bool shared() const {
        if (binding_ == Binding::redirecting)
            throw std::logic_error("Incomplete decoder slot binding");
        return binding_ == Binding::shared;
    }

    unsigned shared_slot(int left, int right) const {
        if (left != right || left < 0 || left > 1 || active_ == static_cast<unsigned>(left))
            throw std::runtime_error("Unexpected shared decoder slot order");
        return static_cast<unsigned>(left);
    }

    template<class Submit>
    void submit(unsigned slot, Submit enqueue) {
        if (active_) throw std::logic_error("Unfinished structural submission");
        enqueue();
        active_ = slot;
    }

    template<class Wait>
    std::optional<unsigned> complete(Wait wait) {
        if (!active_) return {};
        wait();  // A failed wait must never return a decoder slot.
        const auto done = std::exchange(active_, std::nullopt);
        if (binding_ == Binding::shared) {
            source->release(static_cast<int>(*done));
            test->release(static_cast<int>(*done));
        }
        return done;
    }

    bool stop() {
        if (binding_ == Binding::copied) return true;
        const bool left = source->stop_feeder();
        const bool right = test->stop_feeder();
        return left && right;
    }

private:
    std::optional<unsigned> active_;
    enum class Binding { copied, redirecting, shared } binding_ = Binding::copied;
};

// The caller returns complete pairs after copying, scoring or a fence wait.
// Only an unmatched source picture is always safe to return immediately.
template<class Stream, class Cancel>
std::optional<std::pair<int, int>> next_slots(Stream& a, Stream& b, const Cancel& cancel) {
    const auto left = a.next(cancel);
    if (!left) return {};
    if (const auto right = b.next(cancel))
        return std::pair{left->slot, right->slot};
    a.release(left->slot);
    return {};
}

// Shared buffers alternate by parity. Copying is required for skipped
// pictures or independently phased starts, even on a shareable device.
inline bool synchronized_slots(int step, long long source, long long test) {
    return step == 1 && (source & 1) == (test & 1);
}

}  // namespace vml
