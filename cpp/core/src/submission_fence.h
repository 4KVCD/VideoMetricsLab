#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

namespace vml {

// One compute submission may be outstanding. Only a successful queue submit
// arms the fence. Failed waits and abandonment never return decoder storage.
class SubmissionFence {
public:
    explicit operator bool() const { return slot_.has_value(); }

    template<class Submit>
    void submit(unsigned slot, Submit enqueue) {
        if (slot_) throw std::logic_error("Unfinished structural submission");
        enqueue();
        slot_ = slot;
    }

    template<class Wait, class Recycle>
    std::optional<unsigned> complete(Wait wait, Recycle recycle) {
        if (!slot_) return {};
        wait();
        const auto done = slot_;
        slot_.reset();
        recycle(*done);
        return done;
    }

private:
    std::optional<unsigned> slot_;
};

// A decoder may retain a redirected output even if binding its partner
// throws. From the first bind until both feeders stop, storage belongs to
// the pair. A detached feeder forbids freeing the imports.
template<class Stream>
class SharedDecoderSlots {
public:
    void bind(Stream& source, Stream& test, std::uint64_t front, std::uint64_t back,
              std::uint64_t offset, std::uint64_t bytes) {
        if (source_ || !front || !back || bytes <= offset)
            throw std::logic_error("Invalid decoder slot binding");
        source_ = &source;
        test_ = &test;
        source_->set_output_slots(front, back, offset);
        test_->set_output_slots(front + offset, back + offset, bytes - offset);
        bound_ = true;
    }

    bool bound() const { return bound_; }

    void completed(unsigned slot) {
        if (!bound_) return;
        source_->release(static_cast<int>(slot));
        test_->release(static_cast<int>(slot));
    }

    bool stop() {
        if (!source_) return true;
        const bool source_done = source_->stop_feeder();
        const bool test_done = test_->stop_feeder();
        return source_done && test_done;
    }

private:
    Stream* source_ = nullptr;
    Stream* test_ = nullptr;
    bool bound_ = false;
};

// A successful direct submission transfers both slots to the fence. An
// unmatched picture has never been submitted and can be returned immediately.
// If submission throws, teardown stops both feeders before freeing imports.
template<class Stream, class Cancel, class Submit>
bool submit_next_pair(Stream& a, Stream& b, const Cancel& cancel, bool direct, Submit submit) {
    const auto left = a.next(cancel);
    if (!left) return false;
    const auto right = b.next(cancel);
    if (!right) {
        a.release(left->slot);
        return false;
    }
    submit(left->slot, right->slot);
    if (!direct) {
        a.release(left->slot);
        b.release(right->slot);
    }
    return true;
}

// Shared buffers alternate by parity. Copying is required for skipped
// pictures or independently phased starts, even on a shareable device.
inline bool synchronized_slots(int step, long long source, long long test) {
    return step == 1 && (source & 1) == (test & 1);
}

}  // namespace vml
