#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "submission_fence.h"

namespace vml {

TEST(SubmissionFence, OnlyConfirmedWorkRecyclesAndOnlyOnce) {
    SubmissionFence flight;
    std::vector<unsigned> released;
    const auto recycle = [&](unsigned slot) { released.push_back(slot); };
    const auto fails = [] { throw std::runtime_error("queue unavailable"); };
    EXPECT_THROW(flight.submit(0, fails), std::runtime_error);
    EXPECT_FALSE(flight.complete(fails, recycle));
    flight.submit(1, [] {});
    EXPECT_THROW(flight.complete(fails, recycle), std::runtime_error);
    EXPECT_THROW(flight.submit(0, [] {}), std::logic_error);
    EXPECT_TRUE(released.empty());
    EXPECT_EQ(flight.complete([&] { EXPECT_TRUE(released.empty()); }, recycle), 1U);
    flight.submit(0, [] {});
    EXPECT_EQ(flight.complete([] {}, recycle), 0U);
    EXPECT_FALSE(flight.complete(fails, recycle));
    EXPECT_EQ(released, (std::vector<unsigned>{1, 0}));
}

TEST(SubmissionFence, PartialBindingAndCancellationKeepBothImportsAlive) {
    struct Fake {
        bool fails = false;
        bool detached = false;
        bool stopped = false;
        int releases = 0;
        void set_output_slots(std::uint64_t, std::uint64_t, std::uint64_t) const {
            if (fails) throw std::runtime_error("bind failed");
        }
        void release(int) { ++releases; }
        bool stop_feeder() {
            stopped = true;
            return !detached;
        }
    };
    Fake a, b;
    SharedDecoderSlots<Fake> pair;
    b.fails = true;
    EXPECT_THROW(pair.bind(a, b, 100, 200, 50, 100), std::runtime_error);
    EXPECT_FALSE(pair.bound());
    EXPECT_TRUE(pair.stop());
    EXPECT_TRUE(a.stopped && b.stopped);
    a = b = Fake{};
    a.detached = true;
    SharedDecoderSlots<Fake> bound;
    bound.bind(a, b, 100, 200, 50, 100);
    {
        SubmissionFence pending;
        pending.submit(0, [] {});
        // Cancellation abandons the pending slot without returning it.
    }
    EXPECT_FALSE(bound.stop());
    EXPECT_TRUE(a.stopped && b.stopped);
    EXPECT_EQ(a.releases + b.releases, 0);
}

TEST(SubmissionFence, IndependentSkipsCannotBindAlternatingSlots) {
    EXPECT_TRUE(synchronized_slots(1, 3, 1));
    EXPECT_FALSE(synchronized_slots(1, 3, 2));
    EXPECT_FALSE(synchronized_slots(7, 0, 0));
}

}  // namespace vml
