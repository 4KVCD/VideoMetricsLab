#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "submission_fence.h"
#include "structural_policy.h"

namespace vml {
namespace {
using namespace structural_policy;

constexpr Adapter unknown{"unknown", false, true, 24ull << 30};
constexpr auto apple_small = Adapter{"Apple M1 Pro", true, false, 8ull << 30};
constexpr auto apple_large = Adapter{"Apple M1 Pro", true, false, 16ull << 30};
constexpr auto automatic_upload = StructuralUpload::automatic;
constexpr auto apple_mapped = upload_policy(apple_small, 3840, 2160, 8, automatic_upload, false);
constexpr auto apple_decoded = upload_policy(apple_large, 3840, 2160, 8, automatic_upload, true);
static_assert(slot_plan(apple_small, apple_mapped, automatic_upload, 3840, 2160) == SlotPlan::single);
static_assert(slot_plan(apple_large, apple_mapped, automatic_upload, 3840, 2160) == SlotPlan::opportunistic);
static_assert(slot_plan(apple_large, apple_decoded, automatic_upload, 3840, 2160) == SlotPlan::mandatory);
static_assert(slot_plan(apple_large, apple_mapped, StructuralUpload::direct, 3840, 2160) == SlotPlan::single);

static_assert(upload_policy({"NVIDIA GeForce RTX 3070", false, true, 0}, 3840, 2160, 8, StructuralUpload::automatic, false).staged);
static_assert(upload_policy({"NVIDIA GeForce RTX 5090", false, true, 0}, 3840, 2160, 8, StructuralUpload::automatic, false).concurrent);
static_assert(!upload_policy(apple_large, 3840, 2160, 8, StructuralUpload::automatic, true).staged);
static_assert(upload_policy(unknown, 1920, 1080, 4, StructuralUpload::staged, false).staged);

constexpr auto unknown_auto = upload_policy(unknown, 3840, 2160, 16, automatic_upload, false);
static_assert(!unknown_auto.pipeline && !unknown_auto.concurrent && !unknown_auto.staged && !unknown_auto.overlap);
static_assert(slot_plan(unknown, unknown_auto, automatic_upload, 3840, 2160) == SlotPlan::single);
static_assert(slot_plan(unknown, upload_policy(unknown, 3840, 2160, 16, automatic_upload, true),
                        automatic_upload, 3840, 2160) == SlotPlan::mandatory);
static_assert(!upload_policy({"NVIDIA GeForce RTX 5090", false, true, 0}, 3840, 2160, 7, automatic_upload, false)
                   .concurrent);
}  // namespace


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

TEST(SubmissionFence, ShorterStreamReturnsOnlyUnsubmittedSlotsUntilDrain) {
    struct Stream {
        struct Frame { int slot; };
        int length;
        int index = 0;
        std::vector<int> released{};
        std::optional<Frame> next(bool) {
            if (index == length) return {};
            return Frame{index++};
        }
        void release(int slot) { released.push_back(slot); }
    };
    for (bool left_short : {false, true}) {
        Stream a{left_short ? 1 : 2}, b{left_short ? 2 : 1};
        SubmissionFence pending;
        const auto submit = [&](int left, int right) {
            EXPECT_EQ(left, right);
            pending.submit(static_cast<unsigned>(left), [] {});
        };
        EXPECT_TRUE(submit_next_pair(a, b, false, true, submit));
        EXPECT_FALSE(submit_next_pair(a, b, false, true, submit));
        EXPECT_TRUE(b.released.empty());
        EXPECT_EQ(a.released, left_short ? std::vector<int>{} : std::vector<int>{1});
        pending.complete([] {}, [&](unsigned slot) {
            a.release(static_cast<int>(slot));
            b.release(static_cast<int>(slot));
        });
        EXPECT_EQ(a.released.size(), left_short ? 1U : 2U);
        EXPECT_EQ(b.released, std::vector<int>{0});
    }
    Stream a{1}, b{1};
    EXPECT_TRUE(submit_next_pair(a, b, false, false, [](int, int) {}));
    EXPECT_EQ(a.released, std::vector<int>{0});
    EXPECT_EQ(b.released, std::vector<int>{0});
}

TEST(SubmissionFence, IndependentSkipsCannotBindAlternatingSlots) {
    EXPECT_TRUE(synchronized_slots(1, 3, 1));
    EXPECT_FALSE(synchronized_slots(1, 3, 2));
    EXPECT_FALSE(synchronized_slots(7, 0, 0));
}

}  // namespace vml
