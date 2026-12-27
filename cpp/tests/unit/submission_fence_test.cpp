#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "submission_fence.h"
#include "structural_policy.h"

namespace vml {
namespace {
using namespace structural_policy;

constexpr Adapter unknown{"unknown", false, true, 24ull << 30};
constexpr Adapter apple_small{"Apple M1 Pro", true, false, 8ull << 30};
constexpr Adapter apple_large{"Apple M1 Pro", true, false, 16ull << 30};
constexpr Adapter rtx3070{"NVIDIA GeForce RTX 3070", false, true, 0};
constexpr Adapter rtx5090{"NVIDIA GeForce RTX 5090", false, true, 0};

constexpr auto plan_4k(Adapter adapter, bool yuv, unsigned threads = 8,
                       StructuralUpload mode = StructuralUpload::automatic) {
    struct Plan { UploadPolicy upload; SlotPlan slots; };
    const auto upload = upload_policy(adapter, 3840, 2160, threads, mode, yuv);
    return Plan{upload, slot_plan(adapter, upload, mode, 3840, 2160)};
}

static_assert(plan_4k(apple_small, false).slots == SlotPlan::single);
static_assert(plan_4k(apple_large, false).slots == SlotPlan::opportunistic);
static_assert(plan_4k(apple_large, false, 8, StructuralUpload::direct).slots == SlotPlan::single);
static_assert(plan_4k(rtx3070, false).upload.staged);
static_assert(plan_4k(rtx5090, false).upload.concurrent);
static_assert(!plan_4k(rtx5090, false, 7).upload.concurrent);
constexpr auto apple_yuv = plan_4k(apple_large, true);
constexpr auto rtx_yuv = plan_4k(rtx3070, true);
static_assert(!apple_yuv.upload.staged && apple_yuv.slots == SlotPlan::mandatory);
static_assert(!rtx_yuv.upload.staged && rtx_yuv.slots == SlotPlan::mandatory);

static_assert(upload_policy(unknown, 1920, 1080, 4, StructuralUpload::staged, false).staged);
constexpr auto unknown_auto = plan_4k(unknown, false, 16);
static_assert(!unknown_auto.upload.pipeline && !unknown_auto.upload.concurrent && !unknown_auto.upload.staged &&
              !unknown_auto.upload.overlap && unknown_auto.slots == SlotPlan::single);
static_assert(plan_4k(unknown, true, 16).slots == SlotPlan::mandatory);

struct Stream {
    struct Frame { int slot; };
    int length = 2;
    int index = 0;
    bool fails = false;
    bool detached = false;
    bool stopped = false;
    std::vector<int> released{};
    std::optional<Frame> next(bool) {
        if (index == length) return {};
        return Frame{index++};
    }
    void set_output_slots(std::uint64_t, std::uint64_t, std::uint64_t) const {
        if (fails) throw std::runtime_error("bind failed");
    }
    void release(int slot) { released.push_back(slot); }
    bool stop_feeder() {
        stopped = true;
        return !detached;
    }
};
}  // namespace

TEST(SubmissionFence, OnlyConfirmedWorkRecyclesAndOnlyOnce) {
    Stream a, b;
    SubmissionFence<Stream> flight;
    flight.source = &a;
    flight.test = &b;
    flight.redirect(100, 200, 50, 100);
    const auto fails = [] { throw std::runtime_error("queue unavailable"); };
    EXPECT_THROW(flight.submit(0, fails), std::runtime_error);
    EXPECT_FALSE(flight.complete(fails));
    flight.submit(flight.shared_slot(1, 1), [] {});
    EXPECT_THROW(flight.shared_slot(1, 0), std::runtime_error);
    EXPECT_THROW(flight.shared_slot(1, 1), std::runtime_error);
    EXPECT_THROW(flight.complete(fails), std::runtime_error);
    EXPECT_THROW(flight.submit(0, [] {}), std::logic_error);
    EXPECT_EQ(flight.complete([&] { EXPECT_TRUE(a.released.empty() && b.released.empty()); }), 1U);
    flight.submit(flight.shared_slot(0, 0), [] {});
    EXPECT_EQ(flight.complete([] {}), 0U);
    EXPECT_FALSE(flight.complete(fails));
    EXPECT_EQ(a.released, (std::vector<int>{1, 0}));
    EXPECT_EQ(b.released, a.released);
}

TEST(SubmissionFence, PartialBindingAndCancellationKeepBothImportsAlive) {
    for (bool fail_bind : {true, false}) {
        Stream a, b;
        a.detached = true;
        b.fails = fail_bind;
        SubmissionFence<Stream> flight;
        flight.source = &a;
        flight.test = &b;
        if (fail_bind) {
            EXPECT_THROW(flight.redirect(100, 200, 50, 100), std::runtime_error);
            EXPECT_THROW(flight.shared(), std::logic_error);
        } else {
            flight.redirect(100, 200, 50, 100);
            flight.submit(0, [] {});
        }
        EXPECT_FALSE(flight.stop());
        EXPECT_TRUE(a.stopped && b.stopped);
        EXPECT_TRUE(a.released.empty() && b.released.empty());
    }
}

TEST(SubmissionFence, ShorterStreamReturnsOnlyUnsubmittedSlotsUntilDrain) {
    for (bool left_short : {false, true}) {
        Stream a{left_short ? 1 : 2}, b{left_short ? 2 : 1};
        SubmissionFence<Stream> flight;
        flight.source = &a;
        flight.test = &b;
        flight.redirect(100, 200, 50, 100);
        const auto pair = next_slots(a, b, false);
        ASSERT_TRUE(pair);
        flight.submit(flight.shared_slot(pair->first, pair->second), [] {});
        EXPECT_FALSE(next_slots(a, b, false));
        EXPECT_TRUE(b.released.empty());
        EXPECT_EQ(a.released, left_short ? std::vector<int>{} : std::vector<int>{1});
        flight.complete([] {});
        EXPECT_EQ(a.released.size(), left_short ? 1U : 2U);
        EXPECT_EQ(b.released, std::vector<int>{0});
    }
}

TEST(SubmissionFence, CopiedInputsRemainUnderCallerControl) {
    Stream a, b;
    SubmissionFence<Stream> flight;
    flight.source = &a;
    flight.test = &b;
    flight.submit(1, [] {});
    EXPECT_EQ(flight.complete([] {}), 1U);
    EXPECT_TRUE(flight.stop());
    EXPECT_FALSE(a.stopped || b.stopped);
    EXPECT_TRUE(a.released.empty() && b.released.empty());
}

TEST(SubmissionFence, IndependentSkipsCannotBindAlternatingSlots) {
    EXPECT_TRUE(synchronized_slots(1, 3, 1));
    EXPECT_FALSE(synchronized_slots(1, 3, 2));
    EXPECT_FALSE(synchronized_slots(7, 0, 0));
}

}  // namespace vml
