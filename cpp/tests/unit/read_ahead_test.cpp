// Reading ahead on a thread of its own (read_ahead.h): what is read comes in order, the end after it, and closing never
// waits for more than the read under way.
#include "read_ahead.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <semaphore>
#include <thread>
#include <vector>

namespace vml::frames_parts {

TEST(ReadAhead, GivesEveryItemInOrderThenTheEnd) {
    std::array<int, 2> slots{};
    int count = 0;
    ReadAhead<int> ahead(slots, [&count](int& item) {
        item = ++count;
        return count <= 50 ? 0 : -7;
    });
    int item = 0;
    std::vector<int> taken;
    int result = 0;
    while ((result = ahead.take(item)) >= 0) {
        taken.push_back(item);
    }
    EXPECT_EQ(result, -7);
    EXPECT_EQ(ahead.take(item), -7);
    ASSERT_EQ(taken.size(), 50u);
    for (int i = 0; i < 50; ++i) {
        EXPECT_EQ(taken[static_cast<std::size_t>(i)], i + 1);
    }
}

TEST(ReadAhead, ReadsNoFurtherThanItsSlotsAndNotBeforeTheFirstTake) {
    std::array<int, 2> slots{};
    std::atomic<int> reads{0};
    std::counting_semaphore<8> read{0};
    ReadAhead<int> ahead(slots, [&](int& item) {
        item = ++reads;
        read.release();
        return 0;
    });
    EXPECT_EQ(reads, 0);
    int item = 0;
    ASSERT_EQ(ahead.take(item), 0);
    for (int i = 0; i < 3; ++i) {
        read.acquire();  // The one taken and the two ahead of it.
    }
    ahead.join();  // With every slot full.
    EXPECT_EQ(reads, 3);
    EXPECT_LT(ahead.take(item), 0);
}

TEST(ReadAhead, CancellingEndsAWaitWhileAReadHangs) {
    std::array<int, 2> slots{};
    std::binary_semaphore reading{0};
    std::binary_semaphore hanging{0};
    ReadAhead<int> ahead(slots, [&](int&) {
        reading.release();
        hanging.acquire();
        return 0;
    });
    std::atomic<int> result{0};
    std::thread taker([&] {
        int item = 0;
        result = ahead.take(item);
    });
    reading.acquire();
    ahead.cancel();
    taker.join();  // Returned although the read has not.
    EXPECT_LT(result, 0);
    hanging.release();
    ahead.join();
}

}  // namespace vml::frames_parts
