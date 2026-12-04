// A software-decoded picture of an odd size, written into NV12's or P010's
// even sizes, has its last column and row repeated into the one more each:
// nothing unwritten at its edge for Video Compare to draw or scale in.
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <vector>

#include "native_decoder.h"

namespace {

TEST(NativeUpload, AnOddSizedPicturesEdgeIsRepeatedIntoTheEvenSizes) {
    // 8 bits: a 3x3 picture in 4x4, the rest unwritten (0xEE).
    std::vector<std::uint8_t> luma(4 * 4, 0xEE);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 3; ++x) {
            luma[static_cast<std::size_t>(y * 4 + x)] = static_cast<std::uint8_t>(10 * y + x + 1);
        }
    }
    vml::app::fill_odd_edges(luma.data(), 4, 3, 3, 1);
    const std::vector<std::uint8_t> filled{1, 2, 3, 3, 11, 12, 13, 13, 21, 22, 23, 23, 21, 22, 23, 23};
    EXPECT_EQ(luma, filled);

    // 16 bits (P010): a 3x2 picture in 4x2, the row's pitch wider than it.
    std::vector<std::uint16_t> deep(6 * 2, 0xEEEE);
    const std::uint16_t row0[3] = {100, 200, 300};
    const std::uint16_t row1[3] = {400, 500, 600};
    std::memcpy(deep.data(), row0, sizeof(row0));
    std::memcpy(deep.data() + 6, row1, sizeof(row1));
    vml::app::fill_odd_edges(reinterpret_cast<std::uint8_t*>(deep.data()), 12, 3, 2, 2);
    EXPECT_EQ(deep[3], 300);
    EXPECT_EQ(deep[9], 600);
    EXPECT_EQ(deep[4], 0xEEEE);  // past the even size: untouched

    // 16 bits, odd both ways: a 1x3 picture in 2x4, rows 8 bytes apart. The
    // last row is copied whole (both samples), and nothing past it is touched.
    std::vector<std::uint16_t> tall(4 * 5, 0xEEEE);
    tall[0] = 7;
    tall[4] = 8;
    tall[8] = 9;
    vml::app::fill_odd_edges(reinterpret_cast<std::uint8_t*>(tall.data()), 8, 1, 3, 2);
    const std::vector<std::uint16_t> tall_filled{7, 7, 0xEEEE, 0xEEEE, 8, 8, 0xEEEE, 0xEEEE, 9, 9, 0xEEEE, 0xEEEE,
                                                 9, 9, 0xEEEE, 0xEEEE, 0xEEEE, 0xEEEE, 0xEEEE, 0xEEEE};
    EXPECT_EQ(tall, tall_filled);

    // Even sizes: nothing to fill, nothing touched.
    std::vector<std::uint8_t> even(4 * 2, 0xEE);
    even[0] = 1;
    vml::app::fill_odd_edges(even.data(), 4, 2, 2, 1);
    EXPECT_EQ(even[2], 0xEE);
}

}  // namespace
