// Software-decoded pictures uploaded to the native Video Compare presenter.
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "ffmpeg_runtime.h"
#include "yuv_upload.h"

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

TEST(NativeUpload, ConvertedPicturesKeepTheirRangeAndUseThePresentationMatrix) {
    using namespace vml::app;
    if (const auto problem = load_ffmpeg_libraries()) {
        GTEST_SKIP() << *problem;
    }
    OwnedFrame source(av_frame_alloc());
    ASSERT_TRUE(source);
    source->width = 32;
    source->height = 16;
    source->format = AV_PIX_FMT_YUVJ444P;
    ASSERT_EQ(av_frame_get_buffer(source.get(), 0), 0);
    for (int y = 0; y < source->height; ++y) {
        std::memset(source->data[0] + y * source->linesize[0], y < 8 ? 0 : 255, source->width);
        for (int plane : {1, 2}) {
            std::memset(source->data[plane] + y * source->linesize[plane], 128, source->width);
        }
    }
    OwnedScaler converter;
    EXPECT_TRUE(upload_colour(*source).full_range);
    const auto levels = converted_to_420(converter, *source, false, upload_colour(*source));
    ASSERT_TRUE(levels);
    EXPECT_EQ(levels->data[0][0], 0);
    EXPECT_EQ(levels->data[0][12 * levels->linesize[0]], 255);

    // External decoders lend their planes without an AVBufferRef. Keep
    // full-range 10-bit samples when packing a 4:4:4 picture into P010.
    av_frame_unref(source.get());
    source->format = AV_PIX_FMT_YUV444P10LE;
    source->width = 32;
    source->height = 16;
    source->color_range = AVCOL_RANGE_JPEG;
    alignas(64) std::array<std::uint16_t, 32 * 16> white;
    alignas(64) std::array<std::uint16_t, 32 * 16> neutral;
    white.fill(1023);
    neutral.fill(512);
    for (int plane = 0; plane < 3; ++plane) {
        source->data[plane] = reinterpret_cast<std::uint8_t*>(plane == 0 ? white.data() : neutral.data());
        source->linesize[plane] = 64;
    }
    const auto deep = converted_to_420(converter, *source, true, upload_colour(*source));
    ASSERT_TRUE(deep);
    EXPECT_EQ(deep->format, AV_PIX_FMT_P010LE);
    EXPECT_EQ(*reinterpret_cast<const std::uint16_t*>(deep->data[0]) >> 6, 1023);
    EXPECT_EQ(*reinterpret_cast<const std::uint16_t*>(deep->data[1]) >> 6, 512);

    // Solid red. Changing only the matrix must also change the luma.
    av_frame_unref(source.get());
    source->format = AV_PIX_FMT_RGB24;
    source->width = 32;
    source->height = 720;
    ASSERT_EQ(av_frame_get_buffer(source.get(), 0), 0);
    for (int y = 0; y < source->height; ++y) {
        auto* row = source->data[0] + y * source->linesize[0];
        for (int x = 0; x < source->width; ++x) {
            row[3 * x] = 255;
            row[3 * x + 1] = row[3 * x + 2] = 0;
        }
    }
    source->colorspace = AVCOL_SPC_RGB;
    EXPECT_EQ(upload_colour(*source).matrix, vml::YuvMatrix::bt709);
    EXPECT_FALSE(upload_colour(*source).full_range);
    const auto hd = converted_to_420(converter, *source, false, upload_colour(*source));
    ASSERT_TRUE(hd);
    EXPECT_NEAR(hd->data[0][0], 63, 1);  // 16 + 219 * 0.2126
    source->colorspace = AVCOL_SPC_SMPTE170M;
    EXPECT_EQ(upload_colour(*source).matrix, vml::YuvMatrix::bt601);
    const auto sd = converted_to_420(converter, *source, false, upload_colour(*source));
    ASSERT_TRUE(sd);
    EXPECT_NEAR(sd->data[0][0], 81, 1);  // 16 + 219 * 0.299
}

}  // namespace
