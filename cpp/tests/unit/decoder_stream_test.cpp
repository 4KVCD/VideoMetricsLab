#include <gtest/gtest.h>

#include <algorithm>
#include <array>

#include "test_scopes.h"
#include "private_home.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/model_select.h"
#include "vml/size_changes.h"
#include "vml/temp_files.h"

namespace vml {
namespace {
class DecoderProcess : public ::testing::Test {
protected:
    TempFolder folder = TempFolder::make<std::runtime_error>("decoder-", "Packet stream");
    VideoInfo info;
    DecodePlan plan;

    static void SetUpTestSuite() {
        // The loader remembers its first library until process shutdown.
        static const vml::testing::PrivateHome home;
        ASSERT_EQ(_wputenv_s(L"VML_RESOURCES", std::filesystem::path(VML_SIM_ROOT).c_str()), 0);
    }
    void SetUp() override {
        ASSERT_EQ(resource_folder(), std::filesystem::path(VML_SIM_ROOT).make_preferred());
        ASSERT_TRUE(std::filesystem::is_regular_file(resource_folder() / "native/vpl_frames.dll"));
        info.path = folder.path() / "clock-grid.mov";
        test::write_fixture(info.path, "packet identity");
        info.codec_name = plan.codec = "av1";
        info.fps = 2;
        info.duration = 45;
        info.start_offset = 0.375;
        info.width = plan.width = plan.crop_w = 64;
        info.height = plan.height = plan.crop_h = 64;
        plan.luma_only = true;
    }

    GpuFrameStream open(int mode = 0) {
        // An explicit zero start selects the packet process. Both tools
        // point to the fixture which supplies the same 90 timestamps.
        return GpuFrameStream(info, plan, mode, 2, intel_decoder, VML_REPLY_TOOL, VML_REPLY_TOOL, false, 0.0);
    }
};

TEST_F(DecoderProcess, SkippingReturnsEverySlotAndStopsAtTheLastCompletePicture) {
    auto stream = open();
    stream.start();
    EXPECT_FALSE(stream.handover());
    EXPECT_EQ(stream.backend(), intel_decoder);
    ASSERT_TRUE(stream.skip(88, {}));
    const auto picture = stream.next({});
    ASSERT_TRUE(picture);
    EXPECT_EQ(picture->pts, 44375);
    EXPECT_EQ(picture->slot, 0);
    std::array<std::uint8_t, 4097> buffer{};
    EXPECT_THROW(stream.download(picture->slot, std::span(buffer).first(4095)), std::logic_error);
    stream.download(picture->slot, buffer);
    EXPECT_EQ(buffer.front(), 88);
    EXPECT_EQ(buffer[4095], 88);
    EXPECT_EQ(buffer.back(), 0);
    stream.release(picture->slot);
    EXPECT_FALSE(stream.skip(2, {}));
    stream.close();
    stream.close();
}

TEST_F(DecoderProcess, WideningPreservesTheLumaScaleAndLeavesPaddingAlone) {
    plan.bit_depth = 10;
    plan.shift = 6;
    plan.raised_to_12 = true;
    auto stream = open();
    stream.start();
    ASSERT_TRUE(stream.skip(3, {}));
    const auto picture = stream.next({});
    ASSERT_TRUE(picture);
    alignas(2) std::array<std::uint8_t, 8194> pixels{};
    stream.download(picture->slot, pixels);
    stream.release(picture->slot);
    for (int i = 0; i < 8192; i += 2) {
        ASSERT_EQ(pixels[i] + 256 * pixels[i + 1], (512 + 3) * 4);
    }
    EXPECT_EQ(pixels[8192], 0);
}

TEST_F(DecoderProcess, CancellationWinsEvenWhenPicturesAreWaiting) {
    auto stream = open();
    stream.start();
    CancelToken stop;
    stop.cancel();
    EXPECT_THROW(stream.next(stop), Cancelled);
    stream.close();
}
TEST_F(DecoderProcess, UnsupportedFileDoesNotDisqualifyTheDevice) {
    auto stream = open(2);
    stream.start();
    try {
        (void)stream.next({});
        FAIL() << "Decoder failure was swallowed";
    } catch (const GpuDecodeFailedError& error) {
        EXPECT_EQ(error.kind(), DecodeFailure::file_unsuited);
        EXPECT_EQ(error.backend(), intel_decoder);
    }
}
TEST_F(DecoderProcess, ChangingSizeNeedsRescaling) {
    auto stream = open(1);
    stream.start();
    EXPECT_THROW(stream.next({}), VideoSizeChanged);
}
TEST_F(DecoderProcess, ForeignTimestampCannotBeScored) {
    auto stream = open(3);
    stream.start();
    try {
        (void)stream.next({});
        FAIL() << "Accepted a picture whose timestamp skipped the first packet";
    } catch (const GpuDecodeFailedError& error) {
        EXPECT_EQ(error.backend(), intel_decoder);
        EXPECT_TRUE(error.gpu_decoder());
        EXPECT_EQ(error.kind(), DecodeFailure::other);
        const std::string_view why(error.what());
        EXPECT_NE(why.find("0 pictures"), std::string_view::npos) << why;
        EXPECT_NE(why.find("1 packet"), std::string_view::npos) << why;
    }
}
TEST_F(DecoderProcess, RefusalBeforeStartAllowsAnotherDecoder) {
    try {
        (void)open(4);
        FAIL() << "Unsupported pictures must be refused";
    } catch (const GpuDecodeUnavailableError& error) {
        EXPECT_NE(std::string_view(error.what()).find("unsupported picture"), std::string_view::npos);
    }
}
}  // namespace
}  // namespace vml
