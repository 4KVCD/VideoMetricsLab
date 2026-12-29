#ifdef _WIN32
#include <gtest/gtest.h>

#include "test_scopes.h"
#include "vml/direct_builtin.h"
#include "vml/temp_files.h"
#include "vml/isolated.h"

namespace vml {
namespace {
// Exercise the public CPU runner with two controlled picture pipes. An
// identical pair is followed by a luminance inversion at the next sample.
void sampled_pictures(std::vector<std::string> keys, bool hdr = false) {
    auto folder = TempFolder::make<std::runtime_error>("picture-pipes-", "Picture pipes");
    ASSERT_FALSE(isolation_program());
    DirectMetricRequest request;
    request.environment.ffmpeg = request.environment.ffprobe = VML_REPLY_TOOL;
    auto& source = request.source;
    source.path = folder.path() / "original-patches.avi";
    source.width = source.height = 176;
    source.duration = 0.5;
    source.fps = 8;
    source.nb_frames = 4;
    source.pix_fmt = "yuv444p10le";
    source.codec_name = "mjpeg";
    source.color_range = "tv";
    source.color_primaries = hdr ? "bt2020" : "bt709";
    source.color_space = hdr ? "bt2020nc" : "bt709";
    source.color_transfer = hdr ? "smpte2084" : "bt709";
    request.distorted = source;
    request.distorted.path = folder.path() / "altered-patches.avi";
    test::write_fixture(source.path, "source");
    test::write_fixture(request.distorted.path, "encode");
    request.options.n_subsample = 2;
    request.options.n_threads = 2;
    request.options.devices.set_all(MetricDevice::cpu);
    request.options.gpu_decode = false;
    request.options.crop_mode = CropMode::none;

    const auto output = run_direct_builtin_task(request, keys, CropPair{}, {}, {}, {});
    EXPECT_TRUE(output.failures.empty());
    EXPECT_EQ(output.compared_frame_count, 4);
    for (const auto& key : keys) {
        SCOPED_TRACE(key);
        const auto* series = output.metrics.frame(key);
        ASSERT_NE(series, nullptr);
        EXPECT_EQ(series->frame, (std::vector<int>{0, 2}));
        EXPECT_EQ(series->time, (std::vector<double>{0, 0.25}));
        ASSERT_EQ(series->values.size(), 2u);
        const float identity = key == "hdr_psnr" ? 120.f : key == "ssimulacra2" ? 100.f :
                               key == "butteraugli" ? 0.f : 1.f;
        EXPECT_NEAR(series->values[0], identity, 1e-4);
        if (key == "butteraugli") {
            EXPECT_GT(series->values[1], identity);
        } else {
            EXPECT_LT(series->values[1], identity);
        }
    }
}
TEST(PicturePipes, LumaOnly) { sampled_pictures({"3ssim"}); }
TEST(PicturePipes, PqMetricsShareEverySelectedPicture) {
    sampled_pictures({"hdr_psnr", "hdr_ssim", "hdr_ms_ssim"}, true);
}
TEST(PicturePipes, PerceptualMetricsUseOppositeDirections) {
    sampled_pictures({"butteraugli", "ssimulacra2"});
}
}  // namespace
}  // namespace vml
#endif
