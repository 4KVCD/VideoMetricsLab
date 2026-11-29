#include "vml/metric_availability.h"

#include <gtest/gtest.h>

namespace vml {
namespace {

using Why = MetricUnavailable::Why;

bool any_gpu(VshipBuild) { return true; }
bool no_gpu(VshipBuild) { return false; }

VideoInfo video(const std::string& transfer) {
    VideoInfo info;
    info.width = 3840;
    info.height = 2160;
    info.color_transfer = transfer;
    if (transfer == "smpte2084") {
        info.color_space = "bt2020nc";
        info.color_primaries = "bt2020";
    }
    return info;
}

std::optional<Why> why(std::string_view key, const VmafOptions& options, const VideoInfo* source, const VideoInfo* test,
                       bool (*vship_usable)(VshipBuild) = any_gpu) {
    const std::optional<MetricUnavailable> unavailable = metric_unavailable(key, options, source, test, vship_usable);
    return unavailable ? std::optional(unavailable->why) : std::nullopt;
}

}  // namespace

// CVVDP needs every frame and a GPU Vship can use; the videos say nothing of it.
TEST(MetricAvailability, CvvdpNeedsEveryFrameAndAGpu) {
    VmafOptions options;
    EXPECT_EQ(why("cvvdp", options, nullptr, nullptr), std::nullopt);
    EXPECT_EQ(why("cvvdp", options, nullptr, nullptr, no_gpu), Why::no_gpu);
    options.n_subsample = 2;
    EXPECT_EQ(why("cvvdp", options, nullptr, nullptr, no_gpu), Why::needs_every_frame);
}

// HDR VMAF of a pair that is not PQ says why in core's words; a PQ pair has
// it, but not in a resolution test; videos not read yet say nothing.
TEST(MetricAvailability, HdrVmafNeedsAPqPairOutsideResolutionTests) {
    VmafOptions options;
    const VideoInfo pq = video("smpte2084");
    const VideoInfo sdr = video("bt709");
    const std::optional<MetricUnavailable> refused = metric_unavailable("vmaf_hdr", options, &pq, &sdr, any_gpu);
    ASSERT_TRUE(refused);
    EXPECT_EQ(refused->why, Why::not_pq);
    EXPECT_EQ(refused->detail, "HDR VMAF scores PQ (HDR10) video only: the test video's transfer is bt709.");
    EXPECT_EQ(why("vmaf_hdr", options, &pq, &pq), std::nullopt);
    EXPECT_EQ(why("vmaf_hdr", options, nullptr, &sdr), std::nullopt);
    options.resample_test = resample_target_of_width(1280);
    EXPECT_EQ(why("vmaf_hdr", options, &pq, &pq), Why::resolution_test);
    EXPECT_EQ(why("vmaf_hdr", options, &sdr, &sdr), Why::not_pq);  // as any SDR pair
    EXPECT_EQ(why("psnr", options, &sdr, &sdr), std::nullopt);
}

}  // namespace vml
