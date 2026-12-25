#include "vml/memory_fit.h"

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <vector>

namespace vml {
namespace {

using Keys = std::vector<std::string>;

// VMAF with its U and V, PSNR, PSNR YUV with a plane, and three GPU metrics.
const Keys run_keys{"vmaf", "vmaf_yuv_u", "vmaf_yuv_v", "psnr", "psnr_yuv", "psnr_yuv_y", "cambi", "ms_ssim", "ciede2000"};

TEST(MemoryFitTest, HalvesKeepGroupsTogetherAndCpuMetricsFirstForTheGpu) {
    // For the GPU's memory: all six groups keep GPU memory, so they split evenly in half.
    const auto gpu = halve_metrics(run_keys, true);
    ASSERT_TRUE(gpu);
    EXPECT_EQ(gpu->first, (Keys{"vmaf", "vmaf_yuv_u", "vmaf_yuv_v", "psnr", "psnr_yuv", "psnr_yuv_y"}));
    EXPECT_EQ(gpu->second, (Keys{"cambi", "ms_ssim", "ciede2000"}));
    // For the PC's: all six groups halved, the planes with their metric.
    const auto ram = halve_metrics(run_keys, false);
    ASSERT_TRUE(ram);
    EXPECT_EQ(ram->first, (Keys{"vmaf", "vmaf_yuv_u", "vmaf_yuv_v", "psnr", "psnr_yuv", "psnr_yuv_y"}));
    EXPECT_EQ(ram->second, (Keys{"cambi", "ms_ssim", "ciede2000"}));
    // One group is not split; multiple GPU-memory groups are split.
    EXPECT_FALSE(halve_metrics({"psnr_yuv", "psnr_yuv_y"}, false));
    EXPECT_TRUE(halve_metrics({"vmaf", "psnr", "ssim"}, true));
}

TEST(MemoryWatchTest, ChecksTheFirstReportsAfterFramesAreScored) {
    std::optional<GpuMemory> gpu = GpuMemory{1000, 2000, 0};
    std::optional<unsigned long long> headroom = 8ull << 30;
    MemoryWatch watch(run_keys, [&gpu] { return gpu; }, [&headroom] { return headroom; });
    ASSERT_TRUE(watch.active());
    gpu->used = 3000;                // more than the budget...
    EXPECT_FALSE(watch.check(0));    // ...but the pass's first report is not checked
    EXPECT_FALSE(watch.check(0));    // nor one before a frame more is scored
    gpu->used = 1500;
    EXPECT_FALSE(watch.check(5));    // fits: checks 1 and 2
    EXPECT_FALSE(watch.check(10));
    gpu->spilled = 1;                // spilled into the PC's memory
    EXPECT_TRUE(watch.check(15));
    ASSERT_TRUE(watch.shortage());
    EXPECT_TRUE(watch.shortage()->gpu);
    EXPECT_FALSE(watch.check(20));  // found once
}

// A pass of VMAF's with SSIMULACRA2 beside is watched: Vship's memory counts, and the two can be parted.
TEST(MemoryWatchTest, VshipsMetricsHoldTheGpusMemory) {
    const auto full = [] { return GpuMemory{.used = 2, .budget = 1, .spilled = 0}; };
    EXPECT_FALSE(MemoryWatch({"vmaf"}, full, nullptr).active());
    EXPECT_TRUE(MemoryWatch({"vmaf", "ssimulacra2"}, full, nullptr).active());
}

TEST(MemoryWatchTest, StopsCheckingAfterItsChecksAndWatchesThePcsMemory) {
    std::optional<unsigned long long> headroom = 8ull << 30;
    MemoryWatch watch(run_keys, nullptr, [&headroom] { return headroom; });
    ASSERT_TRUE(watch.active());
    EXPECT_FALSE(watch.check(1));
    headroom = MemoryWatch::headroom_floor - 1;
    EXPECT_TRUE(watch.check(2));
    EXPECT_FALSE(watch.shortage()->gpu);

    MemoryWatch late(run_keys, nullptr, [&headroom] { return headroom; });
    headroom = 8ull << 30;
    for (long long done = 1; done <= MemoryWatch::checks + 1; ++done) {
        EXPECT_FALSE(late.check(done));
    }
    headroom = 0;
    EXPECT_FALSE(late.check(100));  // its buffers were all made by its last check

    // A pass of one group is not watched: it could not be split.
    EXPECT_FALSE(MemoryWatch({"psnr_yuv", "psnr_yuv_y"}, nullptr, [&headroom] { return headroom; }).active());
}

// Each part of a split decodes the videos again: only for metrics that hold much memory themselves.
TEST(MemoryFitTest, SplitsForThePcsMemoryOnlyWhereThatFreesSome) {
    const auto frees = [](const Keys& keys) { return split_frees_memory(keys, 3840, 2160, 24, true); };
    EXPECT_FALSE(frees({"psnr", "ssim", "xpsnr", "psnr_hvs"}));
    EXPECT_FALSE(frees({"vmaf", "psnr", "ssim", "xpsnr"}));
    EXPECT_FALSE(frees({"vmaf"}));
    EXPECT_TRUE(frees({"vmaf_v1", "vmaf_hdr"}));
}

TEST(MemoryWatchTest, APassThatASplitWouldNotHelpGoesOnButAFullGpuStillEndsIt) {
    GpuMemory gpu{.used = 1, .budget = 2, .spilled = 0};
    MemoryWatch watch({"psnr", "ssim"}, [&gpu] { return gpu; }, [] { return 1ull; }, false);
    EXPECT_TRUE(watch.active());  // a refused allocation still splits it (score_watched)
    EXPECT_FALSE(watch.check(1));
    EXPECT_FALSE(watch.check(2));
    gpu.spilled = 1;
    EXPECT_TRUE(watch.check(3));
}

}  // namespace
}  // namespace vml
