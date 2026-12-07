// GPU passes of mixed metrics (gpu_share.h): what each task weighs, which tasks a pass takes together, and a failed
// task's retry alone.
#include "vml/gpu_share.h"

#include <gtest/gtest.h>

#include <future>
#include <string>
#include <vector>

#include "vml/job_runner.h"
#include "vml/run_errors.h"

namespace vml {
namespace {

using Keys = std::vector<std::string>;

GpuCost at_4k(bool vship, const Keys& keys) {
    return gpu_task_cost(vship, keys, 3840, 2160, false);
}

// Metrics that share work weigh once: NEG beside VMAF, MS-SSIM beside MS-SSIM YUV.
TEST(GpuShare, SharedWorkIsCountedOnce) {
    EXPECT_EQ(at_4k(false, {"vmaf"}).weight, 20);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_neg"}).weight, 20);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_neg", "vmaf_v1"}).weight, 35);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr"}).weight, 85);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_yuv_u", "vmaf_yuv_v"}).weight, 30);
    EXPECT_EQ(at_4k(false, {"ms_ssim", "ms_ssim_yuv", "cambi", "ciede2000"}).weight, 70);
    // The CPU's metrics beside VMAF on the GPU weigh nothing.
    EXPECT_EQ(at_4k(false, {"vmaf", "psnr", "ssim"}).weight, 20);
}

// VMAF + SSIMULACRA2 + MS-SSIM fit one pass at 4K (105, 4,110 MB: the RTX 3070 measured 4,107); Butteraugli and
// CVVDP each run alone, as does a task with a metric that has a GPU route running on the CPU.
TEST(GpuShare, APassTakesWhatFits) {
    const GpuCost vmaf = at_4k(false, {"vmaf"});
    const GpuCost ssimulacra2 = at_4k(true, {"ssimulacra2"});
    const GpuCost ms_ssim = at_4k(false, {"ms_ssim"});
    EXPECT_EQ(vmaf.memory_mb + ssimulacra2.memory_mb + ms_ssim.memory_mb, 4110);
    const int video = 0;
    GpuLoad load{1, vmaf.weight, vmaf.memory_mb, &video};
    ASSERT_TRUE(gpu_admits(load, ssimulacra2, &video, gpu_pass_memory_cap_mb, false));
    load = {2, load.weight + ssimulacra2.weight, load.memory_mb + ssimulacra2.memory_mb, &video};
    EXPECT_TRUE(gpu_admits(load, ms_ssim, &video, gpu_pass_memory_cap_mb, false));

    for (const char* alone : {"butteraugli", "cvvdp"}) {
        const GpuCost cost = at_4k(true, {alone});
        EXPECT_GT(cost.weight, gpu_pass_capacity) << alone;
        EXPECT_TRUE(gpu_admits({}, cost, &video, gpu_pass_memory_cap_mb, false)) << alone;
        EXPECT_FALSE(gpu_admits({1, 10, 500, &video}, cost, &video, gpu_pass_memory_cap_mb, false)) << alone;
    }
    EXPECT_GT(gpu_task_cost(false, {"vmaf", "cambi"}, 3840, 2160, true).weight, gpu_pass_capacity);
}

// Never beside another video's task, nor in a process whose scorers are not reentrant, nor past the memory budget.
TEST(GpuShare, APassWaitsForOtherVideosMemoryAndSerialScorers) {
    const int video = 0;
    const int other = 1;
    const GpuLoad load{1, 20, 1100, &video};
    const GpuCost cambi = at_4k(false, {"cambi"});
    EXPECT_FALSE(gpu_admits(load, cambi, &other, gpu_pass_memory_cap_mb, false));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, gpu_pass_memory_cap_mb, true));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb - 1, false));
    EXPECT_TRUE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb, false));
}

// Memory scales with the picture, a quarter of it fixed; the budget is the cap or what the GPU has free less a
// reserve.
TEST(GpuShare, MemoryFollowsSizeAndFreeMemory) {
    EXPECT_EQ(gpu_task_cost(true, {"ssimulacra2"}, 1920, 1080, false).memory_mb, 814);  // 1,860 MB at 4K x 0.4375
    EXPECT_EQ(gpu_memory_budget_mb(std::nullopt), gpu_pass_memory_cap_mb);
    EXPECT_EQ(gpu_memory_budget_mb(std::uint64_t{4096} << 20), 4096 - gpu_memory_reserve_mb);
    EXPECT_EQ(gpu_memory_budget_mb(std::uint64_t{24} << 30), gpu_pass_memory_cap_mb);
    EXPECT_EQ(gpu_memory_budget_mb(std::uint64_t{100} << 20), 0);
}

std::optional<std::uint64_t> free_8_gb() {
    return std::uint64_t{8} << 30;
}

// A ledger's shares: a second task of the video joins, another video's waits until the pass is over.
TEST(GpuShare, TheLedgerKeepsAPassToOneVideo) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    const int other = 1;
    std::optional<GpuShare> first = ledger.try_take(at_4k(false, {"vmaf"}), &video, false);
    ASSERT_TRUE(first);
    std::optional<GpuShare> second = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, false);
    ASSERT_TRUE(second);
    EXPECT_FALSE(ledger.try_take(at_4k(false, {"cambi"}), &other, false));
    first->reset();
    second.reset();
    EXPECT_TRUE(ledger.try_take(at_4k(false, {"cambi"}), &other, false));
}

// A task that failed beside others runs again alone, once; one that ran alone does not. While it waits and runs,
// nothing starts.
TEST(GpuShare, AFailureBesideOthersRunsAgainAlone) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    std::optional<GpuShare> vmaf = ledger.try_take(at_4k(false, {"vmaf"}), &video, false);
    std::optional<GpuShare> ssimulacra2 = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, false);
    ASSERT_TRUE(vmaf && ssimulacra2);
    {
        const GpuShare::Bound bound(*ssimulacra2);
        vmaf->reset();  // the other task's GPU work has ended
        EXPECT_TRUE(gpu_retry_alone(CancelToken()));
        EXPECT_FALSE(ledger.try_take(at_4k(false, {"cambi"}), &video, false));
        EXPECT_FALSE(gpu_retry_alone(CancelToken()));  // once
    }
    EXPECT_FALSE(gpu_retry_alone(CancelToken()));  // outside a task
    ssimulacra2->reset();

    std::optional<GpuShare> alone = ledger.try_take(at_4k(false, {"vmaf"}), &video, false);
    ASSERT_TRUE(alone);
    const GpuShare::Bound bound(*alone);
    EXPECT_FALSE(gpu_retry_alone(CancelToken()));  // its failure is its own
}

// Two tasks failing together each run again alone in turn, rather than wait for each other; a Cancel ends a wait.
TEST(GpuShare, TwoFailuresRetryInTurn) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    std::optional<GpuShare> first = ledger.try_take(at_4k(false, {"vmaf"}), &video, false);
    std::optional<GpuShare> second = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, false);
    ASSERT_TRUE(first && second);
    std::future<bool> other = std::async(std::launch::async, [&] {
        const GpuShare::Bound bound(*first);
        const bool again = gpu_retry_alone(CancelToken());
        first->reset();  // its run alone is over
        return again;
    });
    {
        const GpuShare::Bound bound(*second);
        EXPECT_TRUE(gpu_retry_alone(CancelToken()));
    }
    second->reset();
    EXPECT_TRUE(other.get());

    std::optional<GpuShare> running = ledger.try_take(at_4k(false, {"vmaf"}), &video, false);
    std::optional<GpuShare> failed = ledger.try_take(at_4k(false, {"cambi"}), &video, false);
    ASSERT_TRUE(running && failed);
    CancelToken cancel;
    cancel.cancel();
    const GpuShare::Bound bound(*failed);
    EXPECT_THROW(gpu_retry_alone(cancel), Cancelled);
}

// Unless Vship's metrics run in one pass, one that fits beside another GPU task is a task of its own, the others
// one task; those that run alone go last, where the others share a pass first.
TEST(GpuShare, TasksAreArrangedForSharedPasses) {
    MetricTask engine{"ffmpeg", {"ms_ssim"}};
    engine.engine_lane = true;
    const std::vector<MetricTask> planned{{"ffmpeg", {"psnr"}},
                                          {std::string(gpu_vmaf_task), {"vmaf"}},
                                          {std::string(perceptual_task), {"ssimulacra2", "butteraugli", "cvvdp"}},
                                          engine};
    const auto shape = [](const std::vector<MetricTask>& tasks) {
        std::vector<std::pair<Keys, int>> made;
        for (const MetricTask& task : tasks) {
            made.emplace_back(task.metric_keys, task.gpu_cost.weight);
        }
        return made;
    };
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, false, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"psnr"}, 0},
                                                 {{"vmaf"}, 20},
                                                 {{"ssimulacra2"}, 65},
                                                 {{"ms_ssim"}, 20},
                                                 {{"butteraugli", "cvvdp"}, 275}}));
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, true, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"psnr"}, 0},
                                                 {{"vmaf"}, 20},
                                                 {{"ms_ssim"}, 20},
                                                 {{"ssimulacra2", "butteraugli", "cvvdp"}, 340}}));
    // With nothing to share a pass with, Vship's metrics stay one task (one process's start).
    const std::vector<MetricTask> vship_only{{std::string(perceptual_task), {"ssimulacra2", "butteraugli"}}};
    EXPECT_EQ(shape(arrange_gpu_tasks(vship_only, false, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"ssimulacra2", "butteraugli"}, 210}}));
}

}  // namespace
}  // namespace vml
