// GPU passes of mixed metrics (gpu_share.h): what each task weighs, which tasks a pass takes together, and a failed
// task's retry alone.
#include "vml/gpu_share.h"

#include <gtest/gtest.h>

#include <future>
#include <string>
#include <vector>

#include "vml/job_runner.h"
#include "vml/vmaf_vulkan.h"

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
    ASSERT_TRUE(gpu_admits(load, ssimulacra2, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity));
    load = {2, load.weight + ssimulacra2.weight, load.memory_mb + ssimulacra2.memory_mb, &video};
    EXPECT_TRUE(gpu_admits(load, ms_ssim, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity));

    for (const char* alone : {"butteraugli", "cvvdp"}) {
        const GpuCost cost = at_4k(true, {alone});
        EXPECT_GT(cost.weight, gpu_pass_capacity) << alone;
        EXPECT_TRUE(gpu_admits({}, cost, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity)) << alone;
        EXPECT_FALSE(gpu_admits({1, 10, 500, &video}, cost, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity)) << alone;
    }
    EXPECT_GT(gpu_task_cost(false, {"vmaf", "cambi"}, 3840, 2160, true).weight, gpu_pass_capacity);
}

// Never beside another video's task, nor one at a time (gpu_pass_alone), nor past the memory budget.
TEST(GpuShare, APassWaitsForOtherVideosMemoryAndSerialScorers) {
    const int video = 0;
    const int other = 1;
    const GpuLoad load{1, 20, 1100, &video};
    const GpuCost cambi = at_4k(false, {"cambi"});
    EXPECT_FALSE(gpu_admits(load, cambi, &other, gpu_pass_memory_cap_mb, gpu_pass_capacity));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, gpu_pass_memory_cap_mb, gpu_pass_alone));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb - 1, gpu_pass_capacity));
    EXPECT_TRUE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb, gpu_pass_capacity));
}

// "Calculate more GPU metrics at the same time" doubles a pass: Butteraugli or CVVDP beside VMAF, not beside each
// other; a task running metrics on the CPU still runs alone. One at a time (an integrated GPU), nothing joins, not
// even a task that weighs nothing.
TEST(GpuShare, CapacityDecidesWhatJoins) {
    const int video = 0;
    const GpuCost vmaf = at_4k(false, {"vmaf"});
    const GpuCost butteraugli = at_4k(true, {"butteraugli"});
    const GpuLoad vmaf_running{1, vmaf.weight, vmaf.memory_mb, &video};
    EXPECT_TRUE(gpu_admits(vmaf_running, butteraugli, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity_doubled));
    const GpuLoad butteraugli_running{1, butteraugli.weight, butteraugli.memory_mb, &video};
    EXPECT_FALSE(gpu_admits(butteraugli_running, at_4k(true, {"cvvdp"}), &video, gpu_pass_memory_cap_mb,
                            gpu_pass_capacity_doubled));
    EXPECT_FALSE(gpu_admits(vmaf_running, gpu_task_cost(false, {"cambi"}, 3840, 2160, true), &video,
                            gpu_pass_memory_cap_mb, gpu_pass_capacity_doubled));
    EXPECT_FALSE(gpu_admits(vmaf_running, GpuCost{}, &video, gpu_pass_memory_cap_mb, gpu_pass_alone));
    EXPECT_TRUE(gpu_admits({}, butteraugli, &video, gpu_pass_memory_cap_mb, gpu_pass_alone));

    EXPECT_EQ(gpu_run_capacity(false, false), gpu_pass_capacity);
    EXPECT_EQ(gpu_run_capacity(true, false), gpu_pass_capacity_doubled);
    EXPECT_EQ(gpu_run_capacity(true, true), gpu_pass_alone);
}

// Integrated GPUs run one metric at a time, except the big ones: AMD's Radeon 8060S and 8065S (Ryzen AI Max) and
// Apple's M chips. The Radeon 8050S counts as small.
TEST(GpuShare, SmallIntegratedGpus) {
    const auto device = [](std::string name, std::uint32_t vendor, std::uint32_t kind) {
        VulkanDevice made;
        made.name = std::move(name);
        made.vendor = vendor;
        made.kind = kind;
        return made;
    };
    constexpr std::uint32_t integrated = 1, discrete = 2;
    EXPECT_TRUE(gpu_is_small_integrated(device("Intel(R) UHD Graphics 770", 0x8086, integrated)));
    EXPECT_TRUE(gpu_is_small_integrated(device("Intel(R) Arc(TM) Graphics", 0x8086, integrated)));
    EXPECT_TRUE(gpu_is_small_integrated(device("AMD Radeon 780M Graphics", 0x1002, integrated)));
    EXPECT_TRUE(gpu_is_small_integrated(device("AMD Radeon(TM) 8050S Graphics", 0x1002, integrated)));
    EXPECT_FALSE(gpu_is_small_integrated(device("AMD Radeon(TM) 8060S Graphics", 0x1002, integrated)));
    EXPECT_FALSE(gpu_is_small_integrated(device("AMD Radeon 8060S Graphics (RADV GFX1151)", 0x1002, integrated)));
    EXPECT_FALSE(gpu_is_small_integrated(device("AMD Radeon(TM) 8065S Graphics", 0x1002, integrated)));
    EXPECT_FALSE(gpu_is_small_integrated(device("Apple M2", 0x106B, integrated)));
    EXPECT_FALSE(gpu_is_small_integrated(device("NVIDIA GeForce RTX 3070", 0x10DE, discrete)));
    EXPECT_FALSE(gpu_is_small_integrated(device("Intel(R) Arc(TM) B580 Graphics", 0x8086, discrete)));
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
    std::optional<GpuShare> first = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(first);
    std::optional<GpuShare> second = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(second);
    EXPECT_FALSE(ledger.try_take(at_4k(false, {"cambi"}), &other, gpu_pass_capacity));
    first->reset();
    second.reset();
    EXPECT_TRUE(ledger.try_take(at_4k(false, {"cambi"}), &other, gpu_pass_capacity));
}

// A task that failed beside others runs again alone, once; one that ran alone does not. While it waits and runs,
// nothing starts.
TEST(GpuShare, AFailureBesideOthersRunsAgainAlone) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    std::optional<GpuShare> vmaf = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    std::optional<GpuShare> ssimulacra2 = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(vmaf && ssimulacra2);
    {
        const GpuShare::Bound bound(*ssimulacra2);
        vmaf->reset();  // the other task's GPU work has ended
        std::vector<bool> told;  // whether it waits, as it is told before any wait
        EXPECT_TRUE(gpu_retry_alone(CancelToken(), [&told](bool waits) { told.push_back(waits); }));
        EXPECT_EQ(told, std::vector<bool>{false});
        EXPECT_FALSE(ledger.try_take(at_4k(false, {"cambi"}), &video, gpu_pass_capacity));
        EXPECT_FALSE(gpu_retry_alone(CancelToken()));  // once
    }
    EXPECT_FALSE(gpu_retry_alone(CancelToken()));  // outside a task
    ssimulacra2->reset();

    std::optional<GpuShare> alone = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(alone);
    const GpuShare::Bound bound(*alone);
    EXPECT_FALSE(gpu_retry_alone(CancelToken()));  // its failure is its own
}

// An ended GPU pass's process still going holds a new pass back until it is gone, as long as the bound allows and a
// Cancel does not end the wait; a task that went on beside it runs again alone if it fails.
TEST(GpuShare, AnEndedPassStillGoingHoldsTheNextBack) {
    EXPECT_TRUE(wait_for_ended_gpu_work(CancelToken(), std::chrono::milliseconds(0)));  // none
    gpu_work_ending_began();
    EXPECT_FALSE(wait_for_ended_gpu_work(CancelToken(), std::chrono::milliseconds(0)));  // the bound ran out
    CancelToken cancelled;
    cancelled.cancel();
    EXPECT_THROW(wait_for_ended_gpu_work(cancelled, std::chrono::minutes(1)), Cancelled);
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    std::optional<GpuShare> vmaf = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(vmaf);
    {
        const GpuShare::Bound bound(*vmaf);
        gpu_note_beside_ended_work();  // it went on beside it
        gpu_work_ending_done();        // gone before the retry's own wait
        EXPECT_TRUE(gpu_retry_alone(CancelToken()));
    }
    EXPECT_TRUE(wait_for_ended_gpu_work(CancelToken(), std::chrono::milliseconds(0)));
}

// Two tasks failing together each run again alone in turn, rather than wait for each other; a Cancel ends a wait.
TEST(GpuShare, TwoFailuresRetryInTurn) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    std::optional<GpuShare> first = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    std::optional<GpuShare> second = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(first && second);
    std::future<bool> other = std::async(std::launch::async, [&] {
        const GpuShare::Bound bound(*first);
        const bool again = gpu_retry_alone(CancelToken());
        first->reset();  // its run alone is over
        return again;
    });
    {
        const GpuShare::Bound bound(*second);
        std::optional<bool> waits;
        EXPECT_TRUE(gpu_retry_alone(CancelToken(), [&waits](bool told) { waits = told; }));
        EXPECT_TRUE(waits.has_value());
    }
    second->reset();
    EXPECT_TRUE(other.get());

    std::optional<GpuShare> running = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    std::optional<GpuShare> failed = ledger.try_take(at_4k(false, {"cambi"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(running && failed);
    CancelToken cancel;
    cancel.cancel();
    const GpuShare::Bound bound(*failed);
    EXPECT_THROW(gpu_retry_alone(cancel), Cancelled);
}

// Unless Vship's metrics run in one pass, one that fits beside another GPU task is a task of its own, the others
// one task; those that run alone go last, where the others share a pass first.
TEST(GpuShare, TasksAreArrangedForSharedPasses) {
    MetricTask engine{TaskKind::ffmpeg, {"ms_ssim"}};
    engine.engine_lane = true;
    const std::vector<MetricTask> planned{{TaskKind::ffmpeg, {"psnr"}},
                                          {TaskKind::gpu_vmaf, {"vmaf"}},
                                          {TaskKind::perceptual, {"ssimulacra2", "butteraugli", "cvvdp"}},
                                          engine};
    const auto shape = [](const std::vector<MetricTask>& tasks) {
        std::vector<std::pair<Keys, int>> made;
        for (const MetricTask& task : tasks) {
            made.emplace_back(task.metric_keys, task.gpu_cost.weight);
        }
        return made;
    };
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, false, gpu_pass_capacity, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"psnr"}, 0},
                                                 {{"vmaf"}, 20},
                                                 {{"ssimulacra2"}, 65},
                                                 {{"ms_ssim"}, 20},
                                                 {{"butteraugli", "cvvdp"}, 275}}));
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, true, gpu_pass_capacity, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"psnr"}, 0},
                                                 {{"vmaf"}, 20},
                                                 {{"ms_ssim"}, 20},
                                                 {{"ssimulacra2", "butteraugli", "cvvdp"}, 340}}));
    // A doubled pass splits Butteraugli and CVVDP off too, each to run beside VMAF's and the engine's tasks. One at a
    // time, nothing is split, and the GPU's tasks keep the plan's order.
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, false, gpu_pass_capacity_doubled, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"psnr"}, 0},
                                                 {{"vmaf"}, 20},
                                                 {{"ssimulacra2"}, 65},
                                                 {{"butteraugli"}, 145},
                                                 {{"cvvdp"}, 130},
                                                 {{"ms_ssim"}, 20}}));
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, false, gpu_pass_alone, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"psnr"}, 0},
                                                 {{"vmaf"}, 20},
                                                 {{"ssimulacra2", "butteraugli", "cvvdp"}, 340},
                                                 {{"ms_ssim"}, 20}}));
    // With nothing to share a pass with, Vship's metrics stay one task (one process's start).
    const std::vector<MetricTask> vship_only{{TaskKind::perceptual, {"ssimulacra2", "butteraugli"}}};
    EXPECT_EQ(shape(arrange_gpu_tasks(vship_only, false, gpu_pass_capacity, 3840, 2160)),
              (std::vector<std::pair<Keys, int>>{{{"ssimulacra2", "butteraugli"}, 210}}));
}

}  // namespace
}  // namespace vml
