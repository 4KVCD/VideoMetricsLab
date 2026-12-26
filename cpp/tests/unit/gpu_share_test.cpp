// GPU passes of mixed metrics (gpu_share.h): what each task weighs, which tasks a pass takes together, and a failed
// task's retry alone.
#include "vml/gpu_share.h"

#include <gtest/gtest.h>

#include <future>
#include <string>
#include <vector>

#include "vml/job_runner.h"
#include "vml/vmaf_vulkan.h"
#include "vml/vship_run.h"

namespace vml {
namespace {

using Keys = std::vector<std::string>;

GpuCost at_4k(bool vship, const Keys& keys) {
    return gpu_task_cost(vship, keys, 3840, 2160, false);
}

GpuCost at_1080p(const Keys& keys) {
    return gpu_task_cost(is_direct_metric(keys.front()), keys, 1920, 1080, false);
}

// Metrics that share work weigh once: NEG beside VMAF, MS-SSIM beside MS-SSIM YUV.
TEST(GpuShare, SharedWorkIsCountedOnce) {
    EXPECT_EQ(at_4k(false, {"vmaf"}).weight, 20);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_neg"}).weight, 20);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_neg", "vmaf_v1"}).weight, 30);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_neg", "vmaf_v1", "vmaf_hdr"}).weight, 70);
    EXPECT_EQ(at_4k(false, {"vmaf", "vmaf_yuv_u", "vmaf_yuv_v"}).weight, 25);
    EXPECT_EQ(at_4k(false, {"ms_ssim", "ms_ssim_yuv", "cambi", "ciede2000"}).weight, 60);
    // PSNR, SSIM, XPSNR, PSNR-HVS-M, and structural metrics have calibrated GPU weights.
    EXPECT_EQ(at_4k(false, {"vmaf", "psnr", "ssim"}).weight, 25);
    EXPECT_EQ(at_4k(false, {"psnr", "psnr_yuv", "psnr_yuv_mse"}).weight, 3);
    EXPECT_EQ(at_4k(false, {"ssim", "ssim_yuv"}).weight, 5);
    EXPECT_EQ(at_4k(false, {"xpsnr", "psnr_hvs"}).weight, 13);
    EXPECT_EQ(at_4k(false, {"3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim"}).weight, 40);
}

GpuLoad one_running(const GpuCost& cost, const void* owner) {
    return {1, cost.weight, cost.memory_mb, owner, cost.weight};
}

// The weights beside a pass's heaviest task are what counts: VMAF runs beside any Vship metric, with MS-SSIM too where
// the memory allows, and the engine's four metrics beside VMAF, not beside SSIMULACRA2. A task with a metric that has
// a GPU route running on the CPU runs alone.
TEST(GpuShare, APassTakesWhatFits) {
    const int video = 0;
    const auto joins = [&](const GpuLoad& load, const GpuCost& cost) {
        return gpu_admits(load, cost, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity);
    };
    const GpuCost vmaf = at_4k(false, {"vmaf"});
    const GpuCost ssimulacra2 = at_4k(true, {"ssimulacra2"});
    const GpuCost engine = at_4k(false, {"ms_ssim_yuv", "cambi", "ciede2000"});
    for (const char* heavy : {"ssimulacra2", "cvvdp", "butteraugli"}) {
        const GpuCost cost = gpu_task_cost(true, {heavy}, 3840, 2160, false, 24);
        EXPECT_TRUE(joins(one_running(vmaf, &video), cost)) << heavy;
        EXPECT_TRUE(joins(one_running(cost, &video), vmaf)) << heavy;
        EXPECT_FALSE(joins(one_running(cost, &video), engine)) << heavy;
        EXPECT_TRUE(joins(one_running(cost, &video), at_4k(false, {"ms_ssim", "cambi"}))) << heavy;
        EXPECT_FALSE(joins(one_running(cost, &video), at_4k(false, {"ms_ssim_yuv", "cambi"}))) << heavy;
    }
    const GpuLoad both{2, vmaf.weight + ssimulacra2.weight, vmaf.memory_mb + ssimulacra2.memory_mb, &video,
                       ssimulacra2.weight};
    EXPECT_TRUE(joins(both, at_4k(false, {"ms_ssim"})));
    EXPECT_FALSE(joins(both, engine));
    EXPECT_TRUE(joins(one_running(vmaf, &video), engine));

    const GpuCost on_cpu = gpu_task_cost(false, {"cambi"}, 3840, 2160, true);
    EXPECT_TRUE(joins({}, on_cpu));
    EXPECT_FALSE(joins(one_running(vmaf, &video), on_cpu));
    EXPECT_FALSE(joins(one_running(on_cpu, &video), vmaf));
}

// Never beside another video's task, nor one at a time (gpu_pass_alone), nor past the memory budget.
TEST(GpuShare, APassWaitsForOtherVideosMemoryAndSerialScorers) {
    const int video = 0;
    const int other = 1;
    const GpuLoad load{1, 20, 1100, &video, 20};
    const GpuCost cambi = at_4k(false, {"cambi"});
    EXPECT_FALSE(gpu_admits(load, cambi, &other, gpu_pass_memory_cap_mb, gpu_pass_capacity));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, gpu_pass_memory_cap_mb, gpu_pass_alone));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb - 1, gpu_pass_capacity));
    EXPECT_TRUE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb, gpu_pass_capacity));
}

// With "Calculate more GPU metrics at the same time", VMAF and SSIMULACRA2 run beside Butteraugli or CVVDP, though not
// those two beside each other. One at a time (an integrated GPU), nothing joins, not even a task that weighs nothing.
TEST(GpuShare, CapacityDecidesWhatJoins) {
    const int video = 0;
    const GpuCost vmaf = at_1080p({"vmaf"});
    const GpuCost ssimulacra2 = at_1080p({"ssimulacra2"});
    const GpuCost butteraugli = at_1080p({"butteraugli"});
    const GpuLoad two{2, vmaf.weight + butteraugli.weight, vmaf.memory_mb + butteraugli.memory_mb, &video,
                      butteraugli.weight};
    EXPECT_FALSE(gpu_admits(two, ssimulacra2, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity));
    EXPECT_TRUE(gpu_admits(two, ssimulacra2, &video, gpu_pass_memory_cap_mb, gpu_pass_capacity_doubled));
    EXPECT_FALSE(gpu_admits(one_running(butteraugli, &video), at_1080p({"cvvdp"}), &video, gpu_pass_memory_cap_mb,
                            gpu_pass_capacity_doubled));
    EXPECT_FALSE(gpu_admits(one_running(vmaf, &video), GpuCost{}, &video, gpu_pass_memory_cap_mb, gpu_pass_alone));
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

// Memory scales with the picture, a fifth of it fixed, and is less for 8-bit videos; the engine's metrics share one
// context; CVVDP's grows with the frame rate. The budget is what the GPU has free; less a reserve and at most the cap
// where what other programs hold is not known.
TEST(GpuShare, MemoryFollowsSizeAndFreeMemory) {
    EXPECT_EQ(at_4k(true, {"ssimulacra2"}).memory_mb, 2400);
    EXPECT_EQ(at_1080p({"ssimulacra2"}).memory_mb, 960);  // 2,400 MB x 0.4
    EXPECT_LT(gpu_task_cost(true, {"ssimulacra2"}, 3840, 2160, false, 24, false).memory_mb, 2400);
    EXPECT_EQ(at_4k(false, {"cambi", "ciede2000"}).memory_mb,
              at_4k(false, {"cambi"}).memory_mb + at_4k(false, {"ciede2000"}).memory_mb -
                  at_4k(false, {"ms_ssim"}).memory_mb);
    EXPECT_EQ(other_chroma_memory_mb("yuv444p10le", 3840, 2160), 460);
    EXPECT_EQ(other_chroma_memory_mb("yuvj422p", 1920, 1080), 18);  // half for 8 bits, a quarter of 4K
    EXPECT_EQ(other_chroma_memory_mb("yuv420p10le", 3840, 2160), 0);
    const auto cvvdp_at = [](double fps) { return gpu_task_cost(true, {"cvvdp"}, 3840, 2160, false, fps).memory_mb; };
    EXPECT_EQ(cvvdp_at(60) - cvvdp_at(24), 1898);  // ten more frames of 190 MB
    EXPECT_EQ(cvvdp_at(0), cvvdp_at(60));
    EXPECT_EQ(gpu_memory_budget_mb(std::nullopt), gpu_pass_memory_cap_mb);
    const auto budget = [](std::uint64_t free_mb, bool of_all_programs) {
        return gpu_memory_budget_mb(GpuFreeMemory{free_mb << 20, of_all_programs});
    };
    EXPECT_EQ(budget(4096, false), 4096 - gpu_memory_reserve_mb);
    EXPECT_EQ(budget(16384, false), gpu_pass_memory_cap_mb);
    EXPECT_EQ(budget(100, false), 0);
    EXPECT_EQ(budget(100, true), 0);
    EXPECT_EQ(budget(16384, true), 16384 - gpu_memory_reserve_mb);
}

std::optional<GpuFreeMemory> free_8_gb() {
    return GpuFreeMemory{std::uint64_t{8} << 30, true};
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

// What may join is judged beside the heaviest task still running.
TEST(GpuShare, TheLedgerFollowsTheHeaviestTask) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    const auto take = [&](const Keys& keys) { return ledger.try_take(at_1080p(keys), &video, gpu_pass_capacity); };
    const std::optional<GpuShare> vmaf = take({"vmaf"});
    std::optional<GpuShare> butteraugli = take({"butteraugli"});
    ASSERT_TRUE(vmaf && butteraugli);
    EXPECT_FALSE(take({"ssimulacra2"}));  // 90 beside 150
    butteraugli->reset();
    const std::optional<GpuShare> engine = take({"ms_ssim_yuv", "cambi", "ciede2000"});
    ASSERT_TRUE(engine);
    EXPECT_FALSE(take({"ssimulacra2"}));  // 60 beside 70
}

// A task alone always starts; the memory that was left for it is told, for VMAF's to leave Vship's metrics to passes
// after it (JobRun::run_task).
TEST(GpuShare, ATaskIsToldTheMemoryLeftForIt) {
    const int video = 0;
    GpuCost both = at_4k(false, {"vmaf"});
    both.memory_mb += at_4k(true, {"ssimulacra2"}).memory_mb;
    GpuLedger large(&free_8_gb);
    EXPECT_GE(large.try_take(both, &video, gpu_pass_capacity)->room_mb(), both.memory_mb);
    GpuLedger small(+[]() -> std::optional<GpuFreeMemory> { return GpuFreeMemory{std::uint64_t{3} << 30, true}; });
    const GpuCost vmaf = at_4k(false, {"vmaf"});
    const std::optional<GpuShare> first = small.try_take(vmaf, &video, gpu_pass_capacity);
    EXPECT_EQ(first->room_mb(), (3 << 10) - gpu_memory_reserve_mb);
    EXPECT_EQ(small.try_take({1, 1}, &video, gpu_pass_capacity)->room_mb(), first->room_mb() - vmaf.memory_mb);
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

// The tasks keep their order, each of Vship's metrics a task of its own unless they run in one pass.
TEST(GpuShare, TasksAreArrangedForSharedPasses) {
    MetricTask engine{TaskKind::ffmpeg, {"ms_ssim"}};
    engine.engine_lane = true;
    const std::vector<MetricTask> planned{{TaskKind::ffmpeg, {"psnr"}},
                                          {TaskKind::gpu_vmaf, {"vmaf"}},
                                          {TaskKind::vship_gpu, {"ssimulacra2", "butteraugli", "cvvdp"}},
                                          engine};
    const auto shape = [](const std::vector<MetricTask>& tasks) {
        std::vector<std::pair<Keys, int>> made;
        for (const MetricTask& task : tasks) {
            made.emplace_back(task.metric_keys, task.gpu_cost.weight);
        }
        return made;
    };
    using Shape = std::vector<std::pair<Keys, int>>;
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, false, 3840, 2160)), (Shape{{{"psnr"}, 0},
                                                                           {{"vmaf"}, 20},
                                                                           {{"ssimulacra2"}, 70},
                                                                           {{"butteraugli"}, 150},
                                                                           {{"cvvdp"}, 105},
                                                                           {{"ms_ssim"}, 20}}));
    EXPECT_EQ(shape(arrange_gpu_tasks(planned, true, 3840, 2160)),
              (Shape{{{"psnr"}, 0},
                     {{"vmaf"}, 20},
                     {{"ssimulacra2", "butteraugli", "cvvdp"}, 325},
                     {{"ms_ssim"}, 20}}));
    const std::vector<MetricTask> cvvdp{{TaskKind::vship_gpu, {"cvvdp"}}};
    EXPECT_EQ(arrange_gpu_tasks(cvvdp, false, 3840, 2160, 24, false).at(0).gpu_cost.memory_mb,
              gpu_task_cost(true, {"cvvdp"}, 3840, 2160, false, 24, false).memory_mb);
}

// Vship's metrics join VMAF's task, whose pass then decodes the videos once for all, where that pass can score them;
// else they stay tasks of Vship's, beside VMAF's.
TEST(GpuShare, VulkanLaneStaysAvailableWhenJoiningAnEligibleVshipPass) {
    MetricTask primary{TaskKind::gpu_vmaf, {"vmaf"}};
    primary.hosts_side_scorers = true;
    primary.hosts_engine_lane = true;
    MetricTask engine{TaskKind::ffmpeg, {"ms_ssim", "cambi"}};
    engine.engine_lane = true;
    engine.gpu_planned = engine.metric_keys;
    const auto initial = arrange_gpu_tasks({primary, {TaskKind::vship_gpu, {"cvvdp"}}, engine}, false, 1920, 1080);
    const auto shared = merge_shared_passes(initial, true, true, 1920, 1080, true, true);
    EXPECT_EQ(shared[0].gpu_planned, engine.metric_keys);
    EXPECT_EQ(shared[0].vship_beside, Keys{"cvvdp"});
    EXPECT_EQ(shared[2].stands_by_for, engine.metric_keys);
    EXPECT_TRUE(shared[2].metric_keys.empty());
    EXPECT_GT(shared[2].memory_beside_mb, 0);
    EXPECT_EQ(shared[0].gpu_cost.memory_mb,
              initial[0].gpu_cost.memory_mb + shared[1].memory_beside_mb + shared[2].memory_beside_mb);
    // Even when CVVDP cannot join VMAF's pass, the Vulkan engine lane still joins VMAF to save a decode pass.
    const auto apart = merge_shared_passes(initial, true, false, 1920, 1080, true, true);
    EXPECT_EQ(apart[0].gpu_planned, engine.metric_keys);
    EXPECT_TRUE(apart[2].stands_by());
    EXPECT_TRUE(apart[1].vship_beside.empty());
    const auto without_vship = arrange_gpu_tasks({primary, engine}, false, 1920, 1080);
    const auto joined = merge_shared_passes(without_vship, true, false, 1920, 1080, true, true);
    EXPECT_EQ(joined[0].gpu_planned, engine.metric_keys);
    EXPECT_EQ(joined[1].stands_by_for, engine.metric_keys);
    EXPECT_FALSE(merge_shared_passes(without_vship, true, false, 1920, 1080, true, false)[1].stands_by());
    // Integrated/serial GPUs (can_share=false) still merge the Vulkan engine lane into VMAF's pass.
    const auto serial_joined = merge_shared_passes(without_vship, false, false, 1920, 1080, true, true);
    EXPECT_EQ(serial_joined[0].gpu_planned, engine.metric_keys);
    EXPECT_EQ(serial_joined[1].stands_by_for, engine.metric_keys);
    // 12-bit: Vulkan engine still joins VMAF, while Vship and structural stay separate.
    MetricTask structural{TaskKind::direct_builtin, {"3ssim"}};
    const auto deep12 = arrange_gpu_tasks({primary, {TaskKind::vship_gpu, {"ssimulacra2"}}, engine, structural},
                                          false, 1920, 1080, 0, true);
    const auto shared12 = merge_shared_passes(deep12, true, true, 1920, 1080, true, true, 12, true);
    EXPECT_TRUE(shared12[0].vship_beside.empty());
    EXPECT_TRUE(shared12[0].structural_beside.empty());
    EXPECT_EQ(shared12[0].gpu_planned, engine.metric_keys);
    EXPECT_TRUE(shared12[2].stands_by());
    // Pictures that Vship cannot take as decoded (12-bit, scaled): the engine lane alone joins VMAF.
    auto lane_only = initial;
    lane_only[0].hosts_side_scorers = false;
    const auto lane_joined = merge_shared_passes(lane_only, true, true, 1920, 1080, true, true);
    EXPECT_EQ(lane_joined[0].gpu_planned, engine.metric_keys);
    EXPECT_TRUE(lane_joined[0].vship_beside.empty());
    EXPECT_FALSE(lane_joined[1].stands_by());
    EXPECT_TRUE(lane_joined[2].stands_by());
    // Without VMAF, an engine_lane hosts Vship and structural metrics in one decode pass.
    MetricTask psnr_host{TaskKind::ffmpeg, {"psnr"}};
    psnr_host.engine_lane = true;
    psnr_host.gpu_planned = {"psnr"};
    psnr_host.hosts_side_scorers = true;
    const auto no_vmaf = arrange_gpu_tasks({psnr_host, {TaskKind::vship_gpu, {"ssimulacra2"}}, structural},
                                           false, 1920, 1080, 0, true);
    const auto no_vmaf_shared = merge_shared_passes(no_vmaf, true, true, 1920, 1080, true, true, 10, true);
    EXPECT_EQ(no_vmaf_shared[0].vship_beside, Keys{"ssimulacra2"});
    EXPECT_EQ(no_vmaf_shared[0].structural_beside, Keys{"3ssim"});
    EXPECT_TRUE(no_vmaf_shared[1].stands_by());
    EXPECT_TRUE(no_vmaf_shared[2].stands_by());
    // Joining a pass of CPU metrics alone, a GPU metric needs as much GPU memory as in a pass of its own.
    MetricTask cpu_host{TaskKind::ffmpeg, {"psnr"}};
    cpu_host.hosts_side_scorers = true;
    MetricTask gpu_structural = structural;
    gpu_structural.gpu_planned = {"3ssim"};
    gpu_structural.gpu_cost = gpu_task_cost(false, {"3ssim"}, 1920, 1080, false, 0, true);
    const auto light_host =
        merge_shared_passes({cpu_host, gpu_structural}, true, false, 1920, 1080, true, true, 10, true);
    EXPECT_TRUE(light_host[1].stands_by());
    EXPECT_EQ(light_host[0].gpu_cost.memory_mb, gpu_structural.gpu_cost.memory_mb);
}

TEST(GpuShare, VshipsMetricsJoinVmafsTaskWhereItsPassCanScoreThem) {
    MetricTask vmaf{TaskKind::gpu_vmaf, {"vmaf"}};
    vmaf.hosts_side_scorers = true;
    const auto arranged = [](const MetricTask& first, const Keys& vship, int capacity, bool cvvdp_joins = true) {
        return merge_shared_passes(arrange_gpu_tasks({first, {TaskKind::vship_gpu, vship}}, false, 3840, 2160),
                                capacity != gpu_pass_alone, cvvdp_joins, 3840, 2160);
    };
    const std::vector<MetricTask> joined = arranged(vmaf, {"ssimulacra2"}, gpu_pass_capacity);
    ASSERT_EQ(joined.size(), 2u);
    EXPECT_EQ(joined[0].metric_keys, (Keys{"vmaf", "ssimulacra2"}));
    EXPECT_EQ(joined[0].vship_beside, Keys{"ssimulacra2"});
    EXPECT_EQ(joined[0].gpu_cost.weight, 90);  // both libraries' (20 and 70)
    EXPECT_EQ(joined[0].gpu_cost.memory_mb, at_4k(false, {"vmaf"}).memory_mb + 1400);  // the process's once
    // Beside the pass, as beside the two apart: MS-SSIM (20) with VMAF (20), not CAMBI (25) too.
    GpuLedger ledger(&free_8_gb);
    const std::optional<GpuShare> both = ledger.try_take(joined[0].gpu_cost, &joined, gpu_pass_capacity);
    EXPECT_FALSE(ledger.try_take(at_4k(false, {"ms_ssim", "cambi"}), &joined, gpu_pass_capacity));
    EXPECT_TRUE(ledger.try_take(at_4k(false, {"ms_ssim"}), &joined, gpu_pass_capacity));
    // Vship's own pass stands by, for what VMAF's leaves of it.
    EXPECT_TRUE(joined[1].metric_keys.empty());
    EXPECT_EQ(joined[1].stands_by_for, Keys{"ssimulacra2"});
    EXPECT_EQ(joined[1].gpu_cost.weight, 70);

    // All of them, each with a task that stands by: what runs beside the heaviest (Butteraugli, 150) is the rest.
    const std::vector<MetricTask> all = arranged(vmaf, {"ssimulacra2", "butteraugli", "cvvdp"}, gpu_pass_capacity);
    ASSERT_EQ(all.size(), 4u);
    EXPECT_EQ(all[0].vship_beside, (Keys{"ssimulacra2", "butteraugli", "cvvdp"}));
    EXPECT_EQ(all[0].gpu_cost.heaviest(), 150);
    EXPECT_EQ(all[0].gpu_cost.beside, 20 + 70 + 105);
    EXPECT_EQ(all[2].stands_by_for, Keys{"butteraugli"});
    const std::vector<MetricTask> without_cvvdp = arranged(vmaf, {"ssimulacra2", "cvvdp"}, gpu_pass_capacity, false);
    EXPECT_EQ(without_cvvdp[0].vship_beside, Keys{"ssimulacra2"});
    EXPECT_FALSE(without_cvvdp[2].stands_by());

    MetricTask cannot = vmaf;
    cannot.hosts_side_scorers = false;
    for (const std::vector<MetricTask>& apart :
         {arranged(cannot, {"ssimulacra2"}, gpu_pass_capacity), arranged(vmaf, {"ssimulacra2"}, gpu_pass_alone)}) {
        EXPECT_TRUE(apart.size() > 1 && apart[0].vship_beside.empty() && !apart[1].stands_by());
    }

    // CVVDP widens a range in frames to whole seconds, and scores the frames that a subsampled pass skips.
    VmafOptions options;
    VideoInfo video_info;
    video_info.fps = 30;
    const auto fits = [&] { return vmafs_pass_has_cvvdps_frames(options, video_info, video_info); };
    EXPECT_TRUE(fits());
    options.set_compared_range({30, 90, RangeUnit::frames});
    EXPECT_TRUE(fits());
    options.set_compared_range({35, 80, RangeUnit::frames});
    EXPECT_FALSE(fits());
    options.set_compared_range({1000, 3000, RangeUnit::milliseconds});
    EXPECT_TRUE(fits());
    options.n_subsample = 2;
    EXPECT_FALSE(fits());
}

}  // namespace
}  // namespace vml
