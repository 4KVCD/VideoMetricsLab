// Pure GPU scheduling tests. All devices and budgets are supplied by the test.
#include "vml/gpu_share.h"

#include <gtest/gtest.h>

#include <future>
#include <string>
#include <vector>

#include "vml/task_plan.h"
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

// Admission charges the work beside the heaviest task.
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
    const int video = 0, other = 1;
    const GpuLoad load{1, 20, 1100, &video, 20};
    const GpuCost cambi = at_4k(false, {"cambi"});
    EXPECT_FALSE(gpu_admits(load, cambi, &other, gpu_pass_memory_cap_mb, gpu_pass_capacity));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, gpu_pass_memory_cap_mb, gpu_pass_alone));
    EXPECT_FALSE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb - 1, gpu_pass_capacity));
    EXPECT_TRUE(gpu_admits(load, cambi, &video, 1100 + cambi.memory_mb, gpu_pass_capacity));
}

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

TEST(GpuShare, LedgerTracksTheOwnerAndTheHeaviestRemainingTask) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0, other = 1;
    const auto take = [&](const Keys& keys) { return ledger.try_take(at_1080p(keys), &video, gpu_pass_capacity); };
    const auto another = [&] { return ledger.try_take(at_4k(false, {"cambi"}), &other, gpu_pass_capacity); };
    auto vmaf = take({"vmaf"});
    auto butteraugli = take({"butteraugli"});
    ASSERT_TRUE(vmaf && butteraugli);
    EXPECT_FALSE(another());
    EXPECT_FALSE(take({"ssimulacra2"}));  // 90 beside 150
    butteraugli->reset();
    auto engine = take({"ms_ssim_yuv", "cambi", "ciede2000"});
    ASSERT_TRUE(engine);
    EXPECT_FALSE(take({"ssimulacra2"}));  // engine + VMAF exceed the remaining budget
    vmaf.reset();
    EXPECT_FALSE(another());
    engine.reset();
    EXPECT_TRUE(another());
}

TEST(GpuShare, ATaskIsToldTheMemoryLeftForIt) {
    const int video = 0;
    GpuCost both = at_4k(false, {"vmaf"});
    both.memory_mb += at_4k(true, {"ssimulacra2"}).memory_mb;
    GpuLedger large(&free_8_gb);
    const auto merged = large.try_take(both, &video, gpu_pass_capacity);
    ASSERT_TRUE(merged);
    EXPECT_GE(merged->room_mb(), both.memory_mb);
    GpuLedger small(+[]() -> std::optional<GpuFreeMemory> { return GpuFreeMemory{std::uint64_t{3} << 30, true}; });
    const GpuCost vmaf = at_4k(false, {"vmaf"});
    const auto first = small.try_take(vmaf, &video, gpu_pass_capacity);
    ASSERT_TRUE(first);
    EXPECT_EQ(first->room_mb(), (3 << 10) - gpu_memory_reserve_mb);
    const auto extra = small.try_take({1, 1}, &video, gpu_pass_capacity);
    ASSERT_TRUE(extra);
    EXPECT_EQ(extra->room_mb(), first->room_mb() - vmaf.memory_mb);
}

// A failed concurrent task gets one retry alone. New arrivals must wait.
TEST(GpuShare, AFailureBesideOthersRunsAgainAlone) {
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    auto vmaf = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    auto ssimulacra2 = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, gpu_pass_capacity);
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

    auto alone = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(alone);
    const GpuShare::Bound bound(*alone);
    EXPECT_FALSE(gpu_retry_alone(CancelToken()));  // its failure is its own
}

TEST(GpuShare, AnEndedPassStillGoingHoldsTheNextBack) {
    EXPECT_TRUE(wait_for_ended_gpu_work(CancelToken(), std::chrono::milliseconds(0)));  // none
    GpuLedger ledger(&free_8_gb);
    const int video = 0;
    auto vmaf = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(vmaf);
    gpu_work_ending_began();
    EXPECT_FALSE(wait_for_ended_gpu_work(CancelToken(), std::chrono::milliseconds(0)));  // the bound ran out
    CancelToken cancelled;
    cancelled.cancel();
    EXPECT_THROW(wait_for_ended_gpu_work(cancelled, std::chrono::minutes(1)), Cancelled);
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
    auto first = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    auto second = ledger.try_take(at_4k(true, {"ssimulacra2"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(first && second);
    std::vector<bool> first_waits, second_waits;
    std::future<bool> other = std::async(std::launch::async, [&] {
        const GpuShare::Bound bound(*first);
        const bool again = gpu_retry_alone(CancelToken(), [&](bool waits) { first_waits.push_back(waits); });
        first->reset();  // its run alone is over
        return again;
    });
    {
        const GpuShare::Bound bound(*second);
        EXPECT_TRUE(gpu_retry_alone(CancelToken(), [&](bool waits) { second_waits.push_back(waits); }));
    }
    second->reset();
    EXPECT_TRUE(other.get());
    // The first arrival waits for its peer to queue. The second waits for the first to finish.
    EXPECT_EQ(first_waits, std::vector<bool>{true});
    EXPECT_EQ(second_waits, std::vector<bool>{true});

    auto running = ledger.try_take(at_4k(false, {"vmaf"}), &video, gpu_pass_capacity);
    auto failed = ledger.try_take(at_4k(false, {"cambi"}), &video, gpu_pass_capacity);
    ASSERT_TRUE(running && failed);
    CancelToken cancel;
    cancel.cancel();
    const GpuShare::Bound bound(*failed);
    EXPECT_THROW(gpu_retry_alone(cancel), Cancelled);
    // Releasing the failed share would itself remove a stale queue entry.
    EXPECT_TRUE(ledger.try_take(GpuCost{}, &video, gpu_pass_capacity));
}

TEST(GpuShare, VshipSplitsUnlessRequestedTogether) {
    MetricTask engine{TaskKind::ffmpeg, {"ms_ssim"}};
    engine.engine_lane = true;
    const Keys all{"ssimulacra2", "butteraugli", "cvvdp"};
    const std::vector<MetricTask> tasks{{TaskKind::ffmpeg, {"psnr"}}, {TaskKind::gpu_vmaf, {"vmaf"}},
                                        {TaskKind::vship_gpu, all}, engine};
    using Shape = std::vector<std::pair<Keys, int>>;
    const auto shape = [](const std::vector<MetricTask>& planned) {
        Shape result;
        for (const auto& task : planned) result.emplace_back(task.metric_keys, task.gpu_cost.weight);
        return result;
    };
    const auto split = arrange_gpu_tasks(tasks, false, 3840, 2160, 24, false);
    EXPECT_EQ(shape(split), (Shape{{{"psnr"}, 0}, {{"vmaf"}, 20}, {{"ssimulacra2"}, 70},
                                   {{"butteraugli"}, 150}, {{"cvvdp"}, 105}, {{"ms_ssim"}, 20}}));
    EXPECT_EQ(split.at(4).gpu_cost.memory_mb, 2749);  // 8-bit process, scorer and seven pairs at 24 fps
    EXPECT_EQ(shape(arrange_gpu_tasks(tasks, true, 3840, 2160)),
              (Shape{{{"psnr"}, 0}, {{"vmaf"}, 20}, {all, 325}, {{"ms_ssim"}, 20}}));
}

// A delegated metric moves to its host. The original task must be ready to retry it, and only it.
void expect_assignment(const MetricTask& task, const Keys& keys, bool delegated) {
    EXPECT_EQ(task.metric_keys, delegated ? Keys{} : keys);
    EXPECT_EQ(task.stands_by_for, delegated ? keys : Keys{});
}

// Eligibility is per scorer. Serial GPUs can still share the engine lane.
TEST(GpuShare, ASharedPassKeepsAStandbyForEachDelegatedTask) {
    MetricTask vmaf{TaskKind::gpu_vmaf, {"vmaf"}};
    vmaf.hosts_side_scorers = vmaf.hosts_engine_lane = true;
    MetricTask lane{TaskKind::ffmpeg, {"ms_ssim", "cambi"}};
    lane.engine_lane = true;
    lane.gpu_planned = lane.metric_keys;
    const MetricTask cvvdp{TaskKind::vship_gpu, {"cvvdp"}};
    struct Case {
        const char* name;
        bool sides = true, parallel = true, fits = true, engine = true;
        int depth = 10;
        VshipBuild build = VshipBuild::fast;
        bool joins = false;
    };
    const Case cases[] = {
        {.name = "both", .joins = true},
        {.name = "different frames", .fits = false},
        {.name = "serial", .parallel = false},
        {.name = "scaled", .sides = false},
        {.name = "deep", .depth = 12},
        {.name = "stock", .build = VshipBuild::stock},
        {.name = "engine separate", .engine = false, .joins = true},
    };
    for (const auto& row : cases) {
        SCOPED_TRACE(row.name);
        auto tasks = arrange_gpu_tasks({vmaf, cvvdp, lane}, false, 1920, 1080);
        tasks.at(0).hosts_side_scorers = row.sides;
        tasks.at(1).vship_build = row.build;
        const auto split = merge_shared_passes(tasks, row.parallel, row.fits, 1920, 1080, true, row.engine, row.depth);
        ASSERT_EQ(split.size(), 3u);
        EXPECT_EQ(split[0].vship_beside, row.joins ? cvvdp.metric_keys : Keys{});
        EXPECT_EQ(split[0].gpu_planned, row.engine ? lane.metric_keys : Keys{});
        expect_assignment(split[1], cvvdp.metric_keys, row.joins);
        expect_assignment(split[2], lane.metric_keys, row.engine);
        EXPECT_EQ(split[1].memory_beside_mb > 0, row.joins);
        EXPECT_EQ(split[2].memory_beside_mb > 0, row.engine);
        EXPECT_EQ(split[0].gpu_cost.memory_mb,
                  tasks[0].gpu_cost.memory_mb + split[1].memory_beside_mb + split[2].memory_beside_mb);
    }
    // The engine can join even without a Vship pass.
    const auto pair = arrange_gpu_tasks({vmaf, lane}, false, 1920, 1080);
    for (const bool parallel : {false, true}) {
        const auto alone = merge_shared_passes(pair, parallel, false, 1920, 1080, true, true);
        EXPECT_EQ(alone.at(0).gpu_planned, lane.metric_keys);
        expect_assignment(alone.at(1), lane.metric_keys, true);
    }
    expect_assignment(merge_shared_passes(pair, true, false, 1920, 1080).at(1), lane.metric_keys, false);
}

TEST(GpuShare, StructuralSharingNeedsNoVmafOrGpuHost) {
    MetricTask host{TaskKind::ffmpeg, {"psnr"}};
    host.hosts_side_scorers = true;
    MetricTask structural{TaskKind::direct_builtin, {"3ssim"}};
    structural.gpu_planned = structural.metric_keys;
    const MetricTask vship{TaskKind::vship_gpu, {"ssimulacra2"}};
    const auto planned = [&](int depth) {
        return merge_shared_passes(arrange_gpu_tasks({host, vship, structural}, false, 1920, 1080),
                                   true, true, 1920, 1080, true, true, depth, true);
    };
    const auto cpu = planned(10);
    ASSERT_EQ(cpu.size(), 3u);
    expect_assignment(cpu[1], vship.metric_keys, false);
    expect_assignment(cpu[2], structural.metric_keys, true);
    EXPECT_GT(cpu[2].gpu_cost.memory_mb, 0);
    EXPECT_EQ(cpu[0].gpu_cost.memory_mb, cpu[2].gpu_cost.memory_mb);

    host.engine_lane = true;
    host.gpu_planned = host.metric_keys;
    for (const int depth : {10, 12}) {
        SCOPED_TRACE(depth);
        const auto shared = planned(depth);
        ASSERT_EQ(shared.size(), 3u);
        EXPECT_EQ(shared[0].vship_beside, depth == 10 ? vship.metric_keys : Keys{});
        EXPECT_EQ(shared[0].structural_beside, depth == 10 ? structural.metric_keys : Keys{});
        expect_assignment(shared[1], vship.metric_keys, depth == 10);
        expect_assignment(shared[2], structural.metric_keys, depth == 10);
    }
}

TEST(GpuShare, OnlyEligibleVshipFastTasksJoinVmaf) {
    MetricTask host{TaskKind::gpu_vmaf, {"vmaf"}};
    host.hosts_side_scorers = true;
    const auto planned = [&](const Keys& keys, bool cvvdp_fits = true) {
        return merge_shared_passes(arrange_gpu_tasks({host, {TaskKind::vship_gpu, keys}}, false, 3840, 2160),
                                   true, cvvdp_fits, 3840, 2160);
    };
    const Keys single{"ssimulacra2"};
    const auto joined = planned(single);
    ASSERT_EQ(joined.size(), 2u);
    EXPECT_EQ(joined[0].metric_keys, (Keys{"vmaf", "ssimulacra2"}));
    EXPECT_EQ(joined[0].vship_beside, single);
    EXPECT_EQ(joined[0].gpu_cost.weight, 90);
    EXPECT_EQ(joined[0].gpu_cost.memory_mb, at_4k(false, {"vmaf"}).memory_mb + 1400);
    expect_assignment(joined[1], single, true);
    EXPECT_EQ(joined[1].gpu_cost.weight, 70);
    GpuLedger ledger(&free_8_gb);
    const auto both = ledger.try_take(joined[0].gpu_cost, &joined, gpu_pass_capacity);
    ASSERT_TRUE(both);
    EXPECT_FALSE(ledger.try_take(at_4k(false, {"ms_ssim", "cambi"}), &joined, gpu_pass_capacity));
    EXPECT_TRUE(ledger.try_take(at_4k(false, {"ms_ssim"}), &joined, gpu_pass_capacity));

    const Keys keys{"ssimulacra2", "butteraugli", "cvvdp"};
    const auto all = planned(keys);
    ASSERT_EQ(all.size(), 4u);
    EXPECT_EQ(all[0].vship_beside, keys);
    EXPECT_EQ(all[0].gpu_cost.heaviest(), 150);
    EXPECT_EQ(all[0].gpu_cost.beside, 20 + 70 + 105);
    for (std::size_t i = 0; i < keys.size(); ++i) {
        expect_assignment(all[i + 1], {keys[i]}, true);
    }
    const auto partial = planned({"ssimulacra2", "cvvdp"}, false);
    ASSERT_EQ(partial.size(), 3u);
    EXPECT_EQ(partial[0].vship_beside, single);
    expect_assignment(partial[2], {"cvvdp"}, false);
}

TEST(GpuShare, CvvdpNeedsEveryFrameOfItsRoundedWindow) {
    VmafOptions options;
    VideoInfo video;
    const auto fits = [&](ComparedRange range) {
        options.set_compared_range(range);
        return vmafs_pass_has_cvvdps_frames(options, video, video);
    };
    EXPECT_FALSE(fits({30, 90, RangeUnit::frames}));  // unknown rate
    video.fps = 30;
    EXPECT_TRUE(fits({}));
    EXPECT_TRUE(fits({30, 90, RangeUnit::frames}));
    EXPECT_FALSE(fits({35, 80, RangeUnit::frames}));
    EXPECT_TRUE(fits({1000, 3000, RangeUnit::milliseconds}));
    options.n_subsample = 2;
    EXPECT_FALSE(fits({1000, 3000, RangeUnit::milliseconds}));
}

}  // namespace
}  // namespace vml
