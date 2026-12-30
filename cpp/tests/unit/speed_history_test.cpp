// Historical timings and ETA trust are independent of the saved-score database.
#include "vml/speed_history.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "../device_groups.h"
#include "test_scopes.h"
#include "vml/gpu_choice.h"
#include "vml/platform/system.h"
#include "vml/settings.h"

namespace vml {
namespace {

// This PC's speeds: each done pass of a run gives each of its metrics its
// seconds a frame (pauses left out, shared by the pass's metrics; a YUV
// metric's planes ride with it); a failed or empty pass gives none. An
// estimate takes the median at the nearest size, scaled to the size asked,
// on the device asked where it has samples there, else on the other. The
// newest 50 are kept, and they are read back as written. Speeds are of the
// machine they were timed on: the same board with another CPU or GPU (an
// upgrade, or back again) estimates from its own runs only, and a device
// whose model isn't known keeps no speed. The GPU is the one a run scores on,
// named without a GPU check (#385's review: one scoring only VMAF on the GPU
// may never have a Vship probe answer): the GPU chosen, else every GPU listed.
// Where a metric runs is the run's own plan's, from Settings' routes.
TEST(MetricCache, MixedPassKeepsDevicePlacementAndUnmarkedSamplesCannotOverrideSoloTiming) {
    MachineFacts pc;
    pc.cpu = "cpu";
    pc.scoring_gpu = "gpu";
    RunFacts facts;
    facts.settings.source.width = 10;
    facts.settings.source.height = 10;
    PassTiming mixed{};
    mixed.metric_keys = {"vmaf", "psnr"};
    mixed.gpu_keys = {"vmaf"};
    mixed.on = Device::gpu;
    mixed.seconds = 12;
    mixed.paused_seconds = 2;
    mixed.frames = 100;
    mixed.fps = 10;
    mixed.end = "done";
    facts.passes = {mixed};
    SpeedHistory history;
    history.add_run(facts, pc);
    const auto data = history.to_json();
    EXPECT_TRUE(data.at("samples").at("psnr").contains("cpu"));
    EXPECT_FALSE(data.at("samples").at("psnr").contains("gpu"));
    EXPECT_TRUE(data.at("samples").at("vmaf").contains("gpu"));
    auto legacy = data;
    legacy["samples"]["psnr"]["cpu"][0].erase(3);
    auto loaded = SpeedHistory::from_json(legacy);
    EXPECT_EQ(loaded.estimate_metric("psnr", Device::cpu, 100, pc)->basis, SpeedBasis::shared);
    loaded.add("psnr", {Device::cpu, 100, 0.002, speed_machine(pc, Device::cpu)});
    const auto restored = SpeedHistory::from_json(loaded.to_json());
    EXPECT_DOUBLE_EQ(restored.estimate_metric("psnr", Device::cpu, 100, pc).value().seconds_per_frame, 0.002);
}

TEST(MetricCache, SharedEstimatesDoNotAgeOutAnObservedSoloPass) {
    MachineFacts machine;
    machine.cpu = "test";
    machine.scoring_gpu = "test";
    const auto gpu = speed_machine(machine, Device::gpu);
    SpeedHistory history;
    PassState pass;
    pass.metrics = {{"psnr", Device::gpu}};
    history.add("psnr", {Device::gpu, 100, 0.3, gpu, true});
    EXPECT_EQ(history.estimate(pass, 100, machine)->basis, SpeedBasis::shared);
    history.add("psnr", {Device::gpu, 100, 0.01, gpu});
    for (std::size_t i = 0; i < SpeedHistory::samples_kept + 1; ++i)
        history.add("psnr", {Device::gpu, 100, 0.3, gpu, true});
    const auto loaded = SpeedHistory::from_json(history.to_json());
    const auto prediction = loaded.estimate(pass, 100, machine);
    ASSERT_TRUE(prediction);
    EXPECT_EQ(prediction->basis, SpeedBasis::solo);
    EXPECT_DOUBLE_EQ(prediction->seconds_per_frame, 0.01);
    EXPECT_EQ(loaded.estimate_metric("psnr", Device::cpu, 100, machine)->basis, SpeedBasis::other_device);
    pass.metrics.push_back({"vmaf", Device::gpu});
    EXPECT_FALSE(loaded.estimate(pass, 100, machine));
}

// A frame costs some time whatever its size: 2 s here, and 1 s for each 100 pixels.
TEST(MetricCache, EstimatesForSizesNotMeasuredFollowTheLineThroughTwoMeasuredOnes) {
    MachineFacts machine;
    machine.cpu = "test";
    const auto cpu = speed_machine(machine, Device::cpu);
    SpeedHistory history;
    const auto estimate = [&](long long pixels) {
        return history.estimate_metric("psnr", Device::cpu, pixels, machine)->seconds_per_frame;
    };
    history.add("psnr", {Device::cpu, 400, 6, cpu});
    EXPECT_DOUBLE_EQ(estimate(800), 12);  // One size: in proportion.
    history.add("psnr", {Device::cpu, 390, 6.4, cpu});
    EXPECT_DOUBLE_EQ(estimate(800), 12);  // Two sizes too alike to tell what a pixel costs.
    history.add("psnr", {Device::cpu, 1600, 18, cpu});
    EXPECT_DOUBLE_EQ(estimate(800), 10);
    EXPECT_DOUBLE_EQ(estimate(1600), 18);
    EXPECT_DOUBLE_EQ(estimate(3200), 34);
    history.add("psnr", {Device::cpu, 6400, 17, cpu});  // Disturbed timings: a larger size took no longer.
    EXPECT_DOUBLE_EQ(estimate(12800), 17);
}

TEST(MetricCache, WorkerNamesTheStructuralGpuBeforeTheNextLaunchHasProbedAnything) {
    MachineFacts mac;
    mac.cpu = "Apple M1 Pro";
    mac.apple_auto = true;
    PassState plan;
    plan.metrics = {{"hdr_psnr", Device::gpu}};
    RunFacts facts;
    facts.settings.source.width = facts.settings.source.height = 10;
    auto& run = facts.passes.emplace_back();
    run.metric_keys = {"hdr_psnr"};
    run.on = Device::gpu;
    run.seconds = 2;
    run.frames = 100;
    run.fps = 50;
    run.end = "done";
    SpeedHistory history;
    EXPECT_FALSE(history.add_run(facts, mac));  // Anonymous.
    run.adapter = {"Apple M1 Pro GPU", {}, false, false};
    EXPECT_FALSE(history.add_run(facts, mac));  // No unique automatic choice.
    run.adapter.single = true;
    ASSERT_TRUE(history.add_run(facts, mac));
    const auto saved = history.to_json();
    EXPECT_EQ(saved.at("samples").at("hdr_psnr").at("gpu").at(0).at(2), "gpu:Apple M1 Pro + Apple M1 Pro GPU");
    const auto next = SpeedHistory::from_json(saved);
    EXPECT_DOUBLE_EQ(next.estimate(plan, 100, mac).value().seconds_per_frame, .02);
    MachineFacts selected = mac;
    selected.apple_auto = false;
    selected.scoring_gpu = "M1 Pro";
    EXPECT_FALSE(next.estimate(plan, 100, selected));
    ASSERT_TRUE(history.add_run(facts, selected));
    EXPECT_EQ(SpeedHistory::from_json(history.to_json()).estimate(plan, 100, selected).value().basis,
              SpeedBasis::pass);
    run.adapter = {"Apple M1 Pro GPU", {}, false, true};
    EXPECT_FALSE(history.add_run(facts, selected));
    run.on = Device::cpu;
    run.adapter = {};
    ASSERT_TRUE(history.add_run(facts, mac));
    EXPECT_EQ(history.estimate_metric("hdr_psnr", Device::cpu, 100, mac).value().basis, SpeedBasis::solo);

    SpeedHistory legacy;
    legacy.add("hdr_psnr", {Device::gpu, 100, .5, "gpu:Apple M1 Pro + Apple M1 Pro"});
    EXPECT_DOUBLE_EQ(legacy.estimate(plan, 100, mac).value().seconds_per_frame, .5);
    mac.gpus.resize(2);
    EXPECT_FALSE(legacy.estimate(plan, 100, mac));
    EXPECT_FALSE(next.estimate(plan, 100, mac));
}

TEST(MetricCache, SpeedsAreKeptFromRunsAndScaledToTheVideo) {
    MachineFacts pc;
    pc.cpu = "Ryzen 5 7500X3D";
    pc.scoring_gpu = "GeForce RTX 3060 Ti";
    RunFacts facts;
    facts.settings.source.width = 1920;
    facts.settings.source.height = 1080;
    PassTiming done{TaskKind::gpu_vmaf,
                    {"vmaf", "psnr_yuv", "psnr_yuv_y"},
                    Device::gpu,
                    12.0,
                    2.0,
                    std::nullopt,
                    250,
                    25.0,
                    "done",
                    std::nullopt,
                    {}};
    PassTiming failed = done;
    failed.end = "failed";
    PassTiming empty = done;
    empty.metric_keys = {"ssim"};
    empty.frames = 0;
    facts.passes = {done, failed, empty};
    SpeedHistory speeds;
    speeds.add_run(facts, pc);
    constexpr long long hd = 1920LL * 1080;
    EXPECT_DOUBLE_EQ(speeds.estimate_metric("vmaf", Device::gpu, hd, pc).value().seconds_per_frame, 10.0 / 250 / 2);
    EXPECT_DOUBLE_EQ(speeds.estimate_metric("psnr_yuv", Device::cpu, hd, pc).value().seconds_per_frame, 10.0 / 250 / 2);  // no CPU sample
    EXPECT_FALSE(speeds.estimate_metric("psnr_yuv_y", Device::gpu, hd, pc));
    // The whole pass, by its metrics and their places, at the speed it had once it ran
    PassState pass;
    pass.metrics = {{"psnr_yuv"}, {"vmaf", Device::gpu}, {"psnr_yuv_y"}};
    EXPECT_FALSE(speeds.estimate(pass, hd, pc));
    PassState all_gpu = pass;
    for (auto& metric : all_gpu.metrics) metric.place = Device::gpu;
    const auto recorded = speeds.estimate(all_gpu, hd, pc);
    ASSERT_TRUE(recorded);
    EXPECT_EQ(recorded->basis, SpeedBasis::pass);
    facts.passes[0].gpu_keys = {"vmaf"};
    speeds.add_run(facts, pc);
    EXPECT_DOUBLE_EQ(speeds.estimate(pass, hd, pc)->seconds_per_frame, 1.0 / 25.0);
    EXPECT_DOUBLE_EQ(speeds.estimate(pass, 4 * hd, pc)->seconds_per_frame, 4.0 / 25.0);
    EXPECT_EQ(SpeedHistory::from_json(speeds.to_json()).to_json(), speeds.to_json());
    auto reloaded = SpeedHistory::from_json(speeds.to_json());
    reloaded.add("vmaf", SpeedSample{Device::gpu, hd, 0.008, speed_machine(pc, Device::gpu)});
    EXPECT_DOUBLE_EQ(reloaded.estimate_metric("vmaf", Device::gpu, hd, pc).value().seconds_per_frame, 0.008);
    EXPECT_FALSE(speeds.estimate_metric("ssim", Device::gpu, hd, pc));
    MachineFacts new_cpu = pc;
    new_cpu.cpu = "Ryzen 9 9950X3D";
    MachineFacts new_gpu = pc;
    new_gpu.scoring_gpu = "GeForce RTX 5090";
    MachineFacts no_gpu = pc;
    no_gpu.scoring_gpu.clear();
    for (const MachineFacts* other : {&new_cpu, &new_gpu, &no_gpu}) {
        EXPECT_FALSE(speeds.estimate_metric("vmaf", Device::gpu, hd, *other))
            << other->cpu << " " << other->scoring_gpu;
    }
    SpeedHistory unnamed;
    unnamed.add_run(facts, no_gpu);
    EXPECT_TRUE(unnamed.empty());  // a GPU pass of no GPU named: not kept
    const std::vector<std::string> listed{"NVIDIA GeForce RTX 3060 Ti", "AMD Radeon(TM) Graphics"};
    EXPECT_EQ(scoring_gpu(std::nullopt, listed), "AMD Radeon(TM) Graphics + NVIDIA GeForce RTX 3060 Ti");
    EXPECT_EQ(scoring_gpu("NVIDIA GeForce RTX 3060 Ti", listed), "NVIDIA GeForce RTX 3060 Ti");
    EXPECT_EQ(scoring_gpu("radeon", listed), "AMD Radeon(TM) Graphics");
    EXPECT_EQ(scoring_gpu("Arc", listed), "");  // names none: no GPU scores
    EXPECT_EQ(scoring_gpu("Apple M4", {}), "Apple M4");
    Settings routes;
    test::put(routes.default_devices, "cambi", MetricDevice::cpu);
    for (const auto& [key, on] :
         {std::pair("vmaf", Device::gpu), std::pair("vmaf_v1", Device::gpu), std::pair("cambi", Device::cpu),
          std::pair("ms_ssim", Device::gpu), std::pair("ssimulacra2", Device::gpu), std::pair("cvvdp", Device::gpu),
          std::pair("psnr", Device::gpu)}) {
        EXPECT_EQ(metric_device(routes, key), on) << key;
    }
    test::put(routes.default_devices, "psnr", MetricDevice::cpu);
    EXPECT_EQ(metric_device(routes, "psnr"), Device::cpu);
    test::put(routes.default_devices, "vmaf", MetricDevice::cpu);
    EXPECT_EQ(metric_device(routes, "vmaf"), Device::cpu);

    SpeedHistory sized;
    const std::string gpu = speed_machine(pc, Device::gpu);
    const std::string cpu = speed_machine(pc, Device::cpu);
    for (const double each : {0.01, 0.03, 0.02}) {
        sized.add("cvvdp", SpeedSample{Device::gpu, hd, each, gpu});
    }
    sized.add("cvvdp", SpeedSample{Device::gpu, 4 * hd, 1.0, gpu});
    sized.add("cvvdp", SpeedSample{Device::cpu, hd, 9.0, cpu});
    sized.add("cvvdp", SpeedSample{Device::gpu, hd, 0.001, speed_machine(new_gpu, Device::gpu)});  // the 5090's, apart
    EXPECT_DOUBLE_EQ(sized.estimate_metric("cvvdp", Device::gpu, hd, pc).value().seconds_per_frame, 0.02);
    EXPECT_DOUBLE_EQ(sized.estimate_metric("cvvdp", Device::gpu, hd / 2, pc).value().seconds_per_frame, 0.01);  // 1080p's, halved
    EXPECT_DOUBLE_EQ(sized.estimate_metric("cvvdp", Device::gpu, 3 * hd, pc).value().seconds_per_frame,
                     0.02 + 0.98 * 2 / 3);  // two thirds of the way from 1080p's to 4K's
    EXPECT_DOUBLE_EQ(sized.estimate_metric("cvvdp", Device::cpu, hd, pc).value().seconds_per_frame, 9.0);
    EXPECT_DOUBLE_EQ(sized.estimate_metric("cvvdp", Device::gpu, hd, new_gpu).value().seconds_per_frame, 0.001);
    EXPECT_DOUBLE_EQ(sized.estimate_metric("cvvdp", Device::cpu, hd, new_gpu).value().seconds_per_frame, 9.0);  // the same CPU's
    EXPECT_FALSE(sized.estimate_metric("cvvdp", Device::cpu, hd, new_cpu));
    for (int i = 0; i < 60; ++i) {
        sized.add("cvvdp", SpeedSample{Device::cpu, hd, 1.0 + i, cpu});
    }
    const SpeedHistory read = SpeedHistory::from_json(nlohmann::json::parse(sized.to_json().dump()));
    EXPECT_EQ(read.to_json(), sized.to_json());
    EXPECT_EQ(read.to_json()["samples"]["cvvdp"]["cpu"].size(), SpeedHistory::samples_kept);
    EXPECT_DOUBLE_EQ(read.estimate_metric("cvvdp", Device::cpu, hd, pc).value().seconds_per_frame,
                     35.5);  // the median of the newest 50: 11 to 60

    const test::Folder folder;
    const std::filesystem::path file = folder / "speeds.json";
    EXPECT_TRUE(record_run_speeds(facts, pc, file));
    EXPECT_TRUE(record_run_speeds(facts, pc, file));
    EXPECT_EQ(load_speed_history(file).to_json()["samples"]["vmaf"]["gpu"].size(), 2U);
    facts.passes = {failed};
    EXPECT_FALSE(record_run_speeds(facts, pc, folder / "none.json"));  // nothing to keep: nothing written
    EXPECT_FALSE(std::filesystem::exists(folder / "none.json"));
}

// The break-it pass (2026-12-02): a speeds.json of the wrong shape (a text
// format, a cut file) reads as no history, never an error that ends the
// reports (on the window's scan thread, the app).
TEST(MetricCache, ASpeedHistoryOfTheWrongShapeReadsAsNone) {
    const test::Folder folder;
    for (const char* text : {R"({"format":"1","samples":{}})", R"({"format":1,"samples":[1]})", "{\"form"}) {
        test::write_verified_fixture(folder / "speeds.json", text);
        EXPECT_TRUE(load_speed_history(folder / "speeds.json").empty()) << text;
    }
}

// A speeds.json there that can't be read (held by antivirus), or of a later version's format, is not written over
// with this run's samples alone: a run lost every sample kept before. A file not there is made.
TEST(MetricCache, ASpeedHistoryThatCannotBeReadIsNotWrittenOver) {
    MachineFacts pc;
    pc.cpu = "Ryzen 5 7500X3D";
    RunFacts facts;
    facts.settings.source.width = 1920;
    facts.settings.source.height = 1080;
    facts.passes = {PassTiming{TaskKind::gpu_vmaf, {"vmaf"}, Device::gpu, 12.0, 2.0, std::nullopt, 250, 25.0, "done",
                               std::nullopt, {}}};
    const test::Folder folder;
    const std::filesystem::path file = folder / "speeds.json";
    // An unnamed GPU must never create a CPU pass. Identify it before
    // exercising the independent file-lock, future-format and creation cases.
    EXPECT_FALSE(record_run_speeds(facts, pc, file));
    EXPECT_FALSE(std::filesystem::exists(file));
    pc.scoring_gpu = "GPU";
    const std::string kept = R"({"format":2,"samples":{},"kept":true})";
    test::write_fixture(file, kept);
    {
        const test::ReadingDenied held(file);
        if (!held.denied()) {
            GTEST_SKIP() << "run as root, who reads any file";
        }
        EXPECT_FALSE(record_run_speeds(facts, pc, file));
    }
    EXPECT_EQ(platform::read_file(file), kept);
    const std::string later = R"({"format":3,"samples":{}})";
    test::write_fixture(file, later);
    EXPECT_FALSE(record_run_speeds(facts, pc, file));
    EXPECT_EQ(platform::read_file(file), later);
    EXPECT_TRUE(record_run_speeds(facts, pc, folder / "new.json"));
    EXPECT_FALSE(load_speed_history(folder / "new.json").empty());
}

}  // namespace
}  // namespace vml
