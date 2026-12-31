// Decoder requests and picture transport for GPU VMAF. Historical choices and log lines come from
// score_decoded and score_decoded_v1 at 138d8ccf. No decoder or GPU is opened here.

#include <gtest/gtest.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vml/pixel_layout.h"
#include "vml/pass_sampling.h"
#include "vml/gpu_decoders.h"
#include "vml/pair_transport.h"

namespace vml {
namespace {

TEST(PixelLayout, SurfaceClassDoesNotImplyDecoderEligibility) {
    EXPECT_EQ(planar_layout("yuv420p10be")->depth, 10);
    EXPECT_TRUE(planar_layout("yuvj422p")->jpeg_range);
    EXPECT_TRUE(matches_prores_profile(*planar_layout("yuv422p10le"), "HQ", true));
    EXPECT_TRUE(matches_prores_profile(*planar_layout("yuva444p12le"), "4444", false));
    EXPECT_TRUE(matches_prores_profile(*planar_layout("yuv444p12le"), "XQ", false));
    EXPECT_FALSE(matches_prores_profile(*planar_layout("yuv444p10le"), "4444", false));
    EXPECT_FALSE(matches_prores_profile(*planar_layout("yuv444p12le"), "HQ", false));
    EXPECT_EQ(prores_tag("4444", ChromaLayout::yuv444), 0x68347061U);
    EXPECT_EQ(prores_tag("XQ", ChromaLayout::yuv444), 0x78347061U);
    EXPECT_EQ(prores_tag("HQ", ChromaLayout::yuv422), 0x68637061U);
    EXPECT_EQ(prores_tag("HQ", ChromaLayout::yuv444), 0U);
    EXPECT_EQ(prores_tag("4444", ChromaLayout::yuv422), 0U);
    EXPECT_EQ(prores_tag("unknown", ChromaLayout::yuv444), 0U);
    EXPECT_FALSE(planar_layout("unknown"));
}

TEST(PassSampling, TemporalInputDoesNotForceDenseNeighbourOutputs) {
    const PassSampling sampling({"xpsnr", "ssim", "vmaf"}, 7);
    EXPECT_EQ(sampling.lane_step(false), 1);
    EXPECT_EQ(sampling.lane_step(true), 7);
    EXPECT_EQ(sampling.output_step("ssim"), 7);
    EXPECT_EQ(sampling.output_step("xpsnr"), 1);
    const PassSampling video({"cvvdp", "3ssim"}, 7);
    EXPECT_TRUE(video.requires_full_input());
    EXPECT_FALSE(video.changes_lane_step());
    EXPECT_EQ(video.output_step("cvvdp"), 1);
}

TEST(PassRoster, RefusalsChangeBothMemoryAccountingAndTemporalRequirements) {
    GpuPlan plan{};
    plan.models.emplace_back("vmaf", "model");
    plan.beside = {"psnr", "vmaf"};
    plan.vship.emplace().keys = {"cvvdp"};
    plan.structural.push_back({{"3ssim"}, true});
    plan.cpu.gpu = 1;
    const PassRoster original(plan);
    EXPECT_TRUE(PassSampling(original.all, 7).requires_full_input());
    EXPECT_EQ(original.all, (std::vector<std::string>{"vmaf", "psnr", "cvvdp", "3ssim"}));
    auto combined = plan.with_sides(false, true);
    const PassRoster retry(combined);
    EXPECT_FALSE(PassSampling(retry.all, 7).requires_full_input());
    EXPECT_EQ(retry.all, (std::vector<std::string>{"vmaf", "psnr", "3ssim"}));
    combined.cpu.gpu.reset();  // A failed combined attempt fell back to CPU.
    const auto primary = plan.with_sides(false, false);
    EXPECT_FALSE(primary.has_sides());
    EXPECT_EQ(primary.cpu.gpu, 1);
    EXPECT_EQ(PassRoster(primary).all, (std::vector<std::string>{"vmaf", "psnr"}));
}

using HostSide = VulkanScorer::HostSide;

using enum Transport;
using enum PairEngine;
const std::string nvidia(nvidia_decoder), amd(amd_decoder), mf(media_foundation_decoder), intel(intel_decoder),
    apple(apple_decoder), software(software_decoder), vvdec(vvdec_decoder);

DecodePlan plan_of(bool scaled = false) {
    DecodePlan plan;
    plan.codec = "hevc";
    plan.width = 1920;
    plan.height = 1080;
    plan.crop_w = 1920;
    plan.crop_h = 1080;
    if (scaled) {
        plan.out_w = 1280;
        plan.out_h = 720;
    }
    return plan;
}

constexpr StreamFacts vk{.may_hand_over_beside = true, .device = 3};
constexpr StreamFacts vk_vvdec{.may_hand_over_beside = true, .test_vvdec = true, .device = 3};
constexpr StreamFacts vk_cpu{.beside = true};
constexpr StreamFacts vk_yuv{.beside = true, .may_hand_over_beside = true};
constexpr StreamFacts v1{.engine = v1_vulkan, .may_hand_over_beside = true, .v1_model = true};
constexpr StreamFacts cuda{.engine = v1_cuda, .may_hand_over_beside = true, .v1_model = true};
constexpr StreamFacts v1_yuv{.engine = v1_vulkan, .beside = true, .may_hand_over_beside = true, .v1_model = true};

// These are the expected requests before opening, and the inputs to the independent transport checks.
constexpr StreamChoice keep{.pool = 4, .vvdec = {}, .vvdec_device = 3, .test_hands_over = false,
                            .reference_hands_over = false, .cpu_side = {}};
constexpr StreamChoice hand_over{.pool = 4, .vvdec = {}, .vvdec_device = 3, .test_hands_over = true,
                                 .reference_hands_over = true, .cpu_side = {}};
constexpr StreamChoice textures{.pool = 6, .vvdec = {}, .vvdec_device = 3, .test_hands_over = true,
                                .reference_hands_over = true, .cpu_side = {}};
constexpr StreamChoice cpu_test{.pool = 4, .vvdec = {}, .vvdec_device = 3, .test_hands_over = false,
                                .reference_hands_over = true, .cpu_side = HostSide::distorted};
constexpr StreamChoice cpu_source{.pool = 4, .vvdec = {}, .vvdec_device = 3, .test_hands_over = true,
                                  .reference_hands_over = false, .cpu_side = HostSide::reference};
constexpr StreamChoice v1_cpu_test{.pool = 4, .vvdec = {}, .vvdec_device = 3, .test_hands_over = true,
                                   .reference_hands_over = true, .cpu_side = HostSide::distorted};
constexpr StreamChoice vvdec_test{.pool = 4, .vvdec = {.test = true}, .vvdec_device = 3,
                                  .test_hands_over = false, .reference_hands_over = false, .cpu_side = {}};
constexpr StreamChoice vvdec_both{.pool = 4, .vvdec = {.test = true, .reference = true}, .vvdec_device = 3,
                                  .test_hands_over = false, .reference_hands_over = false, .cpu_side = {}};
constexpr StreamChoice vvdec_mixed{.pool = 4, .vvdec = {.test = true, .mixed = true}, .vvdec_device = 3,
                                   .test_hands_over = true, .reference_hands_over = true, .cpu_side = {}};

TEST(PairTransport, TheDecodersAreAskedAsEachMakerTakes) {
    // A texture query loads a decoder library in the app. Record the exact queries even for a negative answer.
    static thread_local std::vector<std::string> queries;
    static thread_local bool offers_textures;
    const auto check = [](const char* name, StreamFacts facts, const std::pair<std::string, std::string>& source_test,
                          const StreamChoice& expected, const DecodePlan& plan = plan_of(),
                          const std::vector<std::string>& probes = {}, bool available = true) {
        SCOPED_TRACE(name);
        queries.clear();
        facts.device = 3;
        offers_textures = available;
        facts.decoder_gives_textures = [](std::string_view decoder) {
            queries.emplace_back(decoder);
            return offers_textures;
        };
        const auto chosen = choose_streams(facts, {plan, plan}, source_test);
        EXPECT_EQ(queries, probes);
        EXPECT_EQ(chosen.pool, expected.pool);
        EXPECT_EQ(chosen.vvdec.test, expected.vvdec.test);
        EXPECT_EQ(chosen.vvdec.reference, expected.vvdec.reference);
        EXPECT_EQ(chosen.vvdec.mixed, expected.vvdec.mixed);
        EXPECT_EQ(chosen.vvdec_device, expected.vvdec_device);
        EXPECT_EQ(chosen.test_hands_over, expected.test_hands_over);
        EXPECT_EQ(chosen.reference_hands_over, expected.reference_hands_over);
        EXPECT_EQ(chosen.cpu_side, expected.cpu_side);
    };

    const auto scaled = plan_of(true);
    check("Vulkan NVIDIA", vk, {nvidia, nvidia}, hand_over);
    check("Vulkan AMD", vk, {amd, amd}, hand_over);
    check("Vulkan scaled AMD", vk, {amd, amd}, keep, scaled);
    check("Vulkan Intel", vk, {intel, intel}, keep);
    check("Vulkan Apple", vk, {apple, apple}, keep);
    check("Vulkan software", vk, {software, software}, keep);
    check("NVIDIA source", vk, {nvidia, software}, cpu_test);
    check("NVIDIA test", vk, {software, nvidia}, cpu_source);
    check("AMD test", vk, {software, amd}, cpu_source);
    check("Scaled AMD test", vk, {software, amd}, keep, scaled);
    check("NVIDIA source and CPU metrics", vk_cpu, {nvidia, software}, keep);
    check("NVIDIA and VMAF YUV", vk_yuv, {nvidia, nvidia}, hand_over);
    check("VVdeC with host output", {.may_hand_over_beside = true, .host_vvdec = true, .test_vvdec = true},
          {nvidia, software}, vvdec_test);
    auto direct_vvc = vvdec_both;
    direct_vvc.test_hands_over = direct_vvc.reference_hands_over = true;
    check("VVdeC external buffers", {.may_hand_over_beside = true, .external_vvdec = true,
                                    .test_vvdec = true, .reference_vvdec = true},
          {software, software}, direct_vvc);
    auto mixed_vvc = vvdec_mixed;
    mixed_vvc.reference_hands_over = false;
    check("VVdeC external with CPU source", {.may_hand_over_beside = true, .external_vvdec = true, .test_vvdec = true},
          {software, software}, mixed_vvc);
    check("VVdeC test", vk_vvdec, {nvidia, software}, vvdec_mixed);
    check("VVdeC test and CPU metrics", {.beside = true, .test_vvdec = true}, {nvidia, software}, vvdec_test);
    check("VVdeC both", {.may_hand_over_beside = true, .test_vvdec = true, .reference_vvdec = true},
          {software, software}, vvdec_both);
    check("VVdeC source", {.may_hand_over_beside = true, .reference_vvdec = true}, {software, nvidia},
          {.pool = 4, .vvdec = {.reference = true}, .vvdec_device = 3,
           .test_hands_over = false, .reference_hands_over = false, .cpu_side = {}});

    constexpr bool no_textures = false;
    auto cuda_streams = hand_over;
    cuda_streams.vvdec_device = -1;
    auto v1_cpu_source = hand_over;
    v1_cpu_source.cpu_side = HostSide::reference;
    auto v1_vvdec = hand_over;
    v1_vvdec.vvdec.test = true;
    check("v1 AMD textures", v1, {amd, amd}, textures, plan_of(), {amd});
    check("v1 AMD without textures", v1, {amd, amd}, hand_over, plan_of(), {amd}, no_textures);
    check("VMAF alone", {.engine = v1_vulkan, .may_hand_over_beside = true}, {amd, amd}, hand_over);
    check("CUDA AMD", cuda, {amd, amd}, cuda_streams);
    check("v1 AMD and CPU metrics", {.engine = v1_vulkan, .beside = true, .v1_model = true}, {amd, amd}, keep);
    check("v1 scaled AMD", v1, {amd, amd}, textures, scaled, {amd});
    check("v1 NVIDIA source", v1, {nvidia, software}, v1_cpu_test);
    check("v1 AMD test", v1, {software, amd}, v1_cpu_source);
    check("v1 scaled AMD test", v1, {software, amd}, hand_over, scaled);
    check("v1 NVIDIA source and VMAF YUV", v1_yuv, {nvidia, software}, hand_over);
    check("CUDA NVIDIA source", cuda, {nvidia, software}, cuda_streams);
    check("v1 VVdeC test", {.engine = v1_vulkan, .may_hand_over_beside = true, .test_vvdec = true, .v1_model = true},
          {nvidia, software}, v1_vvdec);
}

TransportFacts opened(const std::string& test, const std::string& source, TransportFacts facts = {}) {
    facts.test_decoder = test;
    facts.reference_decoder = source;
    return facts;
}

const std::string vk_log = "VMAF with Vulkan: ";
const std::string v1_log = "VMAF v1 with the GPU: ";
const TransportStep vk_copy{both_copy,
    vk_log + "the two videos' pictures copied on the GPU by their decoders into the engine's memory",
    vk_log + "the two videos' pictures are not both copied on the GPU ("};
const TransportStep vk_mixed{mixed_reference_on_cpu,
    vk_log + "the test video decoded by vvdec-vulkan on the GPU and handed over there, the source's frames "
             "through system memory",
    vk_log + "vvdec-vulkan's pictures go through system memory ("};
const auto two_vvdec = opened(vvdec, vvdec, {.both_copy_on_gpu = true});
const auto vvdec_note = vk_log + "vvdec-vulkan's pictures go through system memory (only a test video's are "
                                 "handed over to the engine)";
const auto vvdec_nvidia = opened(vvdec, nvidia, {.both_copy_on_gpu = true, .as_planes_both = true});

TEST(PairTransport, EachPassTriesItsWaysInOrderWithItsLogLines) {
    const auto check = [](const char* name, StreamFacts facts, const StreamChoice& streams,
                          const TransportFacts& pair, Transport fallback, const std::vector<TransportStep>& tries = {},
                          const std::string& note = {}, bool pictures = false) {
        SCOPED_TRACE(name);
        facts.device = 3;
        const auto chosen = choose_transport(facts, streams, pair);
        EXPECT_EQ(chosen.note, note);
        EXPECT_EQ(chosen.fallback, fallback);
        EXPECT_EQ(chosen.pictures, pictures);
        ASSERT_EQ(chosen.tries.size(), tries.size());
        for (std::size_t i = 0; i < tries.size(); ++i) {
            SCOPED_TRACE(i);
            EXPECT_EQ(chosen.tries[i].transport, tries[i].transport);
            EXPECT_EQ(chosen.tries[i].made, tries[i].made);
            EXPECT_EQ(chosen.tries[i].failed, tries[i].failed);
        }
    };
    const auto nvidia_pair = opened(nvidia, nvidia, {.may_share = true, .as_planes_both = true});
    const auto amd_pair = opened(amd, amd, {.may_share = true});
    const auto separate = opened(mf, amd, {.decoders_apart = true});
    const auto intel_pair = opened(intel, intel);
    const auto cpu_pair = opened(software, software, {.as_planes_both = true});
    const auto nvidia_host = opened(nvidia, nvidia, {.as_planes_both = true});
    auto nvidia_side = nvidia_pair;
    nvidia_side.beside_takes_decoded = true;
    const auto vvdec_side = opened(vvdec, nvidia, {.both_copy_on_gpu = true});
    const std::string apart = "the frames go through system memory (the videos' decoders share no GPU memory)";
    const TransportStep vk_shared{shared, "", vk_log + "the frames go through system memory ("};
    const TransportStep v1_shared{shared, "", v1_log + "the frames go through system memory ("};

    check("NVIDIA", vk, hand_over, nvidia_pair, host_pairs, {vk_shared});
    check("AMF", vk, hand_over, amd_pair, download, {vk_shared});
    check("Windows AMD", vk, hand_over, opened(mf, mf, {.may_share = true}), download, {vk_shared});
    check("Windows AMD and AMF", vk, hand_over, separate, download, {}, vk_log + apart);
    check("Intel", vk, keep, intel_pair, download);
    check("Apple", vk, keep, opened(apple, apple), download);

    // Vship needs whole frames. A single download must also serve the CPU metrics.
    const StreamFacts with_vship{.may_hand_over_beside = true, .vship_beside = true};
    const StreamFacts cpu_vship{.beside = true, .vship_beside = true};
    check("Intel and Vship", with_vship, keep, intel_pair, host_pairs);
    check("Intel with CPU metrics and Vship", cpu_vship, keep, intel_pair, host_pairs);
    check("Intel with CPU metrics", vk_cpu, keep, intel_pair, beside_writes);
    check("Software with CPU metrics and Vship", cpu_vship, keep, cpu_pair, beside_writes);
    check("Software", vk, keep, cpu_pair, host_pairs);
    check("NVIDIA test", vk, cpu_source, opened(nvidia, software, {.as_planes_both = true}), host_pairs,
          {{mixed_reference_on_cpu, vk_log + "the test video's pictures copied on the GPU by its decoder (nvidia) "
                                             "into the engine's memory, the other video's written there by the CPU",
            vk_log + "the test video's pictures go through system memory ("}});
    check("AMD source", vk, cpu_test, opened(software, mf), download,
          {{mixed_test_on_cpu, vk_log + "the source's pictures copied on the GPU by its decoder (amd-mf) into "
                                        "the engine's memory, the other video's written there by the CPU",
            vk_log + "the source's pictures go through system memory ("}});
    auto hdr = vk_yuv;
    hdr.hdr_beside = true;
    check("NVIDIA with CPU metrics", vk_yuv, keep, nvidia_host, beside_writes);
    check("NVIDIA with VMAF YUV", vk_yuv, hand_over, nvidia_side, beside_writes, {vk_shared});
    check("NVIDIA with HDR VMAF", hdr, hand_over, nvidia_side, host_pairs, {vk_shared});
    check("AMD with HDR VMAF", hdr, hand_over, amd_pair, host_pairs);
    check("VVdeC both", vk, vvdec_both, two_vvdec, host_pairs, {vk_copy}, vvdec_note);
    check("VVdeC and NVIDIA", vk, vvdec_mixed, vvdec_nvidia, host_pairs, {vk_copy, vk_mixed});
    check("VVdeC and software", vk, vvdec_mixed, opened(vvdec, software, {.as_planes_both = true}),
          host_pairs, {vk_mixed});
    check("VVdeC with CPU metrics", vk_yuv, vvdec_test, vvdec_side, host_pairs, {},
          vk_log + "vvdec-vulkan's pictures go through system memory (the metrics beside it read them)");

    constexpr bool direct_pictures = true;
    const auto mf_textures = opened(mf, mf, {.may_share = true, .gives_textures_both = true});
    check("v1 NVIDIA", v1, hand_over, nvidia_pair, host_pairs, {v1_shared});
    check("v1 six slots and textures", v1, textures, mf_textures, host_pairs, {v1_shared}, {}, direct_pictures);
    check("v1 six slots without textures", v1, textures, amd_pair, host_pairs, {v1_shared});
    check("v1 four slots with textures", v1, hand_over, mf_textures, host_pairs, {v1_shared});
    check("v1 Windows AMD and AMF", v1, hand_over, separate, host_pairs, {}, v1_log + apart);
    check("CUDA AMD", cuda, hand_over, opened(amd, amd), host_pairs);
    check("v1 Intel", v1, hand_over, intel_pair, host_pairs);
    check("v1 NVIDIA source", v1, v1_cpu_test, opened(software, nvidia, {.as_planes_both = true}), host_pairs,
          {{mixed_test_on_cpu, v1_log + "the source's pictures copied on the GPU by its decoder (nvidia) into "
                                        "the scorers' memory, the other video's written there by the CPU",
            v1_log + "the source's pictures go through system memory ("}});
    auto v1_hdr = v1_yuv;
    v1_hdr.hdr_beside = true;
    check("v1 NVIDIA with CPU metrics", v1_yuv, keep, nvidia_host, host_pairs);
    check("v1 NVIDIA with HDR VMAF", v1_hdr, hand_over, nvidia_side, host_pairs, {v1_shared});
    auto v1_both = hand_over;
    v1_both.vvdec = vvdec_both.vvdec;
    check("v1 VVdeC both", v1, v1_both, two_vvdec, host_pairs,
          {{both_copy, v1_log + "vvdec-vulkan's pictures and the other video's copied on the GPU into the "
                                "scorers' memory",
            v1_log + "vvdec-vulkan's pictures go through system memory ("}});
    check("v1 VVdeC with CPU metrics", v1_yuv, vvdec_test, vvdec_side, host_pairs, {},
          v1_log + "vvdec-vulkan's pictures go through system memory (the metrics beside read them)");
    v1_both.vvdec_device = -1;
    check("CUDA VVdeC both", cuda, v1_both, two_vvdec, host_pairs, {},
          v1_log + "vvdec-vulkan's pictures go through system memory");
}

TEST(PairTransport, TheScorersAreMadeTheFirstWayThatWorks) {
    auto facts = vk_vvdec;
    facts.decoder_gives_textures = [](std::string_view) { return false; };
    const auto streams = choose_streams(facts, {plan_of(), plan_of()}, {nvidia, software});
    const auto choice = choose_transport(facts, streams, vvdec_nvidia);
    const auto check = [](const TransportChoice& plan, std::optional<Transport> winner,
                          const std::vector<Transport>& attempts, const std::vector<std::string>& messages) {
        SCOPED_TRACE(::testing::PrintToString(winner));
        SCOPED_TRACE(::testing::PrintToString(messages));
        std::vector<Transport> tried;
        std::vector<std::string> lines;
        const auto make = [&](Transport route) {
            tried.push_back(route);
            if (route == plan.fallback) {
                EXPECT_EQ(lines, messages);  // Log failures and any note before trying the fallback.
            }
            if (winner == route) return;
            if (route == both_copy) throw std::runtime_error("copy failed");
            if (route == mixed_reference_on_cpu) throw std::runtime_error("import failed");
            throw std::runtime_error("host failed");
        };
        const auto log = [&](const std::string& line) { lines.push_back(line); };
        try {
            const auto made = make_scorers<std::runtime_error>(plan, make, log);
            EXPECT_EQ(winner, made);
        } catch (const std::runtime_error& error) {
            EXPECT_FALSE(winner);
            EXPECT_STREQ(error.what(), "host failed");
        }
        EXPECT_EQ(tried, attempts);
        EXPECT_EQ(lines, messages);
    };
    const auto copy_error = vk_copy.failed + "copy failed)";
    const auto import_error = vk_mixed.failed + "import failed)";
    const std::vector<Transport> all{both_copy, mixed_reference_on_cpu, host_pairs};
    check(choice, both_copy, {both_copy}, {vk_copy.made});
    check(choice, mixed_reference_on_cpu, {both_copy, mixed_reference_on_cpu}, {copy_error, vk_mixed.made});
    check(choice, host_pairs, all, {copy_error, import_error});
    check(choice, std::nullopt, all, {copy_error, import_error});
    facts.reference_vvdec = true;
    const auto both = choose_transport(facts, vvdec_both, two_vvdec);
    check(both, host_pairs, {both_copy, host_pairs}, {copy_error, vvdec_note});
    // The planner emits a note after at most one failure. Exercise the generic loop with two as well.
    check({{vk_copy, vk_mixed}, "fallback note", host_pairs, false}, host_pairs, all,
          {copy_error, import_error, "fallback note"});
    const auto apart = choose_transport(vk, hand_over, opened(mf, amd, {.decoders_apart = true}));
    check(apart, download, {download},
          {vk_log + "the frames go through system memory (the videos' decoders share no GPU memory)"});

    EXPECT_TRUE(stays_on_gpu(mixed_test_on_cpu));
    EXPECT_FALSE(stays_on_gpu(beside_writes));
    EXPECT_EQ(cpu_written_side(mixed_test_on_cpu), HostSide::distorted);
    EXPECT_EQ(cpu_written_side(shared), std::nullopt);
}

// PassRequirements keeps decode chroma layout and host-fallback transport in sync
// for side scorers (Vship and structural) on every GPU maker.
TEST(PairTransport, PassRequirementsKeepDecodeAndTransportInSync) {
    GpuPlan vmaf_with_psnr;
    vmaf_with_psnr.backend = PlanRoute::vulkan;
    vmaf_with_psnr.models = {{"vmaf", "vmaf_v0.6.1"}};
    vmaf_with_psnr.beside = {"psnr"};

    // Structural HDR (chroma) beside Vulkan VMAF + PSNR: needs 4:2:0 chroma AND host_pairs on Intel/Apple.
    const auto hdr_struct = pass_requirements(vmaf_with_psnr, PassRoster(vmaf_with_psnr), false, true, false);
    EXPECT_TRUE(hdr_struct.needs_420_chroma);
    EXPECT_TRUE(hdr_struct.has_attached_side);
    EXPECT_FALSE(hdr_struct.has_vship);
    const std::vector<DecodePlan> plans{plan_of(), plan_of()};
    const StreamFacts intel_facts = stream_facts_for(PairEngine::vulkan, vmaf_with_psnr, hdr_struct, plans, false);
    const StreamChoice intel_streams = choose_streams(intel_facts, plans, {intel, intel});
    const auto intel_opened = opened(intel, intel);
    EXPECT_EQ(choose_transport(intel_facts, intel_streams, intel_opened).fallback, Transport::host_pairs);

    // Vship alone beside Vulkan VMAF keeps needs_420_chroma false (so 4:2:2/4:4:4 uses keeps_own_chroma)
    // while still requesting host_pairs on non-handover decoders.
    GpuPlan vmaf_only;
    vmaf_only.backend = PlanRoute::vulkan;
    vmaf_only.models = {{"vmaf", "vmaf_v0.6.1"}};
    const PassRequirements vship_only = pass_requirements(vmaf_only, PassRoster(vmaf_only), true, false, true);
    EXPECT_FALSE(vship_only.needs_420_chroma);
    EXPECT_TRUE(vship_only.has_vship);
    EXPECT_TRUE(vship_only.has_attached_side);
    const StreamFacts vship_facts = stream_facts_for(PairEngine::vulkan, vmaf_only, vship_only, plans, false);
    const auto vship_streams = choose_streams(vship_facts, plans, {intel, intel});
    EXPECT_EQ(choose_transport(vship_facts, vship_streams, intel_opened).fallback, Transport::host_pairs);

    // HDR VMAF and VMAF v1 always decode 4:2:0 chroma; HDR VMAF honors pass_may_hand_over.
    GpuPlan hdr_plan;
    hdr_plan.backend = PlanRoute::hdr;
    hdr_plan.models = {{"vmaf_hdr", "model"}};
    hdr_plan.beside = {"psnr"};
    const PassRequirements hdr_req = pass_requirements(hdr_plan, PassRoster(hdr_plan), false, false, true);
    EXPECT_TRUE(hdr_req.needs_420_chroma);
    EXPECT_FALSE(hdr_req.may_hand_over);
}

}  // namespace
}  // namespace vml
