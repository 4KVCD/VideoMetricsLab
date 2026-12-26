// How a VMAF pass on the GPU that decodes in the app gets its pictures to its scorers (pair_transport.h), for every
// maker's decoders: what it asks of them, and the ways it tries, with their log lines. Each row's answer was read
// off the passes as they chose before (gpu_vmaf.cpp's score_decoded and vmaf_v1_gpu.cpp's score_decoded_v1 at
// 138d8ccf), where the GPU scorers they make kept them from being run as a test.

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

// The decoders' answer whether they give textures, and how often it was asked.
int textures_asked = 0;
bool gives_textures(std::string_view) {
    ++textures_asked;
    return true;
}
bool gives_no_textures(std::string_view) {
    ++textures_asked;
    return false;
}

// A 1080p video's plan, scaled to 720p for the other video where `scaled` (no hand-over on AMD's decoder).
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

struct StreamsRow {
    const char* what;
    StreamFacts facts;
    std::pair<std::string, std::string> decoders;  // the source's, the test video's
    bool scaled;
    StreamChoice expected;
};

StreamFacts vulkan_facts(bool beside = false, bool may_hand_over = true, bool test_vvdec = false,
                         bool reference_vvdec = false) {
    return {.engine = PairEngine::vulkan,
            .beside = beside,
            .hdr_beside = false,
            .may_hand_over_beside = may_hand_over,
            .test_vvdec = test_vvdec,
            .reference_vvdec = reference_vvdec,
            .v1_model = false,
            .device = 3,
            .decoder_gives_textures = gives_textures};
}

StreamFacts v1_facts(PairEngine engine, bool (*textures)(std::string_view), bool beside = false,
                     bool may_hand_over = true, bool v1_model = true, bool test_vvdec = false) {
    return {.engine = engine,
            .beside = beside,
            .hdr_beside = false,
            .may_hand_over_beside = may_hand_over,
            .test_vvdec = test_vvdec,
            .reference_vvdec = false,
            .v1_model = v1_model,
            .device = 3,
            .decoder_gives_textures = textures};
}

StreamChoice streams_of(int pool, VvdecUse vvdec, int vvdec_device, bool test_hands_over, bool reference_hands_over,
                        std::optional<HostSide> cpu_side = std::nullopt) {
    return {.pool = pool,
            .vvdec = vvdec,
            .vvdec_device = vvdec_device,
            .test_hands_over = test_hands_over,
            .reference_hands_over = reference_hands_over,
            .cpu_side = cpu_side};
}

constexpr VvdecUse no_vvdec{.test = false, .reference = false, .mixed = false};

// What each pass asks of the decoders (score_decoded: gpu_vmaf.cpp:965-990; score_decoded_v1:
// vmaf_v1_gpu.cpp:1562-1581 and its cpu_side, 1616-1619).
TEST(PairTransport, TheDecodersAreAskedAsEachMakerTakes) {
    const std::string nvidia(nvidia_decoder), amd(amd_decoder), intel(intel_decoder), apple(apple_decoder),
        software(software_decoder);
    const std::vector<StreamsRow> rows = {
        {"vulkan, NVIDIA both", vulkan_facts(), {nvidia, nvidia}, false, streams_of(4, no_vvdec, 3, true, true)},
        {"vulkan, AMD (AMF) both", vulkan_facts(), {amd, amd}, false, streams_of(4, no_vvdec, 3, true, true)},
        {"vulkan, AMD scaled", vulkan_facts(), {amd, amd}, true, streams_of(4, no_vvdec, 3, false, false)},
        {"vulkan, Intel both", vulkan_facts(), {intel, intel}, false, streams_of(4, no_vvdec, 3, false, false)},
        {"vulkan, Apple both", vulkan_facts(), {apple, apple}, false, streams_of(4, no_vvdec, 3, false, false)},
        {"vulkan, software both", vulkan_facts(), {software, software}, false,
         streams_of(4, no_vvdec, 3, false, false)},
        {"vulkan, NVIDIA source, software test", vulkan_facts(), {nvidia, software}, false,
         streams_of(4, no_vvdec, 3, false, true, HostSide::distorted)},
        {"vulkan, software source, NVIDIA test", vulkan_facts(), {software, nvidia}, false,
         streams_of(4, no_vvdec, 3, true, false, HostSide::reference)},
        {"vulkan, software source, AMD test", vulkan_facts(), {software, amd}, false,
         streams_of(4, no_vvdec, 3, true, false, HostSide::reference)},
        {"vulkan, software source, AMD test scaled", vulkan_facts(), {software, amd}, true,
         streams_of(4, no_vvdec, 3, false, false)},
        {"vulkan, NVIDIA and software, CPU metrics beside", vulkan_facts(true, false), {nvidia, software}, false,
         streams_of(4, no_vvdec, 3, false, false)},
        {"vulkan, NVIDIA both, VMAF YUV beside", vulkan_facts(true, true), {nvidia, nvidia}, false,
         streams_of(4, no_vvdec, 3, true, true)},
        {"vulkan, vvdec test, NVIDIA source", vulkan_facts(false, true, true), {nvidia, software}, false,
         streams_of(4, {.test = true, .reference = false, .mixed = true}, 3, true, true)},
        {"vulkan, vvdec test, CPU metrics beside", vulkan_facts(true, false, true), {nvidia, software}, false,
         streams_of(4, {.test = true, .reference = false, .mixed = false}, 3, false, false)},
        {"vulkan, vvdec both", vulkan_facts(false, true, true, true), {software, software}, false,
         streams_of(4, {.test = true, .reference = true, .mixed = false}, 3, false, false)},
        {"vulkan, vvdec source, NVIDIA test", vulkan_facts(false, true, false, true), {software, nvidia}, false,
         streams_of(4, {.test = false, .reference = true, .mixed = false}, 3, false, false)},
        {"v1 vulkan, AMD both giving textures", v1_facts(PairEngine::v1_vulkan, gives_textures), {amd, amd}, false,
         streams_of(6, no_vvdec, 3, true, true)},
        {"v1 vulkan, AMD both, no textures", v1_facts(PairEngine::v1_vulkan, gives_no_textures), {amd, amd}, false,
         streams_of(4, no_vvdec, 3, true, true)},
        {"v1 vulkan, AMD both, VMAF alone", v1_facts(PairEngine::v1_vulkan, gives_textures, false, true, false),
         {amd, amd}, false, streams_of(4, no_vvdec, 3, true, true)},
        {"v1 cuda, AMD both", v1_facts(PairEngine::v1_cuda, gives_textures), {amd, amd}, false,
         streams_of(4, no_vvdec, -1, true, true)},
        {"v1 vulkan, AMD both, CPU metrics beside", v1_facts(PairEngine::v1_vulkan, gives_textures, true, false),
         {amd, amd}, false, streams_of(4, no_vvdec, 3, false, false)},
        {"v1 vulkan, AMD scaled", v1_facts(PairEngine::v1_vulkan, gives_textures), {amd, amd}, true,
         streams_of(6, no_vvdec, 3, true, true)},
        {"v1 vulkan, NVIDIA source, software test", v1_facts(PairEngine::v1_vulkan, gives_textures),
         {nvidia, software}, false, streams_of(4, no_vvdec, 3, true, true, HostSide::distorted)},
        {"v1 vulkan, software source, AMD test scaled", v1_facts(PairEngine::v1_vulkan, gives_textures),
         {software, amd}, true, streams_of(4, no_vvdec, 3, true, true)},
        {"v1 vulkan, NVIDIA and software, VMAF YUV beside",
         v1_facts(PairEngine::v1_vulkan, gives_textures, true, true), {nvidia, software}, false,
         streams_of(4, no_vvdec, 3, true, true)},
        {"v1 cuda, NVIDIA source, software test", v1_facts(PairEngine::v1_cuda, gives_textures), {nvidia, software},
         false, streams_of(4, no_vvdec, -1, true, true)},
        {"v1 vulkan, vvdec test", v1_facts(PairEngine::v1_vulkan, gives_textures, false, true, true, true),
         {nvidia, software}, false, streams_of(4, {.test = true, .reference = false, .mixed = false}, 3, true, true)},
    };
    for (const StreamsRow& row : rows) {
        SCOPED_TRACE(row.what);
        const StreamChoice chosen = choose_streams(row.facts, {plan_of(row.scaled), plan_of(row.scaled)}, row.decoders);
        EXPECT_EQ(chosen.pool, row.expected.pool);
        EXPECT_EQ(chosen.vvdec.test, row.expected.vvdec.test);
        EXPECT_EQ(chosen.vvdec.reference, row.expected.vvdec.reference);
        EXPECT_EQ(chosen.vvdec.mixed, row.expected.vvdec.mixed);
        EXPECT_EQ(chosen.vvdec_device, row.expected.vvdec_device);
        EXPECT_EQ(chosen.test_hands_over, row.expected.test_hands_over);
        EXPECT_EQ(chosen.reference_hands_over, row.expected.reference_hands_over);
        EXPECT_EQ(chosen.cpu_side, row.expected.cpu_side);
    }
}

// Windows' decoder is loaded to ask whether it gives textures only where the v1 pass would take six slots for them.
TEST(PairTransport, TexturesAreAskedOnlyForTheV1PassOnVulkanWithOneDecoder) {
    const std::string amd(amd_decoder), software(software_decoder);
    textures_asked = 0;
    static_cast<void>(choose_streams(v1_facts(PairEngine::v1_cuda, gives_textures), {plan_of(), plan_of()}, {amd, amd}));
    static_cast<void>(choose_streams(v1_facts(PairEngine::v1_vulkan, gives_textures, true, false),
                                     {plan_of(), plan_of()}, {amd, amd}));
    static_cast<void>(choose_streams(v1_facts(PairEngine::v1_vulkan, gives_textures), {plan_of(), plan_of()},
                                     {software, amd}));
    static_cast<void>(choose_streams(vulkan_facts(), {plan_of(), plan_of()}, {amd, amd}));
    EXPECT_EQ(textures_asked, 0);
    static_cast<void>(choose_streams(v1_facts(PairEngine::v1_vulkan, gives_textures), {plan_of(), plan_of()}, {amd, amd}));
    EXPECT_EQ(textures_asked, 1);
}

struct TransportRow {
    const char* what;
    StreamFacts facts;
    StreamChoice streams;
    TransportFacts opened;
    TransportChoice expected;
};

TransportFacts opened_of(bool may_share, bool as_planes_both, const std::string& test, const std::string& reference,
                         bool both_copy = false, bool apart = false, bool beside_takes_decoded = false,
                         bool gives_textures_both = false) {
    return {.may_share = may_share,
            .beside_takes_decoded = beside_takes_decoded,
            .both_copy_on_gpu = both_copy,
            .decoders_apart = apart,
            .as_planes_both = as_planes_both,
            .gives_textures_both = gives_textures_both,
            .test_decoder = test,
            .reference_decoder = reference};
}

StreamFacts beside_facts(PairEngine engine, bool hdr = false) {
    StreamFacts facts = engine == PairEngine::vulkan ? vulkan_facts(true) : v1_facts(engine, gives_textures, true);
    facts.hdr_beside = hdr;
    return facts;
}

StreamFacts with_vship(StreamFacts facts) {
    facts.vship_beside = true;
    return facts;
}

TransportChoice choice_of(std::vector<TransportStep> tries, std::string note, Transport fallback,
                          bool pictures = false) {
    return {.tries = std::move(tries), .note = std::move(note), .fallback = fallback, .pictures = pictures};
}

// The log lines of score_decoded (gpu_vmaf.cpp:1030-1094) and score_decoded_v1 (vmaf_v1_gpu.cpp:1620-1671).
const std::string vk = "VMAF with Vulkan: ";
const std::string v1 = "VMAF v1 with the GPU: ";
const TransportStep vk_shared{.transport = Transport::shared, .made = "", .failed = vk + "the frames go through system memory ("};
const TransportStep v1_shared{.transport = Transport::shared, .made = "", .failed = v1 + "the frames go through system memory ("};
const TransportStep vk_both_copy{
    .transport = Transport::both_copy,
    .made = vk + "the two videos' pictures copied on the GPU by their decoders into the engine's memory",
    .failed = vk + "the two videos' pictures are not both copied on the GPU ("};

// The ways each pass tries, in order, and the way it falls back to (score_decoded: gpu_vmaf.cpp:1030-1124;
// score_decoded_v1: vmaf_v1_gpu.cpp:1620-1693).
TEST(PairTransport, EachPassTriesItsWaysInOrderWithItsLogLines) {
    const std::string nvidia(nvidia_decoder), amd(amd_decoder), mf(media_foundation_decoder),
        intel(intel_decoder), apple(apple_decoder), software(software_decoder), vvdec(vvdec_decoder);
    const StreamChoice handing_over = streams_of(4, no_vvdec, 3, true, true);
    const StreamChoice keeping = streams_of(4, no_vvdec, 3, false, false);
    const VvdecUse vvdec_both{.test = true, .reference = true, .mixed = false};
    const VvdecUse vvdec_mixed{.test = true, .reference = false, .mixed = true};
    const VvdecUse vvdec_test{.test = true, .reference = false, .mixed = false};
    const std::vector<TransportRow> rows = {
        {"vulkan, NVIDIA both", vulkan_facts(), handing_over, opened_of(true, true, nvidia, nvidia),
         choice_of({vk_shared}, "", Transport::host_pairs)},
        {"vulkan, AMD (AMF) both", vulkan_facts(), handing_over, opened_of(true, false, amd, amd),
         choice_of({vk_shared}, "", Transport::download)},
        {"vulkan, AMD (Windows' decoder) both", vulkan_facts(), handing_over, opened_of(true, false, mf, mf),
         choice_of({vk_shared}, "", Transport::download)},
        {"vulkan, Windows' decoder and AMF's", vulkan_facts(), handing_over,
         opened_of(false, false, mf, amd, false, true),
         choice_of({}, vk + "the frames go through system memory (the videos' decoders share no GPU memory)",
                   Transport::download)},
        {"vulkan, Intel both", vulkan_facts(), keeping, opened_of(false, false, intel, intel),
         choice_of({}, "", Transport::download)},
        {"vulkan, Apple both", vulkan_facts(), keeping, opened_of(false, false, apple, apple),
         choice_of({}, "", Transport::download)},
        // Whole frames decoded for Vship: one download for all, never into a memory of lumas alone.
        {"vulkan, Intel both, Vship beside", with_vship(vulkan_facts()), keeping,
         opened_of(false, false, intel, intel), choice_of({}, "", Transport::host_pairs)},
        {"vulkan, Intel both, CPU metrics and Vship beside", with_vship(vulkan_facts(true, false)), keeping,
         opened_of(false, false, intel, intel), choice_of({}, "", Transport::host_pairs)},
        {"vulkan, Intel both, CPU metrics beside", vulkan_facts(true, false), keeping,
         opened_of(false, false, intel, intel), choice_of({}, "", Transport::beside_writes)},
        {"vulkan, software both, CPU metrics and Vship beside", with_vship(vulkan_facts(true, false)), keeping,
         opened_of(false, true, software, software), choice_of({}, "", Transport::beside_writes)},
        {"vulkan, software both", vulkan_facts(), keeping, opened_of(false, true, software, software),
         choice_of({}, "", Transport::host_pairs)},
        {"vulkan, NVIDIA test, software source",
         vulkan_facts(), streams_of(4, no_vvdec, 3, true, false, HostSide::reference),
         opened_of(false, true, nvidia, software),
         choice_of({{.transport = Transport::mixed_reference_on_cpu,
                     .made = vk + "the test video's pictures copied on the GPU by its decoder (nvidia) into the "
                                  "engine's memory, the other video's written there by the CPU",
                     .failed = vk + "the test video's pictures go through system memory ("}},
                   "", Transport::host_pairs)},
        {"vulkan, software test, AMD source", vulkan_facts(),
         streams_of(4, no_vvdec, 3, false, true, HostSide::distorted), opened_of(false, false, software, mf),
         choice_of({{.transport = Transport::mixed_test_on_cpu,
                     .made = vk + "the source's pictures copied on the GPU by its decoder (amd-mf) into the "
                                  "engine's memory, the other video's written there by the CPU",
                     .failed = vk + "the source's pictures go through system memory ("}},
                   "", Transport::download)},
        {"vulkan, NVIDIA both, CPU metrics beside", beside_facts(PairEngine::vulkan), keeping,
         opened_of(false, true, nvidia, nvidia), choice_of({}, "", Transport::beside_writes)},
        {"vulkan, NVIDIA both, VMAF YUV beside", beside_facts(PairEngine::vulkan), handing_over,
         opened_of(true, true, nvidia, nvidia, false, false, true), choice_of({vk_shared}, "", Transport::beside_writes)},
        {"vulkan, NVIDIA both, HDR VMAF beside taking them", beside_facts(PairEngine::vulkan, true), handing_over,
         opened_of(true, true, nvidia, nvidia, false, false, true), choice_of({vk_shared}, "", Transport::host_pairs)},
        {"vulkan, AMD both, HDR VMAF beside downloading", beside_facts(PairEngine::vulkan, true), handing_over,
         opened_of(true, false, amd, amd), choice_of({}, "", Transport::host_pairs)},
        {"vulkan, vvdec both", vulkan_facts(), streams_of(4, vvdec_both, 3, false, false),
         opened_of(false, false, vvdec, vvdec, true),
         choice_of({vk_both_copy},
                   vk + "vvdec-vulkan's pictures go through system memory (only a test video's are handed over to "
                        "the engine)",
                   Transport::host_pairs)},
        {"vulkan, vvdec test, NVIDIA source", vulkan_facts(), streams_of(4, vvdec_mixed, 3, true, true),
         opened_of(false, true, vvdec, nvidia, true),
         choice_of({vk_both_copy,
                    {.transport = Transport::mixed_reference_on_cpu,
                     .made = vk + "the test video decoded by vvdec-vulkan on the GPU and handed over there, the "
                                  "source's frames through system memory",
                     .failed = vk + "vvdec-vulkan's pictures go through system memory ("}},
                   "", Transport::host_pairs)},
        {"vulkan, vvdec test, software source", vulkan_facts(), streams_of(4, vvdec_mixed, 3, true, true),
         opened_of(false, true, vvdec, software),
         choice_of({{.transport = Transport::mixed_reference_on_cpu,
                     .made = vk + "the test video decoded by vvdec-vulkan on the GPU and handed over there, the "
                                  "source's frames through system memory",
                     .failed = vk + "vvdec-vulkan's pictures go through system memory ("}},
                   "", Transport::host_pairs)},
        {"vulkan, vvdec test, CPU metrics beside", beside_facts(PairEngine::vulkan),
         streams_of(4, vvdec_test, 3, false, false), opened_of(false, false, vvdec, nvidia, true),
         choice_of({}, vk + "vvdec-vulkan's pictures go through system memory (the metrics beside it read them)",
                   Transport::host_pairs)},
        {"v1 vulkan, NVIDIA both", v1_facts(PairEngine::v1_vulkan, gives_textures), handing_over,
         opened_of(true, true, nvidia, nvidia), choice_of({v1_shared}, "", Transport::host_pairs)},
        {"v1 vulkan, AMD both in six slots, textures", v1_facts(PairEngine::v1_vulkan, gives_textures),
         streams_of(6, no_vvdec, 3, true, true), opened_of(true, false, mf, mf, false, false, false, true),
         choice_of({v1_shared}, "", Transport::host_pairs, true)},
        {"v1 vulkan, AMD both in six slots, no textures", v1_facts(PairEngine::v1_vulkan, gives_textures),
         streams_of(6, no_vvdec, 3, true, true), opened_of(true, false, amd, amd),
         choice_of({v1_shared}, "", Transport::host_pairs)},
        {"v1 vulkan, textures in four slots", v1_facts(PairEngine::v1_vulkan, gives_textures), handing_over,
         opened_of(true, false, mf, mf, false, false, false, true), choice_of({v1_shared}, "", Transport::host_pairs)},
        {"v1 vulkan, Windows' decoder and AMF's", v1_facts(PairEngine::v1_vulkan, gives_textures), handing_over,
         opened_of(false, false, mf, amd, false, true),
         choice_of({}, v1 + "the frames go through system memory (the videos' decoders share no GPU memory)",
                   Transport::host_pairs)},
        {"v1 cuda, AMD both", v1_facts(PairEngine::v1_cuda, gives_textures), handing_over,
         opened_of(false, false, amd, amd), choice_of({}, "", Transport::host_pairs)},
        {"v1 vulkan, Intel both", v1_facts(PairEngine::v1_vulkan, gives_textures), handing_over,
         opened_of(false, false, intel, intel), choice_of({}, "", Transport::host_pairs)},
        {"v1 vulkan, software test, NVIDIA source", v1_facts(PairEngine::v1_vulkan, gives_textures),
         streams_of(4, no_vvdec, 3, true, true, HostSide::distorted), opened_of(false, true, software, nvidia),
         choice_of({{.transport = Transport::mixed_test_on_cpu,
                     .made = v1 + "the source's pictures copied on the GPU by its decoder (nvidia) into the "
                                  "scorers' memory, the other video's written there by the CPU",
                     .failed = v1 + "the source's pictures go through system memory ("}},
                   "", Transport::host_pairs)},
        {"v1 vulkan, NVIDIA both, CPU metrics beside", beside_facts(PairEngine::v1_vulkan), keeping,
         opened_of(false, true, nvidia, nvidia), choice_of({}, "", Transport::host_pairs)},
        {"v1 vulkan, NVIDIA both, HDR VMAF beside taking them", beside_facts(PairEngine::v1_vulkan, true),
         handing_over, opened_of(true, true, nvidia, nvidia, false, false, true),
         choice_of({v1_shared}, "", Transport::host_pairs)},
        {"v1 vulkan, vvdec both", v1_facts(PairEngine::v1_vulkan, gives_textures),
         streams_of(4, vvdec_both, 3, true, true), opened_of(false, false, vvdec, vvdec, true),
         choice_of({{.transport = Transport::both_copy,
                     .made = v1 + "vvdec-vulkan's pictures and the other video's copied on the GPU into the "
                                  "scorers' memory",
                     .failed = v1 + "vvdec-vulkan's pictures go through system memory ("}},
                   "", Transport::host_pairs)},
        {"v1 vulkan, vvdec test, CPU metrics beside", beside_facts(PairEngine::v1_vulkan),
         streams_of(4, vvdec_test, 3, false, false), opened_of(false, false, vvdec, nvidia, true),
         choice_of({}, v1 + "vvdec-vulkan's pictures go through system memory (the metrics beside read them)",
                   Transport::host_pairs)},
        {"v1 cuda, vvdec both", v1_facts(PairEngine::v1_cuda, gives_textures),
         streams_of(4, vvdec_both, -1, true, true), opened_of(false, false, vvdec, vvdec, true),
         choice_of({}, v1 + "vvdec-vulkan's pictures go through system memory", Transport::host_pairs)},
    };
    for (const TransportRow& row : rows) {
        SCOPED_TRACE(row.what);
        const TransportChoice chosen = choose_transport(row.facts, row.streams, row.opened);
        ASSERT_EQ(chosen.tries.size(), row.expected.tries.size());
        for (std::size_t index = 0; index < chosen.tries.size(); ++index) {
            EXPECT_EQ(chosen.tries[index].transport, row.expected.tries[index].transport);
            EXPECT_EQ(chosen.tries[index].made, row.expected.tries[index].made);
            EXPECT_EQ(chosen.tries[index].failed, row.expected.tries[index].failed);
        }
        EXPECT_EQ(chosen.note, row.expected.note);
        EXPECT_EQ(chosen.fallback, row.expected.fallback);
        EXPECT_EQ(chosen.pictures, row.expected.pictures);
    }
}

// The scorers are made the first way that works, each failure logged with its error, else the fallback way after
// the note; the fallback's own failure fails the pass.
TEST(PairTransport, TheScorersAreMadeTheFirstWayThatWorks) {
    const TransportChoice choice = choice_of({{.transport = Transport::both_copy, .made = "both", .failed = "not both ("},
                                              {.transport = Transport::shared, .made = "shared", .failed = "not shared ("}},
                                             "note", Transport::host_pairs);
    std::vector<std::string> lines;
    const auto log = [&](const std::string& line) { lines.push_back(line); };
    std::vector<Transport> tried;
    const auto failing_first = [&](Transport transport) {
        tried.push_back(transport);
        if (transport == Transport::both_copy) {
            throw std::runtime_error("no import");
        }
    };
    EXPECT_EQ(make_scorers<std::runtime_error>(choice, failing_first, log), Transport::shared);
    EXPECT_EQ(tried, (std::vector<Transport>{Transport::both_copy, Transport::shared}));
    EXPECT_EQ(lines, (std::vector<std::string>{"not both (no import)", "shared"}));
    lines.clear();
    const auto failing_but_last = [](Transport transport) {
        if (transport != Transport::host_pairs) {
            throw std::runtime_error("no");
        }
    };
    EXPECT_EQ(make_scorers<std::runtime_error>(choice, failing_but_last, log), Transport::host_pairs);
    EXPECT_EQ(lines, (std::vector<std::string>{"not both (no)", "not shared (no)", "note"}));
    bool fails = true;  // not a constant: no code after the call is unreachable
    const auto failing = [&fails](Transport) {
        if (fails) {
            throw std::runtime_error("none");
        }
    };
    EXPECT_THROW(make_scorers<std::runtime_error>(choice, failing, log), std::runtime_error);
    EXPECT_EQ(stays_on_gpu(Transport::mixed_test_on_cpu), true);
    EXPECT_EQ(stays_on_gpu(Transport::beside_writes), false);
    EXPECT_EQ(cpu_written_side(Transport::mixed_test_on_cpu), HostSide::distorted);
    EXPECT_EQ(cpu_written_side(Transport::shared), std::nullopt);
}

// PassRequirements keeps decode chroma layout and host-fallback transport in sync
// for side scorers (Vship and structural) on every GPU maker.
TEST(PairTransport, PassRequirementsKeepDecodeAndTransportInSync) {
    GpuPlan vmaf_with_psnr;
    vmaf_with_psnr.backend = PlanRoute::vulkan;
    vmaf_with_psnr.models = {{"vmaf", "vmaf_v0.6.1"}};
    vmaf_with_psnr.beside = {"psnr"};

    // Structural HDR (chroma) beside Vulkan VMAF + PSNR: needs 4:2:0 chroma AND host_pairs on Intel/Apple.
    const PassRequirements hdr_struct = pass_requirements(vmaf_with_psnr, PassRoster(vmaf_with_psnr), false, true, false);
    EXPECT_TRUE(hdr_struct.needs_420_chroma);
    EXPECT_TRUE(hdr_struct.has_attached_side);
    EXPECT_FALSE(hdr_struct.has_vship);
    const std::vector<DecodePlan> plans{plan_of(), plan_of()};
    const StreamFacts intel_facts = stream_facts_for(PairEngine::vulkan, vmaf_with_psnr, hdr_struct, plans, false);
    const StreamChoice intel_streams = choose_streams(intel_facts, plans, {std::string(intel_decoder), std::string(intel_decoder)});
    const TransportFacts intel_opened{.may_share = false, .as_planes_both = false};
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
    EXPECT_EQ(choose_transport(vship_facts, intel_streams, intel_opened).fallback, Transport::host_pairs);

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
