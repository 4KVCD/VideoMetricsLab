// A pass's app decoders failing (decode_fallback.h): what is said and switched, and the pass made once more without
// vvdec-vulkan where its process opened it. The Vship pass's own fallbacks are checked through remade_vship_pass
// (perceptual_cpu_test).

#include "vml/decode_fallback.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "test_scopes.h"
#include "vml/gpu_decoders.h"
#include "vml/direct_metrics.h"

namespace vml {
namespace {

using Statuses = std::vector<std::pair<std::string, StatusKind>>;

// A GPU decoder that says the packets repeat timestamps refuses the pair's app decoding (said before the fallback,
// as score_plan_as_planned said it); a pass that notes no pair, or another failure, refuses none. Nothing is
// distrusted here: the caller does that.
TEST(DecodeFallback, FallingBackToFfmpegRefusesAPairWhosePacketsRepeatTimestamps) {
    const test::DecodingTrusted trusted;
    Statuses statuses;
    Restart restart = Restart::none;
    const StatusCallback on_status = [&](const RunStatus& status) {
        statuses.emplace_back(status.text, status.kind);
        restart = status.restart;
    };
    const app_log::Logger log("vml.decode_fallback_test");
    const std::pair videos(std::filesystem::path("fallback-source.mkv"), std::filesystem::path("fallback-test.mkv"));
    const GpuDecodeFailedError repeats("the video's packets repeat timestamps.", std::string(nvidia_decoder), true,
                                       DecodeFailure::timestamps_repeat);
    fall_back_to_ffmpeg(repeats, "Decoding for VMAF on the GPU failed", log, on_status, &videos);
    EXPECT_EQ(statuses, (Statuses{{"fallback-source.mkv\nfallback-test.mkv", StatusKind::app_decoding_refused},
                                  {"GPU decoding failed (the video's packets repeat timestamps); decoding through "
                                   "FFmpeg instead\xE2\x80\xA6",
                                   StatusKind::decoder_fallback}}));
    EXPECT_EQ(restart, Restart::other_decoder);
    EXPECT_TRUE(app_decoding_refused(videos.first, videos.second));
    EXPECT_FALSE(gpu_decoding_distrusted());
    statuses.clear();
    const std::pair others(std::filesystem::path("other-source.mkv"), std::filesystem::path("other-test.mkv"));
    fall_back_to_ffmpeg(repeats, "Decoding in the Vship pass failed", log, on_status);
    fall_back_to_ffmpeg(GpuDecodeFailedError("frame 4 did not decode"), "Decoding for VMAF on the GPU failed", log,
                        on_status, &others);
    EXPECT_EQ(statuses.size(), 2u);
    EXPECT_FALSE(app_decoding_refused(others.first, others.second));
}

// A process that opened vvdec-vulkan and failed runs once more with it off; one that did not open it, one whose
// failure ends the run, and a second failure are thrown as they are.
TEST(DecodeFallback, APassThatOpenedVvdecVulkanAndFailedRunsOnceMoreWithoutIt) {
    const test::DecodingTrusted trusted;
    Statuses statuses;
    const StatusCallback on_status = [&statuses](const RunStatus& status) {
        statuses.emplace_back(status.text, status.kind);
    };
    int attempts = 0;
    // An attempt that opens vvdec-vulkan where `opens`, and fails its first `failures` times with `error`.
    const auto attempt = [&attempts](bool opens, int failures, const std::exception_ptr& error) {
        return [&attempts, opens, failures, error](bool& vvdec_used) {
            vvdec_used = opens;
            if (++attempts <= failures) {
                std::rethrow_exception(error);
            }
            return attempts;
        };
    };
    const auto crashed = std::make_exception_ptr(std::runtime_error("the process crashed"));
    EXPECT_EQ(again_without_vulkan_decoders(attempt(true, 1, crashed), {}, on_status), 2);
    EXPECT_EQ(statuses, (Statuses{{"its pass failed: the process crashed", StatusKind::vvdec_off}}));
    EXPECT_TRUE(vvdec_turned_off());

    trust_gpu_decoding();
    attempts = 0;
    EXPECT_THROW(again_without_vulkan_decoders(attempt(true, 2, crashed), {}, on_status), std::runtime_error);
    EXPECT_EQ(attempts, 2);
    trust_gpu_decoding();
    attempts = 0;
    EXPECT_THROW(again_without_vulkan_decoders(attempt(false, 1, crashed), {}, on_status), std::runtime_error);
    EXPECT_EQ(attempts, 1);
    attempts = 0;
    EXPECT_THROW(
        again_without_vulkan_decoders(attempt(true, 1, std::make_exception_ptr(Cancelled())), {}, on_status), Cancelled);
    EXPECT_EQ(attempts, 1);
    attempts = 0;  // a video that ends early does so with any decoder
    EXPECT_THROW(again_without_vulkan_decoders(
                     attempt(true, 1, std::make_exception_ptr(ComparisonCutShortError("it ends early"))), {}, on_status),
                 ComparisonCutShortError);
    EXPECT_EQ(attempts, 1);
    EXPECT_FALSE(vvdec_turned_off());

    // ProRes on FFmpeg's Vulkan decoder, as the plan says: again with the plan's video on the CPU, but not for a
    // GPU metric beside VMAF that failed
    const HardwareDecoding prores{"vulkan", "cuda"};
    attempts = 0;
    EXPECT_THROW(again_without_vulkan_decoders(
                     attempt(false, 1, std::make_exception_ptr(GpuMetricsFailed("CAMBI on the GPU failed"))), prores,
                     on_status),
                 GpuMetricsFailed);
    EXPECT_EQ(attempts, 1);
    EXPECT_FALSE(vulkan_prores_turned_off());
    attempts = 0;
    EXPECT_EQ(again_without_vulkan_decoders(attempt(false, 1, crashed), prores, on_status), 2);
    EXPECT_TRUE(vulkan_prores_turned_off());
    EXPECT_FALSE(vvdec_turned_off());
    EXPECT_EQ(decoding_now(prores), (HardwareDecoding{std::nullopt, "cuda"}));
    EXPECT_EQ(decoder_here("vulkan"), decoder_here(std::nullopt));
    trust_gpu_decoding();
    EXPECT_EQ(decoding_now(prores), prores);
}

}  // namespace
}  // namespace vml
