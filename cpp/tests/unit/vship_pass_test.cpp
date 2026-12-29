// What a Vship pass decides and makes without Vship's library or a GPU (vship_pass_parts.h): how each video's pictures
// are laid out, which frames are decoded and scored, and the results its lanes' scores become.
#include "vship_pass_parts.h"

#include "vml/gpu_decoders.h"
#include "vml/run_status.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vml {
namespace {

using namespace vship_parts;

VideoInfo video(int width, int height, const std::string& pix_fmt) {
    VideoInfo info;
    info.path = "video.mkv";
    info.width = width;
    info.height = height;
    info.pix_fmt = pix_fmt;
    info.codec_name = "hevc";
    info.fps = 24.0;
    info.duration = 10.0;
    info.nb_frames = 240;
    return info;
}

// Two 10 s videos at 24 fps, `frames` of them compared (an end of 0: to the end), every `step`-th.
DirectMetricRequest request_of(std::pair<long long, long long> frames = {}, int step = 1) {
    DirectMetricRequest request;
    request.source = video(1920, 1080, "yuv420p");
    request.distorted = request.source;
    request.options.n_subsample = step;
    request.options.set_compared_range({frames.first, frames.second, RangeUnit::frames});
    return request;
}

PassPlan pass_of(std::vector<std::string> keys) {
    PassPlan plan;
    plan.keys = std::move(keys);
    return plan;
}

using Pairs = std::pair<long long, long long>;

// An 8-bit video FFmpeg's GPU decoding gives as NV12 is taken so only where FFmpeg does not scale it: scaled in NV12
// its pictures, and so its scores, would not be those of every other way of decoding it. 10-bit P010 always is.
TEST(VshipPass, OnlyAnUnscaledEightBitVideoStaysNv12) {
    DirectMetricRequest request = request_of();
    request.options.scale_direction = ScaleDirection::distorted_to_source;
    PassPlan plan;
    plan.decoding = {"cuda", "cuda"};
    const auto layout = [](const VideoPlan& planned) {
        return planned.passthrough ? planned.passthrough->second : std::string();
    };
    std::array<VideoPlan, 2> videos = plan_videos(request, plan);
    EXPECT_EQ(layout(videos[0]), "nv12");
    EXPECT_EQ(layout(videos[1]), "nv12");

    request.distorted = video(960, 540, "yuv420p");
    videos = plan_videos(request, plan);
    EXPECT_EQ(layout(videos[0]), "nv12");
    EXPECT_EQ(layout(videos[1]), "");
    EXPECT_EQ(videos[1].image.pixel_format, "yuv420p");
    EXPECT_EQ(videos[1].size, std::pair(1920, 1080));

    request.distorted = video(1920, 1080, "yuv420p");
    request.distorted.resample_via = std::pair(960, 540);  // a resolution test's: down and up again
    EXPECT_EQ(layout(plan_videos(request, plan)[1]), "");

    request.distorted = video(960, 540, "yuv420p10le");
    EXPECT_EQ(layout(plan_videos(request, plan)[1]), "p010le");

    plan.decoding = {"cuda", std::nullopt};  // decoded in software: planes
    EXPECT_EQ(layout(plan_videos(request, plan)[1]), "");
}

TEST(VshipPass, SoftwareRecoveryReplacesOnlyTheRefusedDecoder) {
    DirectMetricRequest request = request_of();
    request.source = request.distorted = video(1920, 1080, "yuv422p10le");
    auto plan = pass_of({"ssimulacra2"});
    plan.decoding = {"cuda", "cuda"};
    const auto videos = plan_videos(request, plan);
    const auto retry = [&](const VideoPlan& refused) {
        auto actual = plan.decoding;
        decoder_for(actual, refused.side) = opened_decoder(software_decoder);
        return status_from_json(status_json(decoding_status("Vship GPU", actual))).decoding;
    };
    EXPECT_EQ(retry(videos[0]), (HardwareDecoding{std::nullopt, "cuda"}));
    EXPECT_EQ(retry(videos[1]), (HardwareDecoding{"cuda", std::nullopt}));
}

// A video that does not say where its chroma samples lie is given to Vship with the other's place.
TEST(VshipPass, AVideoWithoutChromaSitingIsDescribedWithTheOthers) {
    DirectMetricRequest request = request_of();
    request.source.chroma_location = "topleft";
    const auto [source, distorted] = plan_videos(request, PassPlan{});
    EXPECT_EQ(source.colour.chromaLocation, distorted.colour.chromaLocation);
    request.source.chroma_location = "";
    EXPECT_NE(plan_videos(request, PassPlan{})[0].colour.chromaLocation, source.colour.chromaLocation);
}

// The frames a pass decodes, and which of its pairs are scored: those before the range are CVVDP's look back, and a
// video may end before any pair of the range.
TEST(VshipPass, OnlyTheRangesPairsAreScored) {
    const PassFrames whole = plan_frames(request_of(), {"ssimulacra2", "cvvdp"});
    EXPECT_EQ(whole.expected, 240);
    EXPECT_EQ(pairs_in_range(whole, 240), Pairs(0, 240));

    // CVVDP scores whole seconds, 4 and 5, and reads the second before them; the others' frames are 100 to 149.
    const PassFrames range = plan_frames(request_of({100, 150}), {"ssimulacra2", "cvvdp"});
    EXPECT_EQ(range.range.decode_start, 72);
    EXPECT_EQ(range.range.decode_end, 151);
    EXPECT_EQ(range.expected, 151 - 72);
    EXPECT_EQ(range.cvvdp_range.start, 96);
    EXPECT_EQ(range.cvvdp_range.end, 144);
    EXPECT_EQ(pairs_in_range(range, 79), Pairs(28, 78));
    EXPECT_EQ(pairs_in_range(range, 50), Pairs(28, 50));  // a video ended within the range
    EXPECT_EQ(pairs_in_range(range, 10), Pairs(10, 10));  // and before it: none, not fewer than none

    // Every fifth frame, 100 decoded first; the first of them in the range is 105.
    const PassFrames stepped = plan_frames(request_of({101, 163}, 5), {"butteraugli"});
    EXPECT_EQ(stepped.range.decode_start, 100);
    EXPECT_EQ(stepped.expected, 63);
    EXPECT_EQ(stepped.total_units, 65);  // whole steps
    EXPECT_EQ(pairs_in_range(stepped, 13), Pairs(1, 13));

    const PassFrames to_the_end = plan_frames(request_of({200, 0}), {"butteraugli"});
    EXPECT_EQ(to_the_end.expected, 40);
    EXPECT_EQ(pairs_in_range(to_the_end, 40), Pairs(0, 40));
}

TEST(VshipPass, MetricsOfOtherStepsShareNoPass) {
    EXPECT_NO_THROW(plan_frames(request_of({}, 2), {"ssimulacra2", "butteraugli"}));
    EXPECT_THROW(plan_frames(request_of({}, 2), {"ssimulacra2", "cvvdp"}), VshipUnavailableError);  // CVVDP: every frame
}

// Each pair's score is given its frame's number and time in the whole videos.
TEST(VshipPass, ScoresAreNumberedAsTheWholeVideosFrames) {
    const DirectMetricRequest request = request_of({101, 163}, 5);
    const PassFrames frames = plan_frames(request, {"butteraugli"});
    PassScores scores;
    scores.pairs = 3;
    scores.by_metric = {{"butteraugli", {1.0F, 2.0F, 3.0F}}};
    const MetricResultSet results =
        pass_results(request, pass_of({"butteraugli"}), frames, "Vship-fast 9", scores);
    ASSERT_EQ(results.keys(), std::vector<std::string>{"butteraugli"});
    const FrameMetricResult& found = *results.frame("butteraugli");
    EXPECT_EQ(found.frame, (std::vector<int>{105, 110}));
    EXPECT_EQ(found.time, (std::vector<double>{105 / 24.0, 110 / 24.0}));
    EXPECT_EQ(found.values, (std::vector<float>{2.0F, 3.0F}));  // frame 100's is not the range's
    EXPECT_EQ(found.provenance.parameters.at("range_frames"), "[101,163]");
    EXPECT_EQ(found.provenance.parameters.at("coverage_step"), "5");
}

// CVVDP's score of a range is its own seconds', as they are saved; a whole run's says how far its last second reached.
TEST(VshipPass, CvvdpKeepsItsRangesSeconds) {
    const std::vector<CvvdpWindow> seconds{{72, 24, 9.123456789}, {96, 24, 8.234567891}, {120, 20, 7.345678912}};
    PassScores scores;
    scores.pairs = 79;
    scores.cvvdp = PassScores::Cvvdp{CvvdpSettings{}, seconds};

    const DirectMetricRequest ranged = request_of({100, 150});
    const MetricResultSet of_range =
        pass_results(ranged, pass_of({"cvvdp"}), plan_frames(ranged, {"cvvdp"}), "Vship-fast 9", scores);
    const SequenceMetricResult& found = *of_range.sequence("cvvdp");
    EXPECT_EQ(found.frame, (std::vector<int>{96, 120}));
    EXPECT_EQ(found.score, pool_cvvdp_windows({{96, 24, 8.234567891F}, {120, 20, 7.345678912F}}));
    EXPECT_EQ(found.provenance.parameters.at("range_frames"), "[96,140]");

    const DirectMetricRequest all = request_of();
    const MetricResultSet of_all =
        pass_results(all, pass_of({"cvvdp"}), plan_frames(all, {"cvvdp"}), "Vship-fast 9", scores);
    EXPECT_EQ(of_all.sequence("cvvdp")->score, pool_cvvdp_windows(seconds));
    EXPECT_EQ(of_all.sequence("cvvdp")->provenance.parameters.at("cvvdp_frames_reached"), "140");
    EXPECT_FALSE(of_all.sequence("cvvdp")->provenance.parameters.contains("range_frames"));

    scores.cvvdp->windows.clear();  // no second scored: no score, not a zero
    EXPECT_TRUE(std::isnan(pass_results(all, pass_of({"cvvdp"}), plan_frames(all, {"cvvdp"}), "", scores)
                               .sequence("cvvdp")
                               ->score));
}

// VMAF's pass decodes a second before a range and a frame after it, and every frame: Vship takes those its own pass
// would decode, from that pass's pictures.
TEST(VshipPass, BesideVmafItTakesItsOwnPassesFrames) {
    const PassFrames every_third = plan_frames(request_of({100, 110}, 3), {"ssimulacra2"});
    std::vector<long long> taken;
    for (long long frame = 72; frame < 111; ++frame) {
        if (takes_frame(every_third, frame)) {
            taken.push_back(frame);
        }
    }
    EXPECT_EQ(taken, (std::vector<long long>{99, 102, 105, 108}));
    const PassFrames whole = plan_frames(request_of(), {"ssimulacra2"});
    EXPECT_TRUE(takes_frame(whole, 0) && takes_frame(whole, 1'000'000));  // the videos' end ends it
}

// Which pictures of VMAF's pass Vship scores as its own pass would, and how it reads an 8-bit video there that is
// compared at 10 bits: its samples' depth changes, its colours do not.
TEST(VshipPass, VmafsPicturesServeVshipUnlessAnEightBitVideoIsWidenedAndChanged) {
    VideoInfo eight = video(1920, 1080, "yuv420p");
    EXPECT_FALSE(vmaf_form_refusal(eight, true, 8));
    EXPECT_FALSE(vmaf_form_refusal(eight, false, 10));
    EXPECT_TRUE(vmaf_form_refusal(eight, true, 10));
    EXPECT_FALSE(vmaf_form_refusal(video(1920, 1080, "yuv420p10le"), true, 10));
    EXPECT_FALSE(vmaf_form_refusal(video(1920, 1080, "yuv422p10le"), false, 10));  // with its own chroma
    EXPECT_TRUE(vmaf_form_refusal(video(1920, 1080, "yuv422p10le"), true, 10));
    EXPECT_TRUE(vmaf_form_refusal(video(1920, 1080, "gbrp"), false, 8));
    EXPECT_TRUE(vmaf_form_refusal(video(1920, 1080, "yuv420p12le"), false, 12));
    eight.color_range = "pc";
    EXPECT_FALSE(vmaf_form_refusal(eight, false, 8));
    EXPECT_TRUE(vmaf_form_refusal(eight, false, 10));

    const VideoPlan own = plan_videos(request_of(), pass_of({"ssimulacra2"}))[0];
    const VideoPlan widened = in_vmaf_form(own, 10);
    EXPECT_EQ(own.image.pixel_format, "yuv420p");
    EXPECT_EQ(widened.image.pixel_format, "yuv420p10le");
    EXPECT_EQ(widened.layout.frame_bytes, 2 * own.layout.frame_bytes);
    EXPECT_NE(widened.colour.sample, own.colour.sample);
    EXPECT_EQ(widened.colour.YUVMatrix, own.colour.YUVMatrix);
    EXPECT_EQ(in_vmaf_form(own, 8).image.pixel_format, "yuv420p");

    VideoPlan full_chroma = own;
    full_chroma.info.pix_fmt = "yuv444p";
    full_chroma.image = vship_image_format(full_chroma.info);
    EXPECT_EQ(in_vmaf_form(full_chroma, 10).image.pixel_format, "yuv444p10le");
}

}  // namespace
}  // namespace vml
