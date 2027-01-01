// How a video's film grain is scored (film_grain_scoring.h): the choice and
// the grain nothing here adds as it should, what FFmpeg's decoding is told,
// which decoders may make the pictures, and what the saved scores record.
#include "vml/decoder_capabilities.h"
#include "vml/film_grain_scoring.h"

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <tuple>

#include "grain_decoding.h"
#include "vml/analysis_request.h"
#include "vml/decode_errors.h"
#include "vml/decode_plan.h"
#include "vml/film_grain_detect.h"
#include "vml/hardware_decoding.h"
#include "vml/results_summary.h"
#include "vml/score_identity.h"

namespace vml {
namespace {

VideoInfo grain_video(const std::string& codec, const std::string& pix_fmt, std::optional<unsigned> kinds,
                      std::optional<bool> with = std::nullopt) {
    VideoInfo info;
    info.path = "clip.mkv";
    info.codec_name = codec;
    info.pix_fmt = pix_fmt;
    info.width = 1920;
    info.height = 1080;
    info.film_grain = kinds;
    info.with_film_grain = with;
    return info;
}

constexpr unsigned h274 = film_grain_h274, model_1 = film_grain_h274_model_1, afgs1 = film_grain_afgs1,
                   av1 = film_grain_av1, av2 = film_grain_av2;

// Each kind of grain, codec, depth and choice: how it is scored, whether a
// reason is given for leaving it out, whether only the app's decoder may make
// its pictures, and what a saved score records (nothing where every score
// made before the choice existed scored it so).
TEST(FilmGrainScoring, EachVideoIsScoredWithOrWithoutItsGrainAsItCanBe) {
    const std::string h274_id(score_identity::film_grain_h274), afgs1_id(score_identity::film_grain_afgs1),
        av2_id(score_identity::film_grain_av2), left_out(score_identity::film_grain_left_out);
    const std::optional<std::string> av1_id;  // every route adds it as dav1d does
    struct Case {
        VideoInfo info;
        GrainScoring scoring;
        bool why;
        bool only_the_app;
        std::optional<std::string> identity;
    };
    const Case cases[] = {
        {grain_video("vvc", "yuv420p10le", std::nullopt), GrainScoring::none, false, false, std::nullopt},
        {grain_video("vvc", "yuv420p10le", 0u), GrainScoring::none, false, false, std::nullopt},
        {grain_video("vvc", "yuv420p10le", h274), GrainScoring::with, false, true, h274_id},
        {grain_video("vvc", "yuv420p10le", model_1, true), GrainScoring::with, false, true, h274_id},
        {grain_video("vvc", "yuv420p10le", h274, false), GrainScoring::without, false, false, std::nullopt},
        {grain_video("vvc", "yuv420p10le", model_1, false), GrainScoring::without, false, false, std::nullopt},
        {grain_video("vvc", "yuv420p", h274, false), GrainScoring::without, false, false, left_out},
        {grain_video("vvc", "yuv420p10le", h274 | afgs1), GrainScoring::without, true, false, left_out},
        {grain_video("vvc", "yuv420p10le", afgs1), GrainScoring::with, false, false, afgs1_id},
        {grain_video("hevc", "yuv420p10le", h274), GrainScoring::without, true, false, std::nullopt},
        {grain_video("hevc", "yuv420p", h274), GrainScoring::without, true, false, left_out},
        {grain_video("h264", "yuv420p", model_1), GrainScoring::without, true, false, std::nullopt},
        {grain_video("hevc", "yuv420p10le", afgs1), GrainScoring::with, false, false, afgs1_id},
        {grain_video("hevc", "yuv420p10le", afgs1, false), GrainScoring::without, false, false, left_out},
        {grain_video("h264", "yuv420p", afgs1), GrainScoring::without, true, false, std::nullopt},
        {grain_video("av1", "yuv420p10le", av1), GrainScoring::with, false, false, av1_id},
        {grain_video("av1", "yuv420p10le", av1, false), GrainScoring::without, false, false, left_out},
        {grain_video("av2", "yuv420p10le", av2), GrainScoring::with, false, false, av2_id},
        {grain_video("av2", "yuv420p10le", av2, false), GrainScoring::without, false, false, left_out},
    };
    for (const Case& expected : cases) {
        SCOPED_TRACE(expected.info.codec_name + " " + expected.info.pix_fmt + " " +
                     std::to_string(expected.info.film_grain.value_or(99)) + " " +
                     (expected.info.with_film_grain ? (*expected.info.with_film_grain ? "with" : "without") : "-"));
        const FilmGrainScoring grain = effective_film_grain(expected.info);
        EXPECT_EQ(grain.scoring, expected.scoring);
        EXPECT_EQ(!grain.why_without.empty(), expected.why);
        EXPECT_EQ(app_managed_only(grain), expected.only_the_app);
        EXPECT_EQ(film_grain_identity(expected.info), expected.identity);
        // What the window compares: the same, but outside Windows AV1's grain
        // added is not grain not known.
#ifdef _WIN32
        EXPECT_EQ(film_grain_route_identity(expected.info), expected.identity);
#else
        const bool av1_added = expected.info.codec_name == "av1" && grain.scoring == GrainScoring::with;
        EXPECT_EQ(film_grain_route_identity(expected.info),
                  av1_added ? std::optional(std::string(score_identity::film_grain_av1)) : expected.identity);
#endif
        // A choice to make: grain read, and none forced out.
        EXPECT_EQ(film_grain_choosable(expected.info), grain.scoring != GrainScoring::none && !expected.why);
    }
    // Forced out whatever is chosen, and said so.
    EXPECT_FALSE(effective_film_grain(grain_video("hevc", "yuv420p10le", h274, false)).why_without.empty());
    EXPECT_FALSE(film_grain_choosable(grain_video("hevc", "yuv420p10le", h274, false)));
    EXPECT_TRUE(film_grain_choosable(grain_video("vvc", "yuv420p10le", h274, false)));
    EXPECT_EQ(film_grain_default_choice("with"), true);
    EXPECT_EQ(film_grain_default_choice("without"), false);
    EXPECT_EQ(film_grain_default_choice(""), std::nullopt);  // ask
    EXPECT_EQ(film_grain_default_choice("With"), std::nullopt);
    // As a video is read: a comparison file's choice first, then the other
    // of its twin's, then Settings'.
    EXPECT_EQ(film_grain_choice_on_read(false, true, "with"), false);
    EXPECT_EQ(film_grain_choice_on_read(std::nullopt, false, "with"), false);
    EXPECT_EQ(film_grain_choice_on_read(std::nullopt, std::nullopt, "without"), false);
    EXPECT_EQ(film_grain_choice_on_read(std::nullopt, std::nullopt, ""), std::nullopt);
}

// The decoders the scores are made with and Video Compare's take one rule
// (grain_decoding.h): VVdeC for every VVC stream, FFmpeg's decoders told to
// leave the grain out, dav1d's switch; and FFmpeg's pictures in the viewers
// leave out what it would not add as the scores have it.
TEST(FilmGrainScoring, EveryDecoderAddsOrLeavesOutTheGrainAsItIsScored) {
    const auto named = [](const GrainDecoding& decoding) {
        return decoding.decoder != nullptr ? std::string(decoding.decoder) : std::string();
    };
    using Options = std::vector<std::string>;
    const Options left_out{"-export_side_data", "film_grain"};
    struct Case {
        VideoInfo info;
        std::string decoder;
        bool export_grain;
        bool apply_grain;
        Options pictures;  // FFmpeg's, in Frame Compare and the playback fallback
    };
    const Case cases[] = {
        {grain_video("vvc", "yuv420p10le", h274), "libvvdec", false, true, left_out},  // FFmpeg cannot add it
        {grain_video("vvc", "yuv420p10le", model_1), "libvvdec", false, true, left_out},
        {grain_video("vvc", "yuv420p10le", h274, false), "libvvdec", true, false, left_out},
        {grain_video("vvc", "yuv420p10le", afgs1), "libvvdec", false, true, {}},
        {grain_video("hevc", "yuv420p", h274), "", true, false, left_out},  // forced out
        {grain_video("av1", "yuv420p10le", av1), "", false, true, {}},
        {grain_video("av1", "yuv420p10le", av1, false), "", true, false, left_out},
        {grain_video("vvc", "yuv420p10le", 0u), "libvvdec", false, true, {}},
        {grain_video("vvc", "yuv420p", std::nullopt), "libvvdec", false, true, {}},  // not known: as VVdeC adds it
    };
    for (const Case& expected : cases) {
        SCOPED_TRACE(expected.info.codec_name + " " + std::to_string(expected.info.film_grain.value_or(99)));
        const GrainDecoding got = video_grain_decoding(expected.info);
        EXPECT_EQ(named(got), expected.decoder);
        EXPECT_EQ(got.export_grain, expected.export_grain);
        EXPECT_EQ(got.apply_grain, expected.apply_grain);
        EXPECT_EQ(picture_grain_options(expected.info), expected.pictures);
    }
}

// VVdeC decodes every VVC video but one with the palette mode, which FFmpeg's decoder takes on every route.
TEST(FilmGrainScoring, VvcWithThePaletteModeIsFfmpegs) {
    VideoInfo video = grain_video("vvc", "yuv444p10le", 0u);
    video.width = 1280;
    video.height = 720;
    EXPECT_TRUE(decoded_by_the_app(video));
    EXPECT_NO_THROW(plan_decode(video, std::nullopt));
    video.vvc_palette = true;
    EXPECT_FALSE(decoded_by_the_app(video));
    EXPECT_THROW(plan_decode(video, std::nullopt), GpuDecodeUnavailableError);
    EXPECT_EQ(video_grain_decoding(video).decoder, nullptr);
}

// VVdeC's own parse delay for the threads, (threads * 24) >> 4 at most 48;
// Video Compare's, half of it and at least 2; and scoring's, one per thread,
// at least 2 and at most 48 (grain_decoding.h).
TEST(FilmGrainScoring, VvdecParsesAheadAsTheRuleForEachUseSays) {
    for (const auto& [threads, vvdec, video_compare, scoring] :
         {std::tuple(0u, 0u, 2u, 2u), std::tuple(1u, 1u, 2u, 2u), std::tuple(16u, 24u, 12u, 16u),
          std::tuple(24u, 36u, 18u, 24u), std::tuple(32u, 48u, 24u, 32u), std::tuple(64u, 48u, 24u, 48u)}) {
        EXPECT_EQ(vvdec_default_parse_delay(threads), vvdec) << threads << " threads";
        EXPECT_EQ(video_compare_parse_delay(threads), video_compare) << threads << " threads";
        EXPECT_EQ(scoring_parse_delay(threads), scoring) << threads << " threads";
    }
}

// The results' JSON and CSV record a video's film grain and how it was
// scored; a video without grain has nothing more than before.
TEST(FilmGrainScoring, TheResultsSayHowEachVideosGrainWasScored) {
    nlohmann::ordered_json entry;
    add_media(entry, grain_video("hevc", "yuv420p10le", 0u));
    EXPECT_FALSE(entry.contains("film_grain"));
    add_media(entry, grain_video("vvc", "yuv420p10le", h274, false));
    EXPECT_EQ(entry.at("film_grain"),
              (nlohmann::ordered_json{{"kinds", {"h274"}}, {"scored", "without"}}));
    add_media(entry, grain_video("hevc", "yuv420p10le", h274 | afgs1));
    EXPECT_EQ(entry.at("film_grain").at("scored"), "without");
    EXPECT_EQ(entry.at("film_grain").at("kinds"), (nlohmann::ordered_json{"h274", "afgs1"}));
    EXPECT_TRUE(entry.at("film_grain").contains("why_without"));
}

// FFmpeg's decoding is told to leave the grain out, and refuses to make the
// pictures of H.274's grain added: it adds it at 8 bits only, rounded down.
TEST(FilmGrainScoring, FfmpegLeavesTheGrainOutOrRefusesToAddH274s) {
    using Options = std::vector<std::string>;
    EXPECT_EQ(grain_video("vvc", "yuv420p10le", 0u).decode_options(), Options{});
    EXPECT_EQ(grain_video("vvc", "yuv420p10le", h274, false).decode_options(),
              (Options{"-export_side_data", "film_grain"}));
    EXPECT_EQ(grain_video("hevc", "yuv420p", h274).decode_options(), (Options{"-export_side_data", "film_grain"}));
    EXPECT_EQ(grain_video("hevc", "yuv420p10le", afgs1).decode_options(), Options{});  // FFmpeg 9 adds it
    EXPECT_EQ(grain_video("av1", "yuv420p10le", av1).decode_options(), Options{});
    EXPECT_THROW(grain_video("vvc", "yuv420p10le", h274).decode_options(), FilmGrainRefusal);
    EXPECT_EQ(grain_video("vvc", "yuv420p10le", h274).input_options(), Options{});  // stream copies, ffprobe
}

// No GPU decoder adds H.274's grain or AFGS1; AMD's in the app and Apple's
// cannot leave AV1's out, and Apple's is not known to add it. Video
// Compare's FFmpeg D3D11VA does both.
TEST(FilmGrainScoring, GrainNoGpuDecoderAddsOrLeavesOutIsDecodedInSoftware) {
    DecodingCapabilities pc;
    pc.hwaccels = {"cuda", "d3d11va"};
    pc.vendors = {GpuVendor::nvidia, GpuVendor::amd};
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, grain_video("hevc", "yuv420p10le", afgs1)), std::nullopt);
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, grain_video("hevc", "yuv420p10le", afgs1, false)), "cuda");
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, grain_video("hevc", "yuv420p10le", h274)), "cuda");  // left out
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, grain_video("av1", "yuv420p10le", av1, false)), "cuda");
    EXPECT_EQ(pick_decode(pc, GpuVendor::amd, grain_video("av1", "yuv420p10le", av1)), "d3d11va");
    EXPECT_EQ(pick_decode(pc, GpuVendor::amd, grain_video("av1", "yuv420p10le", av1, false)), std::nullopt);
    EXPECT_EQ(software_decoding_reason(grain_video("av1", "yuv420p10le", av1, false), true),
              "no GPU decoder here for av1 that leaves its film grain out (AMD's and Apple's cannot)");
    EXPECT_FALSE(grain_needs_software_decoding(grain_video("av1", "yuv420p10le", av1, false), "d3d11va"));
    EXPECT_TRUE(grain_needs_software_decoding(grain_video("av1", "yuv420p10le", av1, false), "videotoolbox"));
    EXPECT_TRUE(grain_needs_software_decoding(grain_video("vvc", "yuv420p10le", h274), "d3d11va"));
    DecodingCapabilities mac;
    mac.hwaccels = {"videotoolbox"};
    mac.profiles["videotoolbox"].codecs = std::set<std::string>{"av1"};
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, grain_video("av1", "yuv420p10le", 0u), MacGpuDecoding::on),
              "videotoolbox");
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, grain_video("av1", "yuv420p10le", av1), MacGpuDecoding::on),
              std::nullopt);
    // AV1 whose grain is not known: as dav1d decodes it on a Mac (it may have
    // grain), as before on Windows' routes, which add it alike.
    const VideoInfo av1_unknown = grain_video("av1", "yuv420p10le", std::nullopt);
    EXPECT_TRUE(grain_needs_software_decoding(av1_unknown, "videotoolbox"));
    EXPECT_FALSE(grain_needs_software_decoding(av1_unknown, "d3d11va"));
    EXPECT_FALSE(grain_needs_software_decoding(grain_video("hevc", "yuv420p10le", std::nullopt), "videotoolbox"));
    EXPECT_EQ(pick_decode(mac, GpuVendor::automatic, av1_unknown, MacGpuDecoding::on), std::nullopt);
    EXPECT_EQ(pick_decode(pc, GpuVendor::nvidia, av1_unknown), "cuda");
#ifdef __APPLE__
    EXPECT_EQ(software_decoding_reason(av1_unknown, true),
              "its film grain is not known, and Apple's decoder may leave it out");
#else
    EXPECT_EQ(software_decoding_reason(av1_unknown, true), "no GPU decoder here for av1");
#endif
}

// A comparison of videos with no grain keeps the identity its saved scores
// were filed under; one with grain records each side's, so that its scores
// with and without the grain are saved apart. Which decoder made a VVC
// video's pictures is not recorded: VVdeC's scores and FFmpeg's are the same
// ones (0fe441b's identity hid every VVC score saved before it).
TEST(FilmGrainScoring, SavedScoresAreFiledUnderEachSidesGrainAlone) {
    const VideoInfo plain = grain_video("hevc", "yuv420p10le", 0u);
    const auto recipe = [](const VideoInfo& source, const VideoInfo& distorted) {
        return analysis_request(VmafOptions{}, {"psnr"}, {}, CvvdpSettings{}, source, distorted).recipe.identity();
    };
    const nlohmann::json before = recipe(VideoInfo{}, VideoInfo{});
    EXPECT_FALSE(before.contains("film_grain"));
    EXPECT_EQ(recipe(plain, grain_video("hevc", "yuv420p10le", h274, false)), before);  // as every run scored it
    const VideoInfo vvc = grain_video("vvc", "yuv420p10le", h274, false);
    EXPECT_EQ(recipe(plain, vvc), before);  // VVdeC's pictures
    const nlohmann::json with = recipe(plain, grain_video("vvc", "yuv420p10le", h274));
    EXPECT_EQ(with.at("film_grain"),
              (nlohmann::json{{"source", nullptr}, {"distorted", std::string(score_identity::film_grain_h274)}}));
    EXPECT_EQ(recipe(grain_video("av1", "yuv420p10le", av1, false), plain).at("film_grain"),
              (nlohmann::json{{"source", std::string(score_identity::film_grain_left_out)}, {"distorted", nullptr}}));
    nlohmann::json without_grain = with;
    without_grain.erase("film_grain");
    EXPECT_EQ(without_grain, before);  // nothing else changes
}

// VVdeC makes every VVC video's pictures wherever a route can take them from
// the app; a video of another codec only where its H.274 grain is added.
TEST(EnhancementLayer, NeitherInputCanReuseBaseScoresOrFallBackToBaseFrames) {
    const auto base = grain_video("hevc", "yuv420p", 0u);
    auto enhanced = base;
    enhanced.lcevc = true;
    EXPECT_TRUE(decoded_by_the_app(enhanced));
    EXPECT_TRUE(only_the_app_decodes(enhanced));
    const auto recipe = [](const VideoInfo& source, const VideoInfo& distorted) {
        return analysis_request(VmafOptions{}, {"psnr"}, {}, CvvdpSettings{}, source, distorted).recipe.identity();
    };
    const auto plain = recipe(base, base);
    EXPECT_FALSE(plain.contains("source_lcevc"));
    EXPECT_FALSE(plain.contains("test_lcevc"));
    EXPECT_NE(plain, recipe(enhanced, base));
    EXPECT_NE(plain, recipe(base, enhanced));
    EXPECT_NE(recipe(enhanced, base), recipe(base, enhanced));
}

TEST(FilmGrainScoring, TheAppDecodesEveryVvcVideoAndGrainOnlyItAdds) {
    EXPECT_TRUE(decoded_by_the_app(grain_video("vvc", "yuv420p10le", 0u)));
    EXPECT_TRUE(decoded_by_the_app(grain_video("vvc", "yuv420p", std::nullopt)));
    EXPECT_TRUE(decoded_by_the_app(grain_video("vvc", "yuv420p10le", h274, false)));
    EXPECT_TRUE(decoded_by_the_app(grain_video("vvc", "yuv420p10le", afgs1)));
    EXPECT_FALSE(decoded_by_the_app(grain_video("hevc", "yuv420p10le", 0u)));
    EXPECT_FALSE(decoded_by_the_app(grain_video("av1", "yuv420p10le", av1)));
    // FFmpeg may decode a VVC video where the app cannot feed a route; not one
    // whose H.274 grain only the app adds.
    EXPECT_FALSE(only_the_app_decodes(grain_video("vvc", "yuv420p10le", 0u)));
    EXPECT_FALSE(only_the_app_decodes(grain_video("vvc", "yuv420p10le", h274, false)));
    EXPECT_TRUE(only_the_app_decodes(grain_video("vvc", "yuv420p10le", h274)));
    EXPECT_FALSE(only_the_app_decodes(grain_video("hevc", "yuv420p10le", 0u)));
    // Video Compare without VVdeC leaves out only the grain VVdeC alone adds.
    EXPECT_TRUE(video_grain_decoding(grain_video("vvc", "yuv420p10le", h274)).only_decoder_adds);
    EXPECT_FALSE(video_grain_decoding(grain_video("vvc", "yuv420p10le", afgs1)).only_decoder_adds);
}

}  // namespace
}  // namespace vml
