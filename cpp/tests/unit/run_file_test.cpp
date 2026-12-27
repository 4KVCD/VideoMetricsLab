// Legacy .metrics.json files must still load, including their error messages and column order.
#include "vml/run_file.h"

#include <gtest/gtest.h>

#include "reference.h"
#include "vml/build_info.h"
#include "vml/ffmpeg_commands.h"
#include "vml/variant_names.h"

namespace vml {
namespace {

using Json = nlohmann::json;

TEST(RunFile, LegacySavesLoadsAndDiagnostics) {
    const auto reference = test::load_reference("run_files.json");
    const auto stamped = [](std::string text) {
        return text.substr(0, text.size() - 1) + ", \"saved_by\": \"" + build_stamp() + "\"}";
    };
    ASSERT_FALSE(reference.at("saved").empty());
    for (const auto& item : reference.at("saved")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        EXPECT_EQ(run_file_text(test::result_from(item.at("result")), item.at("label")), stamped(item.at("text")));
    }
    ASSERT_FALSE(reference.at("loads").empty());
    for (const auto& item : reference.at("loads")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const std::string text = item.at("text");
        if (item.contains("error")) {
            try {
                run_from_text(text);
                ADD_FAILURE() << "loaded a malformed run";
            } catch (const RunFileError& error) {
                const std::string why = item.at("error");
                if (!why.empty()) {
                    EXPECT_EQ(error.what(), why);  // Parser-specific wording is unspecified.
                }
            }
            continue;
        }
        const auto [result, label] = run_from_text(text);
        EXPECT_EQ(label, item.at("label").get<std::string>());
        EXPECT_EQ(run_file_text(result, label), stamped(item.at("resaved")));
        const auto& scores = result.metric_results;
        for (const auto& key : scores.keys()) {
            const auto* frame = scores.frame(key);
            EXPECT_EQ(frame ? frame->av1_grain_dav1d : scores.sequence(key)->av1_grain_dav1d, false) << key;
        }
    }
}

void check_variant_paths(ComparisonResult result) {
    using Path = std::filesystem::path;
    result.source = "new/reference.mkv";
    result.source_info.path = "old/reference.mkv";
    const auto decoded = [&result](const Path& distorted, const Path& details) {
        result.distorted = distorted;
        result.distorted_info.path = details;
        const auto loaded = run_from_text(run_file_text(result, "")).first;
        EXPECT_EQ(loaded.source_info.path, "new/reference.mkv");
        return loaded.distorted_info.path;
    };
    const Path video = "new/test.mkv";
    EXPECT_EQ(decoded(video, "old/test.mkv"), video);
    EXPECT_EQ(decoded(video, "old/another name.mkv"), video);
    const Path without_grain = synthetic_film_grain_variant_path(video, false);
    const Path on_tv = synthetic_cvvdp_display_variant_path(without_grain, "TV");
    for (const Path& variant :
         {without_grain, on_tv, synthetic_scale_direction_variant_path(video, ScaleDirection::distorted_to_source)}) {
        EXPECT_EQ(decoded(variant, "old/test.mkv"), video) << variant;
        EXPECT_TRUE(variant_kind(variant, video)) << variant;
        EXPECT_EQ(decoded(variant, "old/another name.mkv"), "old/another name.mkv") << variant;
    }
    // A video whose own name ends as a variant's.
    EXPECT_EQ(decoded(without_grain, "old" / without_grain.filename()), without_grain);
    result.resample_target = ResampleTarget{1280, "720p"};
    EXPECT_EQ(decoded(synthetic_resample_distorted_path("new/reference.mkv", *result.resample_target), "old/reference.mkv"),
              "new/reference.mkv");

    // Early resolution tests recorded the scaler on the run alone.
    auto legacy = Json::parse(run_file_text(result, ""));
    legacy.at("resample_target").erase("scaler");
    legacy["scale_algorithm"] = "lanczos";
    const auto migrated = run_from_json(legacy).first;
    ASSERT_TRUE(migrated.resample_target);
    EXPECT_EQ(migrated.resample_target->scaler, "lanczos");
    EXPECT_EQ(migrated.distorted, synthetic_resample_distorted_path(result.source, *migrated.resample_target));
}

TEST(RunFile, ReloadPreservesMetricOrderPathsAndMetadata) {
    const FrameMetricResult vmaf{"vmaf", {0, 1}, {0.0, 0.04}, {96, 80}, {}};
    const FrameMetricResult psnr{"psnr", {0, 1}, {0.0, 0.04}, {39, 38.5F}, {}};
    ComparisonResult run;
    run.metric_results.add(psnr);
    run.metric_results.add(vmaf);
    const auto plain = run_file_text(run, "encode");
    run.metric_results = MetricResultSet{};
    run.metric_results.add(vmaf);
    run.metric_results.add(psnr);
    EXPECT_EQ(run_file_text(run, "encode"), plain);
    const auto saved_scores = Json::parse(plain);
    EXPECT_FALSE(saved_scores.contains("bitrate"));
    EXPECT_EQ(saved_scores.at("metric_results").at(0).at("key"), "vmaf");
    EXPECT_EQ(run_from_text(plain).first.metric_results.keys(), (std::vector<std::string>{"vmaf", "psnr"}));

    check_variant_paths(run);
    run.source_info.profile = "High";
    run.scored_bit_rate = 0;  // Packets read, rate zero.
    run.distorted_bitrate = BitrateStats{3.0, 72, 1500000, 3999.96, 2500.0, 5600.04};
    run.leads = {36, 2};
    auto saved = Json::parse(run_file_text(run, "encode"));
    EXPECT_EQ(saved.at("source_info").at("profile"), "High");
    EXPECT_FALSE(saved.at("distorted_info").contains("profile"));
    EXPECT_TRUE(saved.at("bitrate").at("source").is_null());
    EXPECT_EQ(saved.at("bitrate").at("distorted").at("average_kbps"), 4000.0);
    const auto loaded = run_from_json(saved).first;
    EXPECT_EQ(loaded.source_info.profile, "High");
    EXPECT_TRUE(loaded.distorted_info.profile.empty());
    EXPECT_EQ(loaded.scored_bit_rate, 0);
    EXPECT_FALSE(loaded.source_bitrate);
    EXPECT_EQ(loaded.distorted_bitrate, (BitrateStats{3.0, 72, 1500000, 4000.0, 2500.0, 5600.0}));
    EXPECT_EQ(loaded.leads, run.leads);

    saved["lead_frames"] = saved.at("start_offset_frames");
    EXPECT_THROW(run_from_json(saved), RunFileError);  // Ambiguous even when the two values agree.
    saved.erase("start_offset_frames");
    EXPECT_EQ(run_from_json(saved).first.leads, run.leads);
    saved.erase("lead_frames");
    for (const auto& damaged : {Json("36"), Json(), Json::object(), Json{{"source", 36}},
                                Json{{"source", "36"}, {"distorted", 0}}, Json{{"source", 0}, {"distorted", 1.5}}}) {
        saved["start_offset_frames"] = damaged;
        EXPECT_THROW(run_from_json(saved), RunFileError) << damaged;
    }
}

}  // namespace
}  // namespace vml
