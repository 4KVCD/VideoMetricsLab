// Saved runs, held to reference/run_files.json: the text a result is saved as, and what a file loads as, or why it does
// not.
#include "vml/run_file.h"

#include <gtest/gtest.h>

#include <optional>
#include <string>

#include "reference.h"
#include "vml/build_info.h"
#include "vml/ffmpeg_commands.h"
#include "vml/variant_names.h"

namespace vml {
namespace {

// A reference file's `text` as the app saves it now: with the build that saved it last, which the file does not say.
std::string with_saved_by(const std::string& text) {
    return text.substr(0, text.size() - 1) + ", \"saved_by\": \"" + build_stamp() + "\"}";
}

// Every kind of score, crops, VMAF v1's model, a resolution test, and no label: the file is the reference's to the
// byte, but for saved_by.
TEST(RunFile, SavesAResultAsThePythonApp) {
    // Held here: a loop over load_reference(...).at(...) would read the
    // list after the file's JSON is gone.
    const nlohmann::json reference = test::load_reference("run_files.json");
    ASSERT_FALSE(reference.at("saved").empty());
    for (const nlohmann::json& item : reference.at("saved")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        EXPECT_EQ(run_file_text(test::result_from(item.at("result")), item.at("label").get<std::string>()),
                  with_saved_by(item.at("text").get<std::string>()));
    }
}

// A file loads as the result it was saved from (it is saved again as the reference's text); or it is refused with the
// reference's reason, which the window shows.
TEST(RunFile, LoadsFilesAsThePythonApp) {
    const nlohmann::json reference = test::load_reference("run_files.json");
    ASSERT_FALSE(reference.at("loads").empty());
    for (const nlohmann::json& item : reference.at("loads")) {
        SCOPED_TRACE(item.at("name").get<std::string>());
        const std::string text = item.at("text");
        if (item.contains("error")) {
            try {
                run_from_text(text);
                ADD_FAILURE() << "loaded";
            } catch (const RunFileError& error) {
                // Python's JSON parser words its errors its own way.
                if (const std::string why = item.at("error"); !why.empty()) {
                    EXPECT_EQ(error.what(), why);
                }
            }
            continue;
        }
        const auto [result, label] = run_from_text(text);
        EXPECT_EQ(label, item.at("label").get<std::string>());
        EXPECT_EQ(run_file_text(result, label), with_saved_by(item.at("resaved").get<std::string>()));
        // A run file records no decoding marks: its scores say none
        // (score_validity.h's av1_grain_dav1d).
        for (const std::string& key : result.metric_results.keys()) {
            const FrameMetricResult* frame = result.metric_results.frame(key);
            EXPECT_EQ(frame ? frame->av1_grain_dav1d : result.metric_results.sequence(key)->av1_grain_dav1d,
                      std::optional(false))
                << key;
        }
    }
}

// A video's H.264 profile is saved where it is known, and loads again:
// without it, Intel's and AMD's GPUs leave the video to software decoding
// (pick_decode). A video without one is saved as before.
TEST(RunFile, KeepsTheVideosProfile) {
    const nlohmann::json reference = test::load_reference("run_files.json");
    ComparisonResult result = test::result_from(reference.at("saved").at(0).at("result"));
    result.source_info.profile = "High";
    result.distorted_info.profile.clear();
    const std::string text = run_file_text(result, "");
    const nlohmann::json saved = nlohmann::json::parse(text);
    EXPECT_EQ(saved.at("source_info").at("profile"), "High");
    EXPECT_FALSE(saved.at("distorted_info").contains("profile"));
    const auto [loaded, label] = run_from_text(text);
    EXPECT_EQ(loaded.source_info.profile, "High");
    EXPECT_EQ(loaded.distorted_info.profile, "");
}

// The details of a run name its files, also where an older app saved the
// places they were scored at before they were moved. A variant's own path is
// made up: its video is the old file's name beside it, or, renamed too, the
// old place.
TEST(RunFile, ItsDetailsNameTheRunsFiles) {
    const nlohmann::json reference = test::load_reference("run_files.json");
    ComparisonResult result = test::result_from(reference.at("saved").at(0).at("result"));
    ASSERT_FALSE(result.resample_target);
    const auto decoded = [&result](const std::filesystem::path& distorted, const std::filesystem::path& details) {
        result.source = "new/reference.mkv";
        result.source_info.path = "old/reference.mkv";
        result.distorted = distorted;
        result.distorted_info.path = details;
        const ComparisonResult loaded = run_from_text(run_file_text(result, "")).first;
        EXPECT_EQ(loaded.source_info.path, "new/reference.mkv");
        return loaded.distorted_info.path;
    };
    const std::filesystem::path video = "new/test.mkv";
    EXPECT_EQ(decoded(video, "old/test.mkv"), video);
    EXPECT_EQ(decoded(video, "old/another name.mkv"), video);
    const std::filesystem::path without_grain = synthetic_film_grain_variant_path(video, false);
    const std::filesystem::path on_tv = synthetic_cvvdp_display_variant_path(without_grain, "TV");
    for (const std::filesystem::path& variant :
         {without_grain, on_tv, synthetic_scale_direction_variant_path(video, ScaleDirection::distorted_to_source)}) {
        EXPECT_EQ(decoded(variant, "old/test.mkv"), video) << variant;
        EXPECT_TRUE(variant_kind(variant, video)) << variant;  // what its row is made of
        EXPECT_EQ(decoded(variant, "old/another name.mkv"), "old/another name.mkv") << variant;
    }
    // A video whose own name ends as a variant's.
    EXPECT_EQ(decoded(without_grain, "old" / without_grain.filename()), without_grain);
    result.resample_target = ResampleTarget{1280, "720p"};
    EXPECT_EQ(decoded(synthetic_resample_distorted_path("new/reference.mkv", *result.resample_target), "old/reference.mkv"),
              "new/reference.mkv");
}

// A part of the test video whose packets were read but gave it no rate is
// saved with a rate of 0 (ComparisonRun's part_rate), and loads as 0, not as
// unread.
TEST(RunFile, KeepsAPartsRateOfZero) {
    const nlohmann::json reference = test::load_reference("run_files.json");
    ComparisonResult result = test::result_from(reference.at("saved").at(0).at("result"));
    result.scored_bit_rate = 0;
    EXPECT_EQ(run_from_text(run_file_text(result, "")).first.scored_bit_rate, 0);
}

// The files' bitrate statistics read for a report are kept in the run file,
// as the reports write them (kb/s to a tenth), and read back for a report of
// it; a run file without them stays as it was.
TEST(RunFile, KeepsTheFilesBitrateStatistics) {
    const nlohmann::json reference = test::load_reference("run_files.json");
    ComparisonResult result = test::result_from(reference.at("saved").at(0).at("result"));
    EXPECT_EQ(nlohmann::json::parse(run_file_text(result, "")).count("bitrate"), 0U);
    result.distorted_bitrate = BitrateStats{3.0, 72, 1500000, 3999.96, 2500.0, 5600.04};
    const std::string text = run_file_text(result, "");
    const nlohmann::json saved = nlohmann::json::parse(text);
    EXPECT_TRUE(saved.at("bitrate").at("source").is_null());
    EXPECT_EQ(saved.at("bitrate").at("distorted").at("average_kbps"), 4000.0);
    const ComparisonResult loaded = run_from_text(text).first;
    EXPECT_FALSE(loaded.source_bitrate);
    ASSERT_TRUE(loaded.distorted_bitrate);
    EXPECT_EQ(*loaded.distorted_bitrate, (BitrateStats{3.0, 72, 1500000, 4000.0, 2500.0, 5600.0}));
}

// A run file with a lead keeps it; one whose lead is damaged (a text, null,
// a side missing or not a whole number) is refused, not read as no lead,
// which would pair frame N with N instead of N plus the lead.
TEST(RunFile, ADamagedLeadIsRefusedNotReadAsNone) {
    const nlohmann::json reference = test::load_reference("run_files.json");
    ComparisonResult result = test::result_from(reference.at("saved").at(0).at("result"));
    result.leads.source = 36;
    const nlohmann::json saved = nlohmann::json::parse(run_file_text(result, ""));
    EXPECT_EQ(run_from_json(saved).first.leads.source, 36);
    // Legacy `lead_frames` is still accepted when reading older run files.
    nlohmann::json legacy = saved;
    legacy["lead_frames"] = legacy.at("start_offset_frames");
    legacy.erase("start_offset_frames");
    EXPECT_EQ(run_from_json(legacy).first.leads.source, 36);
    for (const nlohmann::json& damaged :
         {nlohmann::json("36"), nlohmann::json(), nlohmann::json::object(),
          nlohmann::json{{"source", "36"}, {"distorted", 0}}, nlohmann::json{{"source", 36}}}) {
        nlohmann::json file = saved;
        file["start_offset_frames"] = damaged;
        EXPECT_THROW(run_from_json(file), RunFileError) << damaged.dump();
    }
}

// The metrics are saved in the registry's order, not the order they came
// in: a run adds its CPU metrics before its GPU ones, its saved scores come
// in the registry's order, and the same scores must give the same file.
TEST(RunFile, SavesTheMetricsInTheRegistrysOrder) {
    const FrameMetricResult vmaf{"vmaf", {0, 1}, {0.0, 0.04}, {96.0F, 80.0F}, {}};
    const FrameMetricResult psnr{"psnr", {0, 1}, {0.0, 0.04}, {39.0F, 38.5F}, {}};
    ComparisonResult as_run;
    as_run.metric_results.add(psnr);
    as_run.metric_results.add(vmaf);
    ComparisonResult as_saved;
    as_saved.metric_results.add(vmaf);
    as_saved.metric_results.add(psnr);
    const std::string text = run_file_text(as_run, "encode");
    EXPECT_EQ(text, run_file_text(as_saved, "encode"));
    EXPECT_LT(text.find("\"key\": \"vmaf\""), text.find("\"key\": \"psnr\""));
    // Loaded, it keeps the file's order.
    EXPECT_EQ(run_from_text(text).first.metric_results.keys(), (std::vector<std::string>{"vmaf", "psnr"}));
}

}  // namespace
}  // namespace vml
