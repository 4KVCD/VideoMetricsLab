// A comparison list as a file (application/comparison_list_file.h): what is
// compared and how, read back as written; where it runs, the reader's.

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "vml/comparison_list.h"
#include "vml/comparison_list_file.h"
#include "vml/film_grain_detect.h"
#include "vml/pair_job.h"

namespace vml {
namespace {

const std::filesystem::path folder = std::filesystem::temp_directory_path() / "lists";

VideoInfo video(const std::filesystem::path& path, int width, int height) {
    VideoInfo info;
    info.path = path;
    info.codec_name = "vvc";
    info.pix_fmt = "yuv420p10le";
    info.width = width;
    info.height = height;
    return info;
}

// An entry as the planners make it: the running program's options, the
// measurement laid over them.
ComparisonEntry entry_for(const VideoInfo& info, const VmafOptions& run) {
    ComparisonEntry entry;
    entry.path = info.path;
    entry.metrics = {"vmaf", "psnr", "cvvdp"};
    entry.options = run;
    entry.options.n_subsample = 2;
    entry.options.crop_mode = CropMode::manual;
    entry.options.manual_test_crop = CropEdges{0, 0, 8, 8};
    entry.options.set_compared_range(ComparedRange{24, 120, RangeUnit::frames});
    entry.options = options_for_metrics(entry.options, entry.metrics);
    return entry;
}

ComparisonList round_trip(const ComparisonList& list, const VmafOptions& run) {
    return comparison_list_from(nlohmann::json::parse(comparison_list_json(list).dump()), folder, run, {});
}

// Every kind of entry a planner makes comes back as it was: a video, its
// other direction and that one's film grain twin, CVVDP on a further
// display, and a resolution test.
TEST(ComparisonListFile, EveryKindOfEntryReadsBackAsWritten) {
    const VmafOptions run;
    const VideoInfo reference = video(folder / "ref.mkv", 3840, 2160);
    VideoInfo test = video(folder / "test.mkv", 1920, 1080);
    test.film_grain = film_grain_h274;

    ComparisonList list{reference.path, false, true, {}};
    ComparisonEntry own = entry_for(test, run);
    own.with_film_grain = true;
    list.entries.push_back(own);
    ComparisonEntry opposite = *opposite_direction_entry(own, test, reference);
    list.entries.push_back(opposite);
    list.entries.push_back(*film_grain_twin_entry(opposite, test));
    CvvdpDisplay tv = own.cvvdp.display;
    tv.diagonal_inches = 65.123456789;  // not rounded as parameters() rounds
    list.entries.push_back(*cvvdp_display_entry(own, "TV", tv));
    list.entries.push_back(resolution_test_entry(entry_for(reference, run), reference, 1280, "lanczos").entry);

    EXPECT_EQ(round_trip(list, run), list);
}

// A window row no builder made (an imported run of CVVDP on another display,
// named as the run file named it) would be read back by --list as another
// comparison: it is left out of a list being saved, the rest kept.
TEST(ComparisonListFile, SavedEntriesReadBackAsTheSameComparison) {
    const VmafOptions run;
    const VideoInfo reference = video(folder / "ref.mkv", 3840, 2160);
    const VideoInfo test = video(folder / "test.mkv", 1920, 1080);
    ComparisonList list{reference.path, std::nullopt, false, {}};
    const ComparisonEntry own = entry_for(test, run);
    list.entries.push_back(own);
    CvvdpDisplay tv = own.cvvdp.display;
    tv.diagonal_inches = 65;
    list.entries.push_back(*cvvdp_display_entry(own, "TV", tv));
    ComparisonEntry imported = list.entries.back();
    imported.path = folder / "test (CVVDP on a phone).mkv";
    imported.cvvdp_preset = "Phone";
    imported.cvvdp.display.diagonal_inches = 6;
    list.entries.push_back(imported);

    const LeftOutOfList left_out = prepare_list_for_saving(list);
    EXPECT_EQ(left_out.read_otherwise, std::vector<std::filesystem::path>{imported.path});
    ASSERT_EQ(list.entries.size(), 2U);
    EXPECT_EQ(list.entries[1].cvvdp_preset, "TV");
}

// Where it runs is the reader's (threads here), not the writer's, and a
// path not absolute is taken from the list's folder.
TEST(ComparisonListFile, RunsWhereTheReaderRuns) {
    VmafOptions writer;
    writer.n_threads = 4;
    ComparisonList list{
        folder / "ref.mkv", std::nullopt, false, {entry_for(video(folder / "a.mkv", 1920, 1080), writer)}};
    nlohmann::json json = nlohmann::json::parse(comparison_list_json(list).dump());
    json["entries"][0]["video"] = "a.mkv";
    VmafOptions reader;
    reader.n_threads = 12;
    const ComparisonList read = comparison_list_from(json, folder, reader, {});
    EXPECT_EQ(read.entries.at(0).options.n_threads, 12);
    EXPECT_EQ(read.entries.at(0).path, folder / "a.mkv");
}

// What a list cannot say is refused, not guessed at.
TEST(ComparisonListFile, RefusesWhatItCannotCompare) {
    const VmafOptions run;
    const VideoInfo test = video(folder / "a.mkv", 1920, 1080);
    ComparisonList list{folder / "ref.mkv", std::nullopt, false, {entry_for(test, run)}};
    const nlohmann::json good = nlohmann::json::parse(comparison_list_json(list).dump());
    const auto refused = [&run](const nlohmann::json& json) {
        EXPECT_THROW(comparison_list_from(json, folder, run, {}), ComparisonListError) << json.dump();
    };
    nlohmann::json json = good;
    json["format"] = "comparison-list-2";  // a later version's
    refused(json);
    json = good;
    json["entries"][0]["colour"] = "bt709";  // a field it does not have
    refused(json);
    json = good;
    json["entries"][0]["metrics"] = {"psnr", "nonsense"};
    refused(json);
    json = good;
    json["entries"][0]["cvvdp_display_of"] = 1;  // itself: not an entry before it
    refused(json);
    json = good;
    json["entries"].push_back(good["entries"][0]);  // the same id twice
    refused(json);
    json = good;
    json["entries"][0]["resolution_test"] = {{"width", 1280}, {"scaler", "bicubic"}};  // not of the reference
    refused(json);
}

// ---------------------------------------------------------------------------
// Found by an independent review of step 2 (2026-12-01).

// A comparison list (the window's Save comparison, compare --save-list and
// --list) keeps an entry's range but not its lead: a row lined up at an offset
// (range 0-2159 in frames, test lead 36) reads back as that range with no
// lead, which no alignment check looks at again (it has a range), and is
// scored out of step.
TEST(ComparisonListFile, Review2AnEntrysLeadReadsBackAsWritten) {
    const VmafOptions run;
    const VideoInfo reference = video(folder / "ref.mkv", 1920, 1080);
    const VideoInfo test = video(folder / "late.mkv", 1920, 1080);
    ComparisonList list{reference.path, std::nullopt, false, {}};
    ComparisonEntry own = entry_for(test, run);
    own.options.set_compared_range(ComparedRange{0, 2160, RangeUnit::frames});
    own.options.leads.test = 36;
    list.entries.push_back(own);
    const ComparisonList read = round_trip(list, run);
    ASSERT_EQ(read.entries.size(), 1U);
    EXPECT_EQ(read.entries[0].options.compared_range(), (ComparedRange{0, 2160, RangeUnit::frames}));
    EXPECT_EQ(read.entries[0].options.leads.test, 36) << "the lead is not in the list";
}

// compare --save-list kept a lead given as a time (--test-lead 0:40) out of
// the list: replayed, the pair was not lined up, and failed. It is kept as
// asked, to be lined up when the list runs; read with the command line's own
// rules (one lead, no lead in frames, no range, no resolution test).
TEST(ComparisonListFile, ALeadGivenAsATimeReadsBackAsWritten) {
    const VmafOptions run;
    const VideoInfo test = video(folder / "sample.mkv", 1920, 1080);
    ComparisonList list{folder / "ref.mkv", std::nullopt, false, {}};
    ComparisonEntry asked = entry_for(test, run);
    asked.options.set_compared_range(ComparedRange{});
    asked.options.test_lead_near = 40.0;
    list.entries.push_back(asked);
    const nlohmann::json good = nlohmann::json::parse(comparison_list_json(list).dump());
    EXPECT_EQ(good["entries"][0]["start_offset_seconds"], (nlohmann::json{{"test", 40.0}}));
    EXPECT_FALSE(good["entries"][0].contains("start_offset_frames"));
    const ComparisonList read = round_trip(list, run);
    ASSERT_EQ(read.entries.size(), 1U);
    EXPECT_EQ(read.entries[0].options.test_lead_near, 40.0);
    EXPECT_EQ(read.entries[0].options.source_lead_near, 0.0);
    // Legacy `lead_seconds` is still accepted on read.
    nlohmann::json legacy = good;
    legacy["entries"][0]["lead_seconds"] = legacy["entries"][0].at("start_offset_seconds");
    legacy["entries"][0].erase("start_offset_seconds");
    const ComparisonList read_legacy = comparison_list_from(legacy, folder, run, {});
    ASSERT_EQ(read_legacy.entries.size(), 1U);
    EXPECT_EQ(read_legacy.entries[0].options.test_lead_near, 40.0);

    // Lined up (the window's row once its frames are found, with the range lining up set): the frames, as before
    ComparisonEntry found = asked;
    found.options.leads.test = 960;
    found.options.set_compared_range(ComparedRange{0, 1200, RangeUnit::frames});
    list.entries = {found};
    EXPECT_FALSE(comparison_list_json(list)["entries"][0].contains("start_offset_seconds"));
    EXPECT_FALSE(comparison_list_json(list)["entries"][0].contains("lead_seconds"));

    const auto refused = [&run](const nlohmann::json& json) {
        EXPECT_THROW(comparison_list_from(json, folder, run, {}), ComparisonListError) << json.dump();
    };
    nlohmann::json json = good;
    json["entries"][0]["lead_seconds"] = {{"source", 40.0}, {"test", 40.0}};
    refused(json);
    json["entries"][0]["lead_seconds"] = {{"test", 0}};
    refused(json);
    json["entries"][0]["lead_seconds"] = {{"middle", 40.0}};
    refused(json);
    json = good;
    json["entries"][0]["lead_frames"] = {{"source", 0}, {"test", 0}};
    refused(json);
    json = good;
    json["entries"][0]["range"] = {{"start", 0}, {"end", 600}, {"unit", "frames"}};
    refused(json);
    json = good;
    json["entries"][0]["video"] = "ref.mkv";
    json["entries"][0]["resolution_test"] = {{"width", 1280}, {"scaler", "bicubic"}};
    refused(json);
}

// A resolution test has no lead: a list edited to give one lead_frames is
// refused (the command line's exit 4, the window's open error) rather than
// scored with the lead left out; leads of 0 are none.
TEST(ComparisonListFile, AResolutionTestWithALeadIsRefused) {
    const VmafOptions run;
    const VideoInfo reference = video(folder / "ref.mkv", 1920, 1080);
    ComparisonList list{reference.path, std::nullopt, false, {}};
    list.entries.push_back(resolution_test_entry(entry_for(reference, run), reference, 1280, "bicubic").entry);
    nlohmann::json json = nlohmann::json::parse(comparison_list_json(list).dump());
    json["entries"][0]["lead_frames"] = {{"source", 0}, {"test", 0}};
    EXPECT_NO_THROW(comparison_list_from(json, folder, run, {})) << json.dump();
    json["entries"][0]["lead_frames"] = {{"test", 24}};
    EXPECT_THROW(comparison_list_from(json, folder, run, {}), ComparisonListError) << json.dump();
}

}  // namespace
}  // namespace vml
