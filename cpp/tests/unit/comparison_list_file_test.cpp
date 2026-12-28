// A comparison list as a file (application/comparison_list_file.h): what is
// compared and how, read back as written; where it runs, the reader's.

#include <gtest/gtest.h>
#include "vml/stored_file.h"
#include "test_scopes.h"

#include <filesystem>
#include <string>

#include "test_data.h"
#include "vml/comparison_list.h"
#include "vml/comparison_list_file.h"
#include "vml/film_grain_detect.h"
#include "vml/pair_job.h"

namespace vml {
namespace {

const std::filesystem::path folder = std::filesystem::temp_directory_path() / "lists";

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

using Json = nlohmann::json;

Json document_for(const ComparisonList& list) {
    return Json::parse(comparison_list_json(list).dump());
}

// Every kind of entry a planner makes comes back as it was: a video, its
// other direction and that one's film grain twin, CVVDP on a further
// display, and a resolution test.
TEST(ComparisonListFile, EveryKindOfEntryReadsBackAsWritten) {
    const VmafOptions run;
    const VideoInfo reference = test::vvc_video(folder / "ref.mkv", 3840, 2160);
    VideoInfo test = test::vvc_video(folder / "test.mkv", 1920, 1080);
    test.film_grain = film_grain_h274;

    ComparisonList list{reference.path, false, true, {}};
    ComparisonEntry own = entry_for(test, run);
    own.with_film_grain = true;
    list.entries.push_back(own);
    ComparisonEntry opposite = opposite_direction_entry(own, test, reference).value();
    list.entries.push_back(opposite);
    list.entries.push_back(film_grain_twin_entry(opposite, test).value());
    CvvdpDisplay tv = own.cvvdp.display;
    tv.diagonal_inches = 65.123456789;  // not rounded as parameters() rounds
    list.entries.push_back(cvvdp_display_entry(own, "TV", tv).value());
    list.entries.push_back(resolution_test_entry(entry_for(reference, run), reference, 1280, "lanczos").entry);

    EXPECT_EQ(comparison_list_from(document_for(list), folder, run), list);
}

// A window row no builder made (an imported run of CVVDP on another display,
// named as the run file named it) would be read back by --list as another
// comparison: it is left out of a list being saved, the rest kept.
TEST(ComparisonListFile, SavedEntriesReadBackAsTheSameComparison) {
    const VmafOptions run;
    const VideoInfo reference = test::vvc_video(folder / "ref.mkv", 3840, 2160);
    const VideoInfo test = test::vvc_video(folder / "test.mkv", 1920, 1080);
    ComparisonList list{reference.path, std::nullopt, false, {}};
    const ComparisonEntry own = entry_for(test, run);
    list.entries.push_back(own);
    CvvdpDisplay tv = own.cvvdp.display;
    tv.diagonal_inches = 65;
    list.entries.push_back(cvvdp_display_entry(own, "TV", tv).value());
    ComparisonEntry imported = list.entries.back();
    imported.path = folder / "test (CVVDP on a phone).mkv";
    imported.cvvdp_preset = "Phone";
    imported.cvvdp.display.diagonal_inches = 6;
    list.entries.push_back(imported);

    const auto [left_out, text] = prepare_list_for_saving(list);
    EXPECT_EQ(text, comparison_list_json(list).dump(2) + "\n");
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
        folder / "ref.mkv", std::nullopt, false, {entry_for(test::vvc_video(folder / "a.mkv", 1920, 1080), writer)}};
    Json json = document_for(list);
    json["entries"][0]["video"] = "a.mkv";
    VmafOptions reader;
    reader.n_threads = 12;
    const ComparisonList read = comparison_list_from(json, folder, reader);
    EXPECT_EQ(read.entries.at(0).options.n_threads, 12);
    EXPECT_EQ(read.entries.at(0).path, folder / "a.mkv");
}

// Each damaged list starts from the same valid document. A bad offset used to be
// added beside its alias, so the reader rejected the duplicate before checking the value.
void expect_refusal(const Json& document, const char* reason) {
    try {
        comparison_list_from(document, folder, {});
        ADD_FAILURE() << "Expected " << reason << " in " << document;
    } catch (const ComparisonListError& error) {
        EXPECT_NE(std::string(error.what()).find(reason), std::string::npos) << error.what() << '\n' << document;
    }
}

void reject_entry(Json document, const Json& changes, const char* reason) {
    document.at("entries").at(0).update(changes);
    expect_refusal(document, reason);
}

TEST(ComparisonListFile, RefusesWhatItCannotCompare) {
    const auto entry = entry_for(test::vvc_video(folder / "a.mkv", 1920, 1080), {});
    const Json good = document_for({folder / "ref.mkv", std::nullopt, false, {entry}});
    ASSERT_NO_THROW(comparison_list_from(good, folder, {}));
    Json later = good;
    later["format"] = "comparison-list-2";
    expect_refusal(later, "later format");
    Json duplicate = good;
    duplicate["entries"].push_back(good.at("entries").front());
    expect_refusal(duplicate, "another entry's");
    reject_entry(good, {{"colour", "bt709"}}, "field \"colour\"");
    for (const auto* field : {"range", "cvvdp"}) {
        SCOPED_TRACE(field);
        auto nested = good.at("entries").at(0).at(field);
        nested["unexpected_option"] = true;
        reject_entry(good, {{field, nested}}, "field \"unexpected_option\"");
    }
    reject_entry(good, {{"metrics", {"psnr", "nonsense"}}}, "is not a metric");
    reject_entry(good, {{"cvvdp_display_of", 1}}, "names no entry before it");
    reject_entry(good, {{"subsample", 0}}, "\"subsample\" is from");
    reject_entry(good, {{"resolution_test", {{"width", 1280}, {"scaler", "bicubic"}}}}, "must be the reference");
    reject_entry(good, {{"start_offset_frames", {{"source", -1}}}}, "frames from 0");
    reject_entry(good, {{"lead_frames", {{"test", 3}}}, {"start_offset_frames", {{"test", 3}}}}, "cannot both");
}

TEST(ComparisonListFile, TimeOffsetBecomesAnExactFrameOffsetAfterAlignment) {
    auto asked = entry_for(test::vvc_video(folder / "late.mkv", 1920, 1080), {});
    asked.options.set_compared_range({});
    asked.options.test_lead_near = 40.0;
    const auto saved = [&] { return document_for({folder / "ref.mkv", std::nullopt, false, {asked}}); };
    const Json good = saved();
    const auto& entry = good.at("entries").at(0);
    EXPECT_EQ(entry.at("start_offset_seconds"), (Json{{"test", 40.0}}));
    EXPECT_FALSE(entry.contains("start_offset_frames"));
    EXPECT_FALSE(entry.contains("lead_seconds"));
    const auto check_seconds = [](const Json& document) {
        const auto list = comparison_list_from(document, folder, {});
        ASSERT_EQ(list.entries.size(), 1U);
        EXPECT_EQ(list.entries.front().options.test_lead_near, 40.0);
        EXPECT_EQ(list.entries.front().options.source_lead_near, 0.0);
    };
    check_seconds(good);
    Json legacy = good;
    auto& old = legacy.at("entries").at(0);
    old["lead_seconds"] = entry.at("start_offset_seconds");
    old.erase("start_offset_seconds");
    check_seconds(legacy);
    reject_entry(good, {{"lead_seconds", {{"test", 40}}}}, "cannot both");
    reject_entry(good, {{"start_offset_seconds", {{"source", 40}, {"test", 40}}}}, "one offset");
    reject_entry(legacy, {{"lead_seconds", {{"test", 0}}}}, "time above 0");
    reject_entry(good, {{"start_offset_seconds", {{"middle", 40}}}}, "field \"middle\"");
    reject_entry(good, {{"lead_frames", {{"source", 0}, {"test", 0}}}}, "cannot go with \"start_offset_frames\"");
    reject_entry(good, {{"range", {{"start", 0}, {"end", 600}, {"unit", "frames"}}}}, "cannot go with a range");

    // Once aligned the original time request must not override the exact lead.
    asked.options.leads.test = 960;
    asked.options.set_compared_range({0, 1200, RangeUnit::frames});
    const Json resolved = saved();
    const auto& row = resolved.at("entries").at(0);
    EXPECT_EQ(row.at("start_offset_frames").at("test"), 960);
    EXPECT_FALSE(row.contains("start_offset_seconds") || row.contains("lead_seconds"));
    const auto read = comparison_list_from(resolved, folder, {});
    ASSERT_EQ(read.entries.size(), 1U);
    const auto& options = read.entries.front().options;
    EXPECT_EQ(options.leads.test, 960);
    EXPECT_EQ(options.test_lead_near, 0);
    EXPECT_EQ(options.compared_range(), (ComparedRange{0, 1200, RangeUnit::frames}));
}

TEST(ComparisonListFile, AResolutionTestWithALeadIsRefused) {
    const VideoInfo ref = test::vvc_video(folder / "ref.mkv", 1920, 1080);
    auto scaled = resolution_test_entry(entry_for(ref, {}), ref, 1280, "bicubic").entry;
    scaled.options.set_compared_range({});
    const Json good = document_for({ref.path, std::nullopt, false, {scaled}});
    auto resolution = good.at("entries").at(0).at("resolution_test");
    resolution["unexpected_option"] = true;
    reject_entry(good, {{"resolution_test", resolution}}, "field \"unexpected_option\"");
    Json zero = good;
    zero["entries"][0]["lead_frames"] = {{"source", 0}, {"test", 0}};
    ASSERT_NO_THROW(comparison_list_from(zero, folder, {}));
    reject_entry(good, {{"lead_frames", {{"test", 24}}}}, "resolution test has no lead");
    reject_entry(good, {{"start_offset_seconds", {{"test", 40}}}}, "resolution test has no lead");
}

}  // namespace
}  // namespace vml

TEST(StoredJson, AnEscapedNulIsDataButARawNulCannotHideTrailingBytes) {
    vml::test::Folder folder;
    const auto file = folder.write("record.json", R"({"key":"a\u0000b"})");
    EXPECT_EQ(vml::read_stored_json(file).state, vml::StoredState::read);
    folder.write("record.json", std::string("{}\0extra", 8));
    EXPECT_EQ(vml::read_stored_json(file).state, vml::StoredState::damaged);
}
