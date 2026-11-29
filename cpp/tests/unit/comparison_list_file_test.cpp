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
    entry.options.set_compared_range(ComparedRange{24, 120, true});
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

}  // namespace
}  // namespace vml
