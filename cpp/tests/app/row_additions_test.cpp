// What "Test both" and "Also score CVVDP on" add for the selected rows, and
// why they add nothing, which the lists show beside a disabled entry
// (row_additions.h).
#include <gtest/gtest.h>

#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "row_additions.h"

namespace vml::app {
namespace {

VideoInfo video(const char* path, int width, int height) {
    VideoInfo info;
    info.path = path;
    info.width = width;
    info.height = height;
    return info;
}

ComparisonEntry entry_for(const VideoInfo& info) {
    ComparisonEntry entry;
    entry.path = info.path;
    entry.metrics = {"psnr", "cvvdp"};
    return entry;
}

// A list holding `paths`.
InList list_of(std::set<std::filesystem::path> paths) {
    return [paths](const std::filesystem::path& path) { return paths.contains(path); };
}

std::string reason(const RowAddition& addition) {
    return addition.refusal != nullptr ? addition.refusal : "";
}

// Each case opposite_direction_entry leaves out has its own reason; a row
// whose other direction is in the list is "already added", and so is the
// other direction's own row.
TEST(RowAdditions, TestBothSaysWhyItAddsNothing) {
    const VideoInfo reference = video("ref.mkv", 3840, 2160);
    const VideoInfo test = video("test.mkv", 1920, 1080);
    const ComparisonEntry own = entry_for(test);
    const InList empty = list_of({});

    const RowAddition adds = opposite_direction_addition(own, test, reference, empty);
    ASSERT_TRUE(adds.entry);
    EXPECT_EQ(adds.refusal, nullptr);
    EXPECT_EQ(reason(opposite_direction_addition(own, test, reference, list_of({adds.entry->path}))),
              "already added");
    EXPECT_EQ(reason(opposite_direction_addition(*adds.entry, test, reference, empty)), "already added");
    EXPECT_EQ(reason(opposite_direction_addition(own, std::nullopt, reference, empty)), "not read yet");
    EXPECT_EQ(reason(opposite_direction_addition(entry_for(reference), reference, reference, empty)),
              "same size as the reference");
    const ResolutionTest resolution = resolution_test_entry(entry_for(reference), reference, 1280, "lanczos");
    EXPECT_EQ(reason(opposite_direction_addition(resolution.entry, reference, reference, empty)), "a resolution test");
    CvvdpDisplay tv = own.cvvdp.display;
    tv.peak_luminance = 1000.0;
    const ComparisonEntry on_tv = *cvvdp_display_entry(own, "TV", tv);
    EXPECT_EQ(reason(opposite_direction_addition(on_tv, test, reference, empty)), "a CVVDP display row");
}

// The row's own display is "its own display", one it scores already
// "already scored".
TEST(RowAdditions, AlsoScoreCvvdpSaysWhyItAddsNothing) {
    const ComparisonEntry own = entry_for(video("test.mkv", 1920, 1080));
    CvvdpPreset same;
    same.name = "Office";
    same.settings = own.cvvdp;
    CvvdpPreset tv = same;
    tv.name = "TV";
    tv.settings.display.peak_luminance = 1000.0;
    const InList empty = list_of({});

    const RowAddition adds = cvvdp_display_addition(own, true, tv, empty);
    ASSERT_TRUE(adds.entry);
    EXPECT_EQ(reason(cvvdp_display_addition(own, true, tv, list_of({adds.entry->path}))), "already scored");
    EXPECT_EQ(reason(cvvdp_display_addition(own, true, same, empty)), "its own display");
    EXPECT_EQ(reason(cvvdp_display_addition(own, false, tv, empty)), "not read yet");
    EXPECT_EQ(reason(cvvdp_display_addition(*adds.entry, true, same, empty)), "a CVVDP display row");
}

// Over several selected rows: an entry is offered while it adds a row for
// any; else their one reason, or "nothing to add" for different ones. The
// reason follows the selection: a row chosen with others changes it.
TEST(RowAdditions, SeveralRowsGiveOneReason) {
    const RowAddition adds{ComparisonEntry{}, nullptr};
    const RowAddition added{std::nullopt, "already added"};
    const RowAddition same_size{std::nullopt, "same size as the reference"};
    EXPECT_EQ(refusal_of({}), nullptr);
    EXPECT_EQ(refusal_of({added, adds}), nullptr);
    EXPECT_STREQ(refusal_of({added}), "already added");
    EXPECT_STREQ(refusal_of({added, added}), "already added");
    EXPECT_STREQ(refusal_of({added, same_size}), "nothing to add");
    EXPECT_STREQ(refusal_of({same_size}), "same size as the reference");
}

}  // namespace
}  // namespace vml::app
