// The variants a comparison list adds, by one set of rules for the window and
// the command line (application/comparison_list.h).

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "vml/comparison_list.h"
#include "vml/film_grain_detect.h"
#include "vml/variant_names.h"

namespace vml {
namespace {

VideoInfo video(const char* path, int width, int height) {
    VideoInfo info;
    info.path = path;
    info.codec_name = "vvc";
    info.pix_fmt = "yuv420p10le";
    info.width = width;
    info.height = height;
    return info;
}

ComparisonEntry entry_for(const VideoInfo& info) {
    ComparisonEntry entry;
    entry.path = info.path;
    entry.metrics = {"psnr", "cvvdp"};
    entry.options.set_metric_enabled("psnr", true);
    return entry;
}

// "Test both directions" and the film grain twin, made in the command line's
// order: each decodes the test video's file, is named after what it changes,
// and is not made again of what is already a variant.
TEST(ComparisonList, ScaleAndFilmGrainVariantsNameWhatTheyChange) {
    const VideoInfo reference = video("ref.mkv", 3840, 2160);
    VideoInfo test = video("test.mkv", 1920, 1080);
    test.film_grain = film_grain_h274;
    ComparisonEntry own = entry_for(test);

    EXPECT_FALSE(opposite_direction_entry(own, video("same.mkv", 3840, 2160), reference));
    const std::optional<ComparisonEntry> twin = film_grain_twin_entry(own, test);
    ASSERT_TRUE(twin);
    EXPECT_EQ(own.with_film_grain, true);  // held: as scored now
    EXPECT_EQ(twin->with_film_grain, false);
    EXPECT_EQ(twin->path, std::filesystem::path("test [without film grain].mkv"));
    EXPECT_EQ(twin->media_path, std::filesystem::path("test.mkv"));
    EXPECT_EQ(twin->film_grain_twin_of, std::filesystem::path("test.mkv"));
    ComparisonEntry twin_again = *twin;
    EXPECT_FALSE(film_grain_twin_entry(twin_again, test));

    const std::optional<ComparisonEntry> opposite = opposite_direction_entry(own, test, reference);
    ASSERT_TRUE(opposite);
    EXPECT_EQ(opposite->options.scale_direction, ScaleDirection::distorted_to_source);
    EXPECT_TRUE(opposite->scale_direction_pinned);
    EXPECT_FALSE(opposite_direction_entry(*opposite, test, reference));
    ComparisonEntry opposite_own = *opposite;
    const std::optional<ComparisonEntry> opposite_twin = film_grain_twin_entry(opposite_own, test);
    ASSERT_TRUE(opposite_twin);
    EXPECT_EQ(opposite_twin->path,
              std::filesystem::path("test [upscale-distorted-to-source] [without film grain].mkv"));
    EXPECT_EQ(opposite_twin->media_path, std::filesystem::path("test.mkv"));

    VideoInfo no_grain = test;
    no_grain.film_grain = 0u;
    ComparisonEntry plain = entry_for(no_grain);
    EXPECT_FALSE(film_grain_twin_entry(plain, no_grain));
    EXPECT_FALSE(plain.with_film_grain);
}

// CVVDP on another display scores CVVDP alone, on that display, filled as
// its entry's; never on the entry's own display (an automatic one's too),
// nor of a display entry. A resolution test's stays a resolution test.
TEST(ComparisonList, AnotherDisplayScoresCvvdpAlone) {
    const VideoInfo test = video("test.mkv", 1920, 1080);
    ComparisonEntry own = entry_for(test);
    own.cvvdp.resize_to_display = true;
    CvvdpDisplay tv = own.cvvdp.display;
    tv.peak_luminance = 1000.0;

    EXPECT_FALSE(cvvdp_display_entry(own, "same", own.cvvdp.display));
    const std::optional<ComparisonEntry> other = cvvdp_display_entry(own, "TV", tv);
    ASSERT_TRUE(other);
    EXPECT_EQ(other->metrics, std::vector<std::string>{"cvvdp"});
    EXPECT_FALSE(other->options.metric_enabled("psnr"));
    EXPECT_FALSE(other->options.switches.on("vmaf"));
    EXPECT_TRUE(other->cvvdp.resize_to_display);
    EXPECT_EQ(other->cvvdp_preset, "TV");
    EXPECT_EQ(other->cvvdp_display_of, std::filesystem::path("test.mkv"));
    EXPECT_EQ(other->path, std::filesystem::path("test [CVVDP on TV].mkv"));
    EXPECT_FALSE(cvvdp_display_entry(*other, "TV 2", own.cvvdp.display));
    ComparisonEntry automatic = own;
    automatic.cvvdp_automatic = true;
    EXPECT_FALSE(cvvdp_display_entry(automatic, "same", automatic.cvvdp.display));

    const VideoInfo reference = video("ref.mkv", 3840, 2160);
    const ResolutionTest resolution = resolution_test_entry(entry_for(reference), reference, 1280, "lanczos");
    const std::optional<ComparisonEntry> test_on_tv = cvvdp_display_entry(resolution.entry, "TV", tv);
    ASSERT_TRUE(test_on_tv);
    EXPECT_EQ(test_on_tv->options.resample_test, resolution.entry.options.resample_test);
    EXPECT_EQ(test_on_tv->media_path, std::filesystem::path("ref.mkv"));
    EXPECT_EQ(test_on_tv->cvvdp_display_of, resolution.entry.path);
}

// A saved run names its video by its path alone: every variant the builders
// make, of a variant too, is read back from its name as the one it is.
TEST(ComparisonList, AVariantIsKnownByItsName) {
    const VideoInfo reference = video("clips/ref.mkv", 3840, 2160);
    VideoInfo test = video("clips/test.mkv", 1920, 1080);
    test.film_grain = film_grain_h274;
    CvvdpDisplay tv = CvvdpSettings{}.display;
    tv.peak_luminance = 1000.0;
    const auto known = [](const ComparisonEntry& entry, const std::filesystem::path& file) {
        SCOPED_TRACE(entry.path.string());
        const std::optional<VariantKind> kind = variant_kind(entry.path, file);
        ASSERT_TRUE(kind);
        EXPECT_EQ(kind->scale_direction, entry.scale_direction_pinned ? std::optional(entry.options.scale_direction)
                                                                      : std::nullopt);
        EXPECT_EQ(kind->film_grain_twin_of, entry.film_grain_twin_of);
        EXPECT_EQ(kind->cvvdp_display_of, entry.cvvdp_display_of);
    };
    const auto known_and_on_a_display = [&](const ComparisonEntry& entry) {
        known(entry, test.path);
        known(*cvvdp_display_entry(entry, "TV [with film grain", tv), test.path);  // a name like another's end
    };
    for (const ScaleDirection own_way : {ScaleDirection::source_to_distorted, ScaleDirection::distorted_to_source}) {
        ComparisonEntry own = entry_for(test);
        own.options.scale_direction = own_way;
        known(*cvvdp_display_entry(own, "TV", tv), test.path);
        const ComparisonEntry twin = *film_grain_twin_entry(own, test);
        known_and_on_a_display(twin);
        known_and_on_a_display(*opposite_direction_entry(twin, test, reference));
        ComparisonEntry opposite = *opposite_direction_entry(own, test, reference);
        known_and_on_a_display(opposite);
        known_and_on_a_display(*film_grain_twin_entry(opposite, test));
    }
    const ComparisonEntry smaller = resolution_test_entry(entry_for(reference), reference, 1280, "lanczos").entry;
    known(*cvvdp_display_entry(smaller, "TV", tv), smaller.path);

    // The file itself, whatever its name ends with, another's, or a run that does not say its file: no variant.
    EXPECT_FALSE(variant_kind("test [CVVDP on TV].mkv", "test [CVVDP on TV].mkv"));
    EXPECT_FALSE(variant_kind("test [without film grain].mkv", "other.mkv"));
    EXPECT_FALSE(variant_kind("test [without film grain].mkv", ""));
}

// The window's rows as a list its file can hold: a table sorted so that a
// twin, and a CVVDP display entry of that twin, came before the video; a row
// with nothing ticked; a twin whose video was removed.
TEST(ComparisonList, SavedFromTheWindowVariantsFollowTheirEntry) {
    const auto entry = [](const char* path, std::vector<std::string> metrics = {"vmaf"}) {
        ComparisonEntry made;
        made.path = path;
        made.metrics = std::move(metrics);
        return made;
    };
    ComparisonEntry twin = entry("a [grain].mkv");
    twin.film_grain_twin_of = "a.mkv";
    ComparisonEntry display = entry("a [grain] [phone].mkv", {"cvvdp"});
    display.film_grain_twin_of = "a.mkv";
    display.cvvdp_display_of = "a [grain].mkv";
    ComparisonEntry orphan = entry("gone [grain].mkv");
    orphan.film_grain_twin_of = "gone.mkv";
    ComparisonEntry unticked_twin = entry("unticked [grain].mkv");  // goes with its video
    unticked_twin.film_grain_twin_of = "unticked.mkv";
    ComparisonEntry sibling = entry("a [tv].mkv", {"cvvdp"});
    sibling.cvvdp_display_of = "a.mkv";
    ComparisonList list;
    list.entries = {display, twin, sibling, entry("b.mkv"), entry("unticked.mkv", {}), unticked_twin,
                    orphan, entry("a.mkv"), entry("c.mkv")};

    const LeftOutOfList left_out = place_variants_after_entries(list);
    std::vector<std::filesystem::path> order;
    for (const ComparisonEntry& kept : list.entries) {
        order.push_back(kept.path);
    }
    // The earlier display becomes ready after the twin. It precedes the already-ready sibling.
    EXPECT_EQ(order, (std::vector<std::filesystem::path>{"b.mkv", "a.mkv", "a [grain].mkv",
                                                        "a [grain] [phone].mkv", "a [tv].mkv", "c.mkv"}));
    EXPECT_EQ(left_out.without_metrics, std::vector<std::filesystem::path>{"unticked.mkv"});
    EXPECT_EQ(left_out.without_original,
              (std::vector<std::filesystem::path>{"unticked [grain].mkv", "gone [grain].mkv"}));
}

// A resolution test decodes the reference, at an even width it can have, by
// its own scaler; a reference too small for one has none.
TEST(ComparisonList, AResolutionTestDecodesTheReference) {
    const VideoInfo reference = video("ref.mkv", 3840, 2160);
    const ResolutionTest test = resolution_test_entry(entry_for(reference), reference, 1281, "lanczos");
    EXPECT_EQ(test.tested, 1280);
    ASSERT_TRUE(test.entry.options.resample_test);
    EXPECT_EQ(test.entry.options.resample_test->width, 1280);
    EXPECT_EQ(test.entry.options.resample_test->scaler, "lanczos");
    EXPECT_EQ(test.entry.options.scale_algorithm, "lanczos");
    EXPECT_EQ(test.entry.media_path, std::filesystem::path("ref.mkv"));
    EXPECT_FALSE(opposite_direction_entry(test.entry, reference, video("other.mkv", 1920, 1080)));
    EXPECT_TRUE(resolution_test_possible(reference));
    EXPECT_FALSE(resolution_test_possible(video("tiny.mkv", 17, 10)));
}

}  // namespace
}  // namespace vml
