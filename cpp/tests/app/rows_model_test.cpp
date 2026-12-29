// The Videos list's data (rows_model.h): its order and the rules every copy of
// a video's details follows.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>

#include "rows_model.h"

namespace vml::app {
namespace {

std::shared_ptr<RowData> row_of(const char* path) {
    auto row = std::make_shared<RowData>();
    row->path = path;
    row->video_info = VideoInfo{};
    row->video_info->path = path;
    return row;
}

TEST(RowsModel, AReorderMovesEveryRowOnceOrNothing) {
    RowsModel rows;
    const auto a = row_of("a.mkv"), b = row_of("b.mkv"), c = row_of("c.mkv");
    for (const auto& row : {a, b, c}) rows.append(row);
    for (const auto& order : std::vector<std::vector<int>>{{0, 1, 2}, {2, 2, 0}, {-1, 2, 0}, {1, 3, 0}, {1, 0}}) {
        SCOPED_TRACE(::testing::PrintToString(order));
        EXPECT_FALSE(rows.reorder(order));
        EXPECT_TRUE(std::ranges::equal(rows, std::array{a, b, c}));
        EXPECT_EQ(rows.index_of("c.mkv"), 2);
    }
    ASSERT_TRUE(rows.reorder({2, 0, 1}));
    EXPECT_TRUE(std::ranges::equal(rows, std::array{c, a, b}));
    EXPECT_EQ(rows.index_of("c.mkv"), 0);
    EXPECT_EQ(rows.index_of(a.get()), 1);
}

TEST(RowsModel, AGrainCompanionCanOutliveItsParent) {
    RowsModel rows;
    auto parent = row_of("parent.mkv");
    auto twin = row_of("twin.mkv");
    auto display = row_of("display.mkv");
    twin->film_grain_twin_of = display->film_grain_twin_of = parent->path;
    rows.append(parent);
    EXPECT_TRUE(rows.grain_twins(parent->path).empty());
    rows.append(twin);
    rows.append(display);
    EXPECT_TRUE(std::ranges::equal(rows.grain_twins(parent->path), std::array{twin.get(), display.get()}));
    ASSERT_TRUE(rows.reorder({0, 2, 1}));
    rows.remove(0);
    EXPECT_TRUE(std::ranges::equal(rows.grain_twins(parent->path), std::array{display.get(), twin.get()}));
    rows.append(parent);
    rows.remove(0);
    EXPECT_TRUE(std::ranges::equal(rows.grain_twins(parent->path), std::array{twin.get()}));
    rows.remove(0);
    EXPECT_TRUE(rows.grain_twins(parent->path).empty());
}

TEST(RowsModel, AReusedPathDoesNotMakeAnOldJobCurrent) {
    RowsModel rows;
    auto first = row_of("dir/a.mkv");
    rows.append(first);
    auto held = rows.hold({0});
    EXPECT_EQ(rows.index_of(first.get()), 0);
    rows.append(row_of("other.mkv"));
    rows.append(row_of("dir/a.mkv"));
    EXPECT_EQ(rows.index_of("dir/a.mkv"), 0);
    EXPECT_EQ(rows.index_of(rows[2].get()), 2);
    rows.remove(0);
    EXPECT_EQ(rows.index_of("dir/a.mkv"), 1);
    EXPECT_FALSE(rows.index_of(first.get()));
    EXPECT_TRUE(rows.still_listed(held).empty());
#ifdef _WIN32
    EXPECT_EQ(rows.index_of("DIR\\A.MKV"), 1);
#else
    EXPECT_EQ(rows.index_of("dir//a.mkv"), 1);
    EXPECT_FALSE(rows.index_of("dir/./a.mkv"));
    EXPECT_FALSE(rows.index_of("dir/a.mkv/"));
    EXPECT_FALSE(rows.index_of("dir/A.mkv"));
#endif
    rows.clear();
    EXPECT_FALSE(rows.index_of("dir/a.mkv"));
    rows.append(first);
    EXPECT_EQ(rows.still_listed(held), std::vector<int>{0});
}

// Rows held while an action waits for its answer: found where they are by
// then, in the order held, without those gone.
TEST(RowsModel, HeldRowsAreFoundWhereTheyAreNow) {
    RowsModel rows;
    for (const char* path : {"a.mkv", "b.mkv", "c.mkv", "d.mkv"}) {
        rows.append(row_of(path));
    }
    const RowsModel::Held held = rows.hold({3, 0, 1});
    EXPECT_EQ(rows.still_listed(held), (std::vector<int>{3, 0, 1}));
    ASSERT_TRUE(rows.reorder({1, 3, 2, 0}));  // b, d, c, a
    rows.remove(0);
    EXPECT_EQ(rows.still_listed(held), (std::vector<int>{0, 2}));  // d, a
}

// Film grain twins share a file, a reference can be a test video too, and a
// row's results carry their own copies: each takes a rate sampled for its
// file, and the window is told which of those it shows changed.
TEST(RowsModel, ARateSampledForAFileReachesEveryCopyOfIt) {
    RowsModel rows;
    rows.append(row_of("other.mkv"));
    rows.append(row_of("encode.mkv"));
    rows.append(row_of("encode.mkv"));  // its film grain twin
    rows[0]->completed_run = std::make_shared<CompletedRun>();
    rows[0]->completed_run->result.source_info.path = "encode.mkv";
    VideoInfo reference;
    reference.path = "encode.mkv";
    rows.set_reference(reference);

    VideoInfo estimate;
    estimate.path = "encode.mkv";
    estimate.bit_rate = 1'500'000;
    const RowsModel::RateTaken taken = rows.take_rate(estimate);
    EXPECT_TRUE(taken.reference);
    EXPECT_EQ(taken.rows, (std::vector<std::size_t>{1, 2}));
    ASSERT_TRUE(rows.reference());
    EXPECT_EQ(rows.reference()->bit_rate, 1'500'000);
    EXPECT_EQ(rows[1]->video_info->bit_rate, 1'500'000);
    EXPECT_EQ(rows[2]->video_info->bit_rate, 1'500'000);
    EXPECT_EQ(rows[0]->completed_run->result.source_info.bit_rate, 1'500'000);
    EXPECT_NE(rows[0]->video_info->bit_rate, 1'500'000);

    VideoInfo saved;  // a saved result's copy, made before the rate was sampled
    saved.path = "encode.mkv";
    rows.take_current_rate(saved);
    EXPECT_EQ(saved.bit_rate, 1'500'000);
}

TEST(RowsModel, ImportedCopiesFollowTheirOwnMediaAndFirstListedRate) {
    RowsModel rows;
    auto alias = row_of("variant.mkv"), original = row_of("test.mkv"), duplicate = row_of("test.mkv");
    alias->media_path = original->path;
    alias->video_info->bit_rate = 100;
    original->video_info->bit_rate = 200;
    duplicate->video_info->bit_rate = 300;
    for (const auto& row : {alias, original, duplicate}) rows.append(row);
    ASSERT_EQ(rows.index_of("test.mkv"), 1);

    VideoInfo test;
    test.path = "test.mkv";
    rows.take_current_rate(test);
    EXPECT_EQ(test.bit_rate, 200);
    alias->video_info->path = test.path;
    rows.take_current_rate(test);
    EXPECT_EQ(test.bit_rate, 100);
    alias->completed_run = std::make_shared<CompletedRun>();
    auto& imported = alias->completed_run->result;
    imported.source_info.path = "source.mkv";
    imported.distorted_info.path = test.path;
    duplicate->video_info->codec_name = "different";
    VideoInfo source;
    source.path = imported.source_info.path;
    source.start_offset = 1.5;
    test.start_offset = 2.5;
    const std::array reads{source, test};
    EXPECT_TRUE(rows.take_read_details(reads));
    EXPECT_EQ(imported.source_info.start_offset, 1.5);
    EXPECT_EQ(imported.distorted_info.start_offset, 2.5);
    EXPECT_EQ(original->video_info->start_offset, 2.5);
    EXPECT_EQ(alias->video_info->start_offset, 2.5);
    EXPECT_NE(duplicate->video_info->start_offset, 2.5);
    EXPECT_FALSE(rows.take_read_details(reads));

    alias->video_info.reset();
    original->video_info->path = "renamed.mkv";
    rows.take_current_rate(test);
    EXPECT_EQ(test.bit_rate, 300);
}

// Saved scores found for a row (after a relaunch, the reopened videos') give
// the Bitrate Viewer the files a run's would: the reference, then the file
// the row decodes, under its name now; a resolution test, the reference
// alone.
TEST(RowsModel, TheFilesARowsScoresAreOf) {
    RowsModel rows;
    const std::shared_ptr<RowData> row = row_of("encode.mkv");
    EXPECT_TRUE(rows.scored_files(*row).empty());  // no reference
    VideoInfo reference;
    reference.path = "reference.mkv";
    rows.set_reference(reference);
    const auto paths = [&rows, &row] {
        std::vector<std::filesystem::path> files;
        for (const VideoInfo& info : rows.scored_files(*row)) {
            files.push_back(info.path);
        }
        return files;
    };
    row->video_info->path = "named-so-when-saved.mkv";  // the saved scores' details, the row not read yet
    EXPECT_EQ(paths(), (std::vector<std::filesystem::path>{"reference.mkv", "encode.mkv"}));
    row->media_path = "decoded.mkv";  // a made-up row's file
    EXPECT_EQ(paths(), (std::vector<std::filesystem::path>{"reference.mkv", "decoded.mkv"}));
    row->options.resample_test = ResampleTarget{1280, "720p"};
    EXPECT_EQ(paths(), (std::vector<std::filesystem::path>{"reference.mkv"}));
}

}  // namespace
}  // namespace vml::app
