// The Videos list's data (rows_model.h): its order and the rules every copy of
// a video's details follows.
#include <gtest/gtest.h>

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
    for (const char* path : {"a.mkv", "b.mkv", "c.mkv"}) {
        rows.append(row_of(path));
    }
    const RowData* a = rows[0].get();
    const RowData* c = rows[2].get();
    EXPECT_FALSE(rows.reorder({0, 1, 2}));  // moves none
    EXPECT_FALSE(rows.reorder({2, 2, 0}));  // not every row once
    EXPECT_FALSE(rows.reorder({1, 0}));     // not every row
    EXPECT_EQ(rows[0].get(), a);
    EXPECT_TRUE(rows.reorder({2, 0, 1}));  // row i takes order[i]'s place
    EXPECT_EQ(rows[0].get(), c);
    EXPECT_EQ(rows[1].get(), a);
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
    EXPECT_EQ(rows.reference()->bit_rate, 1'500'000);
    EXPECT_EQ(rows[2]->video_info->bit_rate, 1'500'000);
    EXPECT_EQ(rows[0]->completed_run->result.source_info.bit_rate, 1'500'000);
    EXPECT_NE(rows[0]->video_info->bit_rate, 1'500'000);

    VideoInfo saved;  // a saved result's copy, made before the rate was sampled
    saved.path = "encode.mkv";
    rows.take_current_rate(saved);
    EXPECT_EQ(saved.bit_rate, 1'500'000);
}

}  // namespace
}  // namespace vml::app
