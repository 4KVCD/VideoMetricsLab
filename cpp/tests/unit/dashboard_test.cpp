#include <gtest/gtest.h>

#include <string>

#include "dashboard.h"

namespace vml::cli {
namespace {

TEST(Dashboard, ShowsTheCurrentPassAndCountsEachJobOnce) {
    VideoState state;
    state.asked = {"psnr", "ssim"};
    state.percent = 50.0;
    auto& pass = state.passes.emplace_back();
    pass.phase = PassPhase::playing;
    pass.began = 1;
    pass.metrics = {{"psnr", Device::gpu, MetricPhase::running}, {"ssim", Device::gpu, MetricPhase::running}};
    pass.frames = 100;
    pass.length = 200;
    pass.fps = 10.0;
    pass.decoding = HardwareDecoding{"cuda", std::nullopt};

    Dashboard dashboard;
    dashboard.total = 4;
    dashboard.active[1] = {"clip.mkv", state, false, 2.0};
    dashboard.finish(0, "done");
    dashboard.finish(2, "timed_out");
    const auto rows = dashboard.lines({128, 12}, 3.0, true, false);
    ASSERT_GE(rows.size(), 3U);
    EXPECT_NE(rows[0].find("1 done  1 active  1 queued  1 failed"), std::string::npos);
    EXPECT_EQ(rows[1], "2. clip.mkv");
    EXPECT_NE(rows[2].find("10.0 shared fps  ETA 0:00:09"), std::string::npos);
    EXPECT_NE(rows[2].find("decode cuda/CPU  score GPU"), std::string::npos);

    const auto narrow = dashboard.lines({46, 5}, 3.0, true, true);
    ASSERT_EQ(narrow.size(), 4U);
    EXPECT_TRUE(narrow.front().starts_with("Paused"));
    EXPECT_NE(narrow.back().find("decode cuda/CPU  score GPU"), std::string::npos);
    for (const auto& row : narrow) EXPECT_LT(row.size(), 46U);
}

}  // namespace
}  // namespace vml::cli
