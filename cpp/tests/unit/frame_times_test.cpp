// Which of a line's points is at a time (frame_times.h).
#include "vml/frame_times.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <optional>
#include <vector>

namespace vml {
namespace {

// Each frame's time as the boxes show it, rounded to the millisecond, read
// back is that frame from both sides, at rates whose frame times end in half
// a millisecond. Frame 165 at 29.97 fps was read back as 166; of these
// 20,000 frames, 124 at 29.97, 141 at 23.976, 72 at 59.94 and 2,259 at 80 fps
// were the next one.
TEST(FrameTimes, AFramesTimeAsShownIsTheFrame) {
    constexpr int frames = 20000;
    constexpr double file_start = 1.4;  // a stream that does not start at 0, shown from 0
    struct Rate {
        double numerator;
        double denominator;
    };
    for (const Rate rate : {Rate{24000, 1001}, Rate{30000, 1001}, Rate{60000, 1001}, Rate{80, 1}}) {
        std::vector<double> times;
        for (const double start : {0.0, file_start}) {
            times.clear();
            for (int frame = 0; frame < frames; ++frame) {
                times.push_back(start + frame * rate.denominator / rate.numerator);
            }
            const std::array lines{LineTimes{{}, times, start}};
            int moved = 0;
            for (int frame = 0; frame < frames; ++frame) {
                const double shown = std::round((times[static_cast<std::size_t>(frame)] - start) * 1000.0) / 1000.0;
                moved += frame_at_time(lines, shown, true) != frame || frame_at_time(lines, shown, false) != frame;
            }
            EXPECT_EQ(moved, 0) << rate.numerator / rate.denominator << " fps from " << start << " s";
        }
    }
}

TEST(FrameTimes, TheNearestAndTheLastPointStarted) {
    const std::vector<double> times{1.0, 2.0, 2.0, 4.0};  // a step's edge: two points of one time
    EXPECT_EQ(nearest_index(times, 0.0), 0U);
    EXPECT_EQ(nearest_index(times, 1.5), 0U);  // two as near: the earlier
    EXPECT_EQ(nearest_index(times, 1.5, NearestTie::later), 1U);
    EXPECT_EQ(nearest_index(times, 3.0), 2U);
    EXPECT_EQ(nearest_index(times, 3.0, NearestTie::later), 3U);
    EXPECT_EQ(nearest_index(times, 3.1), 3U);
    EXPECT_EQ(nearest_index(times, 9.0), 3U);
    EXPECT_EQ(nearest_index({}, 1.0), 0U);

    EXPECT_EQ(last_at_or_before<double>(times, 0.9), std::nullopt);
    EXPECT_EQ(last_at_or_before<double>(times, 1.0), 0U);
    EXPECT_EQ(last_at_or_before<double>(times, 2.0), 2U);
    EXPECT_EQ(last_at_or_before<double>(times, 9.0), 3U);
}

// Issue #140's rule: past a shorter line's end, the longer one answers; past
// them all, the latest last frame, and none after it. A line's frame numbers
// are its own (a subsampled run's).
TEST(FrameTimes, TheFirstLineThatReachesTheTimeAnswers) {
    const std::vector<double> shorter{0.0, 0.5};
    const std::vector<int> every_tenth{0, 10, 20};
    const std::vector<double> longer{0.0, 1.0, 2.0};
    const std::array lines{LineTimes{{}, {}, 0.0}, LineTimes{{}, shorter, 0.0}, LineTimes{every_tenth, longer, 0.0}};
    EXPECT_EQ(frame_at_time(lines, 0.4, true), 1);
    EXPECT_EQ(frame_at_time(lines, 0.4, false), 0);
    EXPECT_EQ(frame_at_time(lines, 0.6, true), 10);
    EXPECT_EQ(frame_at_time(lines, 1.6, false), 10);
    EXPECT_EQ(frame_at_time(lines, 9.0, false), 20);
    EXPECT_EQ(frame_at_time(lines, 9.0, true), std::nullopt);
    EXPECT_EQ(frame_at_time(lines, -1.0, false), std::nullopt);  // before the first frame
    EXPECT_EQ(frame_at_time({}, 1.0, false), std::nullopt);
}

}  // namespace
}  // namespace vml
