// A task made again another way (run_again.h): from the videos' start where FFmpeg read a range from a seek, and the
// distrust loop's size changes and Cancel. Its rescoring on the CPU is checked through run_perceptual_task
// (perceptual_cpu_test).

#include "vml/run_again.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "test_scopes.h"

namespace vml {
namespace {

// A run that failed after FFmpeg read from a seek is made once more, range seeks off; one read from the start, a
// second failure and any other error are thrown as they are.
TEST(RunAgain, ARunThatFailedAfterASeekIsMadeOnceMoreFromTheStart) {
    const test::DecodingTrusted trusted;
    int attempts = 0;
    std::vector<RunStatus> sent;
    const StatusCallback keep = [&sent](const RunStatus& status) { sent.push_back(status); };
    const auto failing = [&attempts](int failures) {
        return [&attempts, failures] {
            if (++attempts <= failures) {
                throw VmafRunError("the video ended at frame 10");
            }
            return attempts;
        };
    };
    EXPECT_EQ(again_from_start_if_seeked(failing(1), [] { return true; }, keep), 2);
    ASSERT_EQ(sent.size(), 1u);  // its frames count from 0 again
    EXPECT_EQ(sent.front().restart, Restart::decoding);
    EXPECT_TRUE(range_seek_turned_off());
    trust_gpu_decoding();
    attempts = 0;
    EXPECT_THROW(again_from_start_if_seeked(failing(1), [] { return false; }, keep), VmafRunError);
    EXPECT_EQ(attempts, 1);
    EXPECT_FALSE(range_seek_turned_off());
    attempts = 0;
    EXPECT_THROW(again_from_start_if_seeked(failing(2), [] { return true; }, keep), VmafRunError);
    EXPECT_EQ(attempts, 2);
    trust_gpu_decoding();
    const auto other = []() -> int { throw std::logic_error("not a run's failure"); };
    EXPECT_THROW(again_from_start_if_seeked(other, [] { return true; }, nullptr), std::logic_error);
    EXPECT_FALSE(range_seek_turned_off());
}

// A size change makes the task again as on_size_change says, or ends it; a Cancel and other failures end it at
// once where the GPU's decoding was not found wrong.
TEST(RunAgain, ASizeChangeMakesTheTaskAgainOrEndsItAsItsCallerSays) {
    const test::DecodingTrusted trusted;
    int sizes_taken = 0;
    const DistrustedDecoding task{
        .from_gpu = [] { return true; },
        .to_cpu = [](const std::string&, Restart) { FAIL() << "nothing was found wrong"; },
        .on_size_change =
            [&sizes_taken](const VideoSizeChanged&) {
                if (++sizes_taken > 1) {
                    throw std::runtime_error("the size changed again");
                }
            },
    };
    int attempts = 0;
    const auto changing = [&attempts]() -> int {
        if (++attempts <= 2) {
            throw VideoSizeChanged();
        }
        return attempts;
    };
    EXPECT_THROW(rescored_on_cpu_if_distrusted(changing, task, CancelToken()), std::runtime_error);
    EXPECT_EQ(attempts, 2);
    sizes_taken = -1;
    attempts = 0;
    EXPECT_EQ(rescored_on_cpu_if_distrusted(changing, task, CancelToken()), 3);
    attempts = 0;
    const auto cancelled = [&attempts]() -> int {
        ++attempts;
        throw Cancelled();
    };
    EXPECT_THROW(rescored_on_cpu_if_distrusted(cancelled, task, CancelToken()), Cancelled);
    EXPECT_EQ(attempts, 1);
}

}  // namespace
}  // namespace vml
