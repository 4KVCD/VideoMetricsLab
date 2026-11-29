// A comparison's run (comparison_run.h), with the real runners: what a video
// that cannot be read tells, in order, and that a run ends once its jobs have.
#include "vml/comparison_run.h"

#include <gtest/gtest.h>

#include <mutex>
#include <variant>
#include <vector>

#include "vml/session.h"

namespace vml {
namespace {

// A video's PSNR on the CPU, of files that are not there.
RunJob missing_video(const std::filesystem::path& saved_in) {
    VmafJob job;
    job.options.compute_vmaf = false;
    job.options.set_metric_enabled("psnr", true);
    job.metric_keys = {"psnr"};
    job.tasks = {{"ffmpeg", {"psnr"}}};
    job.source_info.path = "C:/no such folder/reference.mkv";
    job.distorted_info.path = "C:/no such folder/test.mkv";
    return {job, SaveTarget{saved_in, job.distorted_info.path, {}, "test", {}}};
}

// A video that fails tells it started, how its run went, then why it
// failed, and nothing is saved: there is no result to save.
TEST(ComparisonRun, AVideoThatFailsTellsItStartedThenItsFactsThenWhy) {
    Session session;
    RunRequest request;
    request.environment.ffmpeg = "C:/no such folder/ffmpeg.exe";
    request.environment.ffprobe = "C:/no such folder/ffprobe.exe";
    request.jobs.push_back(missing_video(testing::TempDir()));
    std::mutex mutex;
    std::vector<std::size_t> told;  // each event's place in RunEvent
    run_comparisons(
        session, std::move(request),
        [&](const RunEvent& event) {
            if (!std::holds_alternative<run_events::JobProgress>(event)) {
                const std::lock_guard lock(mutex);
                told.push_back(event.index());
            }
        },
        CancelToken());
    const std::vector<std::size_t> expected{RunEvent(run_events::JobStarted{}).index(),
                                            RunEvent(run_events::JobFacts{}).index(),
                                            RunEvent(run_events::JobFailed{}).index()};
    EXPECT_EQ(told, expected);
}

}  // namespace
}  // namespace vml
