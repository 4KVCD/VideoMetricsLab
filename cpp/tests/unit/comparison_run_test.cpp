// A comparison's run (comparison_run.h): with the real runners, what a video
// that cannot be read tells, in order, and that a run ends once its jobs have;
// faked (FakeRun), that a run on a thread of its own runs and can be
// cancelled, and gives a video that fails or is cancelled no result.
#include "vml/comparison_run.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <optional>
#include <string>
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

// A run cancelled before it counts a result answered by saved scores alone
// (RunRequest::saved) tells only that, once: nothing counted, nothing saved.
TEST(ComparisonRun, ACancelledRunCountsNoSavedResult) {
    Session session;
    RunRequest request;
    request.environment.ffprobe = "C:/no such folder/ffprobe.exe";
    auto result = std::make_shared<ComparisonResult>();
    result->source_info.path = "C:/no such folder/reference.mkv";
    result->distorted_info.path = "C:/no such folder/test.mkv";
    result->frames_short = FramesShort{.scored_pairs = 700, .length_frames = 712};
    const std::filesystem::path saved_in = std::filesystem::path(testing::TempDir()) / "cancelled count run";
    request.saved.push_back({result, SaveTarget{saved_in, result->distorted_info.path, {}, "test", {}}});
    CancelToken cancel;
    cancel.cancel();
    std::vector<std::size_t> told;  // each event's place in RunEvent
    run_comparisons(session, std::move(request), [&](const RunEvent& event) { told.push_back(event.index()); }, cancel);
    EXPECT_EQ(told, std::vector<std::size_t>{RunEvent(run_events::RunCancelled{}).index()});
    EXPECT_FALSE(std::filesystem::exists(saved_in));
}

// A video to fake a run of: its PSNR to calculate, and its SSIM saved from
// an earlier run, which a real run would keep in the video's result; saved
// where a real run would save it.
RunJob job_with_saved_scores() {
    VmafJob job;
    job.options.compute_vmaf = false;
    job.options.set_metric_enabled("psnr", true);
    job.metric_keys = {"psnr", "ssim"};
    job.tasks = {{"ffmpeg", {"psnr"}}};
    job.distorted_info.nb_frames = 240;
    ComparisonResult saved;
    FrameMetricResult ssim{"ssim", {0, 1}, {0.0, 1.0 / 24.0}, {0.9F, 0.95F}, {}};
    saved.metric_results.add(std::move(ssim));
    job.cached_metrics = saved.metric_results;
    job.cached_result = std::move(saved);
    return {job, SaveTarget{testing::TempDir(), "test.mkv", {}, "test", {}}};
}

// What a faked run (ComparisonRun) told, from its threads, and its end.
class FakedRun {
public:
    FakedRun(Session& session, RunJob job, FakeRun fake) {
        RunRequest request;
        request.jobs.push_back(std::move(job));
        request.fake = fake;
        run_.emplace(
            session, Settings{}, std::move(request),
            [this](RunEvent event) {
                const std::lock_guard lock(mutex_);
                told_.push_back(std::move(event));
                changed_.notify_all();
            },
            [this] {
                const std::lock_guard lock(mutex_);
                ended_ = true;
            });
    }

    // Waits for an event of type `Event` (at most 30 s, the fake ticking every 10 ms).
    template <typename Event>
    bool wait_for() {
        std::unique_lock lock(mutex_);
        return changed_.wait_for(lock, std::chrono::seconds(30), [this] { return count_locked<Event>() > 0; });
    }
    void cancel() { run_->cancel(); }
    // Waits for the run's end; whether `on_end` was told.
    bool end() {
        run_->wait();
        const std::lock_guard lock(mutex_);
        return ended_;
    }

    template <typename Event>
    int count() {
        const std::lock_guard lock(mutex_);
        return count_locked<Event>();
    }
    // The message of its first JobFailed.
    std::string failure() {
        const std::lock_guard lock(mutex_);
        for (const RunEvent& event : told_) {
            if (const auto* failed = std::get_if<run_events::JobFailed>(&event)) {
                return failed->message;
            }
        }
        return {};
    }

private:
    template <typename Event>
    int count_locked() const {
        return static_cast<int>(
            std::ranges::count_if(told_, [](const RunEvent& event) { return std::holds_alternative<Event>(event); }));
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::vector<RunEvent> told_;
    bool ended_ = false;
    std::optional<ComparisonRun> run_;  // last: its thread tells the rest
};

// A faked run over a video scored already (nothing left to plan) runs, and
// can be cancelled, as over one not scored: it did not fail at once as
// having no task.
TEST(ComparisonRun, AFakedRunOverAScoredVideoRuns) {
    Session session;
    RunJob scored = job_with_saved_scores();
    scored.job.tasks.clear();
    {
        FakedRun run(session, scored, FakeRun::endless);
        ASSERT_TRUE(run.wait_for<run_events::JobProgress>());
        EXPECT_EQ(run.count<run_events::JobStarted>(), 1);
        run.cancel();
        ASSERT_TRUE(run.end());
        EXPECT_EQ(run.count<run_events::RunCancelled>(), 1);
        EXPECT_EQ(run.count<run_events::JobFailed>() + run.count<run_events::JobScores>(), 0);
    }
    {
        FakedRun run(session, scored, FakeRun::failing);
        ASSERT_TRUE(run.end());
        ASSERT_EQ(run.count<run_events::JobFailed>(), 1);
        EXPECT_NE(run.failure().find("fake"), std::string::npos) << run.failure();
    }
}

// A faked run that fails, or is cancelled, gives its video no result: the
// window then neither changes the row's earlier scores nor is anything saved.
// A real run gives a video with saved scores a result made of them, partly
// failed.
TEST(ComparisonRun, AFakedRunThatFailsOrIsCancelledGivesNoResult) {
    Session session;
    {
        FakedRun run(session, job_with_saved_scores(), FakeRun::failing);
        ASSERT_TRUE(run.end());
        EXPECT_EQ(run.count<run_events::JobFailed>(), 1);
        EXPECT_EQ(run.count<run_events::JobScores>() + run.count<run_events::ScoresSaved>(), 0);
    }
    {
        FakedRun run(session, job_with_saved_scores(), FakeRun::endless);
        ASSERT_TRUE(run.wait_for<run_events::JobStarted>());
        run.cancel();
        ASSERT_TRUE(run.end());
        EXPECT_EQ(run.count<run_events::RunCancelled>(), 1);
        EXPECT_EQ(run.count<run_events::JobScores>() + run.count<run_events::JobFailed>() +
                      run.count<run_events::ScoresSaved>(),
                  0);
    }
}

}  // namespace
}  // namespace vml
