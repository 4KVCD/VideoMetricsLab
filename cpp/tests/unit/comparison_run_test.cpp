// Comparison event order and saved-score handling.
#include "vml/comparison_run.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <future>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "run_fixtures.h"
#include "test_scopes.h"
#include "vml/bitrate_store.h"
#include "vml/file_fingerprint.h"
#include "vml/saved_results.h"
#include "vml/session.h"

namespace vml {
namespace {

using namespace run_events;

// Omit intermediate progress. Keep every score and save event so a stray write fails the trace.
struct Trace {
    std::mutex mutex;
    std::vector<std::size_t> order;
    std::string failure;
    std::promise<void> progress;
    bool scoring = false;

    void record(const RunEvent& event) {
        const std::lock_guard lock(mutex);
        if (const auto* changed = std::get_if<VideoChanged>(&event)) {
            const auto active = [](const auto& pass) { return pass.frames > 0; };
            if (!scoring && std::ranges::any_of(changed->state.passes, active)) {
                scoring = true;
                progress.set_value();
            }
            return;
        }
        if (const auto* failed = std::get_if<JobFailed>(&event)) failure = failed->message;
        order.push_back(event.index());
    }

    void expect(std::initializer_list<RunEvent> expected) const {
        std::vector<std::size_t> indices;
        for (const auto& event : expected) indices.push_back(event.index());
        EXPECT_EQ(order, indices);
    }
};

TEST(ComparisonRun, FailedAndCancelledJobsNeverPublishOrSaveScores) {
    Session session;
    const test::Folder folder;
    const auto saved = folder / "saved";
    for (const auto mode : {FakeRun::none, FakeRun::failing, FakeRun::endless}) {
        SCOPED_TRACE(mode == FakeRun::none ? "missing files" : mode == FakeRun::failing ? "failure" : "cancel");
        auto job = test::job_of({{TaskKind::ffmpeg, {"psnr"}}});
        job.source_info.path = folder / "missing-reference.mkv";
        job.distorted_info.path = folder / "missing-test.mkv";
        const SaveTarget target{saved, job.distorted_info.path, {}, "test", {}};
        RunRequest request;
        request.fake = mode;
        Trace trace;
        const auto record = [&](const RunEvent& event) { trace.record(event); };
        int ended = 0;
        if (mode == FakeRun::none) {
            request.environment.ffmpeg = (folder / "missing-ffmpeg.exe").string();
            request.environment.ffprobe = (folder / "missing-ffprobe.exe").string();
            request.jobs.push_back({job, target});
            run_comparisons(session, std::move(request), record, CancelToken());
        } else {
            // A fully cached job still has to run the fake scorer. Cancelling a partially
            // cached job must not publish the earlier scores as a successful result.
            if (mode == FakeRun::failing) {
                job.cached_result = test::result_with({{"psnr", {0, 1}}});
                job.tasks.clear();
            } else {
                job.cached_result = test::result_with({{"ssim", {0, 1}}});
                job.metric_keys.push_back("ssim");
            }
            job.cached_metrics = job.cached_result->metric_results;
            request.jobs.push_back({job, target});
            ComparisonRun run(session, {}, std::move(request), record, [&] { ++ended; });
            if (mode == FakeRun::endless) {
                EXPECT_EQ(trace.progress.get_future().wait_for(std::chrono::seconds(30)), std::future_status::ready);
                run.cancel();  // Always stop before joining, even if progress never came.
                run.wait();
            }
        }  // On failure the owner relies on destruction to join the worker.
        if (mode != FakeRun::none) {
            EXPECT_EQ(ended, 1);
        }
        if (mode == FakeRun::failing) {
            EXPECT_NE(trace.failure.find("fake"), std::string::npos) << trace.failure;
        }
        if (mode == FakeRun::endless) {
            trace.expect({JobStarted{}, JobFacts{}, RunCancelled{}});
        } else {
            trace.expect({JobStarted{}, JobFacts{}, JobFailed{}});
        }
        EXPECT_FALSE(std::filesystem::exists(saved));
    }
}

TEST(ComparisonRun, CancellationSkipsSavedFrameCounts) {
    Session session;
    const test::Folder folder;
    const auto saved = folder / "saved";
    RunRequest request;
    auto result = std::make_shared<ComparisonResult>();
    result->frames_short = FramesShort{.scored_pairs = 700, .length_frames = 712};
    request.saved.push_back({result, SaveTarget{saved, folder / "test.mkv", {}, "test", {}}});
    for (bool before : {true, false}) {
        SCOPED_TRACE(before ? "before counting" : "when counting starts");
        CancelToken cancel;
        if (before) cancel.cancel();
        Trace trace;
        run_comparisons(session, request, [&](const RunEvent& event) {
            trace.record(event);
            if (const auto* counting = std::get_if<CountingSaved>(&event)) {
                EXPECT_EQ(counting->count, 1U);
                cancel.cancel();
            }
        }, cancel);
        if (before) {
            trace.expect({RunCancelled{}});
        } else {
            trace.expect({CountingSaved{}, RunCancelled{}});
        }
        EXPECT_FALSE(std::filesystem::exists(saved));
    }
}

// #365: zero means the packets were read. An unset rate would make the next load scan them again.
TEST(ComparisonRun, SavedRangeWithoutPacketsKeepsZeroBitrate) {
    const test::Folder folder;
    const auto& base = folder.path();
    const auto file = folder.write("test.mkv", std::string(4096, 'v'));
    const auto content = sampled_file_hash(file);
    ASSERT_TRUE(content);
    auto result = std::make_shared<ComparisonResult>();
    result->source_info.path = "C:/no such folder/reference.mkv";
    result->distorted_info.path = file.string();
    result->distorted_info.fps = 10;
    result->distorted_info.duration = 10;
    result->leads.test = 50;
    SavedBitrate saved;
    saved.info = result->distorted_info;
    saved.data = bitrate_data(file, {0.0}, {0.1}, {1000}, {true});
    save_bitrate(base, *content, saved);
    Session session;
    RunRequest request;
    request.environment.ffprobe = "C:/no such folder/ffprobe.exe";
    request.saved_bitrate_folder = base;
    request.saved.push_back({result, SaveTarget{base / "saved", file, {}, "test", {}}});
    std::optional<long long> rate;
    run_comparisons(session, std::move(request), [&](const RunEvent& event) {
        if (const auto* counted = std::get_if<SavedCounted>(&event)) rate = counted->scored_bit_rate;
    }, CancelToken());
    EXPECT_EQ(rate, 0);
    const auto list = list_saved_comparisons(base / "saved");
    ASSERT_EQ(list.size(), 1U);
    const auto loaded = load_saved_comparison(list[0]);
    ASSERT_TRUE(loaded);
    EXPECT_EQ(loaded->first.scored_bit_rate, 0);
}

}  // namespace
}  // namespace vml
