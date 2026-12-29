// The process's video reads (video_reader.h) and the threads they share
// (task_pool.h): the order the window is told things in.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vml/ffprobe.h"
#include "vml/task_pool.h"
#include "vml/video_reader.h"

namespace vml {
namespace {

// What was told, in order, from any thread.
struct Events {
    std::mutex mutex;
    std::vector<std::string> said;
    void add(std::string event) {
        const std::lock_guard lock(mutex);
        said.push_back(std::move(event));
    }

    VideoReads::Listener listener() {
        VideoReads::Listener calls;
        calls.read = [this](auto, const auto&) { add("published"); };
        calls.all_read = [this] { add("all"); };
        calls.sampled = [this](auto, const auto&) { add("sampled"); };
        calls.done = [this] { add("done"); };
        return calls;
    }
};

// Tasks queued `now` run before those queued `later` earlier, whoever queued them.
TEST(TaskPool, TakesNowTasksBeforeLaterOnes) {
    Events events;
    {
        TaskPool pool(1);
        std::promise<void> release;
        pool.submit([ready = release.get_future().share()] { ready.wait(); }, TaskPool::When::now);
        pool.submit([&events] { events.add("later"); }, TaskPool::When::later);
        pool.submit([&events] { events.add("now 1"); }, TaskPool::When::now);
        pool.submit([&events] { events.add("first"); }, TaskPool::When::first);
        pool.submit([&events] { events.add("now 2"); }, TaskPool::When::now);
        release.set_value();
    }  // the pool runs what is queued before it goes
    EXPECT_EQ(events.said, (std::vector<std::string>{"first", "now 1", "now 2", "later"}));
}

// With later tasks limited to fewer threads than the pool has, a task queued
// `now` runs while the later ones hold theirs, and a later one past the
// limit waits for one to end.
TEST(TaskPool, KeepsAThreadForNowTasksWhileLaterOnesRun) {
    Events events;
    std::promise<void> now_ran;
    bool ran = false;
    std::vector<std::string> said_while_held;
    {
        TaskPool pool(2, 1);
        std::promise<void> release;
        const std::shared_future<void> released = release.get_future().share();
        pool.submit([released] { released.wait(); }, TaskPool::When::later);
        pool.submit([&events] { events.add("later"); }, TaskPool::When::later);
        pool.submit(
            [&events, &now_ran] {
                events.add("now");
                now_ran.set_value();
            },
            TaskPool::When::now);
        // Only a guard against a hang: a correct pool runs it at once.
        ran = now_ran.get_future().wait_for(std::chrono::seconds(30)) == std::future_status::ready;
        {
            const std::lock_guard lock(events.mutex);
            said_while_held = events.said;
        }
        release.set_value();
    }
    EXPECT_TRUE(ran);
    EXPECT_EQ(said_while_held, std::vector<std::string>{"now"});  // the second later one waited
    EXPECT_EQ(events.said, (std::vector<std::string>{"now", "later"}));
}

// The active probe can still succeed after Cancel. Its answer must not reach
// the window, and the queued video must never be opened.
TEST(VideoReads, CancellingAnActiveBatchDiscardsALateSuccess) {
    Events events;
    std::promise<void> entered, release;
    {
        TaskPool pool(1);
        const auto read = [&, resume = release.get_future().share()](const auto& path, const CancelToken& cancel,
                                                                      VideoReads::Sample& later) {
            events.add("probe " + path.string());
            later = [&](const auto&, const auto&) { events.add("sample"); return VideoInfo{}; };
            if (path == "a.mkv") {
                entered.set_value();
                resume.wait();
                EXPECT_TRUE(cancel.cancelled());
            }
            return VideoInfo{};
        };
        const auto reads = VideoReads::start(pool, {"a.mkv", "b.mkv"}, read, events.listener());
        EXPECT_EQ(entered.get_future().wait_for(std::chrono::seconds(30)), std::future_status::ready);
        reads->cancel();
        release.set_value();
        reads->wait();
    }
    EXPECT_EQ(events.said, (std::vector<std::string>{"probe a.mkv", "all", "done"}));
}

TEST(VideoReads, RejectingPartOfABatchPublishesNoResults) {
    struct NoSecondWorker : std::runtime_error {
        NoSecondWorker() : std::runtime_error("no worker") {}
    };
    static thread_local std::future<void> start;
    std::promise<void> submitted;
    start = submitted.get_future();
    Events events;
    {
        TaskPool pool(2, 1, [](std::function<void()> work) {
            if (!start.valid()) throw NoSecondWorker();
            return std::thread([gate = std::move(start), work = std::move(work)] {
                gate.wait();
                work();
            });
        });
        const auto read = [](const auto&, const auto&, auto&) { return VideoInfo{}; };
        EXPECT_THROW(VideoReads::start(pool, {"a.mkv", "b.mkv"}, read, events.listener()), NoSecondWorker);
        submitted.set_value();
        EXPECT_FALSE(start.valid());  // The first launch consumed the gate before the second was refused.
    }
    EXPECT_TRUE(events.said.empty());
}

TEST(VideoReads, UnavailableSampleWorkerKeepsTheProbedRateAndCompletes) {
    static thread_local Events* refuse = nullptr;
    Events events;
    std::shared_ptr<VideoReads> reads;
    {
        TaskPool pool(2, 1, [](std::function<void()> work) {
            if (refuse) {
                refuse->add("rejected");
                throw std::runtime_error("no worker");
            }
            return std::thread(std::move(work));
        });
        VideoReads::Listener listener;
        listener.all_read = [&] {
            events.add("all");
            refuse = &events;
        };
        listener.done = [&] { events.add("done"); };
        reads = VideoReads::start(pool, {"a.mkv"}, [](const auto&, const auto&, auto& later) {
            later = [](const auto&, const auto&) { return VideoInfo{}; };
            VideoInfo video;
            video.bit_rate = 123;
            return video;
        }, listener);
    }
    EXPECT_EQ(events.said, (std::vector<std::string>{"all", "rejected", "done"}));
    ASSERT_TRUE(reads->result(0).info);
    EXPECT_EQ(reads->result(0).info->bit_rate, 123);
}

// With one worker a completed read cannot settle the batch while others are
// queued. With several, only the order between stages is guaranteed.
TEST(VideoReads, OnlyReadableVideosAreSampledAndFailuresKeepTheProbedRate) {
    for (const unsigned workers : {0U, 1U, 3U}) {
        SCOPED_TRACE(workers);
        Events events;
        const bool empty = workers == 0;
        std::promise<void> done;
        VideoReads::Listener listener;
        listener.read = [&](std::size_t index, const VideoRead& result) {
            const auto value = result.info ? std::to_string(result.info->bit_rate) : result.error();
            events.add(std::to_string(index) + " " + result.path.string() + " " + value);
        };
        listener.all_read = [&] { events.add("all"); };
        listener.sampled = [&](std::size_t index, const VideoInfo& estimate) {
            events.add(std::to_string(index) + " at " + std::to_string(estimate.bit_rate));
        };
        listener.done = [&] {
            events.add("done");
            done.set_value();
        };
        const auto read = [&](const auto& path, const auto&, VideoReads::Sample& later) {
            if (path == "bad") throw ProbeError("damaged");
            if (path != "known") {
                later = [&](const auto& file, const auto&) -> std::optional<VideoInfo> {
                    events.add("sample " + file.string());
                    if (file == "throws") throw std::runtime_error("sample failed");
                    if (file == "unknown") return std::nullopt;
                    VideoInfo estimate;
                    estimate.bit_rate = 900;
                    return estimate;
                };
            }
            VideoInfo info;
            static const std::map<std::string, int> rates{
                {"throws", 1000}, {"estimated", 1100}, {"unknown", 1200}, {"known", 1300}};
            info.bit_rate = rates.at(path.string());
            return info;
        };
        std::vector<std::filesystem::path> paths;
        if (!empty) paths = {"throws", "bad", "estimated", "unknown", "known"};
        std::shared_ptr<VideoReads> reads;
        {
            TaskPool pool(std::max(1U, workers));
            reads = VideoReads::start(pool, paths, read, listener);
            // Pool shutdown changes scheduling. Keep it alive through the last callback.
            ASSERT_EQ(done.get_future().wait_for(std::chrono::seconds(30)), std::future_status::ready);
        }
        if (empty) {
            EXPECT_EQ(events.said, (std::vector<std::string>{"all", "done"}));
            continue;
        }
        ASSERT_EQ(events.said.size(), 11U);
        std::sort(events.said.begin(), events.said.begin() + 5);
        std::sort(events.said.begin() + 6, events.said.end() - 1);
        EXPECT_EQ(events.said,
                  (std::vector<std::string>{"0 throws 1000", "1 bad damaged", "2 estimated 1100", "3 unknown 1200",
                                            "4 known 1300", "all", "2 at 900", "sample estimated", "sample throws",
                                            "sample unknown", "done"}));
        EXPECT_FALSE(reads->result(1).info);
        EXPECT_EQ(reads->result(1).error(), "damaged");
        const std::vector<int> expected{1000, 0, 900, 1200, 1300};
        ASSERT_EQ(paths.size(), expected.size());
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const auto& result = reads->result(i);
            EXPECT_EQ(result.path, paths[i]);
            if (i == 1) continue;
            ASSERT_TRUE(result.info);
            EXPECT_EQ(result.info->bit_rate, expected[i]) << paths[i];
        }
    }
}

}  // namespace
}  // namespace vml
