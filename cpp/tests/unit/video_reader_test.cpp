// The process's video reads (video_reader.h) and the threads they share
// (task_pool.h): the order the window is told things in, and a cancel.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <future>
#include <stdexcept>
#include <mutex>
#include <string>
#include <thread>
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
};

// A pool's only thread held until `release` is set: what is queued meanwhile
// waits, and runs in the pool's order once it is released.
std::shared_future<void> hold(TaskPool& pool, std::promise<void>& release) {
    std::shared_future<void> released = release.get_future().share();
    pool.submit([released] { released.wait(); }, TaskPool::When::now);
    return released;
}

// Tasks queued `now` run before those queued `later` earlier, whoever queued them.
TEST(TaskPool, TakesNowTasksBeforeLaterOnes) {
    Events events;
    {
        TaskPool pool(1);
        std::promise<void> release;
        hold(pool, release);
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

// With one worker a completed read cannot settle the batch while others are
// queued. With several, only the order between stages is guaranteed.
TEST(VideoReads, OnlyReadableVideosAreSampledAndFailuresKeepTheProbedRate) {
    for (const unsigned workers : {0U, 1U, 3U}) {
        SCOPED_TRACE(workers);
        Events events;
        TaskPool pool(std::max(1U, workers));
        const bool empty = workers == 0;
        std::promise<void> done;
        VideoReads::Listener listener;
        listener.read = [&](std::size_t index, const VideoRead&) { events.add("read " + std::to_string(index)); };
        listener.all_read = [&] { events.add("all"); };
        listener.sampled = [&](std::size_t index, const VideoInfo& estimate) {
            events.add(std::to_string(index) + " at " + std::to_string(estimate.bit_rate));
        };
        listener.done = [&] {
            events.add("done");
            done.set_value();
        };
        const auto read = [](std::size_t index, const CancelToken&) {
            if (index == 1) throw ProbeError("damaged");
            VideoInfo info;
            info.bit_rate = 1000;
            return info;
        };
        const auto sample = [&](std::size_t index, const CancelToken&) -> std::optional<VideoInfo> {
            events.add("sample " + std::to_string(index));
            if (index == 0) throw std::runtime_error("sample failed");
            if (index == 3) return std::nullopt;
            VideoInfo estimate;
            estimate.bit_rate = 900;
            return estimate;
        };
        std::vector<std::filesystem::path> paths;
        if (!empty) paths = {"a.mkv", "b.mkv", "c.mkv", "d.mkv"};
        const auto reads = VideoReads::start(pool, paths, read, sample, listener);
        done.get_future().wait();
        if (empty) {
            EXPECT_EQ(events.said, (std::vector<std::string>{"all", "done"}));
            continue;
        }
        ASSERT_EQ(events.said.size(), 10U);
        std::sort(events.said.begin(), events.said.begin() + 4);
        std::sort(events.said.begin() + 5, events.said.end() - 1);
        EXPECT_EQ(events.said, (std::vector<std::string>{"read 0", "read 1", "read 2", "read 3", "all",
                                                         "2 at 900", "sample 0", "sample 2", "sample 3", "done"}));
        EXPECT_FALSE(reads->result(1).info);
        EXPECT_EQ(reads->result(1).error(), "damaged");
        for (const std::size_t i : {0U, 2U, 3U}) {
            ASSERT_TRUE(reads->result(i).info);
            EXPECT_EQ(reads->result(i).info->bit_rate, i == 2 ? 900 : 1000);
        }
    }
}

// A batch cancelled before any video is read reads none, and is told
// all_read on the pool's thread, not within cancel().
TEST(VideoReads, CancelledBeforeAnyReadIsToldAllReadOnThePool) {
    TaskPool pool(1);
    std::promise<void> release;
    hold(pool, release);
    Events events;
    std::thread::id told_on;
    VideoReads::Listener listener;
    listener.read = [&events](std::size_t, const VideoRead&) { events.add("read"); };
    listener.all_read = [&told_on] { told_on = std::this_thread::get_id(); };
    const auto read = [&events](std::size_t, const CancelToken&) {
        events.add("reading");
        return VideoInfo();
    };
    const auto sample = [](std::size_t, const CancelToken&) { return std::optional<VideoInfo>(); };
    const std::shared_ptr<VideoReads> reads = VideoReads::start(pool, {"a.mkv", "b.mkv"}, read, sample, listener);
    reads->cancel();
    EXPECT_EQ(told_on, std::thread::id());
    release.set_value();
    reads->wait();
    EXPECT_NE(told_on, std::thread::id());
    EXPECT_NE(told_on, std::this_thread::get_id());
    EXPECT_TRUE(events.said.empty());
}

}  // namespace
}  // namespace vml
