// The window's tasks off its thread (background_tasks.h): their calls reach
// the window's thread in order, and none reaches an owner that has gone or a
// task cancelled before it started.

#include "background_tasks.h"

#include <QCoreApplication>

#include <gtest/gtest.h>

#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "vml/task_pool.h"

namespace vml::app {
namespace {

// Holds a pool's only thread until `release` is set.
void hold(TaskPool& pool, std::promise<void>& release) {
    pool.submit([released = release.get_future().share()] { released.wait(); }, TaskPool::When::now);
}

// A task's calls run on the window's thread, in the order posted, then its
// `finished`; it counts as running until then.
TEST(BackgroundTasks, RunsATasksCallsInOrderThenFinished) {
    BackgroundTasks tasks;
    std::vector<std::string> said;
    const std::thread::id window = std::this_thread::get_id();
    bool on_window = true;
    {
        TaskPool pool(1);
        tasks.run(
            pool, TaskPool::When::later,
            [&](const BackgroundTasks::Post& post, const CancelToken&) {
                for (const char* call : {"first", "second"}) {
                    post([&, call] {
                        on_window = on_window && std::this_thread::get_id() == window;
                        said.emplace_back(call);
                    });
                }
            },
            [&] { said.emplace_back("finished"); });
    }  // the pool runs what is queued before it goes
    EXPECT_TRUE(tasks.busy());
    EXPECT_TRUE(said.empty());
    QCoreApplication::processEvents();  // the calls posted
    EXPECT_FALSE(tasks.busy());
    EXPECT_EQ(said, (std::vector<std::string>{"first", "second", "finished"}));
    EXPECT_TRUE(on_window);
}

TEST(BackgroundTasks, ARejectedLaunchLeavesNoPendingWork) {
    BackgroundTasks tasks;
    int completed = 0;
    const auto submit = [&](TaskPool& pool) {
        return tasks.run(pool, TaskPool::When::now, [](const auto&, const auto&) {}, [&] { ++completed; });
    };
    {
        TaskPool unavailable(1, 1, [](std::function<void()>) -> std::thread {
            throw std::runtime_error("no worker");
        });
        EXPECT_THROW(submit(unavailable), std::runtime_error);
    }
    QCoreApplication::processEvents();
    EXPECT_EQ(tasks.running(), 0U);
    EXPECT_EQ(completed, 0);
    {
        TaskPool available(1);
        submit(available);
    }
    EXPECT_EQ(tasks.running(), 1U);
    QCoreApplication::processEvents();
    EXPECT_FALSE(tasks.busy());
    EXPECT_EQ(completed, 1);
}

TEST(BackgroundTasks, ReportingALaunchFailureCanCloseTheWindow) {
    TaskPool pool(1, 1, [](std::function<void()>) -> std::thread {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
    });
    auto tasks = std::make_unique<BackgroundTasks>();
    bool completed = false;
    tasks->run_or_report(pool, TaskPool::When::now, [](const auto&, const auto&) { ADD_FAILURE(); },
                         [&] { completed = true; }, [&](const std::string&) { tasks.reset(); });
    ASSERT_TRUE(tasks);
    EXPECT_TRUE(tasks->busy());
    QCoreApplication::processEvents();
    EXPECT_FALSE(tasks);
    EXPECT_FALSE(completed);
}

TEST(BackgroundTasks, CancellingOneOrAllDoesNotCancelFutureTasks) {
    BackgroundTasks tasks;
    std::vector<int> worked;
    std::vector<int> finished;
    {
        TaskPool pool(1);
        std::promise<void> release;
        hold(pool, release);
        const auto queue = [&](int id) {
            return tasks.run(
                pool, TaskPool::When::now,
                [&, id](const auto&, const auto&) { worked.push_back(id); },
                [&, id] { finished.push_back(id); });
        };
        auto first = queue(1);
        const auto second = queue(2);
        first.cancel();
        EXPECT_TRUE(first.cancelled());
        EXPECT_FALSE(second.cancelled());
        tasks.cancel_all();
        EXPECT_TRUE(second.cancelled());
        queue(3);
        auto last = queue(4);
        last.cancel();  // No group cancellation can mask this one.
        release.set_value();
    }
    EXPECT_EQ(worked, (std::vector<int>{3}));
    EXPECT_EQ(tasks.running(), 4U);
    EXPECT_TRUE(finished.empty());
    QCoreApplication::processEvents();
    EXPECT_FALSE(tasks.busy());
    EXPECT_EQ(finished, (std::vector<int>{1, 2, 3, 4}));
}

// Calls posted after their owner has gone are dropped.
TEST(BackgroundTasks, DropsTheCallsOfAnOwnerThatHasGone) {
    bool called = false;
    {
        TaskPool pool(1);
        std::promise<void> release;
        hold(pool, release);
        auto tasks = std::make_unique<BackgroundTasks>();
        const BackgroundTasks::Post post = tasks->post();
        tasks->run(
            pool, TaskPool::When::now, [&](const BackgroundTasks::Post&, const CancelToken&) {},
            [&] { called = true; });
        tasks.reset();  // the owner goes while its task waits
        post([&] { called = true; });
        release.set_value();
    }  // the pool runs what is queued before it goes: the task, cancelled, posts its end
    QCoreApplication::processEvents();
    EXPECT_FALSE(called);
}

}  // namespace
}  // namespace vml::app
