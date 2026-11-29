// The window's tasks off its thread (background_tasks.h): their calls reach
// the window's thread in order, and none reaches an owner that has gone or a
// task cancelled before it started.

#include "background_tasks.h"

#include <QCoreApplication>

#include <gtest/gtest.h>

#include <future>
#include <memory>
#include <string>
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

// A task cancelled before it starts never runs its work; its `finished`
// still comes, so that what waits for the tasks goes on.
TEST(BackgroundTasks, ACancelledTaskSkipsItsWorkButFinishes) {
    BackgroundTasks tasks;
    bool worked = false;
    bool finished = false;
    {
        TaskPool pool(1);
        std::promise<void> release;
        hold(pool, release);
        CancelToken token = tasks.run(
            pool, TaskPool::When::now, [&](const BackgroundTasks::Post&, const CancelToken&) { worked = true; },
            [&] { finished = true; });
        token.cancel();
        release.set_value();
    }  // the pool runs what is queued before it goes
    QCoreApplication::processEvents();
    EXPECT_FALSE(tasks.busy());
    EXPECT_FALSE(worked);
    EXPECT_TRUE(finished);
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
