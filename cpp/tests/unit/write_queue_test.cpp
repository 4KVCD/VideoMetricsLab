// The process's write queue (vml/write_queue.h).

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "vml/task_pool.h"
#include "vml/write_queue.h"

namespace vml {
namespace {

TEST(WriteQueue, WorkerStartFailureRejectsOnlyTheNewSubmission) {
    static thread_local bool refuse;
    const auto launch = [](std::function<void()> work) {
        if (refuse) throw std::runtime_error("no worker");
        return std::thread(std::move(work));
    };

    refuse = true;
    std::atomic<bool> completed = false;
    WriteQueue queue(launch);
    std::weak_ptr<int> retained;
    {
        auto owner = std::make_shared<int>();
        retained = owner;
        EXPECT_THROW(queue.submit([owner] { ADD_FAILURE(); }, [owner](const auto&) { ADD_FAILURE(); }),
                     std::runtime_error);
    }
    EXPECT_TRUE(retained.expired());
    EXPECT_TRUE(queue.idle());

    refuse = false;
    queue.submit([] {}, [&](const std::string& error) {
        EXPECT_TRUE(error.empty());
        EXPECT_FALSE(queue.idle());
        completed = true;
    });
    queue.wait_until_idle();
    EXPECT_TRUE(completed.load());

    std::atomic<int> rejected_runs = 0;
    std::promise<void> started;
    {
        TaskPool pool(2, 1, launch);
        const auto rejected = [&](TaskPool::When when) {
            auto owner = std::make_shared<int>();
            retained = owner;
            EXPECT_THROW(pool.submit([owner, &rejected_runs] { ++rejected_runs; }, when), std::runtime_error);
            owner.reset();
            EXPECT_TRUE(retained.expired());
        };
        refuse = true;
        for (auto when : {TaskPool::When::first, TaskPool::When::now, TaskPool::When::later}) {
            SCOPED_TRACE(static_cast<int>(when));
            rejected(when);
        }

        // A later success would drain any rejected task left on the queues.
        refuse = false;
        std::promise<void> release;
        pool.submit([&started, gate = release.get_future().share()] {
            started.set_value();
            gate.wait();
        }, TaskPool::When::now);
        ASSERT_EQ(started.get_future().wait_for(std::chrono::seconds(30)), std::future_status::ready);
        refuse = true;
        rejected(TaskPool::When::first);
        release.set_value();
    }
    EXPECT_EQ(rejected_runs.load(), 0);
}

// The writes run in the order they were queued, each followed by its own
// `done`; a failing write's error goes to its own `done` and stops nothing
// after it; the queue is idle once every write and `done` has run.
TEST(WriteQueue, RunsInOrderAndTellsEachWriteItsOwnFailure) {
    std::vector<std::string> events;  // changed on the queue's thread only, read once it is idle
    WriteQueue queue;
    queue.submit([&events] { events.push_back("write 1"); },
                 [&events](const std::string& error) { events.push_back("done 1: " + error); });
    queue.submit([] { throw std::runtime_error("disk full"); },
                 [&events](const std::string& error) { events.push_back("done 2: " + error); });
    queue.submit([&events] { events.push_back("write 3"); });
    queue.wait_until_idle();
    EXPECT_TRUE(queue.idle());
    EXPECT_EQ(events, (std::vector<std::string>{"write 1", "done 1: ", "done 2: disk full", "write 3"}));
}

}  // namespace
}  // namespace vml
