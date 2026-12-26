// The process's write queue (vml/write_queue.h).

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "vml/write_queue.h"
#include "vml/task_pool.h"
#include <future>
#include <utility>

namespace vml {
namespace {

TEST(WriteQueue, WorkerStartFailureRejectsOnlyTheNewSubmission) {
    const auto reject = [](std::function<void()>) -> std::thread { throw std::runtime_error("no worker"); };
    WriteQueue queue(reject);
    EXPECT_THROW(queue.submit([] {}), std::runtime_error);
    EXPECT_TRUE(queue.idle());

    for (auto priority : {TaskPool::When::first, TaskPool::When::now, TaskPool::When::later}) {
        TaskPool empty(1, 1, reject);
        EXPECT_THROW(empty.submit([] { FAIL() << "rejected task ran"; }, priority), std::runtime_error);
    }

    int ran = 0;
    std::promise<void> started, release;
    {
        TaskPool pool(2, 1, [](std::function<void()> work) {
            static thread_local bool first;
            if (std::exchange(first, !first)) {
                throw std::runtime_error("no worker");
            }
            return std::thread(std::move(work));
        });
        pool.submit([&] {
            started.set_value();
            release.get_future().wait();
        }, TaskPool::When::now);
        started.get_future().wait();
        EXPECT_THROW(pool.submit([&] { ++ran; }, TaskPool::When::first), std::runtime_error);
        release.set_value();
    }
    EXPECT_EQ(ran, 0);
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
