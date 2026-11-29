// A run's Cancel reaches every program it runs (cancel.h), as the Python
// app's process handles do (tests/test_process_control.py), here with real
// programs: the test child, sleeping for a minute.
#include "vml/cancel.h"

#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

#include "vml/platform/process.h"

namespace vml {
namespace {

platform::ChildProcess sleeping() { return platform::ChildProcess::start({VML_TEST_CHILD, "sleep"}); }

// A paused program writes nothing, so the code reading it cannot look at the
// flag: Cancel ends the run's programs, which ends the read (the Python app
// waited for good there before release/v2.1 c21eebf). A program attached
// after the Cancel ends at once: a fallback started then would otherwise run
// on, and the run wait for it.
TEST(CancelToken, CancelEndsEveryProgramOfTheRunEvenPausedAndAnyAttachedAfter) {
    CancelToken cancel;
    platform::ChildProcess first = sleeping();
    platform::ChildProcess second = sleeping();
    const CancelToken::Attached first_attached = cancel.attach(first);
    const CancelToken::Attached second_attached = cancel.attach(second);
    cancel.pause();
    std::thread reader([&first] {  // as a run reads its FFmpeg
        while (first.read_line()) {
        }
    });
    cancel.cancel();
    platform::ChildProcess late = sleeping();
    const CancelToken::Attached late_attached = cancel.attach(late);
    for (platform::ChildProcess* program : {&first, &second, &late}) {
        // Ended now, not after its minute: not ended within 30 s is a
        // failure, and the program is then ended here so that the test ends.
        const bool ended = program->wait_for(std::chrono::seconds(30));
        EXPECT_TRUE(ended);
        if (!ended) {
            program->terminate();
        }
    }
    reader.join();
}

// A child token (a video's, a pass's) stops its own part alone: its programs
// end, the run and the other parts go on. The run's cancel reaches the
// child, which says it was not cancelled itself (a video stopped alone
// fails "Stopped"; one stopped with the run is cancelled). Pause is the
// run's, asked of a child too.
TEST(CancelToken, AChildStopsItsPartAloneAndFollowsTheRun) {
    CancelToken run;
    CancelToken video = run.child();
    const CancelToken other = run.child();
    const CancelToken pass = video.child();
    platform::ChildProcess program = sleeping();
    const CancelToken::Attached attached = pass.attach(program);
    video.pause();
    EXPECT_TRUE(run.paused());
    video.resume();
    EXPECT_FALSE(run.paused());

    video.cancel();
    EXPECT_TRUE(video.cancelled_itself());
    EXPECT_TRUE(pass.cancelled());
    EXPECT_FALSE(pass.cancelled_itself());
    EXPECT_FALSE(run.cancelled());
    EXPECT_FALSE(other.cancelled());
    const bool ended = program.wait_for(std::chrono::seconds(30));
    EXPECT_TRUE(ended);
    if (!ended) {
        program.terminate();
    }

    run.cancel();
    EXPECT_TRUE(other.cancelled());
    EXPECT_FALSE(other.cancelled_itself());
}

// A program attached to a child while the run is paused is held once, by
// the run: one Resume lets it go on. Held twice (by the child's level
// too), it would stay suspended, and the read below wait for good.
TEST(CancelToken, AProgramAttachedToAChildOfAPausedRunGoesOnWithOneResume) {
    constexpr std::size_t bytes = 1024 * 1024;
    CancelToken run;
    const CancelToken video = run.child();
    run.pause();
    platform::ChildProcess program = platform::ChildProcess::start({VML_TEST_CHILD, "data", std::to_string(bytes)});
    const CancelToken::Attached attached = video.attach(program);
    run.resume();
    std::future<std::size_t> read = std::async(std::launch::async, [&program] {
        std::vector<char> into(bytes);
        std::size_t got = 0;
        while (got < bytes) {
            const std::size_t now = program.read(into.data() + got, bytes - got);
            if (now == 0) {
                break;
            }
            got += now;
        }
        return got;
    });
    // Not read within 30 s is a failure; the program is then ended so that
    // the test ends.
    if (read.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
        ADD_FAILURE() << "the program stayed held";
        program.terminate();
    }
    EXPECT_EQ(read.get(), bytes);
}

// The time a run spent paused, for the results file: every pause in all, the
// one still on counted to now, a second Pause or Resume changing nothing.
TEST(CancelToken, CountsTheTimeSpentPaused) {
    double clock = 100.0;
    CancelToken token([&clock] { return clock; });
    EXPECT_EQ(token.now(), 100.0);
    EXPECT_EQ(token.paused_seconds(), 0.0);
    token.pause();
    clock = 103.0;
    token.pause();
    EXPECT_EQ(token.paused_seconds(), 3.0);
    clock = 104.0;
    token.resume();
    clock = 110.0;
    token.resume();
    EXPECT_EQ(token.paused_seconds(), 4.0);
    token.pause();
    clock = 112.5;
    EXPECT_EQ(token.paused_seconds(), 6.5);
}

// A wait for a lock another caller holds (a GPU probe, which can take many
// seconds) answers Cancel: it throws, leaving the lock to its holder.
TEST(CancelToken, AWaitForALockEndsWhenTheRunIsCancelled) {
    std::timed_mutex mutex;
    std::promise<void> locked;
    std::promise<void> release;
    std::thread holder([&] {
        const std::lock_guard lock(mutex);
        locked.set_value();
        release.get_future().wait();
    });
    locked.get_future().wait();
    CancelToken token;
    token.cancel();
    EXPECT_THROW(lock_unless_cancelled(mutex, token), Cancelled);
    release.set_value();
    holder.join();
    // Free, it is taken whatever the run's state.
    EXPECT_TRUE(lock_unless_cancelled(mutex, token).owns_lock());
}

}  // namespace
}  // namespace vml
