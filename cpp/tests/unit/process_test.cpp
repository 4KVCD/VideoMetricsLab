#include "vml/platform/process.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "test_scopes.h"
#include "vml/platform/blocking_calls.h"
#include "vml/platform/paths.h"
#include "vml/platform/pipe.h"
#include "vml/platform/this_process.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "vml/platform/driver_threads.h"
#else
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/select.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace vml::platform {
namespace {

using namespace std::chrono_literals;

TEST(Process, PreservesArgumentsAndSeparatesOutputFromErrors) {
    const std::vector<std::string> command{VML_TEST_CHILD, "echo", "plain", "with space", "say \"hi\"",
                                           R"(C:\folder\)", R"(back\\"slash)", "", "ünïcödé ∞"};
    const auto output = run_program(command, 30s);
    std::string expected;
    for (std::size_t i = 2; i < command.size(); ++i) expected += command[i] + "\n";
    EXPECT_EQ(output.standard_output, expected);
    EXPECT_TRUE(output.standard_error.starts_with("to standard error"));
    EXPECT_EQ(output.exit_code, 3);
    EXPECT_FALSE(output.timed_out);
}

TEST(Process, KeepsTheEndOfALongErrorOutput) {
    ProcessOptions options;
    std::vector<std::string> lines;
    options.on_error_line = [&](std::string_view line) { lines.emplace_back(line); };
    const auto output = run_program({VML_TEST_CHILD, "warn", "10000"}, 60s, options);
    ASSERT_EQ(lines.size(), 10003u);
    EXPECT_EQ(lines.front(), std::string(8191, 'x'));
    EXPECT_TRUE(lines[1].empty());
    EXPECT_EQ(lines.back(), "the last line");
    EXPECT_LE(output.standard_error.size(), error_tail_bytes);
    EXPECT_GT(output.standard_error.size(), error_tail_bytes / 2);
    EXPECT_TRUE(output.standard_error.starts_with("warning "));
    EXPECT_TRUE(output.standard_error.ends_with("warning 9999 of 10000\nthe last line"));
}

TEST(Process, AProgramThatIsNotThereCannotBeStarted) {
    EXPECT_THROW(ChildProcess::start({"vml-no-such-program-anywhere"}), ProgramNotFound);
    EXPECT_THROW(run_program({"/vml-no-such-folder/vml-no-such-program", "-version"}, 10s), ProgramNotFound);
}

TEST(Process, ReadFullReturnsAValidPartialFrameAtEof) {
    auto child = ChildProcess::start({VML_TEST_CHILD, "data", "2"});
    char bytes[3]{};
    ASSERT_EQ(child.read_full(bytes, sizeof bytes), 2u);
    EXPECT_EQ(bytes[1], 1);
    EXPECT_EQ(child.wait(), 0);
}

// A line read buffers part of the binary data. The next read spans many more pipe buffers.
TEST(Process, ReadsLinesAndLargeBinaryFramesFromOnePipe) {
    constexpr std::size_t frame = 251 * 1024;
    ProcessOptions options;
    options.output_pipe_bytes = 16 * 1024;
    auto child = ChildProcess::start({VML_TEST_CHILD, "data", std::to_string(11 + frame + 3)}, options);
    ASSERT_EQ(child.read_line(), std::string("\0\1\2\3\4\5\6\7\b\t", 10));
    EXPECT_EQ(child.read(nullptr, 0), 0u);
    std::vector<std::uint8_t> data(frame);
    ASSERT_EQ(child.read_full(data.data(), data.size()), frame);
    for (std::size_t i = 0; i < frame; ++i) {
        if (data[i] != (11 + i) % 251) {
            FAIL() << "Corrupt frame at byte " << i;
        }
    }
    EXPECT_EQ(child.read_line(), std::string("\v\f\r"));  // No newline, so the CR is data.
    EXPECT_FALSE(child.read_line());
    EXPECT_EQ(child.output_error(), 0);
    EXPECT_EQ(child.wait(), 0);
}

#ifndef _WIN32
// A descriptor a program inherits is its own: what it writes arrives, and the
// reader sees the end when it ends. This process keeps no copy, whether the
// program started or not.
TEST(Process, AProgramInheritsADescriptorThatEndsWithIt) {
    InboundPipe pipe("inherited", 64 * 1024);
    const int writer = pipe.take_writer();
    ASSERT_GE(writer, 0);
    EXPECT_EQ(pipe.path(), "pipe:" + std::to_string(writer));
    EXPECT_EQ(pipe.take_writer(), -1);  // once only
    ProcessOptions options;
    options.inherited_descriptors = {writer};
    ChildProcess process =
        ChildProcess::start({"/bin/sh", "-c", "printf x >&" + std::to_string(writer)}, options);
    char bytes[2] = {};
    EXPECT_EQ(pipe.read(bytes, 1), 1u);
    EXPECT_EQ(bytes[0], 'x');
    EXPECT_EQ(pipe.read(bytes, 1), 0u);
    EXPECT_EQ(fcntl(writer, F_GETFD), -1);
    EXPECT_EQ(process.wait(), 0);

    InboundPipe never_started("never", 64 * 1024);
    ProcessOptions failing;
    failing.inherited_descriptors = {never_started.take_writer()};
    const int number = failing.inherited_descriptors[0];
    EXPECT_THROW(ChildProcess::start({"/nonexistent/program"}, failing), ProcessError);
    EXPECT_EQ(fcntl(number, F_GETFD), -1);
    EXPECT_EQ(never_started.read(bytes, 1), 0u);
}

// A reader whose writer will not come finds the end, as often as it is said.
TEST(Process, APipeWithNoWriterEnds) {
    InboundPipe pipe("no writer", 64 * 1024);
    pipe.no_writer_will_come();
    pipe.no_writer_will_come();
    EXPECT_EQ(pipe.take_writer(), -1);
    char byte = 0;
    EXPECT_EQ(pipe.read(&byte, 1), 0u);
}
#endif

// An inherited writer would keep a different comparison's pipe open until this child exited.
TEST(Process, NoUnrelatedPipeWritersAreInherited) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
    HANDLE read_end = nullptr;
    HANDLE write_end = nullptr;
    ASSERT_TRUE(CreatePipe(&read_end, &write_end, &inheritable, 0));
    ChildProcess child = ChildProcess::start({VML_TEST_CHILD, "sleep"});
    CloseHandle(write_end);
    // With no other copy of its write end, the pipe has ended.
    DWORD waiting = 0;
    const BOOL peeked = PeekNamedPipe(read_end, nullptr, 0, nullptr, &waiting, nullptr);
    const DWORD error = GetLastError();
    CloseHandle(read_end);
    EXPECT_FALSE(peeked);
    EXPECT_EQ(error, static_cast<DWORD>(ERROR_BROKEN_PIPE));
#else
    int ends[2];
    ASSERT_EQ(pipe(ends), 0);  // without FD_CLOEXEC
    ChildProcess child = ChildProcess::start({VML_TEST_CHILD, "sleep"});
    close(ends[1]);
    // With no other copy of its write end, the pipe has ended: reading it
    // gives nothing at once.
    pollfd read_end{ends[0], POLLIN, 0};
    const int ready = poll(&read_end, 1, 0);
    char byte = 0;
    const ssize_t read_bytes = ready == 1 ? read(ends[0], &byte, 1) : -1;
    close(ends[0]);
    EXPECT_EQ(ready, 1);
    EXPECT_EQ(read_bytes, 0);
#endif
    child.terminate();
}

#ifndef _WIN32
// Killing the child must also close the FIFO held by its own child.
TEST(Process, KillingTheParentClosesTheGrandchildsPipe) {
    const test::Folder folder;
    const auto fifo = (folder / "held").string();
    ASSERT_EQ(mkfifo(fifo.c_str(), 0600), 0);
    const int reader = open(fifo.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    ASSERT_GE(reader, 0);
    ASSERT_LT(reader, FD_SETSIZE);
    // Hold the write end until the grandchild writes, to avoid premature POLLHUP.
    const int writer = open(fifo.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
    ASSERT_GE(writer, 0);
    auto child = ChildProcess::start({VML_TEST_CHILD, "spawn-hold", fifo});
    const auto read_byte = [&] {
        // On macOS poll can miss FIFO EOF after the last writer closes.
        fd_set readable;
        FD_ZERO(&readable);
        FD_SET(reader, &readable);
        timeval timeout{30, 0};  // Guard a broken process group.
        if (select(reader + 1, &readable, nullptr, nullptr, &timeout) != 1) return -1;
        char byte = 0;
        const auto count = read(reader, &byte, 1);
        return count == 1 ? static_cast<int>(byte) : static_cast<int>(count);
    };
    EXPECT_EQ(read_byte(), 'h');
    close(writer);
    child.terminate();
    child.wait();
    EXPECT_EQ(read_byte(), 0);
    close(reader);
}

// A program suspended (Pause) is not taken for ended: a wait that does not
// wait leaves it be, and one that waits lets it be resumed meanwhile (when
// the waiting thread is in its wait by then, as it mostly is).
TEST(Process, ASuspendedProgramIsNotEndedByWaitingForIt) {
    ChildProcess child = ChildProcess::start({VML_TEST_CHILD, "sleep"});
    child.suspend();
    siginfo_t info{};
    ASSERT_EQ(waitid(P_PID, static_cast<id_t>(child.process_id()), &info, WSTOPPED | WNOWAIT), 0);  // stopped now
    EXPECT_FALSE(child.wait_for(0ms));
    EXPECT_EQ(kill(child.process_id(), 0), 0);  // still there
    int code = 0;
    std::thread waiting([&] { code = child.wait(); });
    child.resume();     // not held up by the wait
    child.terminate();  // which then ends
    waiting.join();
    EXPECT_EQ(code, -SIGKILL);
}
#endif

#ifdef _WIN32
// A linked video written again must be seen as changed: the link's own time stays. Windows itself has such a link,
// C:\Users\All Users (a program may not make one without a privilege).
TEST(Paths, ASymbolicLinksTimeIsThatOfTheFileItLeadsTo) {
    const std::filesystem::path target(platform::environment_variable("ALLUSERSPROFILE").value_or(""));
    const std::filesystem::path link = target.parent_path() / "Users" / "All Users";
    std::error_code error;
    if (!std::filesystem::is_symlink(link, error) || !std::filesystem::equivalent(link, target, error)) {
        GTEST_SKIP() << "no such link here";
    }
    std::optional<long long> before, through_the_link;
    do {  // the folder may be written to meanwhile
        before = platform::modified_ns(target);
        through_the_link = platform::modified_ns(link);
    } while (before != platform::modified_ns(target));
    ASSERT_TRUE(before);
    EXPECT_EQ(through_the_link, before);
}

// Only a display driver's threads are raised: one of the app's own below
// normal keeps its priority.
TEST(DriverThreads, TheAppsOwnKeepTheirPriority) {
    std::atomic<bool> done{false};
    std::thread own([&done] { done.wait(false); });
    SetThreadPriority(own.native_handle(), THREAD_PRIORITY_LOWEST);
    raise_driver_threads();
    EXPECT_EQ(GetThreadPriority(own.native_handle()), THREAD_PRIORITY_LOWEST);
    done = true;
    done.notify_one();
    own.join();
}
#endif

TEST(BlockingCalls, AreToldOnTheWatchedThreadOnly) {
    std::vector<std::string> told;
    watch_blocking_calls(std::this_thread::get_id(), [&told](std::string_view what) { told.emplace_back(what); });
    blocking_call("a wait");
    blocking_call("a wait");
    std::thread([] { blocking_call("another thread's wait"); }).join();
    watch_blocking_calls({}, {});
    blocking_call("after the watch");
    EXPECT_EQ(told, (std::vector<std::string>{"a wait", "a wait"}));
}

}  // namespace
}  // namespace vml::platform
