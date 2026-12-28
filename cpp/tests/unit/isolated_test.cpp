// Work run in a process of its own (isolated.h): the tests' own tasks (below) in this program, the app's (the
// probes) in vml-cli.
#include "vml/isolated.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <utility>
#include <vector>

#include "isolated_parts.h"
#include "isolated_test_tasks.h"
#include "test_scopes.h"
#include "vml/app_log.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_cpu_metrics.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/memory_fit.h"
#include "vml/direct_metrics.h"
#include "vml/platform/pipe.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/run_errors.h"
#include "vml/size_changes.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/threads.h"
#include "vml/vship.h"
#ifdef _WIN32
#include "vship_scorers.h"
#endif

namespace vml {

using namespace std::chrono_literals;

namespace testing {
namespace {

constexpr IsolatedTask test_tasks[] = {
    // Two messages, a file (the request's text, then the folder the child works in), and the request back as the
    // result.
    {"test-echo",
     [](const nlohmann::json& request, const std::filesystem::path& folder) -> nlohmann::json {
         send_isolated_message({{"progress", {1, 2, 3.5}}});
         send_isolated_message({{"status", "on its way"}});
         std::ofstream(folder / "echo.txt", std::ios::binary) << request.value("file", "") << "\n"
                                                              << platform::path_text(std::filesystem::current_path());
         // Simulate slow decoder shutdown without sleeping. The test releases this child only
         // after receiving its answer and reading the file.
         platform::InboundPipe release(request.at("release").get<std::string>());
         send_isolated_message({{"result", request}});
         char byte;
         release.read(&byte, 1);
         return nullptr;
     }},
    // A real crash, which the process reports before it ends: an access violation on Windows, an abort elsewhere
    // (AddressSanitizer keeps SIGSEGV to itself, not SIGABRT).
    {"test-fault",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
#ifdef _WIN32
         volatile int* nowhere = nullptr;
         *nowhere = 1;
#else
         std::abort();
#endif
         return nullptr;
     }},
    // A program this one starts holds a file in this one's folder open, as FFmpeg holds its timestamps, and this
    // waits to be cancelled.
    {"test-hold",
     [](const nlohmann::json&, const std::filesystem::path& folder) -> nlohmann::json {
         std::promise<bool> opened;
         auto ready = opened.get_future();
         platform::ProcessOptions options;
         options.on_error_line = [&](std::string_view line) {
             if (line == "held" || line == "failed") opened.set_value(line == "held");
         };
         auto holder = platform::ChildProcess::start(
             {VML_TEST_CHILD, "sleep", platform::path_text(folder / "held.txt")}, options);
         if (ready.wait_for(30s) != std::future_status::ready || !ready.get()) {
             throw std::runtime_error("could not hold file");
         }
         send_isolated_message({{"folder", platform::path_text(folder)}});
         holder.wait_for(30s);  // Failure guard. Cancellation must stop both processes.
         throw std::runtime_error("holder was not cancelled");
     }},
    // A simulated hung decoder ignores cancellation.
    {"test-hung",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         send_isolated_message({{"pid", platform::process_id()}});
         std::promise<void> blocked;
         (void)blocked.get_future().wait_for(30s);  // Guard against orphaning the fake decoder.
         return nullptr;
     }},
    {"test-stop-when-asked",
     [](const nlohmann::json& request, const std::filesystem::path&) -> nlohmann::json {
         send_isolated_message({{"waiting", true}});
         while (!isolated_stop_token().cancelled()) std::this_thread::yield();
         std::ofstream(platform::path_from_text(request.at("closed").get<std::string>())) << "closed";
         throw Cancelled();
     }},
};

}  // namespace

std::span<const IsolatedTask> isolated_test_tasks() { return test_tasks; }

}  // namespace testing

namespace {

// The tests' own tasks run in this program (main() runs them). It, and how long a child's end is waited for, are the
// whole program's: put back however a test ends.
class Isolated : public ::testing::Test {
protected:
    Isolated() { set_isolation_program(platform::executable_path()); }
    ~Isolated() override {
        set_isolation_program(std::nullopt);
        set_child_end_waits({});
    }
};

// Probe the fake HIP library without enumerating real adapters.
#ifdef _WIN32
std::string fake_hip_resources(const test::Folder& folder) {
    const auto hip = folder / "resources" / "tools" / "vship" / "hip";
    std::filesystem::create_directories(hip);
    const std::filesystem::path fake(VML_FAKE_VSHIP);
    std::filesystem::copy_file(fake, hip / fake.filename());
    return platform::path_text(folder / "resources");
}

TEST(VshipScorers, FailedMetricDrainsItsJobsAndLeavesOtherScoresInPairOrder) {
    const test::Folder folder;
    const test::ScopedVariable resources("VML_RESOURCES", fake_hip_resources(folder));
    VshipLibrary library(VshipBuild::hip);
    library.init_handler = [](void** handler, void*) {
        static int token;
        *handler = &token;
        return 0;
    };
    library.free_handler = [](void*) { return 0; };
    library.compute_handler = [](void*, void* score, const std::uint8_t* const* source, const std::uint8_t* const*,
                                 const std::int64_t*, const std::int64_t*) {
        if (*static_cast<int*>(score) == vship_api::score_butteraugli) return 1;
        static_cast<vship_api::ScoreSsimulacra2*>(score)->score = *source[0];
        return 0;
    };

    vship_parts::PassPlan plan;
    plan.keys = {"butteraugli", "ssimulacra2"};
    const std::uint8_t frames[] = {0, 1, 2, 3, 4};
    vship_parts::VshipScorers::Slots video;
    for (const auto& frame : frames) video.planes.push_back({&frame, nullptr, nullptr});
    std::mutex mutex;
    std::vector<std::pair<int, int>> released;
    vship_parts::VshipScorers scorers(library, {}, plan, {}, {video, video}, 0, [&](int source, int distorted) {
        const std::lock_guard lock(mutex);
        released.emplace_back(source, distorted);
    });
    for (int pair = 0; pair < 5; ++pair) scorers.give(pair, pair, 4 - pair);
    scorers.stop();

    std::sort(released.begin(), released.end());
    EXPECT_EQ(released, (std::vector<std::pair<int, int>>{{0, 4}, {1, 3}, {2, 2}, {3, 1}, {4, 0}}));
    EXPECT_FALSE(scorers.failure());
    const auto errors = scorers.errors();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors.front().first, "butteraugli");
    const auto reason = message_of(errors.front().second);
    EXPECT_NE(reason.find("fake error"), std::string::npos);
    const auto scores = scorers.scores(5, {{errors.front().first, reason}});
    EXPECT_EQ(scores.pairs, 5);
    ASSERT_EQ(scores.by_metric.size(), 1U);
    EXPECT_EQ(scores.by_metric.front().first, "ssimulacra2");
    EXPECT_EQ(scores.by_metric.front().second, (std::vector<float>{0, 1, 2, 3, 4}));
}

class VshipSelection : public Isolated, public ::testing::WithParamInterface<bool> {};

TEST_P(VshipSelection, ChecksOnlyEligibleDevices) {
    const test::Folder folder;
    const test::ScopedVariable resources("VML_RESOURCES", fake_hip_resources(folder));
    const test::ScopedVariable no_vulkan("VK_DRIVER_FILES", platform::path_text(folder / "none.json"));
    const bool explicit_gpu = GetParam();
    const test::ScopedVariable chosen("VML_GPU", explicit_gpu ? "spare" : "");
    set_isolation_program(std::filesystem::path(VML_CLI));
    nlohmann::json request{{"vship_build", "vship-hip"}};
    if (!explicit_gpu) request["skip"] = nlohmann::json::array({{1, "HIP GPU 1 (Crashed): its check crashed"}});
    std::vector<int> checked;
    const auto result = run_isolated("vship-probe", "the test", request, [&](const nlohmann::json& message) {
        checked.push_back(message.at("checking").at(0).get<int>());
    }, CancelToken());
    // Auto skips the crashed GPU and tries the discrete one before falling back to integrated.
    EXPECT_EQ(checked, explicit_gpu ? std::vector<int>{3} : (std::vector<int>{2, 0}));
    const auto device = vship_device_from(result.at("device"));
    ASSERT_TRUE(device);
    EXPECT_EQ(device->gpu_id, explicit_gpu ? 3 : 0);
    EXPECT_EQ(device->name, explicit_gpu ? "Spare" : "Integrated");
}
INSTANTIATE_TEST_SUITE_P(Hip, VshipSelection, ::testing::Bool());
#endif

// The wire format must keep the exact exception type used for retry decisions.
template <class Error>
Error round_trip(const std::exception& error) {
    try {
        const auto message = isolated_parts::child_error_json(error).dump();
        isolated_parts::throw_child_error(nlohmann::json::parse(message));
    } catch (const Error& found) {
        EXPECT_EQ(typeid(found), typeid(Error));
        EXPECT_STREQ(found.what(), error.what());
        return found;
    }
}

TEST(ChildErrors, PreserveTheFailureTypeAndRetryDetails) {
    const auto changed = round_trip<VideoSizeChanged>(
        VideoSizeChanged("its size changed", std::filesystem::path("test.mkv"), std::pair(1280, 536)));
    EXPECT_EQ(changed.video(), std::filesystem::path("test.mkv"));
    EXPECT_EQ(changed.new_size(), std::pair(1280, 536));
    for (const bool flag : {true, false}) {
        EXPECT_EQ(round_trip<FilmGrainRefusal>(FilmGrainRefusal("refused", flag)).decode_failed(), flag);
        EXPECT_EQ(round_trip<MemoryShort>(MemoryShort({flag, "memory is short"})).gpu(), flag);
    }
    const auto failed = round_trip<DirectRunError>(DirectRunError("FFmpeg failed", "its last lines"));
    EXPECT_EQ(failed.stderr_tail(), "its last lines");
    round_trip<GpuMetricsFailed>(GpuMetricsFailed("CAMBI on the GPU failed"));
    EXPECT_TRUE(ends_the_run(round_trip<GpuDecodingWrong>(GpuDecodingWrong("wrong frames"))));
    round_trip<ComparisonCutShortError>(ComparisonCutShortError("it ends early"));
    round_trip<DirectRunError>(VshipUnavailableError("no GPU"));
    (void)round_trip<std::runtime_error>(std::logic_error("another"));
}

// Read the result and its file while the child is still shutting down.
TEST_F(Isolated, ReceivesMessagesAndResultBeforeTheChildExits) {
    using platform::OutboundPipe;
    const auto path = OutboundPipe::unique_path("release");
    OutboundPipe release(path, 1024);
    set_child_end_waits({.end = 0ms, .answered = 30s});
    const nlohmann::json request{{"file", "written"}, {"release", path}};
    auto messages = nlohmann::json::array();
    const auto result = run_isolated(
        "test-echo", "the test", request, [&](const auto& message) { messages.push_back(message); },
        CancelToken(), [&](const auto&, const auto& folder) {
            std::ifstream file(folder / "echo.txt");
            std::string echoed, cwd;
            std::getline(file, echoed);
            std::getline(file, cwd);
            EXPECT_EQ(echoed, "written");
            EXPECT_EQ(cwd, platform::path_text(std::filesystem::current_path()));
        }, ChildGpu::pass);
    EXPECT_EQ(result, request);
    const nlohmann::json progress{{"progress", {1, 2, 3.5}}}, status{{"status", "on its way"}};
    EXPECT_EQ(messages, nlohmann::json::array({progress, status}));
    EXPECT_GT(gpu_work_ending(), 0);
    release.connect();
    EXPECT_TRUE(release.finish());
    EXPECT_TRUE(wait_for_ended_gpu_work(CancelToken(), 30s));
}

TEST_F(Isolated, ReportedErrorsAreNotCrashes) {
    try {
        run_isolated("no-such-task", "the test", nlohmann::json::object(), {}, CancelToken());
        ADD_FAILURE() << "no error";
    } catch (const IsolatedCrashError&) {
        ADD_FAILURE() << "an error the child reports is not a crash";
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "there is no task no-such-task");
    }
}

// Cancel ends the child and what it started. A program the child started
// can still have a file in the child's folder open for a moment after that
// (FFmpeg, a file it writes): the folder goes all the same.
TEST_F(Isolated, ItsFolderGoesWhenAProgramItStartedHadAFileThereOpen) {
    set_child_end_waits({.end = 30s});  // its end waited for here: its folder goes after it
    std::filesystem::path folder;
    CancelToken cancel;
    EXPECT_THROW(run_isolated(
                     "test-hold", "the test", nlohmann::json::object(),
                     [&](const nlohmann::json& message) {
                         folder = platform::path_from_text(message.at("folder").get<std::string>());
                         cancel.cancel();
                     },
                     cancel),
                 Cancelled);
    ASSERT_FALSE(folder.empty());
    EXPECT_FALSE(std::filesystem::exists(folder));
}

// Paused GPU work must resume to acknowledge cancellation and close its decoder.
class CooperativeStop : public Isolated, public ::testing::WithParamInterface<ChildGpu> {};

TEST_P(CooperativeStop, LetsTheChildCloseItsWork) {
    set_child_end_waits({.end = 30s});
    const test::Folder folder;
    const auto closed = folder / "closed.txt";
    CancelToken cancel;
    const auto stop = [&](const auto&) {
        if (GetParam() == ChildGpu::pass) cancel.pause();
        cancel.cancel();
    };
    EXPECT_THROW(run_isolated("test-stop-when-asked", "the test", {{"closed", platform::path_text(closed)}},
                              stop, cancel, {}, GetParam()), Cancelled);
    EXPECT_TRUE(std::filesystem::exists(closed));
    EXPECT_EQ(asked_children_ending(), 0);
}
INSTANTIATE_TEST_SUITE_P(Gpu, CooperativeStop, ::testing::Values(ChildGpu::decoder, ChildGpu::pass));

// A child asked to stop that has not answered within the grace is ended: one stuck in its GPU's driver must not run on.
// Counted as still ending until then (the app's end waits for it), and as ended GPU work until it is gone.
TEST_F(Isolated, AChildAskedToStopIsEndedWhenItDoesNotWithinTheGrace) {
    set_child_end_waits({.end = 0ms, .grace = 0ms});
    int id = 0;
    CancelToken cancel;
    EXPECT_THROW(run_isolated(
                     "test-hung", "the test", nlohmann::json::object(),
                     [&](const nlohmann::json& message) {
                         id = message.at("pid").get<int>();
                         EXPECT_TRUE(platform::process_running(id));
                         cancel.cancel();
                     },
                     cancel, {}, ChildGpu::pass),
                 Cancelled);
    const auto guard = 30s;  // a failure's bound only
    EXPECT_TRUE(wait_for_asked_children(std::chrono::steady_clock::now() + guard));
    EXPECT_TRUE(wait_for_ended_gpu_work(CancelToken(), guard));
    ASSERT_NE(id, 0);
    EXPECT_FALSE(platform::process_running(id));
}

// Each GPU check runs under the token it is given (inside a run, the run's):
// cancelled, it throws Cancelled and keeps no answer, so a later caller asks
// again.
TEST_F(Isolated, AGpuCheckUnderACancelledTokenThrowsAndKeepsNoAnswer) {
    set_isolation_program(std::filesystem::path(VML_CLI));
    CancelToken run;
    run.cancel();
    EXPECT_THROW(gpu_vmaf_backend(run), Cancelled);
    EXPECT_FALSE(gpu_vmaf_probe_ready());
    EXPECT_THROW(detect_vship_device(VshipBuild::fast, run), Cancelled);
    EXPECT_FALSE(vship_probe_ready(VshipBuild::fast));
    EXPECT_FALSE(known_vship_device(VshipBuild::fast).has_value());
    EXPECT_THROW(v1_available(run), Cancelled);
    EXPECT_FALSE(v1_probe_ready());
}

// A real crash of the child: the app's log says where it happened, from the child's own report.
TEST_F(Isolated, ACrashIsReportedInTheLogWithWhereItHappened) {
    const test::Folder folder;
    const std::filesystem::path logs = folder / "logs";
    ASSERT_TRUE(app_log::start_logging(logs).has_value());
    EXPECT_THROW(run_isolated("test-fault", "the test", nlohmann::json::object(), {}, CancelToken()),
                 IsolatedCrashError);
    app_log::stop_logging();
    const std::string log = platform::read_file(logs / "VideoMetricsLab.log").value_or("");
    EXPECT_NE(log.find("the test crashed"), std::string::npos) << log;
    EXPECT_NE(log.find("; its stack at the crash:"), std::string::npos) << log;
#ifdef _WIN32
    EXPECT_NE(log.find("the test crashed (exit code 0xC0000005); its stack at the crash:"), std::string::npos) << log;
    const std::string program = platform::path_text(platform::executable_path().filename());
    EXPECT_NE(log.find("Fatal exception 0xC0000005 at " + program + "+0x"), std::string::npos) << log;
#else
    EXPECT_NE(log.find("Aborted\nStack:\n"), std::string::npos) << log;
#endif
}

TEST(ChildErrors, DescribesPlatformExitCodes) {
    EXPECT_EQ(describe_exit_code(0), "exit code 0");
    EXPECT_EQ(describe_exit_code(65535), "exit code 65535");
#ifdef _WIN32
    EXPECT_EQ(describe_exit_code(static_cast<int>(0xC0000005u)), "exit code 0xC0000005");
    EXPECT_EQ(describe_exit_code(-1), "exit code 0xFFFFFFFF");
#else
    EXPECT_EQ(describe_exit_code(-11), "signal 11");  // as ChildProcess::wait says a killed process
#endif
}

}  // namespace
}  // namespace vml
