// Work run in a process of its own (isolated.h): the tests' own tasks (below) in this program, the app's (the
// probes) in vml-cli.
#include "vml/isolated.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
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
#include "vml/perceptual.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/run_errors.h"
#include "vml/size_changes.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vship.h"

namespace vml {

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
         return request;
     }},
    // A VideoSizeChanged with the video and the size in the request, which come back with it.
    {"test-size-changed",
     [](const nlohmann::json& request, const std::filesystem::path&) -> nlohmann::json {
         throw VideoSizeChanged("its size changed", platform::path_from_text(request.at("video").get<std::string>()),
                                request.at("size").get<std::pair<int, int>>());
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
         const std::filesystem::path hold_request = folder / "hold.json";
         std::ofstream(hold_request, std::ios::binary)
             << nlohmann::json{{"file", platform::path_text(folder / "held.txt")}}.dump();
         platform::ChildProcess holder = platform::ChildProcess::start(
             {platform::path_text(platform::executable_path()), std::string(isolated_argument), "test-hold-file",
              platform::path_text(hold_request)});
         holder.read_line();  // the file is open
         send_isolated_message({{"waiting", true}, {"folder", platform::path_text(folder)}});
         std::this_thread::sleep_for(std::chrono::minutes(1));
         return nullptr;
     }},
    // Answers with its process's id, then goes on for a minute, as a process that held a GPU can take seconds to end.
    {"test-answer-then-stay",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         send_isolated_message({{"result", platform::process_id()}});
         std::this_thread::sleep_for(std::chrono::minutes(1));
         return nullptr;
     }},
    // Waits to be asked to stop (isolated_stop_token), then closes its work, as a GPU pass closes its decoders and
    // engine: the request's file written only then, then Cancelled, as a pass throws it.
    {"test-stop-when-asked",
     [](const nlohmann::json& request, const std::filesystem::path&) -> nlohmann::json {
         send_isolated_message({{"waiting", true}});
         for (int waited = 0; !isolated_stop_token().cancelled() && waited < 60000; ++waited) {
             std::this_thread::sleep_for(std::chrono::milliseconds(1));
         }
         std::ofstream(platform::path_from_text(request.at("closed").get<std::string>()), std::ios::binary) << "closed";
         throw Cancelled();
     }},
    // Says its process's id, then goes on for a minute whatever it is asked: a GPU process stuck in its driver.
    {"test-ignore-ask",
     [](const nlohmann::json&, const std::filesystem::path&) -> nlohmann::json {
         send_isolated_message({{"pid", platform::process_id()}});
         std::this_thread::sleep_for(std::chrono::minutes(1));
         return nullptr;
     }},
    // Holds the request's file open.
    {"test-hold-file",
     [](const nlohmann::json& request, const std::filesystem::path&) -> nlohmann::json {
         const std::ofstream held(platform::path_from_text(request.at("file").get<std::string>()), std::ios::binary);
         send_isolated_message({{"holding", true}});
         std::this_thread::sleep_for(std::chrono::minutes(1));
         return nullptr;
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

// vml-cli's Vship probe on a stand-in for Vship's library with the GPUs given, as "<name>|<integrated>;...".
// No Vulkan driver: the probe lists the GPUs Vulkan sees as it ends, which would load this PC's.
class IsolatedVshipProbe {
public:
    explicit IsolatedVshipProbe(const std::string& gpus)
        : resources_("VML_RESOURCES", platform::path_text(folder_ / "resources")),
          gpus_("VML_FAKE_VSHIP_GPUS", gpus),
          no_vulkan_("VK_DRIVER_FILES", platform::path_text(folder_ / "none.json")) {
        const std::filesystem::path hip = folder_ / "resources" / "tools" / "vship" / "hip";
        std::filesystem::create_directories(hip);
        const std::filesystem::path fake(VML_FAKE_VSHIP);
        std::filesystem::copy_file(fake, hip / fake.filename());
        set_isolation_program(std::filesystem::path(VML_CLI));
    }

    // The GPU the probe takes; those it checked, in turn, in `checked`.
    std::optional<VshipDevice> run(const nlohmann::json& request) {
        const nlohmann::json result = run_isolated(
            "vship-probe", "the test", request,
            [this](const nlohmann::json& message) { checked.push_back(message.at("checking").at(0).get<int>()); },
            CancelToken());
        return vship_device_from(result.at("device"));
    }

    std::vector<int> checked;

private:
    const test::Folder folder_;
    const test::ScopedVariable resources_, gpus_, no_vulkan_;
};

// Vship's GPU probe, in its own process, on a stand-in for Vship's library:
// the GPUs are checked one at a time, a discrete one first, and the first that
// passes is used, so a GPU after it is never touched; a GPU the probe is told
// to skip (one whose check crashed an earlier probe) is not checked, and a
// GPU whose check fails gives way to the next.
TEST_F(Isolated, VshipsProbeChecksTheGpusInTurnSkippingOneThatCrashed) {
#ifndef _WIN32
    GTEST_SKIP() << "the stand-in is laid out as Windows' HIP build";
#endif
    const test::ScopedVariable fails("VML_FAKE_VSHIP_FAILS", "2");
    IsolatedVshipProbe probe("Integrated|1;Crashed|0;Discrete|0;Spare|1");
    const std::optional<VshipDevice> device = probe.run(
        {{"vship_build", "vship-hip"}, {"skip", nlohmann::json::array({{1, "HIP GPU 1 (Crashed): its check crashed"}})}});
    EXPECT_EQ(probe.checked, (std::vector<int>{2, 0}));  // the discrete one, which fails, then the first integrated one
    ASSERT_TRUE(device.has_value());
    EXPECT_EQ(device->gpu_id, 0);
    EXPECT_EQ(device->name, "Integrated");
}

// With a GPU chosen (gpu_choice.h), Vship's probe checks that one alone, here
// an integrated one where a discrete one would come first: a GPU it cannot use
// leaves the build no GPU rather than taking another.
TEST_F(Isolated, VshipsProbeChecksOnlyTheGpuChosen) {
#ifndef _WIN32
    GTEST_SKIP() << "the stand-in is laid out as Windows' HIP build";
#endif
    const test::ScopedVariable chosen("VML_GPU", "spare");
    IsolatedVshipProbe probe("Integrated|1;Discrete|0;Spare|1");
    const std::optional<VshipDevice> device = probe.run({{"vship_build", "vship-hip"}});
    EXPECT_EQ(probe.checked, std::vector<int>{2});
    ASSERT_TRUE(device.has_value());
    EXPECT_EQ(device->name, "Spare");
}

// What a child's `error` is in its parent: its message's JSON thrown again.
std::exception_ptr across(const std::exception& error) {
    try {
        isolated_parts::throw_child_error(isolated_parts::child_error_json(error));
    } catch (...) {
        return std::current_exception();
    }
}

// `error`, thrown again, as an `Error`; a test failure where it is another type (one derived from it too).
template <class Error>
Error exactly(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const Error& found) {
        EXPECT_EQ(typeid(found), typeid(Error));
        return found;
    }
}

// The errors a parent's run answers by their type keep it, with what they say beside their text.
TEST_F(Isolated, AnErrorTheRunAnswersByItsTypeKeepsIt) {
    for (const bool decode_failed : {true, false}) {  // the app's decoder began and failed, or declined the video
        const auto refusal = exactly<FilmGrainRefusal>(across(FilmGrainRefusal("refused", decode_failed)));
        EXPECT_STREQ(refusal.what(), "refused");
        EXPECT_EQ(refusal.decode_failed(), decode_failed);
    }
    for (const bool gpu : {true, false}) {  // false must come back as such, not as no MemoryShort
        EXPECT_EQ(exactly<MemoryShort>(across(MemoryShort({gpu, "memory is short"}))).gpu(), gpu);
    }
    const auto failed = exactly<PerceptualRunError>(across(PerceptualRunError("FFmpeg failed", "its last lines")));
    EXPECT_STREQ(failed.what(), "FFmpeg failed");
    EXPECT_EQ(failed.stderr_tail(), "its last lines");
    EXPECT_STREQ(exactly<GpuMetricsFailed>(across(GpuMetricsFailed("CAMBI on the GPU failed"))).what(),
                 "CAMBI on the GPU failed");
    const auto wrong = exactly<GpuDecodingWrong>(across(GpuDecodingWrong("the GPU's decoder failed")));
    EXPECT_STREQ(wrong.what(), "the GPU's decoder failed");
    EXPECT_TRUE(ends_the_run(wrong));
    // Not as its base, which the run would answer by another route
    EXPECT_STREQ(exactly<ComparisonCutShortError>(across(ComparisonCutShortError("it ends early"))).what(),
                 "it ends early");
    // Vship's as its base: run_vship_pass makes it Vship's again
    EXPECT_STREQ(exactly<PerceptualRunError>(across(VshipUnavailableError("no GPU"))).what(), "no GPU");
    EXPECT_STREQ(exactly<std::runtime_error>(across(std::logic_error("another"))).what(), "another");
}

// A video's size changing in the child is one here, with the video and the new size, which the run answers by
// making the run again.
TEST_F(Isolated, AVideoSizeChangeComesBackWithTheVideoAndTheSize) {
    try {
        run_isolated("test-size-changed", "the test", nlohmann::json{{"video", "test.mkv"}, {"size", {1280, 536}}}, {},
                     CancelToken());
        ADD_FAILURE() << "no size change";
    } catch (const VideoSizeChanged& changed) {
        EXPECT_STREQ(changed.what(), "its size changed");
        EXPECT_EQ(changed.video(), std::optional(std::filesystem::path("test.mkv")));
        EXPECT_EQ(changed.new_size(), std::optional(std::pair(1280, 536)));
    }
}

// The child's messages come back in order, then its result and the file it
// left; an error the child reports is thrown here as that error, not as a
// crash.
TEST_F(Isolated, RunsWorkInAProcessOfItsOwn) {
    std::vector<nlohmann::json> messages;
    std::string echoed;
    std::string working_folder;
    const nlohmann::json request{{"file", "written"}, {"n", 1.25}};
    const nlohmann::json result = run_isolated(
        "test-echo", "the test", request, [&](const nlohmann::json& message) { messages.push_back(message); },
        CancelToken(), [&](const nlohmann::json&, const std::filesystem::path& folder) {
            std::ifstream file(folder / "echo.txt");
            std::getline(file, echoed);
            std::getline(file, working_folder);
        });
    EXPECT_EQ(result, request);
    ASSERT_EQ(messages.size(), 2u);
    EXPECT_EQ(messages[0], (nlohmann::json{{"progress", {1, 2, 3.5}}}));
    EXPECT_EQ(messages[1], (nlohmann::json{{"status", "on its way"}}));
    EXPECT_EQ(echoed, "written");
    // This process's working folder, where a relative path names a video.
    EXPECT_EQ(working_folder, platform::path_text(std::filesystem::current_path()));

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
    set_child_end_waits({.end = std::chrono::seconds(30)});  // its end waited for here: its folder goes after it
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

// A child that has answered is not waited for to end (nor one ended by a Cancel, the same wait): a process that held
// a GPU can take seconds to go, which a run does not wait for. Its answer comes back while it still runs; it is left
// to end on its own (ended once `answered` has passed, or with this program).
TEST_F(Isolated, AChildIsNotWaitedForToEndOnceItAnswered) {
    set_child_end_waits({.end = std::chrono::milliseconds(0), .answered = std::chrono::minutes(10)});
    const nlohmann::json result =
        run_isolated("test-answer-then-stay", "the test", nlohmann::json::object(), {}, CancelToken());
    ASSERT_TRUE(result.is_number_integer());
    EXPECT_TRUE(platform::process_running(result.get<int>()));
}

// A Cancel asks a child holding GPU state to stop rather than ending it: it closes its work (an NVIDIA GPU logs an
// error for a process ended mid-work) and ends on its own. One that ends within the run's wait for it is not counted
// as still ending: nothing then waits for it.
TEST_F(Isolated, ACancelAsksAChildHoldingAGpuToStopAndItClosesItsWork) {
    set_child_end_waits({.end = std::chrono::seconds(30)});  // its end waited for here, whenever it comes
    const test::Folder folder;
    const std::filesystem::path closed = folder / "closed.txt";
    CancelToken cancel;
    EXPECT_THROW(run_isolated(
                     "test-stop-when-asked", "the test", {{"closed", platform::path_text(closed)}},
                     [&](const nlohmann::json&) { cancel.cancel(); }, cancel, {}, ChildGpu::decoder),
                 Cancelled);
    EXPECT_TRUE(std::filesystem::exists(closed));  // it closed its work: it was not ended
    EXPECT_EQ(asked_children_ending(), 0);
}

// A Cancel of a paused run lets the child it asks to stop run again: held, it could not stop on its own.
TEST_F(Isolated, ACancelWhilePausedLetsTheChildAskedRunToStop) {
    set_child_end_waits({.end = std::chrono::seconds(30)});
    const test::Folder folder;
    const std::filesystem::path closed = folder / "closed.txt";
    CancelToken cancel;
    EXPECT_THROW(run_isolated(
                     "test-stop-when-asked", "the test", {{"closed", platform::path_text(closed)}},
                     [&](const nlohmann::json&) {
                         cancel.pause();
                         cancel.cancel();
                     },
                     cancel, {}, ChildGpu::pass),
                 Cancelled);
    cancel.resume();
    EXPECT_TRUE(std::filesystem::exists(closed));
}

// A child asked to stop that has not answered within the grace is ended: one stuck in its GPU's driver must not run on.
// Counted as still ending until then (the app's end waits for it), and as ended GPU work until it is gone.
TEST_F(Isolated, AChildAskedToStopIsEndedWhenItDoesNotWithinTheGrace) {
    set_child_end_waits({.end = std::chrono::milliseconds(0), .grace = std::chrono::milliseconds(0)});
    int id = 0;
    CancelToken cancel;
    EXPECT_THROW(run_isolated(
                     "test-ignore-ask", "the test", nlohmann::json::object(),
                     [&](const nlohmann::json& message) {
                         id = message.at("pid").get<int>();
                         cancel.cancel();
                     },
                     cancel, {}, ChildGpu::pass),
                 Cancelled);
    const auto guard = std::chrono::seconds(30);  // a failure's bound only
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

TEST_F(Isolated, DescribesExitCodesAsThePythonAppDoes) {
    EXPECT_EQ(describe_exit_code(0), "exit code 0");
    EXPECT_EQ(describe_exit_code(3), "exit code 3");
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
