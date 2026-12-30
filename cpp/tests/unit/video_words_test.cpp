// A running video's words (video_words.h), made from its state (video_view.h): every moment of a run as it is shown, held
// to reference/video_words.txt, which a person reads, and to the rules of video_word_rules.h.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "state_writer.h"
#include "video_word_rules.h"
#include "vml/metrics.h"
#include "vml/python_text.h"
#include "vml/video_state.h"
#include "vml/video_view.h"
#include "vml/video_words.h"

namespace vml {
namespace {

using Keys = std::vector<std::string>;

constexpr std::array restarts{Restart::other_decoder, Restart::decoding, Restart::read_problem, Restart::low_memory,
                              Restart::gpu_error,     Restart::no_gpu,   Restart::error};

PassState pass_of(int id, Device place, const Keys& keys, PassPhase phase) {
    PassState pass;
    pass.id = id;
    pass.queue = place;
    pass.phase = phase;
    const MetricPhase made = phase == PassPhase::queued  ? MetricPhase::to_do
                             : phase == PassPhase::ended ? MetricPhase::done
                                                         : MetricPhase::running;
    for (const std::string& key : keys) {
        pass.metrics.push_back({.key = key, .place = place, .phase = made});
    }
    return pass;
}

PassState queued(int id, Device place, const Keys& keys, std::vector<int> after, bool others = false) {
    PassState pass = pass_of(id, place, keys, PassPhase::queued);
    pass.after = after;
    pass.wait = PassWait{std::move(after), others};
    return pass;
}

PassState playing(PassState pass, long long frames, double fps) {
    pass.phase = PassPhase::playing;
    pass.frames = frames;
    pass.length = 1000;
    pass.fps = fps;
    pass.decoding = HardwareDecoding{"cuda", std::nullopt};
    return pass;
}

PassState starting_over(PassState pass, Restart why, const Keys& about, const Keys& to_cpu = {}) {
    pass.phase = PassPhase::starting;
    pass.restart = why;
    pass.restarting = about;
    pass.to_cpu = to_cpu;
    return pass;
}

PassState checking(PassState pass, std::optional<StepProgress> check) {
    pass.phase = PassPhase::black_bars;
    pass.check = check;
    return pass;
}

PassState failed(PassState pass) {
    pass.phase = PassPhase::ended;
    for (MetricState& metric : pass.metrics) {
        metric.phase = MetricPhase::failed;
    }
    return pass;
}

struct Moment {
    std::string title;
    std::vector<PassState> passes;
    std::optional<double> percent{};
    std::optional<double> left{};
    Hold hold = Hold::none;
    double since = 0.0;
    VideoStep step = VideoStep::none;

    VideoProgressText words() const {
        VideoState state;
        state.passes = passes;
        for (const PassState& pass : state.passes) {
            for (const MetricState& metric : pass.metrics) {
                state.asked.push_back(metric.key);
            }
        }
        state.percent = percent;
        state.seconds_left = left;
        state.step = step;
        return format_video_progress(view_of(state, hold, since));
    }
};

// A run of seven metrics in three passes on the GPU and one on the CPU.
const PassState cpu = pass_of(1, Device::cpu, {"psnr", "ssim", "xpsnr"}, PassPhase::starting);
const PassState vmaf = pass_of(2, Device::gpu, {"vmaf_neg", "vmaf_v1"}, PassPhase::starting);
const PassState later = queued(3, Device::gpu, {"ssimulacra2"}, {2});
const PassState last = queued(4, Device::gpu, {"cvvdp"}, {3});
const PassState alone = [] {
    PassState pass = last;
    pass.phase = PassPhase::starting;
    pass.wait.reset();
    pass.after = {2};
    pass.metrics[0].phase = MetricPhase::running;
    return pass;
}();
const PassState cpu_done = pass_of(1, Device::cpu, {"psnr", "ssim", "xpsnr"}, PassPhase::ended);
const PassState vmaf_done = pass_of(2, Device::gpu, {"vmaf_neg", "vmaf_v1"}, PassPhase::ended);

PassState past_its_length(PassState pass) {
    pass.frames = 1010;
    pass.past_length = true;
    return pass;
}

PassState of_no_length(PassState pass) {
    pass.length.reset();
    pass.frames = 1200;
    return pass;
}

std::vector<Moment> moments() {
    const PassState cpu_plays = playing(cpu, 250, 42.0);
    const PassState vmaf_plays = playing(vmaf, 500, 80.0);
    const PassState alone_plays = playing(alone, 500, 47.3);
    PassState waits = vmaf;
    waits.phase = PassPhase::queued;
    PassState finishing = playing(alone, 1000, 47.3);
    finishing.phase = PassPhase::finishing;
    const StepProgress check{4, 10, 4.2};
    std::vector<Moment> all{
        {"It waits for other videos", {queued(1, Device::cpu, {"psnr"}, {}, true), queued(2, Device::gpu, {"vmaf_neg"}, {}, true)}},
        {"It starts", {cpu, vmaf, later, last}},
        {"Black bars are looked for", {checking(cpu, check), checking(vmaf, std::nullopt), later, last}},
        {"The same, nothing known of how far", {checking(cpu, std::nullopt), checking(vmaf, std::nullopt)}},
        {"It runs, two passes at once", {cpu_plays, vmaf_plays, later, last}, 38.24, 130.4},
        {"The same, a second later", {cpu_plays, vmaf_plays, later, last}, 38.24, 130.4, Hold::none, 1.0},
        {"It runs, and some of the rest was never timed here", {cpu_plays, vmaf_plays, later, last}, 38.24},
        {"Between two passes", {cpu_done, vmaf_done, pass_of(3, Device::gpu, {"ssimulacra2"}, PassPhase::starting), last}, 60.0, 70.0},
        {"One metric is left", {cpu_done, vmaf_done, alone_plays}, 87.4, 31.0},
        {"One slow metric is left", {cpu_done, playing(alone, 10, 0.034)}, 2.0, 28466.0},
        {"The number of frames is not known", {of_no_length(cpu_plays), of_no_length(vmaf_plays)}},
        {"The video goes on past its length", {past_its_length(cpu_plays)}, 99.9},
        {"It waits in the middle, for the GPU", {cpu_done, queued(2, Device::gpu, {"vmaf_neg"}, {}, true)}, 15.0},
        {"It waits in the middle, for the CPU", {vmaf_done, queued(1, Device::cpu, {"psnr"}, {}, true)}, 15.0},
        {"One metric starts over beside the others", {cpu_plays, starting_over(pass_of(5, Device::gpu, {"vmaf_neg"}, PassPhase::starting), Restart::gpu_error, {"vmaf_neg"}), last}, 38.24, 130.0},
        {"One goes on on the CPU", {cpu_plays, starting_over(pass_of(5, Device::cpu, {"vmaf_neg"}, PassPhase::starting), Restart::gpu_error, {"vmaf_neg"}, {"vmaf_neg"})}, 38.24, 130.0},
        {"A metric has failed, the others go on", {failed(pass_of(5, Device::gpu, {"butteraugli"}, PassPhase::ended)), cpu_plays, alone_plays}, 38.24, 130.0},
        {"The last metric's last frames are in", {cpu_done, vmaf_done, finishing}, 99.9},
        {"Its scores are put together", {cpu_done, vmaf_done}, 99.9, std::nullopt, Hold::none, 0.0, VideoStep::putting_scores_together},
        {"Its frames are counted", {cpu_done, vmaf_done}, 99.9, std::nullopt, Hold::none, 12.3, VideoStep::counting_frames},
        {"Paused", {cpu_plays, vmaf_plays, later, last}, 38.24, 130.4, Hold::paused},
        {"Paused, one metric left", {cpu_done, vmaf_done, alone_plays}, 87.4, 31.0, Hold::paused},
        {"Canceled", {cpu_done, vmaf_plays, last}, 38.24, 130.4, Hold::canceling},
        {"VMAF YUV and the colour difference, by their short names", {playing(pass_of(1, Device::cpu, {"ciede2000"}, PassPhase::starting), 250, 42.0), playing(pass_of(2, Device::gpu, {"vmaf_yuv"}, PassPhase::starting), 500, 80.0)}, 25.0, 17.0},
    };
    for (const Restart why : restarts) {
        all.push_back({"All of it starts over", {starting_over(pass_of(1, Device::gpu, {"vmaf_neg", "psnr"}, PassPhase::starting), why, {"vmaf_neg", "psnr"})}, 38.24, 130.0});
    }
    all.push_back({"All of it starts over on the CPU", {starting_over(pass_of(1, Device::cpu, {"vmaf_neg", "psnr"}, PassPhase::starting), Restart::gpu_error, {"vmaf_neg", "psnr"}, {"vmaf_neg", "psnr"})}, 38.24, 130.0});
    return all;
}

std::string catalog() {
    std::string text =
        "What is said of a running video, moment by moment (video_words_test.cpp makes this file; after a change of the\n"
        "words, the failing test prints it whole): what stands after its name and bar, then the lines below. The last\n"
        "ones are the command line's. The end of a run and the progress button are said elsewhere.\n";
    for (const Moment& moment : moments()) {
        const VideoProgressText words = moment.words();
        text += "\n" + moment.title + "\n    " + words.percent +
                (words.percent.empty() || words.beside.empty() ? "" : "   ") + words.beside + "\n";
        for (const std::string& line : words.places) {
            text += "    " + line + "\n";
        }
        text += words.decoder.empty() ? "" : "    " + words.decoder + "\n";
    }
    const Moment runs = moments()[4];
    VideoState state;
    state.passes = runs.passes;
    state.percent = runs.percent;
    state.seconds_left = runs.left;
    text += "\nThe command line, wide and ever narrower\n";
    for (const std::size_t width : {400, 118, 80, 50}) {
        const std::string line = video_line("a film with a long name.mkv", view_of(state), width);
        EXPECT_LE(python_length(line), width);
        text += "    " + line + "\n";
    }
    return text;
}

TEST(VideoProgressText, GroupsEachVideosDecodersIndependently) {
    VideoView view;
    view.decoding = {{{"A"}, false, false}, {{"B"}, false, true}, {{"C"}, true, true}};
    EXPECT_EQ(format_video_progress(view).decoder, "Decoder: Source: CPU (A, B) / GPU (C), test video: CPU (A) / GPU (B, C)");
    view.decoding.pop_back();
    EXPECT_EQ(format_video_progress(view).decoder, "Decoder: Source: CPU, test video: CPU (A) / GPU (B)");
}

// A resolution test scales the reference itself: no test video is decoded.
TEST(VideoProgressText, AResolutionTestNamesOneDecoder) {
    VideoState state;
    state.passes = {playing(cpu, 250, 42.0)};
    EXPECT_TRUE(video_line("640x360", view_of(state), 400, true).ends_with("  Decoder: Source: GPU"));
}

// The plan may have a metric before one that runs first: they are numbered as they run.
TEST(VideoProgressText, MetricsAreNumberedInTheOrderTheyRun) {
    using job_parts::TaskWait;
    const auto task = [](const char* key) {
        return std::vector<job_parts::PlannedPass>{{Device::gpu, {{key, Device::gpu}}}};
    };
    job_parts::StateWriter writer({task("ssimulacra2"), task("cvvdp"), task("ms_ssim")});
    const auto line = [&writer] { return format_video_progress(view_of(writer.state())).places.front(); };
    writer.waits({std::nullopt, TaskWait{{0, 2}}, std::nullopt});
    writer.takes(0);
    writer.takes(2);
    EXPECT_EQ(line(), "GPU metrics 1–2 of 3: SSIMULACRA2, MS-SSIM");
    for (const std::size_t ended : {0, 2}) {
        writer.ends(ended, [](const std::string&) { return job_parts::MetricEnd{}; });
    }
    writer.waits({std::nullopt, std::nullopt, std::nullopt});
    writer.takes(1);
    EXPECT_EQ(line(), "GPU metrics 3 of 3: CVVDP");
}

// Read every line of a change of the file as a user would: is it true, and clear without knowing the app?
TEST(VideoProgressText, EveryMomentSaysWhatTheCatalogHas) {
    std::ifstream file(std::string(VML_REFERENCE_DIR) + "/video_words.txt", std::ios::binary);
    std::string written((std::istreambuf_iterator<char>(file)), {});
    std::erase(written, '\r');
    const std::string now = catalog();
    EXPECT_TRUE(written == now) << "the words changed; the catalog now:\n" << now;
}

TEST(VideoProgressText, EveryMomentHoldsToTheRules) {
    for (const Moment& moment : moments()) {
        for (const Hold hold : {Hold::none, Hold::paused, Hold::canceling}) {
            Moment held = moment;
            held.hold = hold;
            const VideoProgressText words = held.words();
            EXPECT_EQ(broken_rule_of(words), "") << moment.title << "\n" << testing::PrintToString(words.places);
        }
    }
}

// New figures wait for the next second; other words are drawn at once.
TEST(VideoProgressText, OnlyFiguresChangeBetweenTwoCounts) {
    const auto view = [](const PassState& pass, double percent) {
        VideoState state;
        state.passes = {pass};
        state.percent = percent;
        state.seconds_left = 100.0 - percent;
        return view_of(state);
    };
    EXPECT_TRUE(same_but_figures(view(playing(cpu, 250, 42.0), 25.0), view(playing(cpu, 300, 41.0), 30.0)));
    EXPECT_FALSE(same_but_figures(view(playing(cpu, 250, 42.0), 25.0),
                                  view(starting_over(cpu, Restart::error, {"psnr"}), 25.0)));
}

}  // namespace
}  // namespace vml
