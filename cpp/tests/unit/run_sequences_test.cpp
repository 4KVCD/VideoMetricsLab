// Replay historical scheduler failures using seeded fake scorers. Check each live state against
// the scorer's own actions, then reconcile all passes and retained scores after the lanes join.

#include <gtest/gtest.h>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "run_fixtures.h"
#include "slower_progress.h"
#include "test_scopes.h"
#include "vml/decoding_trust.h"
#include "vml/gpu_share.h"
#include "vml/job_runner.h"
#include "vml/platform/this_process.h"
#include "vml/run_errors.h"
#include "vml/run_status.h"
#include "vml/size_changes.h"
#include "vml/video_state.h"
#include "vml/vship.h"
#include "vml/vship_run.h"
#include "vship_run_parts.h"

namespace vml {

using run_parts::SlowerProgress;
using test::job_of;
using test::pass_of;

namespace {

using Keys = std::vector<std::string>;

constexpr long long video_frames = 100;

bool has(const Keys& keys, const std::string& key) { return std::ranges::find(keys, key) != keys.end(); }
Keys without(Keys keys, const Keys& others) {
    std::erase_if(keys, [&others](const auto& key) { return has(others, key); });
    return keys;
}

// This spelling also seeds each task. Keep it stable across platforms.
std::string listed(const Keys& keys) {
    std::string text;
    for (const auto& key : keys) text += (text.empty() ? "" : "+") + key;
    return text;
}

// Tasks may finish in either order and retries can produce identical records. Before the first
// frame the scheduler may not know which device the scorer chose.
using Pass = std::tuple<Keys, long long, bool, std::optional<Device>>;
Pass pass_record(const Keys& keys, long long frames, bool done, Device device) {
    return {keys, frames, done, frames > 0 ? std::optional(device) : std::nullopt};
}

// The same throws for the same seed on every PC (the standard's distributions promise no such thing).
class Dice {
public:
    explicit Dice(std::uint64_t seed) : state_(seed) {}
    // 0 to `sides` - 1.
    int roll(int sides) {
        state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int>((state_ >> 33U) % static_cast<std::uint64_t>(sides));
    }
    bool chance(int percent) { return roll(100) < percent; }
    template <class T>
    const T& one_of(const std::vector<T>& things) {
        return things[static_cast<std::size_t>(roll(static_cast<int>(things.size())))];
    }

private:
    std::uint64_t state_;
};

// What a metric's scorer does with it now. Nothing: it is not at it, as between two passes, and nothing is checked.
enum class State { nothing, runs, waits };

// One run of one to three videos, all its dice thrown from `seed`.
class DicedRun {
public:
    explicit DicedRun(unsigned seed) : seed_(seed), dice_(seed), undisturbed_(dice_.chance(50)) {
        reported_.problem = [this](std::size_t video, const std::string& error) { wrong(video, error); };
        reported_.events.scores_withdrawn = [this](std::size_t video, const MetricResultSet& scores) {
            const std::lock_guard lock(reported_.mutex);
            SCOPED_TRACE("withdrawal, seed " + std::to_string(seed_) + " video " + std::to_string(video));
            for (const auto& key : scores.keys()) {
                const auto removed = kept_[video].extract(key);
                ASSERT_FALSE(removed.empty()) << key;
                check_series(scores, key, removed.mapped().series);
            }
        };
    }

    void run() {
        const int count = 1 + dice_.roll(3);
        for (int i = 0; i < count; ++i) jobs_.push_back(some_video());
        const test::DecodingTrusted trusted;
        JobScheduler scheduler(
            jobs_, reported_.events,
            [this](const VmafJob& job, const VmafOptions& options, const ProgressCallback& progress,
                   const StatusCallback& status, const CancelToken& token) {
                return score_plainly(index_of(job), options.requested_metrics(), progress, status, token);
            },
            [this](const VmafJob& job, const Keys& keys, bool together, const DirectTaskHooks& hooks,
                   const CancelToken& token) { return score_by_vship(index_of(job), keys, together, hooks, token); },
            dice_.chance(50), gpu_pass_capacity, cancel_);
        scheduler_ = &scheduler;
        scheduler.run();
        SCOPED_TRACE("seed " + std::to_string(seed_) + log_);
        EXPECT_EQ(reported_.facts.size(), jobs_.size());
        EXPECT_EQ(reported_.states.size(), static_cast<std::size_t>(reported_.starts.load()));
        for (std::size_t video = 0; video < jobs_.size(); ++video) check_result(video);
        EXPECT_TRUE(fault_.empty()) << fault_;
    }

private:
    VmafJob some_video() {
        static const std::vector<MetricTask> plain{
            {.kind = TaskKind::gpu_vmaf,
             .metric_keys = {"vmaf", "vmaf_neg", "psnr", "ssim"},
             .beside_vmaf = {"psnr", "ssim"}},
            {.kind = TaskKind::gpu_vmaf, .metric_keys = {"vmaf", "vmaf_neg"}},
            {.kind = TaskKind::ffmpeg, .metric_keys = {"psnr", "ssim"}},
            {.kind = TaskKind::ffmpeg, .metric_keys = {"xpsnr"}},
            {.kind = TaskKind::ffmpeg,
             .metric_keys = {"cambi", "ciede2000"},
             .engine_lane = true,
             .gpu_planned = {"cambi", "ciede2000"}},
        };
        static const std::vector<Keys> vship{
            {"ssimulacra2", "butteraugli", "cvvdp"}, {"ssimulacra2", "butteraugli"}, {"butteraugli", "cvvdp"}, {"cvvdp"}};
        std::vector<MetricTask> tasks;
        if (dice_.chance(60)) tasks.push_back(dice_.one_of(plain));
        const bool with_vship = tasks.empty() || dice_.chance(60);
        VmafJob job = job_of(tasks, dice_.chance(30) ? 5 : 1);
        Keys keys = dice_.one_of(vship);
        if (with_vship && keys.size() > 1 && dice_.chance(25)) {  // set to run on the CPU, all but CVVDP
            const Keys on_cpu = without(keys, {"cvvdp"});
            test::add_direct(job, TaskKind::direct_builtin, on_cpu);
            job.tasks.back().heavy_cpu = true;
            for (const auto& key : on_cpu) job.metric_backends[key] = Device::cpu;
            keys = without(keys, on_cpu);
        }
        if (with_vship && !keys.empty()) test::add_direct(job, TaskKind::vship_gpu, keys);
        job.label = std::to_string(jobs_.size());
        return job;
    }
    static std::size_t index_of(const VmafJob& job) { return static_cast<std::size_t>(std::stoi(job.label)); }

    struct Made {
        Device place;
        MetricResult series;
    };

    static void check_series(const MetricResultSet& scores, const std::string& key, const MetricResult& expected) {
        SCOPED_TRACE(key);
        const auto check = [](const auto* actual, const auto& wanted) {
            ASSERT_NE(actual, nullptr);
            EXPECT_EQ(actual->key, wanted.key);
            EXPECT_EQ(actual->frame, wanted.frame);
            EXPECT_EQ(actual->time, wanted.time);
            EXPECT_EQ(actual->values, wanted.values);
            if constexpr (requires { wanted.score; }) {
                EXPECT_EQ(actual->score, wanted.score);
            }
        };
        if (const auto* sequence = std::get_if<SequenceMetricResult>(&expected)) {
            check(scores.sequence(key), *sequence);
        } else {
            check(scores.frame(key), std::get<FrameMetricResult>(expected));
        }
    }

    // Even jobs cancelled before admission receive facts. Only started jobs have live state.
    void check_result(std::size_t video) {
        SCOPED_TRACE(video);
        ASSERT_TRUE(reported_.facts.contains(video));
        const auto& facts = reported_.facts.at(video);
        auto& missing = passes_[video];
        for (const auto& pass : facts.passes) {
            const auto record = pass_record(pass.metric_keys, pass.frames, pass.end == "done", pass.on);
            // A task can stop before entering a scorer and leave an empty, abandoned pass.
            if (missing.extract(record).empty() && (pass.frames > 0 || pass.end == "done")) {
                ADD_FAILURE() << "No scorer made " << testing::PrintToString(record);
            }
        }
        EXPECT_TRUE(missing.empty()) << "Missing passes " << testing::PrintToString(missing);

        // Cancellation may leave no per-video outcome, or still deliver surviving scores.
        EXPECT_LE(reported_.finished.count(video) + reported_.partial.count(video) + reported_.failed.count(video), 1U);
        const ComparisonResult* result = nullptr;
        if (reported_.failed.contains(video)) check_message(reported_.failed.at(video));
        if (reported_.finished.contains(video)) result = &reported_.finished.at(video);
        if (reported_.partial.contains(video)) {
            const auto& partial = reported_.partial.at(video);
            check_message(partial.message);
            EXPECT_FALSE(partial.failures.empty());
            for (const auto& failure : partial.failures) EXPECT_FALSE(failure.first.empty());
            result = &partial.result;
        }
        const auto& kept = kept_[video];
        EXPECT_EQ(result ? result->metric_results.keys().size() : 0U, kept.size());
        if (!reported_.states.contains(video)) {
            EXPECT_TRUE(cancel_.cancelled());
            EXPECT_TRUE(kept.empty());
            return;
        }
        const auto& state = reported_.states.at(video);
        EXPECT_NE(state.end, VideoEnd::none);
        // A provisional update is not proof that the score survived in the final result.
        for (const auto& [key, made] : kept) {
            SCOPED_TRACE(key);
            check_made(state, key, made.place);
            ASSERT_NE(result, nullptr);
            check_series(result->metric_results, key, made.series);
            EXPECT_TRUE(std::ranges::any_of(facts.metrics, [&](const auto& outcome) {
                return outcome.first == key && outcome.second.status == metric_calculated;
            }));
        }
    }

    static void check_message(const std::string& message) {
        EXPECT_EQ(("\n" + message + "\n").find("\n\n"), std::string::npos) << message;
        EXPECT_EQ(("\n" + message).find("\n failed"), std::string::npos) << message;
        EXPECT_EQ(message.find("Canceled by user"), std::string::npos) << message;
    }

    void wrong(std::size_t video, const std::string& what) { wrong("video " + std::to_string(video) + ": " + what); }
    void wrong(const std::string& what) {
        if (fault_.empty()) fault_ = what + " at event " + std::to_string(events_);
    }

    struct Metric {
        State doing = State::nothing;
        Device place = Device::cpu;
    };

    // Each scorer owns its own random stream, independent of lane interleaving.
    struct Scorer {
        std::size_t video;
        Dice dice;
        const CancelToken& cancel;
        Keys keys;  // of its task
        std::map<std::string, Metric> metrics{};
        std::map<std::string, MetricResult> issued{};
        std::map<std::string, Device> made{};  // the metrics it has told the scores of, and where it made them
        // Its pass under way, and the frames the run was told of it
        Keys pass_keys{};
        Device device = Device::gpu;
        long long counted = 0;
        Keys gpu_fails{};  // the metrics that Vship never gives a score of; of the others it sometimes fails
    };

    Scorer scorer(std::size_t video, const Keys& keys, const CancelToken& cancel) {
        const std::lock_guard lock(reported_.mutex);
        std::uint64_t seed = seed_ * 1000003ULL + video * 1009ULL + static_cast<std::uint64_t>(begun_[{video, keys}]++);
        for (const char letter : listed(keys)) {
            seed = seed * 31ULL + static_cast<std::uint64_t>(letter);
        }
        Scorer scorer{.video = video, .dice = Dice(seed), .cancel = cancel, .keys = keys};
        for (const auto& key : keys) {
            if (scorer.dice.chance(40)) scorer.gpu_fails.push_back(key);
        }
        return scorer;
    }

    static ProgressCallback counting(Scorer& scorer, const ProgressCallback& progress) {
        return [&scorer, progress](long long done, long long total) {
            scorer.counted = done;
            progress(done, total);
        };
    }

    static void now(Scorer& scorer, const Keys& keys, State doing, Device place) {
        for (const auto& key : keys) scorer.metrics[key] = {doing, place};
    }

    static void begins_pass(Scorer& scorer, const Keys& keys, Device place) {
        scorer.pass_keys = keys;
        scorer.device = place;
        scorer.counted = 0;
    }

    void ends_pass(Scorer& scorer, bool done) {
        const std::lock_guard lock(reported_.mutex);
        passes_[scorer.video].insert(pass_record(scorer.pass_keys, scorer.counted, done, scorer.device));
    }

    // Give each emission its own values, even for the same metric on a retry. Capture them
    // before routing so a stale result cannot become its own expected answer.
    void emit_score(Scorer& scorer, const std::string& key, MetricResultSet& scores) {
        const std::lock_guard lock(reported_.mutex);
        const float value = static_cast<float>(++serial_) / 128;
        auto& issued = scorer.issued[key];
        if (key == "cvvdp") {
            issued = SequenceMetricResult{key, 8.0 + value, {}, {0, 24}, {0, 1}, {7 + value, 8.5F + value}};
        } else {
            issued = FrameMetricResult{key, {0, 1}, {0, 1 / 24.0}, {value, value + 0.5F}, {}};
        }
        scores.add(issued);
    }

    void has_made(Scorer& scorer, const Keys& keys, Device place) {
        const std::lock_guard lock(reported_.mutex);
        for (const std::string& key : keys) {
            scorer.made[key] = place;
            kept_[scorer.video].insert_or_assign(key, Made{place, scorer.issued.at(key)});
        }
    }

    // The scorer has reported `what`: its video's state has to say what it does. `frames`: how far the pass is whose
    // count it was.
    void told(const Scorer& scorer, const std::string& what, std::optional<long long> frames = std::nullopt) {
        const std::lock_guard lock(reported_.mutex);
        log_ += "\n  " + std::to_string(++events_) + " video " + std::to_string(scorer.video) + " " + listed(scorer.keys) + ": " + what;
        if (!reported_.states.contains(scorer.video)) return wrong(scorer.video, "missing initial state");
        const VideoState& state = reported_.states.at(scorer.video);
        bool counted = false;
        for (const auto& [key, metric] : scorer.metrics) {
            const PassState* const pass = pass_of(state, key);
            if (pass == nullptr) {
                wrong(key + " stands in no pass");
                return;
            }
            const auto& shown = *std::ranges::find(pass->metrics, key, &MetricState::key);
            if (metric.doing == State::runs &&
                (pass->phase == PassPhase::queued || shown.phase != MetricPhase::running)) {
                wrong(key + " runs, and is said to wait");
            }
            if (metric.doing == State::waits && pass->phase != PassPhase::queued) {
                wrong(key + " waits, and is said to run");
            }
            if (metric.doing != State::nothing && shown.place != metric.place) {
                wrong(key + " is said to be calculated on the wrong device");
            }
            counted = counted || (metric.doing == State::runs && frames && pass->frames == *frames);
        }
        for (const auto& [key, place] : scorer.made) {
            check_made(state, key, place);
        }
        if (frames && !counted) {
            wrong("no pass that runs has the " + std::to_string(*frames) + " frames counted");
        }
    }
    // What is made stays made, and where it was, whatever becomes of the others of its pass.
    void check_made(const VideoState& state, const std::string& key, Device place) {
        const PassState* const pass = pass_of(state, key);
        if (!pass || !std::ranges::any_of(pass->metrics, [&](const MetricState& one) {
                return one.key == key && one.phase == MetricPhase::done && one.place == place;
            })) {
            wrong(key + " is done, and the state does not say so, or not where");
        }
    }
    // Spare half the runs so they reach fallback paths after both GPU and CPU failures.
    void interrupt(Scorer& scorer) {
        if (undisturbed_) return;
        if (scorer.dice.chance(2)) cancel_.cancel();
        if (scorer.dice.chance(1)) scheduler_->cancel_job(scorer.video);
        if (scorer.dice.chance(2)) distrust_gpu_decoding("a wrong picture");
        if (scorer.dice.chance(3)) {
            cancel_.pause();
            cancel_.resume();
        }
        scorer.cancel.throw_if_cancelled();
    }

    // What a scorer makes side by side of one decode: its metrics, where, and how it reports.
    struct Part {
        Keys keys;
        Device place;
        ProgressCallback progress;
        StatusCallback status;
        long long length = video_frames;    // as many frames as it goes through
        long long promised = video_frames;  // as many as the files' lengths hold; 0: they do not say
        long long done = 0;
        bool waits = false;  // for the GPU's other passes to end
        bool alone = false;  // it has had its second try on the GPU
        bool ended = false;
        bool says_decoders = true;  // what it decodes with reaches the run
        bool in_engine = false;     // the Vulkan engine's lane, which says where its metrics are
        bool unplaced = false;      // it does not: they are on the CPU, which is known as they count
    };
    // What files may say of their length: nothing, too little, too much, or what is there.
    static long long some_promise(Dice& dice, long long length) {
        return dice.one_of(std::vector<long long>{length, length, length, 0, length * 4 / 5, length * 6 / 5});
    }

    // A part has begun again, or goes on elsewhere, as `status` says.
    void again(Scorer& scorer, Part& part, State doing, Device place, const RunStatus& status,
               const std::string& what) {
        part.done = 0;
        part.waits = doing == State::waits;
        part.place = place;
        now(scorer, part.keys, doing, place);
        part.status(status);
        told(scorer, listed(part.keys) + " " + what);
    }

    // Whether the part goes on: one on the GPU may have a second try alone, then the CPU; what fails on the CPU has
    // failed. Either is a pass of its own.
    bool survives(Scorer& scorer, Part& part) {
        if (part.place == Device::cpu || part.unplaced) {
            return false;
        }
        const bool retries = !part.alone && !part.in_engine && scorer.dice.chance(60);
        ends_pass(scorer, false);
        begins_pass(scorer, scorer.keys, retries ? Device::gpu : Device::cpu);
        if (retries) {
            part.alone = true;
            const bool waits = scorer.dice.chance(60);
            again(scorer, part, waits ? State::waits : State::runs, Device::gpu,
                  gpu_retry_alone_status(part.keys, waits), waits ? "waits to run alone" : "runs again alone");
            return true;
        }
        again(scorer, part, State::runs, Device::cpu,
              {.text = "TEXT",
               .kind = part.in_engine ? StatusKind::step : StatusKind::gpu_vmaf_failed,
               .restart = Restart::gpu_error,
               .to_cpu = part.keys},
              "goes to the CPU");
        return true;
    }

    // The engine's lane says where its metrics are. Through FFmpeg's filters it says nothing: they are on the CPU.
    void says_places(Scorer& scorer, Part& part) {
        part.in_engine = scorer.dice.chance(80);
        part.unplaced = !part.in_engine;
        if (part.in_engine) {
            part.status({.text = metrics_on_gpu_text(part.keys, part.keys), .kind = StatusKind::metrics_on_gpu});
            told(scorer, listed(part.keys) + " are on the GPU");
        }
    }

    // What the part's videos are decoded with.
    void says_decoding(Scorer& scorer, Part& part) {
        static const std::vector<std::optional<std::string>> decoders{std::nullopt, "cuda", "d3d11va"};
        const HardwareDecoding decoding{scorer.dice.one_of(decoders), std::nullopt};
        part.status({.text = "TEXT", .decoding = decoding});
        told(scorer, listed(part.keys) + " decodes: " + decoding.describe());
        const std::lock_guard lock(reported_.mutex);
        const PassState* const pass = pass_of(reported_.states[scorer.video], part.keys.front());
        if (part.says_decoders && (pass == nullptr || pass->decoding != decoding)) {
            wrong(scorer.video, "is said to decode another way");
        }
    }

    // One scheduler event for a VMAF or FFmpeg pass.
    void advance(Scorer& scorer, Part& part) {
        interrupt(scorer);
        if (std::exchange(part.waits, false)) {
            now(scorer, part.keys, State::runs, part.place);
            part.status({.text = "TEXT"});
            told(scorer, listed(part.keys) + " has the GPU");
            return;
        }
        const int roll = scorer.dice.roll(100);
        if (roll < 5) {
            if (!survives(scorer, part)) throw VmafRunError("the scorer failed");
        } else if (roll < 15) {
            static const std::vector restarts{Restart::other_decoder, Restart::decoding, Restart::read_problem};
            again(scorer, part, State::runs, part.place,
                  {.text = "TEXT", .restart = scorer.dice.one_of(restarts)}, "starts over");
        } else if (roll < 25) {
            part.status({.text = "TEXT", .activity = part.done == 0 ? Activity::black_bars : Activity::none});
            told(scorer, listed(part.keys) + " says what it does");
        } else if (roll < 30) {
            says_decoding(scorer, part);
        } else {
            counts(scorer, part);
        }
    }

    void counts(Scorer& scorer, Part& part) {
        part.done = std::min(part.length, part.done + 1 + scorer.dice.roll(50));
        part.ended = part.done == part.length;
        if (std::exchange(part.unplaced, false)) {
            part.place = scorer.device = Device::cpu;
            now(scorer, part.keys, State::runs, part.place);
        }
        const long long before = std::exchange(scorer.counted, -1);
        part.progress(part.done, part.ended ? part.done : whole_so_far(part.done, part.promised));
        const bool said = scorer.counted >= 0;  // else another part is behind, and starts over
        scorer.counted = said ? scorer.counted : before;
        told(scorer, listed(part.keys) + " has " + std::to_string(part.done) + " frames",
             said ? std::optional(scorer.counted) : std::nullopt);
        // Where the part is a pass by itself, that has its own count, whoever is behind
        const std::lock_guard lock(reported_.mutex);
        const PassState* const pass = pass_of(reported_.states[scorer.video], part.keys.front());
        if (pass != nullptr && pass->frames != part.done &&
            std::all_of(pass->metrics.begin(), pass->metrics.end(),
                        [&part](const MetricState& metric) { return has(part.keys, metric.key); })) {
            wrong(scorer.video, listed(part.keys) + " is said to have " + std::to_string(pass->frames) + " frames");
        }
    }

    // VMAF's family and the CPU's metrics, in one part, or the GPU's and the CPU's side by side.
    ComparisonResult score_plainly(std::size_t video, const Keys& asked, const ProgressCallback& progress,
                                   const StatusCallback& status, const CancelToken& cancel) {
        Scorer scorer = this->scorer(video, asked, cancel);
        try {
            play_plainly(scorer, counting(scorer, progress), status);
        } catch (...) {
            ends_pass(scorer, false);
            throw;
        }
        scorer.counted = video_frames;  // as its result says
        ends_pass(scorer, true);
        ComparisonResult result;
        for (const auto& key : asked) {
            emit_score(scorer, key, result.metric_results);
            // Only ordinary libvmaf metrics are sampled here. XPSNR keeps every frame.
            if (key != "xpsnr" && jobs_[video].options.n_subsample > 1) {
                auto& expected = std::get<FrameMetricResult>(scorer.issued.at(key));
                expected.frame.resize(1);
                expected.time.resize(1);
                expected.values.resize(1);
            }
            has_made(scorer, {key}, scorer.metrics.at(key).place);
        }
        result.compared_frame_count = video_frames;
        return result;
    }

    void play_plainly(Scorer& scorer, const ProgressCallback& progress, const StatusCallback& status) {
        const bool engines = has(scorer.keys, "cambi");
        const Keys on_gpu = engines ? scorer.keys : without(scorer.keys, {"psnr", "ssim", "xpsnr"});
        const Keys on_cpu = without(scorer.keys, on_gpu);
        const auto device = on_gpu.empty() ? Device::cpu : Device::gpu;
        begins_pass(scorer, scorer.keys, device);
        now(scorer, on_gpu, State::runs, Device::gpu);
        now(scorer, on_cpu, State::runs, Device::cpu);
        told(scorer, "begins");
        if (scorer.dice.chance(50)) note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, status);
        SlowerProgress slower(progress, 2);
        std::vector<Part> parts;
        if (on_gpu.empty() || on_cpu.empty()) {
            parts.push_back({scorer.keys, device, progress, status});
        } else {
            parts.push_back({on_gpu, Device::gpu, slower.part(0), slower.statuses(0, on_gpu, status)});
            parts.push_back({on_cpu, Device::cpu, slower.part(1), slower.restarts(1, on_cpu, status)});
            parts.back().says_decoders = false;
        }
        for (auto& part : parts) part.promised = some_promise(scorer.dice, video_frames);
        if (engines) says_places(scorer, parts.front());
        while (!std::ranges::all_of(parts, &Part::ended)) {
            auto& part = parts[static_cast<std::size_t>(scorer.dice.roll(static_cast<int>(parts.size())))];
            if (!part.ended) advance(scorer, part);
        }
    }

    DirectTaskOutput score_by_vship(std::size_t video, const Keys& keys, bool together,
                                        const DirectTaskHooks& hooks, const CancelToken& cancel) {
        Scorer scorer = this->scorer(video, keys, cancel);
        told(scorer, "begins");
        if (scorer.dice.chance(40)) gpu_note_beside_ended_work();  // Allow one more GPU attempt alone.
        DirectTaskHooks watched = hooks;
        watched.on_pass_done = [this, &scorer, &hooks](const DirectTaskOutput& output) {
            hooks.on_pass_done(output);
            has_made(scorer, output.metrics.keys(), scorer.device);
            told(scorer, "has the scores of " + listed(output.metrics.keys()));
        };
        watched.on_scores_dropped = [&scorer, &hooks] {
            scorer.made.clear();
            hooks.on_scores_dropped();
        };
        const DirectTaskOutput output = run_direct_metric_task(request_of(video, scorer.dice), keys, together, watched,
                                                                cancel, routes_for(scorer));
        for (const std::string& key : output.metrics.keys()) {
            if (!scorer.made.contains(key)) has_made(scorer, {key}, scorer.device);
        }
        return output;
    }

    DirectMetricRequest request_of(std::size_t video, Dice& dice) const {
        const VmafJob& job = jobs_[video];
        DirectMetricRequest request;
        const std::string name = "seed " + std::to_string(seed_) + " video " + std::to_string(video);
        request.source.path = name + " reference";  // what is found out of files is kept, by their names
        request.distorted.path = name + " test";
        const bool large = dice.chance(20);  // too large for CVVDP on Intel's GPUs
        for (VideoInfo* const info : {&request.source, &request.distorted}) {
            info->width = large ? 3840 : 1920;
            info->height = large ? 2160 : 1080;
            info->fps = 24.0;
            info->nb_frames = video_frames;
        }
        request.options.n_subsample = job.options.n_subsample;
        request.options.gpu_decode = true;
        request.backends = job.metric_backends;
        return request;
    }

    DirectTaskRoutes routes_for(Scorer& scorer) {
        const GpuVendor vendor = scorer.dice.chance(50) ? GpuVendor::nvidia : GpuVendor::intel;
        DirectTaskRoutes routes;
        routes.find_gpu = [&scorer, vendor](VshipBuild, const CancelToken&) {
            const bool found = scorer.dice.chance(85);
            return std::pair(
                found ? std::optional(VshipDevice{"vulkan", "test GPU", 0, "5.1.2", vendor}) : std::nullopt,
                std::string(found ? "" : "no GPU"));
        };
        routes.find_crops = [](const auto&...) { return CropPair{}; };
        const auto route = [this, &scorer](VshipBuild build) {
            return [this, &scorer, build](const auto&... args) {
                const auto score = [this, &scorer](const auto&, const auto& plan, const auto& progress,
                                                  const auto& status, const auto&) {
                    return perceptual_pass(scorer, plan.keys, Device::gpu, progress, status);
                };
                return vship_parts::run_vship_task(args..., build, score);
            };
        };
        routes.run_gpu = route(VshipBuild::fast);
        if (scorer.dice.chance(50)) routes.run_vship51 = route(VshipBuild::stock);
        routes.run_cpu = [this, &scorer](const auto&, const Keys& keys, const auto&, const auto& progress,
                                        const auto& status, const auto&) {
            return perceptual_pass(scorer, keys, Device::cpu, progress, status);
        };
        return routes;
    }

    // One pass of Vship, or of the CPU's tools: all its scores, some of them, or none.
    DirectTaskOutput perceptual_pass(Scorer& scorer, const Keys& keys, Device place,
                                         const ProgressCallback& progress, const StatusCallback& status) {
        begins_pass(scorer, keys, place);
        now(scorer, scorer.keys, State::nothing, place);
        now(scorer, keys, State::runs, place);
        DirectTaskOutput output;
        try {
            told(scorer, "a pass on the " + std::string(device_text(place)) + ": " + listed(keys));
            Part part{keys, place, counting(scorer, progress), status};
            part.length = keys == Keys{"cvvdp"} ? video_frames : video_frames * 3 / 5;
            part.promised = some_promise(scorer.dice, part.length);
            play(scorer, part);
            output.compared_frame_count = part.length;
        } catch (...) {
            now(scorer, keys, State::nothing, place);
            ends_pass(scorer, false);
            throw;
        }
        now(scorer, keys, State::nothing, place);
        for (const std::string& key : keys) {
            if (scorer.dice.chance(80) && (place == Device::cpu || !has(scorer.gpu_fails, key))) {
                emit_score(scorer, key, output.metrics);
            } else {
                output.failures.emplace_back(key, "its handler failed");
            }
        }
        ends_pass(scorer, !output.metrics.empty());
        return output;
    }

    // To the pass's end, through decoders that fail and all. Throws where it fails.
    void play(Scorer& scorer, Part& part) {
        while (!part.ended) {
            interrupt(scorer);
            const int roll = scorer.dice.roll(100);
            if (roll < 5) throw DirectRunError("the pass failed");
            if (roll < 7) throw VideoSizeChanged();  // Restart the whole task.
            if (roll < 15) {
                again(scorer, part, State::runs, part.place, {.text = "TEXT", .restart = Restart::other_decoder},
                      "starts over");
            } else if (roll < 20) {
                says_decoding(scorer, part);
            } else if (roll < 23) {
                note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, part.status);
            } else {
                counts(scorer, part);
            }
        }
    }

    const unsigned seed_;
    Dice dice_;  // of the run before it starts; each scorer has its own
    const bool undisturbed_;
    std::vector<VmafJob> jobs_;
    CancelToken cancel_;
    JobScheduler* scheduler_ = nullptr;  // while it runs
    test::Reported reported_;  // The same mutex protects observations and the expectations below.
    std::map<std::pair<std::size_t, Keys>, int> begun_;  // how often each task has begun
    // Per-video expectations, independent of the reports.
    std::map<std::size_t, std::multiset<Pass>> passes_;
    std::map<std::size_t, std::map<std::string, Made>> kept_;
    unsigned serial_ = 0;
    std::size_t events_ = 0;
    std::string log_;
    std::string fault_;
};

// The 14 seeds reproduce historical state and pass-record failures. Set VML_RUN_SEQUENCES=2000
// for the full search, or VML_RUN_SEQUENCE_SEED=1218 to replay just that seed's choices.
// Concurrent lanes may still interleave differently.
TEST(RunSequences, WhatIsSaidIsWhatTheScorersDo) {
    const auto replay = [](unsigned seed) {
        SCOPED_TRACE("scheduler seed " + std::to_string(seed));
        DicedRun(seed).run();
    };
    const auto count = platform::environment_variable("VML_RUN_SEQUENCES");
    const auto seed = platform::environment_variable("VML_RUN_SEQUENCE_SEED");
    if (!count && !seed) {
        for (unsigned example : {55U, 56U, 131U, 151U, 175U, 216U, 228U, 237U, 306U, 435U, 859U, 1210U, 1218U, 1602U}) {
            replay(example);
        }
        return;
    }
    ASSERT_FALSE(count && seed) << "Choose either VML_RUN_SEQUENCES or VML_RUN_SEQUENCE_SEED";
    const auto& value = seed ? *seed : *count;
    unsigned number = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    ASSERT_TRUE(parsed.ec == std::errc{} && parsed.ptr == end && number != 0)
        << (seed ? "VML_RUN_SEQUENCE_SEED" : "VML_RUN_SEQUENCES") << " needs a positive integer, got " << value;
    if (seed) {
        replay(number);
    } else {
        for (unsigned i = 0; i < number; ++i) replay(i + 1);
    }
}

}  // namespace
}  // namespace vml
