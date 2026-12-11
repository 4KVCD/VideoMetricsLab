// Runs nobody thought of: scorers that do by dice whatever real ones may, in any order that is legal for them, under
// the real scheduler, the real way round Vship's failures (run_perceptual_task) and the real order of its passes
// (run_vship_task). After everything they report, what the run says of its videos has to be what its scorers do; and
// once it has ended, what they made is there, and each of their passes as it was.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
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
using test::output_with;
using test::result_with;

namespace {

using Keys = std::vector<std::string>;

constexpr long long video_frames = 100;  // a pass goes through all of them, or through fewer where it scores some

bool has(const Keys& keys, const std::string& key) { return std::find(keys.begin(), keys.end(), key) != keys.end(); }
Keys without(Keys keys, const Keys& others) {
    std::erase_if(keys, [&others](const std::string& key) { return has(others, key); });
    return keys;
}

std::string listed(const Keys& keys) {
    std::string text;
    for (const std::string& key : keys) {
        text += (text.empty() ? "" : "+") + key;
    }
    return text;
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
enum class Doing { nothing, runs, waits };

// One run of one to three videos, all its dice thrown from `seed`.
class DicedRun {
public:
    explicit DicedRun(unsigned seed) : seed_(seed), dice_(seed), undisturbed_(dice_.chance(50)) {}

    // The first thing that was wrong, with all that had happened by then; empty: nothing.
    std::string faults() {
        for (int count = 1 + dice_.roll(3); count > 0; --count) {
            jobs_.push_back(some_video());
        }
        const test::DecodingTrusted trusted;
        JobScheduler scheduler(
            jobs_, events(),
            [this](const VmafJob& job, const VmafOptions& options, const ProgressCallback& progress,
                   const StatusCallback& status, const CancelToken& token) {
                return score_plainly(index_of(job), options.requested_metrics(), progress, status, token);
            },
            [this](const VmafJob& job, const Keys& keys, bool together, const PerceptualHooks& hooks,
                   const CancelToken& token) { return score_by_vship(index_of(job), keys, together, hooks, token); },
            dice_.chance(50), gpu_pass_capacity, cancel_);
        scheduler_ = &scheduler;
        scheduler.run();
        const std::lock_guard lock(mutex_);
        for (const auto& [video, state] : states_) {
            if (state.end == VideoEnd::none) {
                wrong(video, "has not ended");
            }
            check_kept(video, state);
        }
        return fault_;
    }

private:
    VmafJob some_video() {
        const std::vector<MetricTask> plain{
            {.kind = TaskKind::gpu_vmaf,
             .metric_keys = {"vmaf", "vmaf_neg", "psnr", "ssim"},
             .cpu_beside = {"psnr", "ssim"}},
            {.kind = TaskKind::gpu_vmaf, .metric_keys = {"vmaf", "vmaf_neg"}},
            {.kind = TaskKind::ffmpeg, .metric_keys = {"psnr", "ssim"}},
            {.kind = TaskKind::ffmpeg, .metric_keys = {"xpsnr"}},
            {.kind = TaskKind::ffmpeg,
             .metric_keys = {"cambi", "ciede2000"},
             .engine_lane = true,
             .gpu_planned = {"cambi", "ciede2000"}},
        };
        const std::vector<Keys> vship{{"ssimulacra2", "butteraugli", "cvvdp"},
                                      {"ssimulacra2", "butteraugli"},
                                      {"butteraugli", "cvvdp"},
                                      {"cvvdp"}};
        std::vector<MetricTask> tasks;
        if (dice_.chance(60)) {
            tasks.push_back(dice_.one_of(plain));
        }
        const bool with_vship = tasks.empty() || dice_.chance(60);
        VmafJob job = job_of(tasks, dice_.chance(30) ? 5 : 1);
        const auto add = [&job](const MetricTask& task) {
            job.tasks.push_back(task);
            job.metric_keys.insert(job.metric_keys.end(), task.metric_keys.begin(), task.metric_keys.end());
        };
        Keys keys = dice_.one_of(vship);
        if (with_vship && keys.size() > 1 && dice_.chance(25)) {  // set to run on the CPU, all but CVVDP
            const Keys on_cpu = without(keys, {"cvvdp"});
            add({.kind = TaskKind::perceptual_cpu, .metric_keys = on_cpu, .heavy_cpu = true});
            for (const std::string& key : on_cpu) {
                job.perceptual_backends[key] = Device::cpu;
            }
            keys = without(keys, on_cpu);
        }
        if (with_vship && !keys.empty()) {
            add({TaskKind::perceptual, keys});
        }
        job.label = std::to_string(jobs_.size());
        return job;
    }
    static std::size_t index_of(const VmafJob& job) { return static_cast<std::size_t>(std::stoi(job.label)); }

    // ------------------------------------------------------------ what the run says

    RunEvents events() {
        RunEvents events;
        events.video_state = [this](std::size_t video, const VideoState& state) {
            const std::lock_guard lock(mutex_);
            check_percent(video, states_[video].percent, state);
            states_[video] = state;
            if (const std::string broken = broken_rule(state); !broken.empty()) {
                wrong(video, broken);
            }
            if (const std::string broken = broken_rule_of(video_words(view_of(state))); !broken.empty()) {
                wrong(video, "its lines: " + broken);
            }
        };
        events.result_updated = [this](std::size_t video, const ComparisonResult& result) { take(video, result); };
        events.job_finished = [this](std::size_t video, const ComparisonResult& result) { take(video, result); };
        events.scores_withdrawn = [this](std::size_t video, const MetricResultSet& scores) {
            const std::lock_guard lock(mutex_);
            for (const std::string& key : scores.keys()) {
                kept_[video].erase(key);
            }
        };
        events.job_facts = [this](std::size_t video, const RunFacts& facts) {
            const std::lock_guard lock(mutex_);
            check_facts(video, facts);
            facts_[video] = facts;
        };
        events.job_failed = [this](std::size_t video, const std::string& message, const std::string&, FailureCause) {
            check_message(video, message);
        };
        events.job_partially_failed = [this](std::size_t video, const ComparisonResult& result,
                                             const std::string& message, const std::string&,
                                             const MetricFailures& failures) {
            take(video, result);
            check_message(video, message);
            const std::lock_guard lock(mutex_);
            if (failures.empty() || std::any_of(failures.begin(), failures.end(),
                                                [](const auto& failure) { return failure.first.empty(); })) {
                wrong(video, "failed in part without saying which metrics");
            }
        };
        return events;
    }
    void take(std::size_t video, const ComparisonResult& result) {
        const std::lock_guard lock(mutex_);
        results_[video] = result.metric_results.keys();
    }

    // With mutex_ held, as are the checks that follow. A percent never falls or goes away, and is whole only at the
    // end.
    void check_percent(std::size_t video, const std::optional<double>& before, const VideoState& now) {
        if (before && now.percent.value_or(-1.0) < *before) {
            wrong(video, "its percent falls");
        }
        if (now.percent.value_or(0.0) > 99.9 && now.end == VideoEnd::none) {
            wrong(video, "is said to be whole before its end");
        }
    }
    // A video's passes are those its scorers made: each with its metrics and frames, and whether it gave scores; where
    // it has frames, on its device too. Besides, a task may have ended before its first.
    void check_facts(std::size_t video, const RunFacts& facts) {
        std::vector<std::string> made = passes_[video];
        for (const PassTiming& pass : facts.passes) {
            const std::string text = pass_text(pass.metric_keys, pass.on, pass.frames, pass.end == "done");
            const auto found = std::find(made.begin(), made.end(), text);
            if (found != made.end()) {
                made.erase(found);
            } else if (pass.frames > 0 || pass.end == "done") {
                wrong(video, "no scorer made the pass " + text);
            }
        }
        if (!made.empty()) {
            wrong(video, "its passes lack " + made.front());
        }
    }
    static std::string pass_text(const Keys& keys, Device place, long long frames, bool done) {
        return listed(keys) + (done ? " done, " : " given up, ") + std::to_string(frames) + " frames" +
               (frames > 0 ? " on the " + std::string(device_text(place)) : "");
    }
    // Why a video failed, a line for each reason: none is empty, nor has nothing before its "failed", nor says that
    // the user stopped what he did not.
    void check_message(std::size_t video, const std::string& message) {
        const std::lock_guard lock(mutex_);
        if (("\n" + message + "\n").find("\n\n") != std::string::npos ||
            ("\n" + message).find("\n failed") != std::string::npos ||
            message.find("Canceled by user") != std::string::npos) {
            wrong(video, "failed, and says: '" + message + "'");
        }
    }
    // Every score that was ready and not withdrawn since is in the video's result, whatever became of the others.
    void check_kept(std::size_t video, const VideoState& state) {
        for (const auto& [key, place] : kept_[video]) {
            check_made(state, key, place);
            const auto& outcomes = facts_[video].metrics;
            if (!has(results_[video], key) ||
                std::none_of(outcomes.begin(), outcomes.end(), [&key](const auto& outcome) {
                    return outcome.first == key && outcome.second.status == metric_calculated;
                })) {
                wrong(video, "had the score of " + key + ", and its result has not");
            }
        }
    }
    void wrong(std::size_t video, const std::string& what) { wrong("video " + std::to_string(video) + ": " + what); }
    void wrong(const std::string& what) {
        if (fault_.empty()) {
            fault_ = "seed " + std::to_string(seed_) + ": " + what + "\nafter" + log_;
        }
    }

    // ------------------------------------------------------------ what its scorers do

    struct Metric {
        Doing doing = Doing::nothing;
        Device place = Device::cpu;
    };

    // One scorer at its work, on the thread of the lane that runs its task.
    struct Scorer {
        std::size_t video;
        Dice dice;
        const CancelToken& cancel;
        Keys keys;  // of its task
        std::map<std::string, Metric> metrics{};
        std::map<std::string, Device> made{};  // the metrics it has told the scores of, and where it made them
        // Its pass under way, and the frames the run was told of it
        std::optional<std::pair<Keys, Device>> pass{};
        long long counted = 0;
        Keys gpu_fails{};  // the metrics that Vship never gives a score of; of the others it sometimes fails
    };

    Scorer scorer(std::size_t video, const Keys& keys, const CancelToken& cancel) {
        // Its own dice, whatever the other lane's has done by now
        const std::lock_guard lock(mutex_);
        std::uint64_t seed = seed_ * 1000003ULL + video * 1009ULL + static_cast<std::uint64_t>(begun_[{video, keys}]++);
        for (const char letter : listed(keys)) {
            seed = seed * 31ULL + static_cast<std::uint64_t>(letter);
        }
        Scorer scorer{.video = video, .dice = Dice(seed), .cancel = cancel, .keys = keys};
        std::copy_if(keys.begin(), keys.end(), std::back_inserter(scorer.gpu_fails),
                     [&scorer](const std::string&) { return scorer.dice.chance(40); });
        return scorer;
    }

    static void now(Scorer& scorer, const Keys& keys, Doing doing, Device place) {
        for (const std::string& key : keys) {
            scorer.metrics[key] = {doing, place};
        }
    }

    static void begins_pass(Scorer& scorer, const Keys& keys, Device place) {
        scorer.pass = {keys, place};
        scorer.counted = 0;
    }
    // `done`: it gave scores.
    void ends_pass(Scorer& scorer, bool done) {
        if (const auto pass = std::exchange(scorer.pass, std::nullopt)) {
            const std::lock_guard lock(mutex_);
            passes_[scorer.video].push_back(pass_text(pass->first, pass->second, scorer.counted, done));
        }
    }
    // Scores the run has been told of, made on `place`: they are kept.
    void has_made(Scorer& scorer, const Keys& keys, Device place) {
        const std::lock_guard lock(mutex_);
        for (const std::string& key : keys) {
            scorer.made[key] = kept_[scorer.video][key] = place;
        }
    }

    // The scorer has reported `what`: its video's state has to say what it does. `frames`: how far the pass is whose
    // count it was.
    void told(const Scorer& scorer, const std::string& what, std::optional<long long> frames = std::nullopt) {
        const std::lock_guard lock(mutex_);
        log_ += "\n  video " + std::to_string(scorer.video) + " " + listed(scorer.keys) + ": " + what;
        const VideoState& state = states_[scorer.video];
        bool counted = false;
        for (const auto& [key, metric] : scorer.metrics) {
            const PassState* const pass = pass_of(state, key);
            if (pass == nullptr) {
                wrong(key + " stands in no pass");
                return;
            }
            const MetricState& shown = *std::find_if(pass->metrics.begin(), pass->metrics.end(),
                                                     [&key](const MetricState& one) { return one.key == key; });
            if (metric.doing == Doing::runs &&
                (pass->phase == PassPhase::queued || shown.phase != MetricPhase::running)) {
                wrong(key + " runs, and is said to wait");
            }
            if (metric.doing == Doing::waits && pass->phase != PassPhase::queued) {
                wrong(key + " waits, and is said to run");
            }
            if (metric.doing != Doing::nothing && shown.place != metric.place) {
                wrong(key + " is said to be calculated on the wrong device");
            }
            counted = counted || (metric.doing == Doing::runs && frames && pass->frames == *frames);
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
        if (pass == nullptr || std::none_of(pass->metrics.begin(), pass->metrics.end(), [&](const MetricState& one) {
                return one.key == key && one.phase == MetricPhase::done && one.place == place;
            })) {
            wrong(key + " is done, and the state does not say so, or not where");
        }
    }
    static const PassState* pass_of(const VideoState& state, const std::string& key) {
        for (const PassState& pass : state.passes) {
            for (const MetricState& metric : pass.metrics) {
                if (metric.key == key) {
                    return &pass;
                }
            }
        }
        return nullptr;
    }

    // What can come between any two reports: the user's Pause and Cancel, the video stopped by itself as it takes too
    // long, and another task that finds the GPU's decoding wrong. Half of the runs are spared: else few would come to
    // what follows a failure of both the GPU and the CPU.
    void interrupt(Scorer& scorer) {
        if (undisturbed_) {
            return;
        }
        if (scorer.dice.chance(2)) {
            cancel_.cancel();
        }
        if (scorer.dice.chance(1)) {
            scheduler_->cancel_job(scorer.video);
        }
        if (scorer.dice.chance(2)) {
            distrust_gpu_decoding("a wrong picture");
        }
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
    void again(Scorer& scorer, Part& part, Doing doing, Device place, const RunStatus& status,
               const std::string& what) {
        part.done = 0;
        part.waits = doing == Doing::waits;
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
        const Keys all = scorer.pass->first;
        ends_pass(scorer, false);
        begins_pass(scorer, all, retries ? Device::gpu : Device::cpu);
        if (retries) {
            part.alone = true;
            const bool waits = scorer.dice.chance(60);
            again(scorer, part, waits ? Doing::waits : Doing::runs, Device::gpu,
                  gpu_retry_alone_status(part.keys, waits), waits ? "waits to run alone" : "runs again alone");
            return true;
        }
        again(scorer, part, Doing::runs, Device::cpu,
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
        const HardwareDecoding decoding{scorer.dice.one_of(std::vector<std::optional<std::string>>{
                                            std::nullopt, std::string("cuda"), std::string("d3d11va")}),
                                        std::nullopt};
        part.status({.text = "TEXT", .decoding = decoding});
        told(scorer, listed(part.keys) + " decodes: " + decoding.describe());
        const std::lock_guard lock(mutex_);
        const PassState* const pass = pass_of(states_[scorer.video], part.keys.front());
        if (part.says_decoders && (pass == nullptr || pass->decoding != decoding)) {
            wrong(scorer.video, "is said to decode another way");
        }
    }

    // One thing the part does. False: it has failed for good.
    bool acts(Scorer& scorer, Part& part) {
        interrupt(scorer);
        if (std::exchange(part.waits, false)) {
            now(scorer, part.keys, Doing::runs, part.place);
            part.status({.text = "TEXT"});  // its decoders start
            told(scorer, listed(part.keys) + " has the GPU");
            return true;
        }
        const int roll = scorer.dice.roll(100);
        if (roll < 5) {
            return survives(scorer, part);
        }
        if (roll < 15) {
            const Restart why =
                scorer.dice.one_of(std::vector{Restart::other_decoder, Restart::decoding, Restart::read_problem});
            again(scorer, part, Doing::runs, part.place, {.text = "TEXT", .restart = why}, "starts over");
            return true;
        }
        now(scorer, part.keys, Doing::runs, part.place);
        if (roll < 25) {
            part.status({.text = "TEXT", .activity = part.done == 0 ? Activity::black_bars : Activity::none});
            told(scorer, listed(part.keys) + " says what it does");
            return true;
        }
        if (roll < 30) {
            says_decoding(scorer, part);
            return true;
        }
        counts(scorer, part);
        return true;
    }

    void counts(Scorer& scorer, Part& part) {
        part.done = std::min(part.length, part.done + 1 + scorer.dice.roll(50));
        part.ended = part.done == part.length;
        if (std::exchange(part.unplaced, false)) {
            part.place = scorer.pass->second = Device::cpu;
            now(scorer, part.keys, Doing::runs, part.place);
        }
        const long long before = std::exchange(scorer.counted, -1);
        part.progress(part.done, part.ended ? part.done : whole_so_far(part.done, part.promised), 24.0);
        const bool said = scorer.counted >= 0;  // else another part is behind, and starts over
        scorer.counted = said ? scorer.counted : before;
        told(scorer, listed(part.keys) + " has " + std::to_string(part.done) + " frames",
             said ? std::optional(scorer.counted) : std::nullopt);
        // Where the part is a pass by itself, that has its own count, whoever is behind
        const std::lock_guard lock(mutex_);
        const PassState* const pass = pass_of(states_[scorer.video], part.keys.front());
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
        const ProgressCallback counted = [&scorer, &progress](long long done, long long total, double fps) {
            scorer.counted = done;
            progress(done, total, fps);
        };
        try {
            play_plainly(scorer, counted, status);
        } catch (...) {
            ends_pass(scorer, false);
            throw;
        }
        scorer.counted = video_frames;  // as its result says
        ends_pass(scorer, true);
        for (const auto& [key, metric] : scorer.metrics) {
            has_made(scorer, {key}, metric.place);
        }
        ComparisonResult result = result_with(scores_of(asked));
        result.compared_frame_count = video_frames;
        return result;
    }

    void play_plainly(Scorer& scorer, const ProgressCallback& progress, const StatusCallback& status) {
        const bool engines = has(scorer.keys, "cambi");
        const Keys on_gpu = engines ? scorer.keys : without(scorer.keys, {"psnr", "ssim", "xpsnr"});
        const Keys on_cpu = without(scorer.keys, on_gpu);
        begins_pass(scorer, scorer.keys, on_gpu.empty() ? Device::cpu : Device::gpu);
        now(scorer, on_gpu, Doing::runs, Device::gpu);
        now(scorer, on_cpu, Doing::runs, Device::cpu);
        told(scorer, "begins");
        if (scorer.dice.chance(50)) {
            note_ffmpeg_gpu_decoding({"cuda", std::nullopt}, status);
        }
        SlowerProgress slower(progress, 2);
        std::vector<Part> parts;
        if (on_gpu.empty() || on_cpu.empty()) {
            parts.push_back({.keys = scorer.keys,
                             .place = on_gpu.empty() ? Device::cpu : Device::gpu,
                             .progress = progress,
                             .status = status});
        } else {
            parts.push_back({.keys = on_gpu,
                             .place = Device::gpu,
                             .progress = slower.part(0),
                             .status = slower.statuses(0, on_gpu, status)});
            parts.push_back({.keys = on_cpu,
                             .place = Device::cpu,
                             .progress = slower.part(1),
                             .status = slower.restarts(1, on_cpu, status),
                             .says_decoders = false});
        }
        for (Part& part : parts) {
            part.promised = some_promise(scorer.dice, video_frames);
        }
        if (engines) {
            says_places(scorer, parts.front());
        }
        while (std::any_of(parts.begin(), parts.end(), [](const Part& part) { return !part.ended; })) {
            Part& part = parts[static_cast<std::size_t>(scorer.dice.roll(static_cast<int>(parts.size())))];
            if (!part.ended && !acts(scorer, part)) {
                throw VmafRunError("the scorer failed");
            }
        }
    }

    // ------------------------------------------------------------ Vship

    PerceptualTaskOutput score_by_vship(std::size_t video, const Keys& keys, bool together,
                                        const PerceptualHooks& hooks, const CancelToken& cancel) {
        Scorer scorer = this->scorer(video, keys, cancel);
        told(scorer, "begins");
        if (scorer.dice.chance(40)) {
            gpu_note_beside_ended_work();  // what fails on the GPU runs there once more, alone
        }
        PerceptualHooks watched = hooks;
        Device place = Device::gpu;  // of the pass made last
        watched.on_pass_done = [this, &scorer, &hooks, &place](const PerceptualTaskOutput& output) {
            hooks.on_pass_done(output);
            has_made(scorer, output.metrics.keys(), place);
            told(scorer, "has the scores of " + listed(output.metrics.keys()));
        };
        watched.on_scores_dropped = [&scorer, &hooks] {
            scorer.made.clear();
            hooks.on_scores_dropped();
        };
        const PerceptualTaskOutput output = run_perceptual_task(request_of(video, scorer.dice), keys, together, watched,
                                                                cancel, routes_for(scorer, place));
        for (const std::string& key : output.metrics.keys()) {
            if (!scorer.made.contains(key)) {
                has_made(scorer, {key}, place);  // the last pass's
            }
        }
        return output;
    }

    PerceptualRequest request_of(std::size_t video, Dice& dice) const {
        const VmafJob& job = jobs_[video];
        PerceptualRequest request;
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
        request.backends = job.perceptual_backends;
        return request;
    }

    PerceptualRoutes routes_for(Scorer& scorer, Device& place) {
        const GpuVendor vendor = scorer.dice.chance(50) ? GpuVendor::nvidia : GpuVendor::intel;
        PerceptualRoutes routes;
        routes.find_gpu = [&scorer, vendor](VshipBuild, const CancelToken&) {
            const bool found = scorer.dice.chance(85);
            return std::pair(
                found ? std::optional(VshipDevice{"vulkan", "test GPU", 0, "5.1.2", vendor}) : std::nullopt,
                std::string(found ? "" : "no GPU"));
        };
        routes.find_crops = [](const PerceptualRequest&, const StatusCallback&, const CancelToken&) {
            return CropPair{};
        };
        const auto route = [this, &scorer, &place](VshipBuild build) {
            return [this, &scorer, &place, build](const PerceptualRequest& request, const Keys& keys,
                                                  const VshipDevice& device, const CropPair& crops, bool together,
                                                  const PerceptualHooks& hooks, const CancelToken& cancel) {
                return vship_parts::run_vship_task(
                    request, keys, device, crops, together, hooks, cancel, build,
                    [this, &scorer, &place](const PerceptualRequest&, const vship_parts::PassPlan& plan,
                                            const ProgressCallback& progress, const StatusCallback& status,
                                            const CancelToken&) {
                        place = Device::gpu;
                        return perceptual_pass(scorer, plan.keys, Device::gpu, progress, status);
                    });
            };
        };
        routes.run_gpu = route(VshipBuild::fast);
        if (scorer.dice.chance(50)) {
            routes.run_vship51 = route(VshipBuild::stock);
        }
        routes.run_cpu = [this, &scorer, &place](const PerceptualRequest&, const Keys& keys,
                                                 const std::optional<CropPair>&, const ProgressCallback& progress,
                                                 const StatusCallback& status, const CancelToken&) {
            place = Device::cpu;
            return perceptual_pass(scorer, keys, Device::cpu, progress, status);
        };
        return routes;
    }

    // One pass of Vship, or of the CPU's tools: all its scores, some of them, or none.
    PerceptualTaskOutput perceptual_pass(Scorer& scorer, const Keys& keys, Device place,
                                         const ProgressCallback& progress, const StatusCallback& status) {
        begins_pass(scorer, keys, place);
        now(scorer, scorer.keys, Doing::nothing, place);
        now(scorer, keys, Doing::runs, place);
        PerceptualTaskOutput output;
        try {
            told(scorer, "a pass on the " + std::string(device_text(place)) + ": " + listed(keys));
            Part part{.keys = keys,
                      .place = place,
                      .progress =
                          [&scorer, &progress](long long done, long long total, double fps) {
                              scorer.counted = done;
                              progress(done, total, fps);
                          },
                      .status = status};
            part.length = keys == Keys{"cvvdp"} ? video_frames : video_frames * 3 / 5;
            part.promised = some_promise(scorer.dice, part.length);
            play(scorer, part);
            output.compared_frame_count = part.length;
        } catch (...) {
            now(scorer, keys, Doing::nothing, place);
            ends_pass(scorer, false);
            throw;
        }
        now(scorer, keys, Doing::nothing, place);
        for (const std::string& key : keys) {
            if (scorer.dice.chance(80) && (place == Device::cpu || !has(scorer.gpu_fails, key))) {
                output.metrics.copy_from(output_with(scores_of({key})).metrics, key);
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
            if (roll < 5) {
                throw PerceptualRunError("the pass failed");
            }
            if (roll < 7) {
                throw VideoSizeChanged();  // all of the task once more
            }
            if (roll < 15) {
                again(scorer, part, Doing::runs, part.place, {.text = "TEXT", .restart = Restart::other_decoder},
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

    static std::vector<std::pair<std::string, std::vector<int>>> scores_of(const Keys& keys) {
        std::vector<std::pair<std::string, std::vector<int>>> scores;
        for (const std::string& key : keys) {
            scores.push_back({key, {0, 1}});
        }
        return scores;
    }

    const unsigned seed_;
    Dice dice_;  // of the run before it starts; each scorer has its own
    const bool undisturbed_;
    std::vector<VmafJob> jobs_;
    CancelToken cancel_;
    JobScheduler* scheduler_ = nullptr;  // while it runs
    std::mutex mutex_;                   // guards what follows
    std::map<std::size_t, VideoState> states_;
    std::map<std::pair<std::size_t, Keys>, int> begun_;  // how often each task has begun
    // Of each video: the passes its scorers made (pass_text), the scores the run has to have and where they were made,
    // and those its last result has
    std::map<std::size_t, std::vector<std::string>> passes_;
    std::map<std::size_t, std::map<std::string, Device>> kept_;
    std::map<std::size_t, Keys> results_;
    std::map<std::size_t, RunFacts> facts_;
    std::string log_;
    std::string fault_;
};

// The suite's runs are those of 2,000 that find the faults that the state, and the record of the passes, once had: each
// fault is found by five of them, but for the score that went with the next metric's failure (the last one). After a
// change of what a run reports, or of its scheduler, run it by hand with VML_RUN_SEQUENCES=2000: seeds 1 to 2000.
TEST(RunSequences, WhatIsSaidIsWhatTheScorersDo) {
    const std::optional<std::string> asked = platform::environment_variable("VML_RUN_SEQUENCES");
    std::vector<unsigned> seeds{55, 56, 131, 151, 175, 216, 228, 237, 306, 435, 859, 1210, 1218, 1602};
    if (asked) {
        seeds.resize(static_cast<std::size_t>(std::stoi(*asked)));
        std::iota(seeds.begin(), seeds.end(), 1U);
    }
    for (const unsigned seed : seeds) {
        const std::string faults = DicedRun(seed).faults();
        EXPECT_TRUE(faults.empty()) << faults;
    }
}

}  // namespace
}  // namespace vml
