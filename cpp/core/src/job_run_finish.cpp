#include "job_run.h"
#include "vml/job_runner.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "job_result.h"
#include "scheduler.h"
#include "vml/append.h"
#include "vml/compared_range.h"
#include "vml/decode_timing.h"
#include "vml/decoding_trust.h"
#include "vml/frame_pairing.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/python_text.h"
#include "vml/results.h"
#include "vml/run_checks.h"
#include "vml/run_errors.h"
#include "vml/run_events.h"
#include "vml/run_record.h"
#include "vml/scored_part.h"
#include "vml/task_kinds.h"

namespace vml::job_parts {

namespace {

bool has_failure(const MetricFailures& failures, const std::string& key) {
    return vml::failure_of(failures, key) != nullptr;  // Qualify to avoid shadowing by job_parts::failure_of().
}

}  // namespace

std::optional<FramesShort> JobRun::check_frame_pairing(const std::optional<ComparisonResult>& result) {
    if (scheduler_.cancel.cancelled()) {
        return job_.cached_result ? job_.cached_result->frames_short : std::nullopt;
    }
    if (!result) return std::nullopt;
    const auto seen = frames_short_of_lengths(
        *result, compares_to_the_end(job_.options, job_.source_info, job_.distorted_info), job_.options.n_subsample);
    if (!seen) return std::nullopt;
    FramesShort short_of = *seen;
    // Reuse cached counts for the same pair count, keeping newly computed length fields.
    if (job_.cached_result) {
        const auto& saved = job_.cached_result->frames_short;
        if (saved && !saved->to_count() && saved->scored_pairs == short_of.scored_pairs) {
            short_of.source_frames = saved->source_frames;
            short_of.test_frames = saved->test_frames;
            short_of.counts_refused = saved->counts_refused;
            return short_of;
        }
    }
    if (!scheduler_.events.count_frames) {
        return short_of;
    }
    does(VideoStep::counting_frames);
    if (scheduler_.cancel.cancelled()) return short_of;
    logger.info(name() + ": " + std::to_string(short_of.scored_pairs) + " frame pairs scored where the videos' " +
                "lengths hold " + std::to_string(short_of.length_frames) + "; counting each video's frames");
    try {
        return count_frames_short(short_of, job_.source_info, job_.distorted_info, scheduler_.events.count_frames,
                                  job_.options.leads);
    } catch (const Cancelled&) {
        return short_of;
    }
}

// Returns the bitrate of the scored sub-range (from cache if matching, otherwise read from packets).
std::optional<long long> JobRun::rate_of_the_part(const std::optional<ComparisonResult>& result) {
    if (scheduler_.cancel.cancelled()) {
        return job_.cached_result ? job_.cached_result->scored_bit_rate : std::nullopt;
    }
    if (!result) return std::nullopt;
    const std::optional<std::pair<long long, long long>> part = scored_test_frames(*result);
    if (!part) {
        return std::nullopt;
    }
    if (job_.cached_result && job_.cached_result->scored_bit_rate && scored_test_frames(*job_.cached_result) == part) {
        return job_.cached_result->scored_bit_rate;
    }
    if (!scheduler_.events.part_bit_rate) {
        return std::nullopt;
    }
    does(VideoStep::reading_bitrate);
    if (scheduler_.cancel.cancelled()) return std::nullopt;
    try {
        const std::optional<long long> rate =
            scheduler_.events.part_bit_rate(job_.distorted_info, part->first, part->second, scheduler_.cancel);
        if (rate) {
            logger.info(name() + ": the test video's frames " + std::to_string(part->first) + " to " +
                        std::to_string(part->second - 1) + ", scored, have " + std::to_string(*rate / 1000) +
                        " kb/s of video");
        }
        return rate;
    } catch (const std::exception& error) {
        logger.warning(name() + ": the bitrate of the part scored could not be read: " + error.what());
        return std::nullopt;
    }
}

void JobRun::end_state(VideoEnd end) {
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        if (!tasks_[task].ended()) {
            const auto came_out = [this, task](const std::string& key) {
                return scored(task, key) ? MetricEnd{} : MetricEnd{MetricPhase::canceled, {}};
            };
            emit_state([&](StateWriter& video) { video.ends(task, came_out); });
        }
    }
    emit_state([&](StateWriter& video) { video.ends_video(end); });
    send_state();
}

void JobRun::does(VideoStep step) {
    const std::lock_guard lock(mutex_);
    emit_state([&](StateWriter& video) { video.does(step); });
    send_state();
}

void JobRun::finish() {
    does(VideoStep::putting_scores_together);
    std::optional<ComparisonResult> result;
    {
        const std::lock_guard lock(mutex_);
        if (!scheduler_.cancel.cancelled()) result = merged();
    }
    const auto frames_short = check_frame_pairing(result);
    const auto part_rate = rate_of_the_part(result);
    const std::lock_guard lock(mutex_);
    finalized_ = true;
    const bool stopped = cancel_.cancelled();
    if (stopped) retire_suspect_results(std::nullopt);
    const bool cancelled = scheduler_.cancel.cancelled();
    const auto failed = failures_to_report(cancelled);
    MetricFailures failed_metrics = metric_failures();
    if (cancelled && !has_task_result()) {
        result.reset();  // Cached scores alone do not count as progress on a cancelled run.
    } else if (stopped) {
        result = merged();  // Retirement can withdraw scores without queuing a retry.
    }
    if (result) {
        result->frames_short = frames_short;
        result->scored_bit_rate = part_rate;
        if (frames_short) log_pairing(*frames_short);
        if (!cancelled) add_unmade_yuv_failures(*result, failed, failed_metrics);
    }
    // Emit per-metric facts once, deduplicated across task and per-metric failures.
    send_facts(result, failures_by_metric(failed_metrics, failed, FailureOrder::metrics_first));
    end_state(cancelled                                  ? VideoEnd::canceled
              : !result                                  ? VideoEnd::failed
              : failed.empty() && failed_metrics.empty() ? VideoEnd::finished
                                                         : VideoEnd::some_failed);
    release_task_results();
    report_outcome(result, failed, failed_metrics, cancelled);
}

MetricFailures JobRun::failures_by_metric(const MetricFailures& failed_metrics,
                                              const std::vector<std::size_t>& failed, FailureOrder order) const {
    const bool metrics_first = order == FailureOrder::metrics_first;
    MetricFailures failures = metrics_first ? failed_metrics : MetricFailures{};
    for (const std::size_t task : failed) {
        const std::string why = why_failed(task).first;
        for (const std::string& key : as_asked(plan_[task].metric_keys, job_.metric_keys)) {
            if (!metrics_first || !has_failure(failed_metrics, key)) {
                set_failure(failures, key, why);
            }
        }
    }
    if (!metrics_first) {
        for (const auto& [key, why] : failed_metrics) {
            set_failure(failures, key, why);  // Replaces any task-level failure in place.
        }
    }
    return failures;
}

void JobRun::release_task_results() {
    for (TaskState& state : tasks_) {
        state.result.reset();
    }
}

void JobRun::report_outcome(const std::optional<ComparisonResult>& result, const std::vector<std::size_t>& failed,
                            const MetricFailures& failed_metrics, bool cancelled) const {
    if (!result) {
        report_no_result(failed, cancelled);
        return;
    }
    const std::string metrics = metric_labels(as_asked(result->metric_results.keys(), job_.metric_keys));
    if (!failed.empty() || !failed_metrics.empty()) {
        report_partial(*result, metrics, failed, failed_metrics);
        return;
    }
    logger.info(name() + " finished: " + metrics);
    if (scheduler_.events.job_finished) {
        scheduler_.events.job_finished(index_, *result);
    }
}

void JobRun::report_no_result(const std::vector<std::size_t>& failed, bool cancelled) const {
    const RunEvents& events = scheduler_.events;
    if (!cancelled && cancel_.cancelled_itself()) {
        // Stopped individually (JobScheduler::cancel_job): fail only this video while the run continues.
        logger.info(name() + ": stopped");
        if (events.job_failed) {
            events.job_failed(index_, stopped_at_the_time_limit, "", FailureCause::other);
        }
        return;
    }
    if (cancelled || (!failed.empty() && holds<Cancelled>(tasks_[failed.front()].error))) {
        logger.info(name() + ": canceled");
        scheduler_.report_cancelled_once();
        return;
    }
    // Prefer the first failed task with a specific FailureCause (e.g. cut_short over generic "no frames").
    const auto told = std::find_if(failed.begin(), failed.end(), [this](std::size_t task) {
        return failure_cause(tasks_[task].error) != FailureCause::other;
    });
    const std::optional<std::size_t> first =
        failed.empty() ? std::nullopt : std::optional(told != failed.end() ? *told : failed.front());
    const auto [message, tail] = !first
                                     ? std::pair<std::string, std::string>("No executable metric task was planned.", "")
                                     : failure_of(tasks_[*first].error);
    logger.error(name() + " failed: " + message + stderr_note(tail));
    if (events.job_failed) {
        events.job_failed(index_, message, tail, first ? failure_cause(tasks_[*first].error) : FailureCause::other);
    }
}

void JobRun::report_partial(const ComparisonResult& result, const std::string& metrics,
                            const std::vector<std::size_t>& failed, const MetricFailures& failed_metrics) const {
    std::string message;
    std::string stderr_tail;
    for (const std::size_t task : failed) {
        const auto [why, tail] = why_failed(task);
        message += (message.empty() ? "" : "\n") + metric_labels(as_asked(plan_[task].metric_keys, job_.metric_keys)) +
                   " failed: " + why;
        if (stderr_tail.empty()) {
            stderr_tail = tail;
        }
    }
    for (const auto& [key, why] : failed_metrics) {
        message += (message.empty() ? "" : "\n") + std::string(metric_definition(key).label) + " failed: " + why;
    }
    logger.warning(name() + " finished with failed metrics (kept: " + (metrics.empty() ? "none" : metrics) + "):\n" +
                   message + stderr_note(stderr_tail));
    if (scheduler_.events.job_partially_failed) {
        // Deduplicate per-metric failure reasons, keeping the latest reason per metric.
        scheduler_.events.job_partially_failed(index_, result, message, stderr_tail,
                                               failures_by_metric(failed_metrics, failed, FailureOrder::tasks_first));
    }
}

void JobRun::open_pass(std::size_t task, const std::vector<std::string>& keys) {
    TaskState& state = tasks_[task];
    state.pass_gave_scores = false;
    state.pass_clock.open(keys, scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), state.counted);
}

void JobRun::close_pass(std::size_t task, const std::string& end, std::optional<long long> frames,
                        const ComparisonResult* output) {
    TaskState& state = tasks_[task];
    std::optional<PassTiming> pass =
        state.pass_clock.close(scheduler_.cancel.now(), scheduler_.cancel.paused_seconds(), state.counted, frames);
    if (!pass) {
        return;
    }
    emit_state([&](StateWriter& video) { video.timed(task, pass->fps); });
    pass->task = plan_[task].kind;
    // Attribute the pass to GPU unless it fell back to CPU, or if every metric in a CPU-route task ran on GPU.
    const std::vector<std::string>& keys = pass->metric_keys;
    const bool all_on_gpu = !keys.empty() && std::all_of(keys.begin(), keys.end(), [&state](const std::string& key) {
        const auto it = state.placement.find(key);
        return it != state.placement.end() && it->second == Device::gpu;
    });
    const bool gpu_route = plan_[task].on_gpu() && !state.on_cpu;
    pass->on = gpu_route || all_on_gpu ? Device::gpu : Device::cpu;
    pass->gpu_keys = video_.on_gpu(task, keys);
    // A direct pass may close before the whole task returns its combined result.
    if (!output && state.pass_gave_scores && state.result) output = &*state.result;
    if (output) {
        for (const auto& key : pass->gpu_keys) {
            const auto* frame = output->metric_results.frame(key);
            if (frame && !frame->provenance.adapter.model.empty()) {
                pass->adapter = frame->provenance.adapter;
                break;
            }
        }
    }
    pass->end = state.pass_gave_scores ? "done" : end;  // Mark done if scores were already emitted.
    pass->decode = shown_decoding(state);
    pass->decode_why = decode_why(state, pass->decode);
    if (decode_timing::enabled && state.timings.empty() && pass->end == "done" && pass->paused_seconds == 0) {
        const auto& timing = decode_timing::task;
        if (timing.requests == 1 && timing.measured.pairs == pass->frames && timing.measured.fps > 0) {
            pass->decoder_fps = timing.measured.fps;
        }
    }
    state.timings.push_back(std::move(*pass));
}

std::optional<HardwareDecoding> JobRun::shown_decoding(const TaskState& state) const {
    return state.decode ? std::optional(decoding_now(*state.decode)) : std::nullopt;
}

// Explains why each stream stayed on CPU, preferring the task's own planned reasons over inferred ones.
SoftwareDecodingWhy JobRun::decode_why(const TaskState& state, const std::optional<HardwareDecoding>& shown) const {
    if (!shown) {
        return {};
    }
    const VideoInfo& test = job_.options.resample_test ? job_.source_info : job_.distorted_info;
    SoftwareDecodingWhy why =
        software_decoding_why(shown, job_.source_info, test, job_.options.gpu_decode, gpu_decoding_distrusted());
    if (!shown->source && !state.plan_why.source.empty()) {
        why.source = state.plan_why.source;
    }
    if (!shown->distorted && !state.plan_why.distorted.empty()) {
        why.distorted = state.plan_why.distorted;
    }
    return why;
}

void JobRun::send_facts(const std::optional<ComparisonResult>& result, const MetricFailures& failed) {
    if (facts_sent_) {
        return;
    }
    facts_sent_ = true;
    if (!scheduler_.events.job_facts) {
        return;
    }
    const CancelToken& cancel = scheduler_.cancel;
    RunFacts facts;
    facts.settings = VideoSettings{job_.source_info, job_.distorted_info, job_.options,
                                   job_.metric_keys, job_.metric_backends, job_.cvvdp};
    if (claimed_) {
        facts.started_utc = started_utc_;
        facts.seconds = cancel.now() - began_;
        facts.paused_seconds = cancel.paused_seconds() - paused_before_;
    }
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        close_pass(task, "cancelled");  // No-op if the task already closed its pass.
        append(facts.passes, tasks_[task].timings);
    }
    const bool cancelled = cancel.cancelled();
    for (const std::string& key : job_.metric_keys) {
        MetricOutcome outcome;
        const auto failure =
            std::find_if(failed.begin(), failed.end(), [&key](const auto& item) { return item.first == key; });
        if (result && result->has_metric(key)) {
            // Distinguish cached metrics kept as-is from metrics calculated in this run.
            outcome.status = job_.cached_metrics.has(key) && !task_calculates(key) ? metric_saved : metric_calculated;
        } else if (failure != failed.end()) {
            outcome = {metric_failed, failure->second};
        } else if (cancelled) {
            outcome.status = metric_cancelled;
        } else {
            outcome = {metric_not_run, "no task was planned to calculate it"};
        }
        facts.metrics.emplace_back(key, std::move(outcome));
    }
    scheduler_.events.job_facts(index_, facts);
}

void JobRun::report_stopped(VideoEnd end) {
    const std::lock_guard lock(mutex_);
    if (claimed_ && video_.state().end == VideoEnd::none) {
        end_state(end);
    }
    send_facts(std::nullopt, {});
}

void JobRun::emit_state(const std::function<void(StateWriter& video)>& change) {
    try {
        change(video_);
    } catch (const std::exception& error) {
        if (!std::exchange(state_fault_logged_, true)) {
            logger.error(name() + ": what it does can no longer be told right: " + error.what());
        }
    }
}

void JobRun::send_state() {
    if (scheduler_.events.video_state) {
        VideoState state = video_.state();
        state.asked = job_.metric_keys;
        progress_.work_out(state, scheduler_.cancel.now() - scheduler_.cancel.paused_seconds());
        scheduler_.events.video_state(index_, state);
    }
}

void JobRun::send_result_so_far(std::optional<ComparisonResult> result) const {
    if (finalized_ || !scheduler_.events.result_updated) {
        return;
    }
    if (!result) {
        result = merged();
    }
    if (result) {
        scheduler_.events.result_updated(index_, *result);
    }
}

}  // namespace vml::job_parts
