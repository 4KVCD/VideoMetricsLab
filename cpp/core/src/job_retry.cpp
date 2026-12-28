// Attempt transitions run under JobRun's mutex. Only decoder replacement
// retires the entire task. Pass restarts keep prior placement and timings.
#include "job_run.h"

#include <algorithm>
#include <exception>
#include <mutex>
#include <utility>

#include "job_parts.h"
#include "scheduler.h"
#include "vml/cancel.h"
#include "vml/decoding_trust.h"
#include "vml/metrics.h"
#include "vml/options.h"

namespace vml::job_parts {

// Both kinds withdraw the same provisional set, including derived metrics.
// Only a decoder change discards the entire task and removes its failure.
void JobRun::reset_attempt(std::size_t task, Restart reason) {
    auto& state = tasks_[task];
    const bool replacing = reason == Restart::other_decoder;
    // Snapshot derived scores before detaching their inputs from the old task.
    const auto before = state.result && !state.result->metric_results.empty() ? merged() : std::nullopt;
    MetricResultSet own = before ? std::move(state.result->metric_results) : MetricResultSet{};
    if (replacing) {
        TaskState fresh;
        fresh.timings = std::move(state.timings);
        state = std::move(fresh);
        std::erase(failed_, task);
    } else {
        state.result.reset();
        begin_anew(task);
        state.on_cpu = false;
    }
    tell_state([&](StateWriter& video) { video.starts_afresh(task, reason, replacing); });
    if (!replacing) {
        send_state();
    }
    if (!before) {
        return;
    }

    auto now = merged();
    const bool restore = now && std::ranges::any_of(own.keys(), [&](const auto& key) { return now->has_metric(key); });
    for (const std::string& key : before->metric_results.keys()) {
        if (!own.has(key) && (!now || !now->has_metric(key))) {
            own.copy_from(before->metric_results, key);  // Also withdraw derived metrics (e.g. VMAF YUV).
        }
    }
    logger.info(name() + ": " + metric_labels(own.keys(), " and ") + " withdrawn: their pictures may have been wrong");
    if (scheduler_.events.scores_withdrawn) {
        scheduler_.events.scores_withdrawn(index_, own);
    }
    if (restore) {
        send_result_so_far(std::move(now));  // A previously cached score is visible again.
    }
}

// Called under mutex_, after a task ends or once on cancellation. Never
// requeue cancelled work, even when the same check invalidates several tasks.
bool JobRun::retire_suspect_results(std::optional<std::size_t> ended) {
    if (!gpu_decoding_distrusted()) {
        return false;
    }
    // The ending task can itself be replaced. Keep its crops, not its result.
    // Resolution tests deliberately represent a single crop in different ways.
    std::optional<CropPair> crops;
    if (ended && detects_black_bars(job_.options.crop_mode) && !job_.options.resample_test) {
        if (const auto& result = tasks_[*ended].result) {
            crops.emplace(result->source_crop, result->distorted_crop);
        }
    }
    bool queued = false;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        TaskState& state = tasks_[task];
        if (!state.ended() || !state.result || state.right_pictures) {
            continue;
        }
        const bool other_crop = crops && *crops != CropPair{state.result->source_crop, state.result->distorted_crop};
        if (!state.ffmpeg_gpu_decoding && !other_crop) {
            continue;
        }
        reset_attempt(task, Restart::other_decoder);
        if (ended) {
            logger.info(name() + ": " + task_name(task) + " are made again with the videos decoded on the CPU");
            state.right_pictures = true;  // The replacement uses CPU decoding. Never retry it twice.
            queue_again(task);
            queued = true;
        } else {
            state.error = std::make_exception_ptr(Cancelled());
            failed_.push_back(task);
            tell_state([&](StateWriter& video) {
                video.ends(task, [this, task](const std::string& key) { return metric_end(task, key); });
            });
        }
    }
    if (ended) {
        tasks_[*ended].right_pictures = true;
    }
    if (queued) {
        send_state();
    }
    return queued;
}

void JobRun::begin_anew(std::size_t task) {
    TaskState& state = tasks_[task];
    close_pass(task, "failed");
    state.named = false;
    state.counts = false;
    state.counted = 0;
    open_pass(task, plan_[task].metric_keys);
}

}  // namespace vml::job_parts
