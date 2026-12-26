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

void JobRun::drop_pass_scores(std::size_t task) {
    const std::lock_guard lock(mutex_);
    reset_attempt(task, Restart::none);
}

// Both kinds withdraw the same provisional set, including derived metrics.
// Only a decoder change discards the entire task and removes its failure.
void JobRun::reset_attempt(std::size_t task, Restart reason) {
    auto& state = tasks_[task];
    const bool replacing = reason == Restart::other_decoder;
    const auto before = state.result ? merged() : std::nullopt;
    MetricResultSet own;
    if (state.result) {
        own.add_all(state.result->metric_results);
    }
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
    withdraw(std::move(own), before);
}

void JobRun::withdraw(MetricResultSet own, const std::optional<ComparisonResult>& before) {
    if (own.empty()) {
        return;
    }
    const std::optional<ComparisonResult> now = merged();
    const std::vector<std::string> keys = own.keys();
    for (const std::string& key : before->metric_results.keys()) {
        if (!own.has(key) && (!now || !now->has_metric(key))) {
            own.copy_from(before->metric_results, key);  // Also withdraw derived metrics (e.g. VMAF YUV).
        }
    }
    logger.info(name() + ": " + metric_labels(own.keys(), " and ") + " withdrawn: their pictures may have been wrong");
    if (scheduler_.events.scores_withdrawn) {
        scheduler_.events.scores_withdrawn(index_, own);
    }
    if (now && std::any_of(keys.begin(), keys.end(), [&now](const std::string& key) { return now->has_metric(key); })) {
        send_result_so_far();  // Restore any prior cached score that now shows again.
    }
}

std::vector<std::size_t> JobRun::made_from_wrong_pictures(std::optional<std::size_t> ended) const {
    using Crops = std::pair<std::optional<CropBox>, std::optional<CropBox>>;
    const auto crops_of = [this](std::size_t task) -> std::optional<Crops> {
        const TaskState& state = tasks_[task];
        return state.result ? std::optional<Crops>({state.result->source_crop, state.result->distorted_crop})
                            : std::nullopt;
    };
    // Skip crop comparison for resolution tests (tasks represent its single crop differently).
    const bool bars_found = detects_black_bars(options_.crop_mode) && !options_.resample_test;
    const std::optional<Crops> found_since = bars_found && ended ? crops_of(*ended) : std::nullopt;
    std::vector<std::size_t> wrong;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        const TaskState& state = tasks_[task];
        const std::optional<Crops> crops = crops_of(task);  // nullopt if the task produced no scores.
        if ((state.finished() || state.error) && crops && !state.right_pictures &&
            (state.ffmpeg_gpu_decoding || (found_since && crops != found_since))) {
            wrong.push_back(task);
        }
    }
    return wrong;
}

void JobRun::forget_task(std::size_t task) { reset_attempt(task, Restart::other_decoder); }

bool JobRun::make_wrong_tasks_again(std::size_t ended) {
    if (!gpu_decoding_distrusted() || cancel_.cancelled()) {
        return false;
    }
    const std::vector<std::size_t> wrong = made_from_wrong_pictures(ended);
    tasks_[ended].right_pictures = true;  // Already validated by this check.
    for (const std::size_t task : wrong) {
        logger.info(name() + ": " + task_name(task) + " are made again with the videos decoded on the CPU");
        forget_task(task);
        tasks_[task].right_pictures = true;  // Re-run will use CPU decoding; do not retry a second time.
        again_.push_back(task);
        --finished_tasks_;
    }
    if (!wrong.empty()) {
        send_state();
    }
    return !wrong.empty();
}

void JobRun::begin_another_attempt(std::size_t task, const RunStatus& status) {
    const bool alone = status.kind == StatusKind::gpu_retry_alone;
    // Perceptual tasks signal CPU fallback via report_cpu() instead.
    const bool to_the_cpu = !plan_[task].is_direct() && status.restart == Restart::gpu_error && !status.to_cpu.empty();
    if (alone || to_the_cpu) {
        begin_anew(task);
    }
}

void JobRun::begin_anew(std::size_t task) {
    TaskState& state = tasks_[task];
    close_pass(task, "failed");
    state.named = false;
    state.counts = false;
    state.counted = 0;
    open_pass(task, plan_[task].metric_keys);
}

void JobRun::withdraw_cancelled_attempts() {
    if (gpu_decoding_distrusted() && cancel_.cancelled()) {
        // Do not re-run tainted tasks after cancel; mark them cancelled instead.
        for (const std::size_t wrong : made_from_wrong_pictures(std::nullopt)) {
            forget_task(wrong);
            tasks_[wrong].error = std::make_exception_ptr(Cancelled());
            failed_.push_back(wrong);
            tell_state([&](StateWriter& video) {
                video.ends(wrong, [this, wrong](const std::string& key) { return metric_end(wrong, key); });
            });
        }
    }
}

}  // namespace vml::job_parts
