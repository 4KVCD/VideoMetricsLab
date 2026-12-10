#include "vml/task_snapshot.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "job_parts.h"
#include "job_run.h"
#include "scheduler.h"
#include "vml/decoding_trust.h"
#include "vml/device.h"
#include "vml/gpu_decoders.h"
#include "vml/hardware_decoding.h"
#include "vml/python_text.h"
#include "vml/task_kinds.h"
#include "vml/task_plan.h"
#include "vml/video.h"

namespace vml::job_parts {

namespace {

// A task's metrics but those scored beside them (MetricTask::cpu_beside).
std::vector<std::string> own_keys(const MetricTask& task) {
    std::vector<std::string> keys;
    for (const std::string& key : task.metric_keys) {
        if (!contains(task.cpu_beside, key)) {
            keys.push_back(key);
        }
    }
    return keys;
}

}  // namespace

std::pair<std::vector<std::string>, std::vector<std::string>> JobRun::shown_keys(std::size_t task) const {
    const MetricTask& planned = plan_[task];
    std::vector<std::string> own = as_asked(own_keys(planned), job_.metric_keys);
    std::vector<std::string> beside = as_asked(planned.cpu_beside, job_.metric_keys);
    // HDR VMAF beside the GPU's VMAF scores its features on the GPU too (hdr_plan; only its pictures are converted
    // on the CPU), so it is shown with the GPU's metrics. In the CPU's task it stays there: that task waits for a
    // CPU slot, as the run line says.
    if (pool_of(task) == Device::gpu && job_.options.vmaf_on_gpu) {
        if (const auto hdr = std::find(beside.begin(), beside.end(), "vmaf_hdr"); hdr != beside.end()) {
            own.push_back(*hdr);
            beside.erase(hdr);
        }
    }
    return {std::move(own), std::move(beside)};
}

// Not one that failed on the GPU and the CPU did not take, nor one of a pass that is over, unless a later one has it.
bool JobRun::may_still_score(std::size_t task, const std::string& key) const {
    const TaskState& state = tasks_[task];
    if (!state.cpu_keys.empty()) {
        return contains(as_asked(state.cpu_keys, job_.metric_keys), key);
    }
    if (!state.phase || !state.passes) {
        return true;
    }
    const std::vector<std::vector<std::string>>& passes = *state.passes;
    const auto now = passes.begin() + std::min<std::ptrdiff_t>((*state.phase)[0] - 1, std::ssize(passes));
    const auto takes = [&key](const std::vector<std::string>& pass) { return contains(pass, key); };
    return std::any_of(now, passes.end(), takes) || std::none_of(passes.begin(), now, takes);
}

std::vector<std::string> JobRun::metrics_left(const std::vector<std::size_t>& tasks) const {
    std::vector<std::string> metrics;
    for (const std::size_t task : tasks) {
        if (tasks_[task].finished() || tasks_[task].error) {
            continue;  // its place is about to be free
        }
        const auto [own, beside] = shown_keys(task);
        for (const std::vector<std::string>& keys : {own, beside}) {
            const TaskSnapshot part = snapshot_of(task, plan_[task].kind, pool_of(task), keys);
            std::copy_if(keys.begin(), keys.end(), std::back_inserter(metrics),
                         [this, &part, task](const std::string& key) {
                             return !contains(part.done_keys, key) && may_still_score(task, key);
                         });
        }
    }
    return metrics;
}

std::vector<TaskSnapshot> JobRun::snapshots() const {
    std::vector<TaskSnapshot> found;
    for (std::size_t task = 0; task < tasks_.size(); ++task) {
        const auto [own, beside] = shown_keys(task);
        if (!beside.empty()) {
            // Shown as the CPU's task they were, with the GPU's progress.
            found.push_back(snapshot_of(task, TaskKind::ffmpeg, Device::cpu, beside));
            found.back().beside = true;
        }
        // The engine's pass is shown as the CPU route's task it is (TaskSnapshot::lane).
        const bool gpu_lane = pool_of(task) == Device::gpu && !plan_[task].engine_lane;
        found.push_back(snapshot_of(task, plan_[task].kind, gpu_lane ? Device::gpu : Device::cpu, own));
    }
    return found;
}

TaskSnapshot JobRun::snapshot_of(std::size_t task, TaskKind kind, Device lane,
                                 const std::vector<std::string>& keys) const {
    const MetricTask& planned = plan_[task];
    const TaskState& state = tasks_[task];
    TaskSnapshot snapshot;
    snapshot.kind = kind;
    snapshot.metric_keys = keys;
    snapshot.lane = lane;
    // `keys` name the metrics as the video asks for them (as_asked), the scorers by the keys they calculate: VMAF
    // YUV's U and V are VMAF YUV where only it is asked for.
    const auto add_shown = [&](std::vector<std::string>& shown, const std::string& key) {
        const std::string name = name_as_asked(key, job_.metric_keys);
        if (contains(keys, name) && !contains(shown, name)) {
            shown.push_back(name);
        }
    };
    for (const std::string& key : state.cpu_keys) {
        add_shown(snapshot.cpu_keys, key);
    }
    for (const std::string& key : state.gpu_keys) {
        add_shown(snapshot.gpu_keys, key);
    }
    // Before its scorer says where they run, those the plan sends to the GPU. Not once it has progress: on the
    // route through FFmpeg's filters no scorer says it, and they are calculated on the CPU.
    for (const std::string& key : planned.gpu_planned) {
        if (!state.progress && !contains(state.placed_keys, key) && !contains(state.cpu_keys, key)) {
            add_shown(snapshot.gpu_keys, key);
        }
    }
    snapshot.passes = state.passes.value_or(std::vector<std::vector<std::string>>{keys});
    snapshot.phase = state.phase;
    // Its metrics that have scores: all that it scored once it is done, or
    // those of its finished passes while it runs.
    const auto has_score = [&](const std::string& key) {
        if (state.result) {
            return state.result->has_metric(key);
        }
        if (state.perceptual) {
            return state.perceptual->metrics.has(key);
        }
        return planned.perceptual() &&
               std::any_of(pass_outputs_.begin(), pass_outputs_.end(), [&key, task](const auto& pass) {
                   return pass.first == task && pass.second.metrics.has(key);
               });
    };
    // A metric shown for the planes the task calculates (VMAF YUV for its U and V: it is made from them and VMAF
    // only once the video's passes are done, make_vmaf_yuv) has scores once they all have.
    const auto scored = [&](const std::string& key) {
        if (contains(planned.metric_keys, key)) {
            return has_score(key);
        }
        bool any = false;
        for (const std::string& plane : planned.metric_keys) {
            if (name_as_asked(plane, job_.metric_keys) == key) {
                if (!has_score(plane)) {
                    return false;
                }
                any = true;
            }
        }
        return any;
    };
    for (const std::string& key : keys) {
        if (scored(key)) {
            snapshot.done_keys.push_back(key);
        }
    }
    if (state.progress) {
        snapshot.current = state.progress->current;
        snapshot.total = state.progress->total;
        snapshot.expected = state.expected;
        snapshot.fps = state.progress->fps;
    }
    // A task the run's cancel stopped, or kept from finishing, is cancelled; one
    // stopped alone (JobScheduler::cancel_job: --video-timeout) failed, as its
    // video is reported (report_no_result).
    const bool run_cancelled = scheduler_.cancel.cancelled();
    const bool failed = state.error && !(run_cancelled && is_cancel(state.error));
    // Not taken by a lane yet, or to run again once the passes beside it have ended (gpu_retry_alone_status).
    const bool waits = state.wait || state.activity == Activity::waiting;
    snapshot.state = state.finished() ? TaskStatus::done
                     : failed         ? TaskStatus::failed
                     : run_cancelled  ? TaskStatus::cancelled
                     : waits          ? TaskStatus::waiting
                     : state.progress ? TaskStatus::running
                                      : TaskStatus::starting;
    snapshot.pass_counts = state.pass_counts;
    if (waits) {
        snapshot.waiting_for = pool_of(task);
    }
    if (state.wait) {
        snapshot.waiting_on = metrics_left(state.wait->tasks);
        snapshot.waiting_on_others = state.wait->by_others;
    }
    if (planned.perceptual() && planned.heavy_cpu && pool_of(task) == Device::gpu && state.cpu_keys.empty() &&
        !state.progress) {
        std::copy_if(keys.begin(), keys.end(), std::back_inserter(snapshot.cpu_planned), is_vship_or_cpu);
    }
    snapshot.activity = state.activity;
    snapshot.activity_progress = state.activity_progress;
    const bool restarts_some =
        state.restarting.empty() || std::any_of(state.restarting.begin(), state.restarting.end(), [&](const auto& key) {
            return contains(keys, name_as_asked(key, job_.metric_keys));
        });
    if (state.restart != Restart::none && restarts_some) {
        snapshot.restart = state.restart;
        for (const std::string& key : state.restarting) {
            add_shown(snapshot.restarting, key);
        }
        for (const std::string& key : state.to_cpu) {
            add_shown(snapshot.to_cpu, key);
        }
    }
    snapshot.note = state.note;
    snapshot.decode = shown_decoding(state);
    return snapshot;
}

// A task's plan as its decoder line shows it. vvdec-vulkan is not one of FFmpeg's decoders, so a plan has nothing for
// a video it decodes: each VVC video is marked here instead, for the line alone.
std::optional<HardwareDecoding> JobRun::shown_decoding(const TaskState& state) const {
    std::optional<HardwareDecoding> shown = state.decode;
    if (!shown || !state.on_vvdec_vulkan || vvdec_turned_off()) {
        return shown;
    }
    if (ascii_lower(job_.source_info.codec_name) == "vvc") {
        shown->source = std::string(vvdec_decoder);
    }
    if (ascii_lower(job_.distorted_info.codec_name) == "vvc") {
        shown->distorted = std::string(vvdec_decoder);
    }
    return shown;
}

// Why the task's shown plan left each video it did in software: the run's own reasons, given as it made its plan
// from the videos as it scores them (decoding_why_status); else, for a video its plan put on the GPU, which the GPU's
// decoding failing then took off it, or where it gave none (GPU decoding off, a resolution test, whose test video is
// decoded from the source), the reasons found here.
SoftwareDecodingWhy JobRun::decode_why(const TaskState& state, const std::optional<HardwareDecoding>& shown) const {
    if (!shown) {
        return {};
    }
    const VideoInfo& test = options_.resample_test ? job_.source_info : job_.distorted_info;
    SoftwareDecodingWhy why =
        software_decoding_why(shown, job_.source_info, test, options_.gpu_decode, gpu_decoding_distrusted());
    if (!shown->source && !state.plan_why.source.empty()) {
        why.source = state.plan_why.source;
    }
    if (!shown->distorted && !state.plan_why.distorted.empty()) {
        why.distorted = state.plan_why.distorted;
    }
    return why;
}

}  // namespace vml::job_parts
