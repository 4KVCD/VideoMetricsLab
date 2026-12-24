// Routing and fallback orchestration for SSIMULACRA2, Butteraugli, and CVVDP (vship_run.h):
// Vship-fast on GPU -> stock Vship 5.1.2 -> CPU, plus decoder/input retries.

#include "vml/vship_run.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <optional>
#include <set>

#include "vship_run_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/crop_detect.h"
#include "vml/decode_fallback.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_checks.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/run_again.h"
#include "vml/run_status.h"
#include "vml/size_changes.h"

namespace vml {

using namespace vship_parts;

namespace {

std::string label_of(const std::string& key) { return std::string(metric_definition(key).label); }

// Joins unique failure reasons for `keys` with "; ".
std::string reasons_of(const PerceptualFailures& failures, const std::vector<std::string>& keys) {
    std::vector<std::string> reasons;
    for (const std::string& key : keys) {
        const std::string* found = failure_of(failures, key);
        const std::string reason(found != nullptr ? without_full_stop(*found) : std::string_view());
        if (!reason.empty() && std::find(reasons.begin(), reasons.end(), reason) == reasons.end()) {
            reasons.push_back(reason);
        }
    }
    return join(reasons, "; ");
}

// Merges scores and updated failure reasons from a retry pass into `output`.
void take_second_run(PerceptualTaskOutput& output, const PerceptualTaskOutput& again,
                     const std::vector<std::string>& keys) {
    for (const std::string& key : keys) {
        if (again.metrics.has(key)) {
            output.metrics.copy_from(again.metrics, key);
            std::erase_if(output.failures, [&key](const auto& failure) { return failure.first == key; });
        } else if (const std::string* reason = failure_of(again.failures, key)) {
            set_failure(output.failures, key, *reason);
        }
    }
    output.compared_frame_count = std::max(output.compared_frame_count, again.compared_frame_count);
}

// Orchestrates perceptual metrics across Vship-fast, stock Vship 5.1.2, and CPU fallback.
class MetricRouting {
public:
    MetricRouting(const PerceptualRequest& request, const std::vector<std::string>& keys, bool together,
                  const PerceptualHooks& hooks, const CancelToken& cancel, const PerceptualRoutes& routes)
        : request_(request), keys_(keys), together_(together), hooks_(hooks), cancel_(cancel), routes_(routes) {
        for (const std::string& key : keys) {
            (request.device_of(key) == Device::gpu ? gpu_ : cpu_).push_back(key);
            if (is_vship_only(key)) {
                gpu_only_.push_back(key);
            } else {
                retryable_.push_back(key);  // metrics that can fall back to CPU
            }
        }
    }

    PerceptualTaskOutput run() {
        // CPU-only tasks skip Vship probing and avoid touching the GPU.
        if (gpu_.empty()) {
            return on_cpu(cpu_, {}, std::nullopt);
        }
        // Select GPU device; stock Vship 5.1.2 only falls back to CPU if it fails.
        const auto [device, reason] = routes_.find_gpu(request_.options.vship_build, cancel_);
        if (!device) {
            return without_gpu(reason);
        }
        device_ = *device;
        if (device_->build == VshipBuild::stock && !device_->fast_failure.empty() && hooks_.on_status) {
            // Vship-fast failed its probe on this GPU while stock Vship 5.1.2 passed;
            // notify the UI that the slower stock fallback is being used.
            hooks_.on_status({.text = "VideoMetricsLab's own Vship could not use the GPU (" + device_->fast_failure +
                                      "); calculating " + metric_labels(gpu_, " and ") +
                                      " with stock Vship\xE2\x80\xA6",
                              .kind = StatusKind::gpu_perceptual_failed,
                              .backup = BackupUsed{Backup::gpu_another_way, gpu_,
                                                   std::string(without_full_stop(device_->fast_failure))}});
        }
        const CropPair crops = routes_.find_crops(request_, hooks_.on_status, cancel_);
        refuse_too_small(request_, keys_, crops);  // reject undersized frames before any GPU/CPU work
        PerceptualTaskOutput gpu_output;
        try {
            gpu_output = run_gpu_alone_if_shared(crops);
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                // Do not fall back on run-ending errors (e.g. truncated video would fail
                // on CPU too, after wasting much more time).
                throw;
            }
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            return after_vship_fast_failure(error, crops);
        }
        return after_gpu(std::move(gpu_output), crops, true);
    }

private:
    // Runs GPU metrics; if any fail while sharing the GPU with other tasks, retries them
    // alone on the GPU first before falling back to stock Vship or CPU (so concurrency
    // never silently alters scores).
    PerceptualTaskOutput run_gpu_alone_if_shared(const CropPair& crops) {
        // Track reported pass count so any solo retry numbers its passes after completed ones.
        int passes_reported = 0;
        PerceptualHooks counted = hooks_;
        counted.on_pass = [&passes_reported, report = hooks_.on_pass](int number, int count,
                                                              const std::vector<std::string>& keys) {
            passes_reported = count;
            if (report) {
                report(number, count, keys);
            }
        };
        PerceptualTaskOutput output;
        try {
            output = routes_.run_gpu(request_, gpu_, *device_, crops, together_, counted, cancel_);
        } catch (const std::exception& error) {
            const std::vector<std::string> again = taken_at_the_size(gpu_, crops);
            if (ends_the_run(error) || cancel_.cancelled() || again.empty() ||
                !retry_alone_on_gpu(cancel_, again, hooks_.on_status)) {
                throw;
            }
            logger.warning("Vship's metrics failed on the GPU beside other GPU tasks; running them again alone: " +
                           std::string(error.what()));
            return routes_.run_gpu(request_, gpu_, *device_, crops, together_, hooks_, cancel_);
        }
        std::vector<std::string> failed;
        std::copy_if(gpu_.begin(), gpu_.end(), std::back_inserter(failed),
                     [&output](const std::string& key) { return failure_of(output.failures, key) != nullptr; });
        failed = taken_at_the_size(failed, crops);
        if (failed.empty() || !retry_alone_on_gpu(cancel_, failed, hooks_.on_status)) {
            return output;
        }
        logger.warning("Vship's " + metric_labels(failed, " and ") +
                       " failed on the GPU beside other GPU tasks; running them again alone");
        PerceptualHooks after = hooks_;
        after.on_pass = [before = passes_reported, report = hooks_.on_pass](int number, int count,
                                                                   const std::vector<std::string>& keys) {
            if (report) {
                report(before + number, before + count, keys);
            }
        };
        PerceptualTaskOutput again;
        try {
            again = routes_.run_gpu(request_, failed, *device_, crops, together_, after, cancel_);
        } catch (const std::exception& error) {
            if (ends_the_run(error) || cancel_.cancelled()) {
                throw;
            }
            return output;  // keep original failures for downstream fallbacks in after_gpu()
        }
        take_second_run(output, again, failed);
        return output;
    }

    // ------------------------------------------------------------ CPU execution

    // CPU metrics in a task sample the same frames. Share decoding and publish them together.
    // Retry separately on scorer failure so the other metric can still finish.
    PerceptualTaskOutput run_on_cpu(const std::vector<std::string>& keys, const std::optional<CropPair>& crops) {
        if (keys.size() >= 2) {
            if (hooks_.on_pass) {
                hooks_.on_pass(1, 1, keys);
            }
            std::optional<PerceptualTaskOutput> shared;
            try {
                shared = routes_.run_cpu(request_, keys, crops, hooks_.on_progress, hooks_.on_status, cancel_);
            } catch (const VideoSizeChanged&) {
                throw;
            } catch (const std::exception& error) {
                if (cancel_.cancelled()) {
                    throw Cancelled();
                }
                if (ends_the_run(error)) {
                    throw;
                }
                logger.warning(std::string("Retrying CPU metrics separately: ") + error.what());
            }
            if (shared) {
                if (hooks_.on_pass_done && !shared->metrics.empty()) {
                    hooks_.on_pass_done(*shared);
                }
                return std::move(*shared);
            }
        }
        PerceptualTaskOutput all;
        std::exception_ptr first_error;
        PartsInSequence passes(hooks_.on_progress, static_cast<int>(keys.size()));
        for (std::size_t number = 0; number < keys.size(); ++number) {
            PerceptualTaskOutput output;
            try {
                const std::vector<std::string> pass{keys[number]};
                if (hooks_.on_pass) {
                    hooks_.on_pass(static_cast<int>(number) + 1, static_cast<int>(keys.size()), pass);
                }
                output = routes_.run_cpu(request_, pass, crops, passes.next(), hooks_.on_status, cancel_);
            } catch (const VideoSizeChanged&) {
                throw;  // retry whole task with uniform scaling applied
            } catch (const std::exception& error) {
                if (cancel_.cancelled()) {
                    throw Cancelled();
                }
                logger.error(label_of(keys[number]) + " on the CPU failed: " + error.what());
                first_error = first_error ? first_error : std::current_exception();
                // Run-ending errors apply to all remaining metrics in this task.
                const std::size_t failed = ends_the_run(error) ? keys.size() : number + 1;
                for (std::size_t key = number; key < failed; ++key) {
                    set_failure(all.failures, keys[key], error.what());
                }
                number = failed - 1;
                continue;
            }
            if (all.metrics.empty()) {
                all.source_crop = output.source_crop;
                all.distorted_crop = output.distorted_crop;
                all.compared_frame_count = output.compared_frame_count;
            }
            all.metrics.add_all(output.metrics);
            for (const auto& [key, reason] : output.failures) {
                set_failure(all.failures, key, reason);
            }
            if (hooks_.on_pass_done && !output.metrics.empty()) {
                hooks_.on_pass_done(output);
            }
        }
        if (all.metrics.empty() && first_error) {
            std::rethrow_exception(first_error);
        }
        return all;
    }

    // Notifies hooks_.on_cpu before starting CPU scoring.
    void announce_cpu(const std::vector<std::string>& handed) {
        if (hooks_.on_cpu && !handed.empty()) {
            hooks_.on_cpu(handed);
        }
    }

    // Runs `keys` on the CPU and merges any pre-existing `failures` into the output.
    PerceptualTaskOutput on_cpu(const std::vector<std::string>& keys, const PerceptualFailures& failures,
                                const std::optional<CropPair>& crops) {
        announce_cpu(keys);
        PerceptualTaskOutput output = run_on_cpu(keys, crops);
        for (const auto& [key, reason] : failures) {
            set_failure(output.failures, key, reason);
        }
        return output;
    }

    // ------------------------------------------------------------ GPU unavailable / failure

    // Builds failure entries for GPU-only metrics (CVVDP), or throws PerceptualRunError if
    // no CPU-retryable metrics remain. Only blames the GPU when `no_gpu` is true, since a
    // failed GPU pass may be caused by an unrelated input issue (e.g. mismatched frame rates).
    PerceptualFailures gpu_only_failed(const std::string& reason, bool no_gpu,
                                       const PerceptualFailures* reasons = nullptr) {
        PerceptualFailures messages;
        std::string lines;
        for (const std::string& key : gpu_only_) {
            const std::string* found = reasons != nullptr ? failure_of(*reasons, key) : nullptr;
            const std::string& own = found != nullptr ? *found : reason;
            const std::string message = no_gpu ? label_of(key) + " needs a GPU that Vship can use, and could not use one: " + own
                                               : label_of(key) + " could not be calculated: " + own;
            set_failure(messages, key, message);
            lines += (lines.empty() ? "" : "\n") + message;
        }
        if (retryable_.empty()) {
            throw PerceptualRunError(lines);
        }
        return messages;
    }

    // Falls back to CPU when no usable GPU is found, marking BackupUsed if a GPU probe failed.
    PerceptualTaskOutput without_gpu(const std::string& reason) {
        const PerceptualFailures failures = gpu_only_.empty() ? PerceptualFailures{} : gpu_only_failed(reason, true);
        if (hooks_.on_status) {
            const bool failed = routes_.gpu_check_failed && routes_.gpu_check_failed(request_.options.vship_build);
            RunStatus status{.text = "Vship GPU unavailable (" + reason + "); using CPU reference metrics\xE2\x80\xA6",
                             .restart = Restart::no_gpu,
                             .restarting = retryable_,
                             .to_cpu = retryable_};
            if (failed) {
                status.kind = StatusKind::gpu_perceptual_failed;
                status.backup =
                    BackupUsed{Backup::cpu_without_gpu, retryable_, std::string(without_full_stop(reason))};
            }
            hooks_.on_status(status);
        }
        return on_cpu(retryable_, failures, std::nullopt);
    }

    // ------------------------------------------------------------ Stock Vship 5.1.2 fallback

    // Filters `keys` to metrics eligible for stock Vship 5.1.2 retry (bundled, not already
    // running on 5.1.2, and not refused at this resolution by size_refusals()).
    std::vector<std::string> for_vship51(const std::vector<std::string>& keys, const CropPair& crops) const {
        if (!routes_.run_vship51 || keys.empty() || device_->build != VshipBuild::fast) {
            return {};
        }
        return taken_at_the_size(keys, crops);
    }

    // Returns the subset of `keys` accepted by the GPU at the compared resolution.
    std::vector<std::string> taken_at_the_size(const std::vector<std::string>& keys, const CropPair& crops) const {
        const PerceptualFailures refused = size_refusals(request_, keys, *device_, crops.first, crops.second);
        std::vector<std::string> taken;
        std::copy_if(keys.begin(), keys.end(), std::back_inserter(taken),
                     [&refused](const std::string& key) { return failure_of(refused, key) == nullptr; });
        return taken;
    }

    // Handles a whole-task Vship-fast failure: retries with stock Vship 5.1.2 if available,
    // otherwise falls back to CPU.
    PerceptualTaskOutput after_vship_fast_failure(const std::exception& error, const CropPair& crops) {
        forget_gpu_checks();  // invalidate cached GPU probe so it re-checks next launch
        const std::vector<std::string> keys = for_vship51(gpu_, crops);
        if (keys.empty()) {
            return after_gpu_failure(error, crops);
        }
        logger.warning("Vship-fast failed (" + std::string(error.what()) + "); calculating " +
                       metric_labels(keys, ", ") + " with Vship 5.1.2");
        if (hooks_.on_status) {
            const std::string why(without_full_stop(error.what()));
            hooks_.on_status({.text = "VideoMetricsLab's own Vship failed (" + why + "); calculating " +
                                      metric_labels(keys, " and ") + " with stock Vship\xE2\x80\xA6",
                              .kind = StatusKind::gpu_perceptual_failed,
                              .restart = Restart::gpu_error,
                              .restarting = keys,
                              .backup = BackupUsed{Backup::gpu_another_way, keys, why}});
        }
        PerceptualTaskOutput output;
        try {
            output = routes_.run_vship51(request_, keys, *device_, crops, together_, hooks_, cancel_);
        } catch (const std::exception& again) {
            if (ends_the_run(again)) {
                throw;
            }
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            return after_gpu_failure(again, crops);
        }
        // Preserve Vship-fast's failure reason for any metric not retried on 5.1.2.
        const auto* passes = dynamic_cast<const VshipPassesFailedError*>(&error);
        for (const std::string& key : gpu_) {
            if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
                const std::string* own = passes != nullptr ? failure_of(passes->failures(), key) : nullptr;
                set_failure(output.failures, key, own != nullptr ? *own : std::string(error.what()));
            }
        }
        return after_gpu(std::move(output), crops, false);
    }

    // ------------------------------------------------------------ CPU fallback after GPU failure

    // Falls back all retryable metrics to CPU after the GPU task fails.
    PerceptualTaskOutput after_gpu_failure(const std::exception& error, const CropPair& crops) {
        forget_gpu_checks();  // invalidate cached GPU probe so it re-checks next launch
        const auto* passes = dynamic_cast<const VshipPassesFailedError*>(&error);
        const PerceptualFailures failures =
            gpu_only_.empty() ? PerceptualFailures{}
                              : gpu_only_failed(error.what(), false, passes != nullptr ? &passes->failures() : nullptr);
        if (hooks_.on_status) {
            const std::string why(without_full_stop(error.what()));
            hooks_.on_status({.text = "Vship GPU compute failed (" + why + "); using CPU reference metrics\xE2\x80\xA6",
                              .kind = StatusKind::gpu_perceptual_failed,
                              .restart = Restart::gpu_error,
                              .restarting = retryable_,
                              .to_cpu = retryable_,
                              .backup = BackupUsed{Backup::cpu_after_gpu_error, retryable_, why}});
        }
        // Run all retryable metrics on CPU using the already-detected crops.
        return on_cpu(retryable_, failures, crops);
    }

    // ------------------------------------------------------------ Post-GPU retries and merge

    // Retries individual metrics that failed under Vship-fast using stock Vship 5.1.2
    // (including CVVDP) and merges their results into `gpu_output`.
    void retry_with_vship51(PerceptualTaskOutput& gpu_output, const CropPair& crops) {
        std::vector<std::string> failed;
        for (const std::string& key : gpu_) {
            if (failure_of(gpu_output.failures, key) != nullptr) {
                failed.push_back(key);
            }
        }
        const std::vector<std::string> keys = for_vship51(failed, crops);
        if (keys.empty()) {
            return;
        }
        logger.warning(metric_labels(keys, ", ") + " failed with Vship-fast; calculating it with Vship 5.1.2");
        if (hooks_.on_status) {
            hooks_.on_status(
                {.text = metric_labels(keys, " and ") + " failed on the GPU; calculating it with stock Vship\xE2\x80\xA6",
                 .kind = StatusKind::gpu_perceptual_failed,
                 .restart = Restart::gpu_error,
                 .restarting = keys,
                              .backup = BackupUsed{Backup::gpu_another_way, keys, reasons_of(gpu_output.failures, keys)}});
        }
        PerceptualTaskOutput again;
        try {
            again = routes_.run_vship51(request_, keys, *device_, crops, together_, hooks_, cancel_);
        } catch (const Cancelled&) {
            throw;
        } catch (const ComparisonCutShortError&) {
            throw;
        } catch (const VideoSizeChanged&) {
            throw;
        } catch (const FilmGrainRefusal& refusal) {
            // Film-grain refusal is final; do not retry on CPU, keep any Vship-fast scores.
            for (const std::string& key : keys) {
                set_failure(gpu_output.failures, key, refusal.what());
                refused_.insert(key);
            }
            return;
        } catch (const std::exception& error) {
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            logger.error("Vship 5.1.2 failed too: " + std::string(error.what()));
            const auto* passes = dynamic_cast<const VshipPassesFailedError*>(&error);
            for (const std::string& key : keys) {
                const std::string* own = passes != nullptr ? failure_of(passes->failures(), key) : nullptr;
                set_failure(gpu_output.failures, key, own != nullptr ? *own : std::string(error.what()));
            }
            return;
        }
        take_second_run(gpu_output, again, keys);
    }

    // Retries any failed GPU metrics (via 5.1.2 if requested, then CPU), runs any
    // CPU-assigned metrics, and merges GPU and CPU outputs.
    PerceptualTaskOutput after_gpu(PerceptualTaskOutput gpu_output, const CropPair& crops, bool vship51_next) {
        if (std::any_of(gpu_.begin(), gpu_.end(), [&](const std::string& key) {
                return failure_of(gpu_output.failures, key) != nullptr && !refused_.contains(key);
            })) {
            forget_gpu_checks();  // invalidate cached GPU probe after a non-refusal GPU failure
        }
        if (vship51_next) {
            retry_with_vship51(gpu_output, crops);
        }
        // Queue non-CVVDP GPU failures for CPU retry regardless of video length.
        PerceptualFailures failures = gpu_output.failures;
        std::vector<std::string> gpu_failed;
        for (const std::string& key : gpu_) {
            if (!is_vship_only(key) && failure_of(failures, key) != nullptr && !refused_.contains(key)) {
                gpu_failed.push_back(key);
            }
        }
        // Keep GPU failure reasons so a subsequent CPU failure still reports the original GPU error.
        PerceptualFailures gpu_reasons;
        for (const std::string& key : gpu_failed) {
            gpu_reasons.emplace_back(key, *failure_of(failures, key));
            std::erase_if(failures, [&key](const auto& failure) { return failure.first == key; });
        }
        std::vector<std::string> cpu_keys = cpu_;
        append(cpu_keys, gpu_failed);
        if (cpu_keys.empty()) {
            gpu_output.failures = failures;
            return gpu_output;
        }
        announce_cpu(cpu_keys);
        if (hooks_.on_status && gpu_failed.empty()) {
            hooks_.on_status({"Calculating the selected perceptual metrics on the CPU\xE2\x80\xA6"});
        } else if (hooks_.on_status) {
            hooks_.on_status(
                {.text = metric_labels(gpu_failed, " and ") + " failed on the GPU; calculating it on the CPU\xE2\x80\xA6",
                 .kind = StatusKind::gpu_perceptual_failed,
                 .restart = Restart::gpu_error,
                 .restarting = gpu_failed,
                              .to_cpu = gpu_failed,
                              .backup = BackupUsed{Backup::cpu_after_gpu_error, gpu_failed, reasons_of(gpu_reasons, gpu_failed)}});
        }
        // Prepends the original GPU failure reason if this metric fell back from GPU.
        const auto failed_on_cpu = [&gpu_reasons](const std::string& key, const std::string& reason) {
            const std::string* gpu_reason = failure_of(gpu_reasons, key);
            return gpu_reason != nullptr
                       ? "GPU scoring failed (" + std::string(without_full_stop(*gpu_reason)) +
                             "); the CPU retry failed too: " + reason
                       : reason;
        };
        // Preserve completed GPU scores if the CPU stage fails (e.g. keep CVVDP if CPU errors).
        PerceptualTaskOutput cpu_output;
        try {
            cpu_output = run_on_cpu(cpu_keys, crops);
        } catch (const Cancelled&) {
            throw;
        } catch (const VideoSizeChanged&) {
            throw;  // retry whole task with uniform scaling applied
        } catch (const FilmGrainRefusal& refusal) {
            // Film-grain refusal is final for CPU metrics; keep any GPU scores.
            if (gpu_output.metrics.empty()) {
                throw;
            }
            for (const std::string& key : cpu_keys) {
                set_failure(failures, key, failed_on_cpu(key, refusal.what()));
            }
            gpu_output.failures = failures;
            return gpu_output;
        } catch (const std::exception& error) {
            if (cancel_.cancelled()) {
                throw Cancelled();
            }
            if (gpu_output.metrics.empty()) {
                if (dynamic_cast<const ComparisonCutShortError*>(&error) != nullptr) {
                    throw;  // video truncation is an input error: report directly
                }
                if (!gpu_reasons.empty()) {
                    throw PerceptualRunError(failed_on_cpu(cpu_keys.back(), error.what()));
                }
                throw;
            }
            for (const std::string& key : cpu_keys) {
                set_failure(failures, key, failed_on_cpu(key, error.what()));
            }
            gpu_output.failures = failures;
            return gpu_output;
        }
        for (const auto& [key, reason] : cpu_output.failures) {
            set_failure(failures, key, failed_on_cpu(key, reason));
        }
        return combined(gpu_output, cpu_output, failures);
    }

    // Merges GPU and CPU results, keeping each metric's own frame list (GPU and CPU
    // pipelines can stop 1 frame apart on slightly mismatched video lengths).
    PerceptualTaskOutput combined(const PerceptualTaskOutput& gpu_output, const PerceptualTaskOutput& cpu_output,
                                  const PerceptualFailures& failures) const {
        PerceptualTaskOutput output{{}, gpu_output.source_crop, gpu_output.distorted_crop,
                                    std::max(gpu_output.compared_frame_count, cpu_output.compared_frame_count),
                                    failures};
        for (const std::string& key : keys_) {
            if (failure_of(failures, key) != nullptr) {
                continue;
            }
            const MetricResultSet& found = gpu_output.metrics.has(key) ? gpu_output.metrics : cpu_output.metrics;
            if (const FrameMetricResult* frame = found.frame(key)) {
                output.metrics.add(*frame);
            } else if (const SequenceMetricResult* sequence = found.sequence(key)) {
                output.metrics.add(*sequence);
            } else {
                throw PerceptualRunError("Selected backend did not produce " + key + ".");
            }
        }
        return output;
    }

    const PerceptualRequest& request_;
    const std::vector<std::string>& keys_;
    bool together_;
    const PerceptualHooks& hooks_;
    const CancelToken& cancel_;
    const PerceptualRoutes& routes_;
    std::optional<VshipDevice> device_;   // selected Vship GPU device
    std::vector<std::string> gpu_;        // metrics assigned to GPU
    std::vector<std::string> cpu_;        // metrics assigned to CPU
    std::vector<std::string> gpu_only_;   // GPU-only metrics (CVVDP)
    std::vector<std::string> retryable_;  // metrics eligible for CPU fallback
    std::set<std::string> refused_;       // metrics refused due to film grain (no further retries)
};

// Tracks whether a task's scores may have been affected by an untrusted GPU decoder.
// In-app decoders validate every frame, whereas FFmpeg GPU decoding and shared black-bar
// previews do not.
class ScoresOrigin {
public:
    ScoresOrigin(const PerceptualRequest& request, const PerceptualRoutes& routes, const StatusCallback& on_status)
        : request_(request), routes_(routes), on_status_(on_status) {}

    // Wraps `hooks` to record FFmpeg GPU decode usage and completed pass crops.
    PerceptualHooks watching(const PerceptualHooks& hooks) {
        PerceptualHooks watched = hooks;
        watched.on_status = [this, tell = hooks.on_status](const RunStatus& status) {
            if (status.kind == StatusKind::ffmpeg_gpu_decoding) {
                ffmpeg_on_gpu_ = ffmpeg_on_gpu_ || (status.decoding && status.decoding->uses_gpu());
            }
            if (tell) {
                tell(status);
            }
        };
        watched.on_pass_done = [this, tell = hooks.on_pass_done](const PerceptualTaskOutput& output) {
            take(output);
            if (tell) {
                tell(output);
            }
        };
        return watched;
    }

    void take(const PerceptualTaskOutput& output) { crops_ = CropPair{output.source_crop, output.distorted_crop}; }

    // Resets tracked state when the task restarts.
    void forget() {
        ffmpeg_on_gpu_ = false;
        crops_.reset();
    }

    // Returns true if existing scores (or crops) may have come from a faulty GPU decoder.
    bool may_be_wrong() const {
        return ffmpeg_on_gpu_ || !crops_ || (detects_black_bars(request_.options.crop_mode) && !crops_found_again());
    }

private:
    // Re-runs black-bar detection on CPU to check whether the cached crop still matches
    // (runs without cancellation because discarding hours of valid scores is costly).
    bool crops_found_again() const {
        forget_crop_answer(request_.source);
        forget_crop_answer(request_.distorted);
        try {
            return routes_.find_crops(request_, on_status_, CancelToken()) == crops_;
        } catch (const std::exception&) {
            return false;  // let the restarted task report the crop-detection error
        }
    }

    const PerceptualRequest& request_;
    const PerceptualRoutes& routes_;
    const StatusCallback& on_status_;
    bool ffmpeg_on_gpu_ = false;     // true if any scoring pass used FFmpeg GPU decoding
    std::optional<CropPair> crops_;  // crops used by completed passes so far
};

}  // namespace

PerceptualTaskOutput run_perceptual_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                         bool together, const PerceptualHooks& hooks, const CancelToken& cancel,
                                         const PerceptualRoutes& routes) {
    PerceptualRequest scored = request;
    if (scored.options.resample_test) {
        // Use the resolution test's configured scaler (matching resample_test_run).
        scored.options.scale_algorithm = scored.options.resample_test->scaler;
        if (scored.source.scaled_to) {
            throw PerceptualRunError(size_change_in_resample_test);
        }
    }
    SizeChangeMarks marks(scored.source, scored.distorted);
    // True if this task's passes or black-bar detection may rely on GPU decoding.
    const auto from_gpu = [&scored] {
        return scored.options.gpu_decode &&
               (detects_black_bars(scored.options.crop_mode) ||
                plan_hardware_decoding(scored.environment.decoding, scored.options.gpu_vendor, scored.source,
                                       scored.distorted)
                    .uses_gpu());
    };
    ScoresOrigin origin(scored, routes, hooks.on_status);
    const PerceptualHooks watched = origin.watching(hooks);
    const DistrustedDecoding task{
        .from_gpu = from_gpu,
        // If GPU decoding becomes distrusted mid-run, switch to CPU decoding and clear cached crops.
        .to_cpu =
            [&scored, &hooks](const std::string& reason, Restart restart) {
                scored.options.gpu_decode = false;
                forget_crop_answer(scored.source);
                forget_crop_answer(scored.distorted);
                if (hooks.on_status) {
                    hooks.on_status(gpu_decoding_off_status(reason, restart));
                }
            },
        .on_size_change =
            [&](const VideoSizeChanged& changed) {
                cancel.throw_if_cancelled();  // do not restart after cancellation
                if (scored.options.resample_test) {
                    throw PerceptualRunError(size_change_in_resample_test);
                }
                const std::optional<std::string> found = marks.after(changed, scored.options.scale_algorithm);
                if (!found) {
                    throw PerceptualRunError(size_change_unfixed);
                }
                if (hooks.on_status) {
                    hooks.on_status(decoding_again_status(*found));
                }
            },
        .may_be_wrong = [&origin] { return origin.may_be_wrong(); },
        .drop_scores = hooks.on_scores_dropped,
    };
    PerceptualTaskOutput output = rescored_on_cpu_if_distrusted(
        [&] {
            origin.forget();
            PerceptualTaskOutput scores = MetricRouting(scored, keys, together, watched, cancel, routes).run();
            origin.take(scores);
            return scores;
        },
        task, cancel);
    marks.finished();
    return output;
}

PerceptualTaskOutput remade_vship_pass(const std::function<PerceptualTaskOutput(bool native)>& attempt,
                                       const StatusCallback& on_status, const CancelToken& cancel, bool native_first,
                                       const std::function<bool(bool gpu_wrong)>& to_the_cpu) {
    bool native = native_first;
    bool input_retried = false;
    std::set<std::string> retried_without;  // Vulkan decoders already disabled for retry
    while (true) {
        try {
            return attempt(native);
        } catch (const VshipInputError& error) {
            // Retry transient input errors once before falling back to stock Vship 5.1.2
            // (which produces different scores).
            if (input_retried || cancel.cancelled()) {
                throw;
            }
            logger.warning(std::string("Vship pass: ") + error.what() + " It is made again.");
            if (on_status) {
                on_status({"Reading the videos failed (" + std::string(without_full_stop(error.what())) +
                               "); trying again\xE2\x80\xA6",
                           StatusKind::step, Activity::none, Restart::read_problem});
            }
            input_retried = true;
        } catch (const SeekRefused& error) {
            turn_off_range_seek(error.what());
        } catch (const GpuDecodeFailedError& error) {
            if (!native || retried_without.contains(error.backend())) {
                throw VshipUnavailableError(error.what());
            }
            if (decodes_with_vulkan(error.backend())) {
                // Disable this Vulkan decoder for the run and retry on CPU while keeping
                // the peer video's decoder unchanged.
                fall_back_to_the_cpu(error, "the Vship pass", logger, on_status);
                retried_without.insert(error.backend());
                continue;
            }
            if (to_the_cpu && error.kind() != DecodeFailure::timestamps_repeat && to_the_cpu(error.gpu_decoder())) {
                say_decoded_on_the_cpu(error, "the Vship pass", logger, on_status);
                distrust_failed_decoder(error, on_status);
                continue;
            }
            // Retry via FFmpeg decoding (VVC still uses in-app VVdeC). Repeated-timestamp
            // errors do not globally disable app decoding here; later Vship passes still
            // check timestamps_repeat_early() before opening.
            fall_back_to_ffmpeg(error, "Decoding in the Vship pass failed", logger, on_status);
            distrust_failed_decoder(error, on_status);
            native = false;
        }
    }
}

}  // namespace vml
