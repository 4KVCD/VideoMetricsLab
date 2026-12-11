// Where each of a task's SSIMULACRA2, Butteraugli and CVVDP is calculated
// (vship_run.h): Vship-fast on the GPU, stock Vship 5.1.2 for what it
// fails, the CPU for what that fails too; the passes made again where
// decoding failed.

#include "vml/vship_run.h"

#include <algorithm>
#include <atomic>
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
#include "vml/size_changes.h"

namespace vml {

using namespace vship_parts;

namespace {

std::string label_of(const std::string& key) { return std::string(metric_definition(key).label); }

// Why `keys` failed, each reason once: "out of memory; the device was lost".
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

// Calculates a task's SSIMULACRA2, Butteraugli and CVVDP each where it is
// set to run (the Python app's _MetricRouting). What Vship-fast fails on the
// GPU is calculated again with stock Vship 5.1.2 where it is bundled, and
// what that fails too moves to the CPU, whatever the video's length.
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
                retryable_.push_back(key);  // what may be calculated on the CPU
            }
        }
    }

    PerceptualTaskOutput run() {
        // A choice of the CPU alone does not probe Vship or touch a GPU.
        if (gpu_.empty()) {
            return on_cpu(cpu_, {}, std::nullopt);
        }
        // The video's Vship build: stock Vship 5.1.2's device runs every
        // metric on 5.1.2, as one only 5.1.2 found for Vship-fast does, and
        // has nothing to fall back to but the CPU.
        const auto [device, reason] = routes_.find_gpu(request_.options.vship_build, cancel_);
        if (!device) {
            return without_gpu(reason);
        }
        device_ = *device;
        if (device_->build == VshipBuild::stock && !device_->fast_failure.empty() && hooks_.on_status) {
            // Vship-fast failed its check on this GPU, where stock Vship
            // 5.1.2 passed: a fallback, slower, said as the GPU's failures are.
            // The window names the builds "GPU" and "Vship Vulkan" (stock).
            hooks_.on_status({.text = "VideoMetricsLab's own Vship could not use the GPU (" + device_->fast_failure +
                                      "); calculating " + metric_labels(gpu_, " and ") +
                                      " with stock Vship\xE2\x80\xA6",
                              .kind = StatusKind::gpu_perceptual_failed,
                              .backup = BackupUsed{Backup::gpu_another_way, gpu_,
                                                   std::string(without_full_stop(device_->fast_failure))}});
        }
        const CropPair crops = routes_.find_crops(request_, hooks_.on_status, cancel_);
        refuse_too_small(request_, keys_, crops);  // before any GPU work; CPU metrics too
        PerceptualTaskOutput gpu_output;
        try {
            gpu_output = run_gpu_alone_if_shared(crops);
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                // Not retried with stock Vship or on the CPU: a video that ends early would stop as short there,
                // after hours instead of the GPU's minutes.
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
    // Vship-fast's run of the GPU's metrics. What fails while other GPU tasks run beside it (gpu_share.h) runs
    // once more on the GPU alone (gpu_retry_alone) before stock Vship or the CPU, whose scores differ: running side
    // by side must never change a score.
    PerceptualTaskOutput run_gpu_alone_if_shared(const CropPair& crops) {
        // The passes it reported (its last count): a retry of only the failed metrics is numbered after them, so that
        // the video's state keeps those done.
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
            return output;  // the first failures stand, for the fallbacks (after_gpu)
        }
        for (const std::string& key : failed) {
            if (again.metrics.has(key)) {
                output.metrics.copy_from(again.metrics, key);
                std::erase_if(output.failures, [&key](const auto& failure) { return failure.first == key; });
            } else if (const std::string* reason = failure_of(again.failures, key)) {
                set_failure(output.failures, key, *reason);
            }
        }
        output.compared_frame_count = std::max(output.compared_frame_count, again.compared_frame_count);
        return output;
    }

    // ------------------------------------------------------------ the CPU

    // Calculates `keys` on the CPU, each in a pass of its own: there SSIMULACRA2 and Butteraugli are each heavy in
    // CPU time and memory (2,345 and 2,478 MB at 4K on the Core Ultra 9 285K), and PCs without a GPU tend to have
    // little memory (plan_tasks keeps such metrics apart for the same reason). The task's progress runs over the
    // passes, the window is told of each, and each pass's scores are shown as soon as they are done.
    // One that fails leaves the others theirs, and is in the output's failures. Throws the first error where no pass
    // gives a score.
    PerceptualTaskOutput run_on_cpu(const std::vector<std::string>& keys, const std::optional<CropPair>& crops) {
        PerceptualTaskOutput all;
        std::exception_ptr first_error;
        std::atomic<long long> done{0};  // the passes' progress units so far, also of those that failed
        for (std::size_t number = 0; number < keys.size(); ++number) {
            PerceptualTaskOutput output;
            try {
                output = run_cpu_pass(keys, number, crops, done);
            } catch (const VideoSizeChanged&) {
                throw;  // the whole task is made again, the video scaled first
            } catch (const std::exception& error) {
                if (cancel_.cancelled()) {
                    throw Cancelled();
                }
                logger.error(label_of(keys[number]) + " on the CPU failed: " + error.what());
                first_error = first_error ? first_error : std::current_exception();
                // What no other route mends is the same in every pass after it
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

    // The pass of keys[number]: its progress units go on from the `done` of those before it, and are added to them.
    PerceptualTaskOutput run_cpu_pass(const std::vector<std::string>& keys, std::size_t number,
                                      const std::optional<CropPair>& crops, std::atomic<long long>& done) {
        const std::vector<std::string> pass{keys[number]};
        if (hooks_.on_pass) {
            hooks_.on_pass(static_cast<int>(number) + 1, static_cast<int>(keys.size()), pass);
        }
        ProgressCallback progress;
        if (hooks_.on_progress) {
            // The passes left, this one included, score as many frames as it does.
            progress = [this, before = done.load(), left = static_cast<long long>(keys.size() - number), &done](
                           long long current, long long total, double fps) {
                done = before + current;
                hooks_.on_progress(before + current, total > 0 ? before + left * total : 0, fps);
            };
        }
        return routes_.run_cpu(request_, pass, crops, progress, hooks_.on_status, cancel_);
    }

    // Reports the metrics the CPU is about to calculate (on_cpu).
    void announce_cpu(const std::vector<std::string>& handed) {
        if (hooks_.on_cpu && !handed.empty()) {
            hooks_.on_cpu(handed);
        }
    }

    // Calculates `keys` on the CPU, with `failures` added to the output.
    PerceptualTaskOutput on_cpu(const std::vector<std::string>& keys, const PerceptualFailures& failures,
                                const std::optional<CropPair>& crops) {
        announce_cpu(keys);
        PerceptualTaskOutput output = run_on_cpu(keys, crops);
        for (const auto& [key, reason] : failures) {
            set_failure(output.failures, key, reason);
        }
        return output;
    }

    // ------------------------------------------------------------ when the GPU cannot

    // The failures of the GPU-only metrics (CVVDP), or, when nothing else
    // was asked for, the PerceptualRunError with them. `no_gpu` means no
    // usable GPU was found. Otherwise the GPU pass itself failed, possibly
    // for a reason that has nothing to do with the GPU (the two videos'
    // frame rates differing, say), so the message does not blame the GPU,
    // which would send people looking for the wrong problem. `reasons` are
    // each metric's own, where the passes gave them.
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

    // Calculates on the CPU what can be, when no usable GPU was found: a
    // fallback, said as the GPU's failures are, where a check of the GPU
    // failed rather than finding none.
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

    // ------------------------------------------------------------ stock Vship 5.1.2

    // The metrics of `keys` that stock Vship 5.1.2 calculates again after
    // Vship-fast failed them: none where it is not bundled or is what failed
    // them (on a GPU only 5.1.2 found), and none refused for the size
    // compared at, which hung the GPU with it (size_refusal).
    std::vector<std::string> for_vship51(const std::vector<std::string>& keys, const CropPair& crops) const {
        if (!routes_.run_vship51 || keys.empty() || device_->build != VshipBuild::fast) {
            return {};
        }
        return taken_at_the_size(keys, crops);
    }

    // Those of `keys` that the GPU is given at the size compared at (size_refusal).
    std::vector<std::string> taken_at_the_size(const std::vector<std::string>& keys, const CropPair& crops) const {
        const PerceptualFailures refused = size_refusals(request_, keys, *device_, crops.first, crops.second);
        std::vector<std::string> taken;
        std::copy_if(keys.begin(), keys.end(), std::back_inserter(taken),
                     [&refused](const std::string& key) { return failure_of(refused, key) == nullptr; });
        return taken;
    }

    // After Vship-fast's task failed: its metrics again with stock Vship
    // 5.1.2, then on the CPU what that fails too (after_gpu); or, where Vship
    // 5.1.2 cannot take them or fails them all, on the CPU.
    PerceptualTaskOutput after_vship_fast_failure(const std::exception& error, const CropPair& crops) {
        forget_gpu_checks();  // the saved check said this GPU works: check it again next start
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
        // A metric not retried keeps Vship-fast's reason.
        const auto* passes = dynamic_cast<const VshipPassesFailedError*>(&error);
        for (const std::string& key : gpu_) {
            if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
                const std::string* own = passes != nullptr ? failure_of(passes->failures(), key) : nullptr;
                set_failure(output.failures, key, own != nullptr ? *own : std::string(error.what()));
            }
        }
        return after_gpu(std::move(output), crops, false);
    }

    // ------------------------------------------------------------ the CPU after the GPU

    // Calculates every metric that can be on the CPU after the GPU task
    // failed.
    PerceptualTaskOutput after_gpu_failure(const std::exception& error, const CropPair& crops) {
        forget_gpu_checks();  // the saved check said this GPU works: check it again next start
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
        // After a GPU failure, all metrics run together on the CPU, so that
        // the frames are extracted only once and the result stays whole.
        return on_cpu(retryable_, failures, crops);
    }

    // ------------------------------------------------------------ after the GPU task

    // A metric of Vship-fast's `gpu_output` that failed while the others
    // finished, calculated again with stock Vship 5.1.2, CVVDP too: its
    // scores join the output's, or its new reason replaces Vship-fast's.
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
            // Final for these metrics, which the CPU is not asked for
            // either (after_gpu); what Vship-fast scored stays.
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
        for (const std::string& key : keys) {
            if (again.metrics.has(key)) {
                gpu_output.metrics.copy_from(again.metrics, key);
                std::erase_if(gpu_output.failures, [&key](const auto& failure) { return failure.first == key; });
            } else if (const std::string* reason = failure_of(again.failures, key)) {
                set_failure(gpu_output.failures, key, *reason);
            }
        }
        gpu_output.compared_frame_count = std::max(gpu_output.compared_frame_count, again.compared_frame_count);
    }

    // Calculates the CPU's metrics once the GPU task is done, with any metric
    // that failed on the GPU (after Vship 5.1.2 too, with `vship51_next`),
    // and combines the two.
    PerceptualTaskOutput after_gpu(PerceptualTaskOutput gpu_output, const CropPair& crops, bool vship51_next) {
        if (std::any_of(gpu_.begin(), gpu_.end(), [&](const std::string& key) {
                return failure_of(gpu_output.failures, key) != nullptr && !refused_.contains(key);
            })) {
            forget_gpu_checks();  // a metric failed on the GPU: check it again next start
        }
        if (vship51_next) {
            retry_with_vship51(gpu_output, crops);
        }
        // A metric that failed on the GPU while the others finished is
        // retried on the CPU, as a failed pass is, whatever the video's length.
        PerceptualFailures failures = gpu_output.failures;
        std::vector<std::string> gpu_failed;
        for (const std::string& key : gpu_) {
            if (!is_vship_only(key) && failure_of(failures, key) != nullptr && !refused_.contains(key)) {
                gpu_failed.push_back(key);
            }
        }
        // Kept for the message if the CPU retry fails too: the GPU failure is
        // the first cause, and without it a GPU user would be sent to fix a
        // CPU tool.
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
        // A CPU failure's message, with the GPU failure first if there was one.
        const auto failed_on_cpu = [&gpu_reasons](const std::string& key, const std::string& reason) {
            const std::string* gpu_reason = failure_of(gpu_reasons, key);
            return gpu_reason != nullptr
                       ? "GPU scoring failed (" + std::string(without_full_stop(*gpu_reason)) +
                             "); the CPU retry failed too: " + reason
                       : reason;
        };
        // The GPU pass has finished, so a CPU failure from here on fails only
        // the CPU metrics, and does not throw away what the GPU scored (a
        // finished CVVDP pass lost to a missing libjxl tool, say). The
        // progress from here is a stage of its own, from 0 (on_cpu).
        PerceptualTaskOutput cpu_output;
        try {
            cpu_output = run_on_cpu(cpu_keys, crops);
        } catch (const Cancelled&) {
            throw;
        } catch (const VideoSizeChanged&) {
            throw;  // the whole task is made again, the video scaled first
        } catch (const FilmGrainRefusal& refusal) {
            // Final for the CPU's metrics, as any failure from here is.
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
                    throw;  // the video's fault, which no route mends: said as it is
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

    // The GPU's and the CPU's scores as one output. Each metric keeps its own
    // frames: Vship and the CPU tools can end a frame apart (each stops where
    // the shorter video's pictures do), so a difference must not throw the
    // CPU's finished scores away.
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
    std::optional<VshipDevice> device_;   // the GPU Vship runs on, once found
    std::vector<std::string> gpu_;        // the metrics set to run on the GPU
    std::vector<std::string> cpu_;        // the metrics set to run on the CPU
    std::vector<std::string> gpu_only_;   // the GPU's metrics that run on no CPU (CVVDP)
    std::vector<std::string> retryable_;  // the metrics the CPU can take over
    std::set<std::string> refused_;       // refused for the film grain: tried nowhere else
};

// Where a task's scores so far come from, for the case that the GPU's video decoding is found wrong as it runs. The
// app's own decoders check each picture: a pass of theirs that came to its end is right. FFmpeg's decoding on the GPU
// checks nothing, neither for a pass nor for the black bars' previews (another task's: one answer serves them all).
class ScoresOrigin {
public:
    ScoresOrigin(const PerceptualRequest& request, const PerceptualRoutes& routes, const StatusCallback& on_status)
        : request_(request), routes_(routes), on_status_(on_status) {}

    // `hooks`, with what they are told noted.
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

    // The task begins again.
    void forget() {
        ffmpeg_on_gpu_ = false;
        crops_.reset();
    }

    // Whether the scores may come from wrong pictures. With none yet, what stopped the task may.
    bool may_be_wrong() const {
        return ffmpeg_on_gpu_ || !crops_ || (detects_black_bars(request_.options.crop_mode) && !crops_found_again());
    }

private:
    // Whether the black bars are the same found from pictures decoded on the CPU. Some seconds, also after a Cancel:
    // the scores they decide about can be hours of work.
    bool crops_found_again() const {
        forget_crop_answer(request_.source);
        forget_crop_answer(request_.distorted);
        try {
            return routes_.find_crops(request_, on_status_, CancelToken()) == crops_;
        } catch (const std::exception&) {
            return false;  // said when the task, made again, looks for them
        }
    }

    const PerceptualRequest& request_;
    const PerceptualRoutes& routes_;
    const StatusCallback& on_status_;
    bool ffmpeg_on_gpu_ = false;     // it decoded a video on the GPU for a pass that gave scores
    std::optional<CropPair> crops_;  // of the scores so far
};

}  // namespace

PerceptualTaskOutput run_perceptual_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                         bool together, const PerceptualHooks& hooks, const CancelToken& cancel,
                                         const PerceptualRoutes& routes) {
    PerceptualRequest scored = request;
    if (scored.options.resample_test) {
        // Every scaling of the test with its own scaling algorithm, as resample_test_run's
        scored.options.scale_algorithm = scored.options.resample_test->scaler;
        if (scored.source.scaled_to) {
            throw PerceptualRunError(size_change_in_resample_test);
        }
    }
    SizeChangeMarks marks(scored.source, scored.distorted);
    // The task's scores may come from the GPU's pictures: its Vship passes decode where run_pass plans it, and its
    // black bars may be a box found from them (another task's)
    const auto from_gpu = [&scored] {
        return scored.options.gpu_decode &&
               (detects_black_bars(scored.options.crop_mode) ||
                plan_hardware_decoding(scored.environment.decoding, scored.options.gpu_vendor, scored.source,
                                       scored.distorted, MacGpuDecoding::on)
                    .uses_gpu());
    };
    ScoresOrigin origin(scored, routes, hooks.on_status);
    const PerceptualHooks watched = origin.watching(hooks);
    const DistrustedDecoding task{
        .from_gpu = from_gpu,
        // Where the GPU's video decoding was found wrong (as ffmpeg_run.cpp's run_vmaf): the task decodes on the CPU,
        // its black-bar answers found again, and the video is noted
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
                cancel.throw_if_cancelled();  // not made again after a Cancel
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
                                       const StatusCallback& on_status, const CancelToken& cancel, bool native_first) {
    bool native = native_first;
    bool input_retried = false;
    bool vvdec_retried = false;
    while (true) {
        try {
            return attempt(native);
        } catch (const VshipInputError& error) {
            // A failure of the input alone, such as an FFmpeg that ended
            // partway through a frame, may not come again; stock Vship 5.1.2
            // would read the same frames, and score them otherwise.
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
            if (!native || (error.backend() == vvdec_decoder && vvdec_retried)) {
                throw VshipUnavailableError(error.what());
            }
            if (error.backend() == vvdec_decoder) {
                // vvdec-vulkan failed: off for the run, and the pass made again with VVC decoded by the app's VVdeC
                // on the CPU and the other video by the decoder it had (the other GPU decoders stay trusted)
                fall_back_to_vvdec_cpu(error, "vvdec-vulkan failed in the Vship pass", logger, on_status);
                vvdec_retried = true;
                continue;
            }
            // The pass made again decodes the videos through FFmpeg (VVC with the app's VVdeC, open_stream). Unlike
            // the other passes, a decoder saying the packets repeat timestamps does not send the pair's later
            // passes to FFmpeg here (a later Vship pass still checks timestamps_repeat_early before it opens).
            fall_back_to_ffmpeg(error, "Decoding in the Vship pass failed", logger, on_status);
            distrust_failed_decoder(error, on_status);
            native = false;
        }
    }
}

}  // namespace vml
