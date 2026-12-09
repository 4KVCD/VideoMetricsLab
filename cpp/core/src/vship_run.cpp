#include "vml/vship_run.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>

#include "vship_run_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/perceptual_cpu.h"
#include "vml/run_errors.h"
#include "vml/threads.h"

namespace vml {

using namespace vship_parts;

namespace {

const std::vector<std::string> vship_metrics{"ssimulacra2", "butteraugli", "cvvdp"};

// The source's and the test video's leads (frame_range.h's with_leads); none where the test video is resampled.
std::pair<long long, long long> leads(const VmafOptions& options) {
    if (options.resample_test) {
        return {0, 0};
    }
    return {std::max(0LL, options.source_lead_frames), std::max(0LL, options.test_lead_frames)};
}

}  // namespace

namespace vship_parts {

// Where the pairs end in the reference's frames: the test video's end moved by the leads.
long long pair_frames(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted) {
    const auto [source_lead, test_lead] = leads(options);
    return std::max(0LL, std::min(source.estimated_frame_count(),
                                  distorted.estimated_frame_count() - test_lead + source_lead));
}

// ------------------------------------------------------------------- a task

// The metrics of `keys` that `device` does not calculate at the size the
// videos are compared at (size_refusal), each with the reason.
PerceptualFailures size_refusals(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                 const VshipDevice& device, const std::optional<CropBox>& source_crop,
                                 const std::optional<CropBox>& distorted_crop) {
    const std::pair<int, int> size =
        vship_scaled_sizes(request.source, request.distorted, request.options.scale_direction, source_crop,
                           distorted_crop)
            .first;
    PerceptualFailures refused;
    for (const std::string& key : keys) {
        // CVVDP set to fill the display is calculated at the display's size,
        // so a 1080p comparison on a 4K display would otherwise get through
        // at the size that hangs Intel's GPU.
        const std::optional<std::pair<int, int>> computed =
            key == "cvvdp" ? std::optional(cvvdp_computed_size(
                                 size, CvvdpSettings::from_parameters(nlohmann::json(request.cvvdp.parameters()))))
                           : std::nullopt;
        if (const std::optional<std::string> reason = size_refusal(device, key, size, computed)) {
            set_failure(refused, key, *reason);
        }
    }
    return refused;
}

}  // namespace vship_parts

namespace {

// Scores one task's Vship metrics, in one pass or several (the Python app's
// _VshipTask).
class VshipTask {
public:
    // `build`: on stock Vship 5.1.2, the fallback, rather than the build found;
    // always on a device only 5.1.2 found.
    VshipTask(const PerceptualRequest& request, const std::vector<std::string>& keys, const VshipDevice& device,
              const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop,
              bool together, const PerceptualHooks& hooks, const CancelToken& cancel,
              std::optional<VshipBuild> build = std::nullopt)
        : request_(with_resample_test_video(request, source_crop)),
          keys_(keys),
          device_(device),
          source_crop_(source_crop),
          distorted_crop_(distorted_crop),
          together_(together),
          hooks_(hooks),
          cancel_(cancel),
          build_(build.value_or(device.build)) {}

    PerceptualTaskOutput run() {
        const PerceptualFailures refused = refused_for_size();
        if (!refused.empty()) {
            return run_without(refused);
        }
        if (keys_.size() <= 1) {
            if (hooks_.on_pass) {
                hooks_.on_pass(1, 1, keys_);
            }
            return run_pass(keys_, hooks_.on_progress);
        }
        return run_passes();
    }

private:
    PerceptualFailures refused_for_size() const {
        return size_refusals(request_, keys_, device_, source_crop_, distorted_crop_);
    }

    // Scores the metrics not `refused`, which are reported as failed with
    // their reasons.
    PerceptualTaskOutput run_without(const PerceptualFailures& refused) {
        for (const auto& [key, reason] : refused) {
            logger.warning(std::string(metric_definition(key).label) + " not started: " + reason);
        }
        std::vector<std::string> keys;
        for (const std::string& key : keys_) {
            if (failure_of(refused, key) == nullptr) {
                keys.push_back(key);
            }
        }
        if (keys.empty()) {
            throw VshipPassesFailedError(refused.front().second, refused);
        }
        PerceptualTaskOutput output;
        try {
            output = VshipTask(request_, keys, device_, source_crop_, distorted_crop_, together_, hooks_, cancel_,
                               build_)
                         .run();
        } catch (const ComparisonCutShortError&) {
            throw;
        } catch (const VshipPassesFailedError& error) {
            // The others failed too. Each keeps its own reason.
            PerceptualFailures reasons = error.failures();
            for (const auto& [key, reason] : refused) {
                set_failure(reasons, key, reason);
            }
            throw VshipPassesFailedError(error.what(), reasons);
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                throw;
            }
            PerceptualFailures reasons;
            for (const std::string& key : keys) {
                set_failure(reasons, key, error.what());
            }
            for (const auto& [key, reason] : refused) {
                set_failure(reasons, key, reason);
            }
            throw VshipPassesFailedError(error.what(), reasons);
        }
        for (const auto& [key, reason] : refused) {
            set_failure(output.failures, key, reason);
        }
        return output;
    }

    PerceptualTaskOutput run_pass(const std::vector<std::string>& keys, const ProgressCallback& progress) const {
        // On a Mac every video VideoToolbox decodes, 8-bit ones too: the
        // pass is slower than its decoding (MacGpuDecoding).
        const PassPlan plan{keys,
                            device_,
                            source_crop_,
                            distorted_crop_,
                            request_.options.gpu_decode
                                ? plan_hardware_decoding(request_.environment.decoding, request_.options.gpu_vendor,
                                                         request_.source, request_.distorted, MacGpuDecoding::on)
                                : HardwareDecoding{},
                            build_};
        if (hooks_.on_status && request_.options.gpu_decode) {
            hooks_.on_status(
                decoding_why_status(plan.decoding, request_.source, request_.distorted, MacGpuDecoding::on));
        }
        return run_vship_pass(request_, plan, progress, hooks_.on_status, cancel_);
    }

    // Scores the metrics in the passes vship_passes groups them into, then
    // each metric that failed in a shared pass in a pass of its own. They
    // share one pass only when Settings > GPU metrics says so: it decodes
    // each video once for all of them, which is faster only on a very
    // powerful GPU, and takes far more of the GPU's memory.
    PerceptualTaskOutput run_passes() {
        const std::vector<std::vector<std::string>> passes =
            vship_passes(keys_, request_.options.n_subsample, together_);
        run_groups(passes, 0, static_cast<int>(passes.size()));
        std::vector<std::string> shared;
        for (const std::vector<std::string>& group : passes) {
            if (group.size() > 1) {
                for (const std::string& key : group) {
                    if (failure_of(failures_, key) != nullptr) {
                        shared.push_back(key);
                    }
                }
            }
        }
        if (!shared.empty()) {
            retry_alone(shared, static_cast<int>(passes.size()));
        }
        if (metrics_.empty()) {
            if (errors_.empty()) {
                throw VshipUnavailableError("Vship produced no scores.");
            }
            throw VshipPassesFailedError(message_of(errors_.front()), failures_);
        }
        return PerceptualTaskOutput{metrics_, source_crop_, distorted_crop_, frames_, failures_};
    }

    // Scores each metric that failed in a shared pass in a pass of its own,
    // numbered after the `passes_before` passes.
    void retry_alone(const std::vector<std::string>& shared, int passes_before) {
        const std::string labels = metric_labels(shared, " and ");
        logger.warning(labels + " failed in the GPU pass shared with the other metrics; calculating " +
                       (shared.size() == 1 ? "it in a pass of its own" : "them in a pass of their own"));
        if (hooks_.on_status) {
            hooks_.on_status({labels + " failed in the shared GPU pass; calculating " +
                              (shared.size() == 1 ? "it" : "each") + " in a pass of its own\xE2\x80\xA6"});
        }
        for (const std::string& key : shared) {
            std::erase_if(failures_, [&key](const auto& failure) { return failure.first == key; });
        }
        std::vector<std::exception_ptr> failed_before;
        failed_before.swap(errors_);
        std::vector<std::vector<std::string>> alone;
        for (const std::string& key : shared) {
            alone.push_back({key});
        }
        run_groups(alone, passes_before, passes_before + static_cast<int>(shared.size()));
        append(errors_, failed_before);  // the retries' own first
    }

    // Runs `passes` as passes first + 1 onwards of `count`, keeping each
    // one's scores, or its error as each of its metrics' failure.
    void run_groups(const std::vector<std::vector<std::string>>& passes, int first, int count) {
        for (std::size_t offset = 0; offset < passes.size(); ++offset) {
            const int number = first + static_cast<int>(offset);
            const std::vector<std::string>& group = passes[offset];
            if (hooks_.on_status && count > 1) {
                hooks_.on_status({"GPU metric " + std::to_string(number + 1) + "/" + std::to_string(count) + ": " +
                                      metric_labels(group, " + "),
                                  StatusKind::gpu_pass});
            }
            if (hooks_.on_pass) {
                hooks_.on_pass(number + 1, count, group);
            }
            reached_.push_back(0);
            ProgressCallback progress;
            if (hooks_.on_progress) {
                long long done = 0;
                for (const long long reached : reached_) {
                    done += reached;
                }
                progress = pass_progress(reached_.size() - 1, done, count - number);
            }
            PerceptualTaskOutput output;
            try {
                output = run_pass(group, progress);
            } catch (const ComparisonCutShortError&) {
                // A video that ends early is cut short for every metric: the
                // file's fault, the same in each pass and on the CPU.
                throw;
            } catch (const std::exception& error) {
                if (ends_the_run(error)) {
                    throw;  // the same in every pass and on the CPU
                }
                if (cancel_.cancelled()) {
                    throw Cancelled();
                }
                logger.error("GPU metric " + std::to_string(number + 1) + "/" + std::to_string(count) + " (" +
                             metric_labels(group, " + ") + ") failed: " + error.what());
                errors_.push_back(std::current_exception());
                for (const std::string& key : group) {
                    set_failure(failures_, key, error.what());
                }
                continue;
            }
            metrics_.add_all(output.metrics);
            for (const auto& [key, reason] : output.failures) {
                set_failure(failures_, key, reason);
            }
            frames_ = std::max(frames_, output.compared_frame_count);
            if (hooks_.on_pass_done && !output.metrics.empty()) {
                hooks_.on_pass_done(output);
            }
        }
    }

    // Reports a pass's progress as the task's: after `done` units of the
    // passes before it, with `left` passes of its length to go, this one
    // included (they score the same frames). A retry's count follows the
    // passes before it, so the task never goes from 100% back to 0%.
    ProgressCallback pass_progress(std::size_t slot, long long done, int left) {
        return [this, slot, done, left](long long current, long long total, double fps) {
            reached_[slot] = current;
            hooks_.on_progress(done + current, done + left * total, fps);
        };
    }

    const PerceptualRequest request_;
    std::vector<std::string> keys_;
    const VshipDevice& device_;
    std::optional<CropBox> source_crop_;
    std::optional<CropBox> distorted_crop_;
    bool together_;
    const PerceptualHooks& hooks_;
    const CancelToken& cancel_;
    VshipBuild build_;
    MetricResultSet metrics_;
    PerceptualFailures failures_;
    std::vector<std::exception_ptr> errors_;
    long long frames_ = 0;
    std::vector<long long> reached_;
};

}  // namespace

// ----------------------------------------------------------------- public

bool is_perceptual_metric(std::string_view key) {
    return std::find(vship_metrics.begin(), vship_metrics.end(), key) != vship_metrics.end();
}

VshipRanges vship_ranges(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted, int step,
                         bool with_cvvdp) {
    // Each video's lead (frame_range.h's with_leads): the frames stay the reference's, the test video's moved by the
    // leads.
    const auto [source_lead, test_lead] = leads(options);
    const ComparedRange compared = options.compared_range();
    // CVVDP looks at the frames before the one it scores.
    FrameRange pass = frame_range(compared, source.fps, step, with_cvvdp);
    FrameRange cvvdp = pass;
    if (with_cvvdp && !compared.in_seconds()) {
        // CVVDP scores whole seconds: those nearest a range of frames, decoded with the frames the others compare.
        cvvdp = frame_range(cvvdp_seconds(compared, source.fps, pair_frames(options, source, distorted)), source.fps,
                            step, true);
        pass = union_of(pass, cvvdp);
    }
    return {with_leads(pass, source_lead, test_lead, step), with_leads(cvvdp, source_lead, test_lead, step)};
}

std::vector<std::vector<std::string>> vship_passes(const std::vector<std::string>& keys, int n_subsample,
                                                   bool together) {
    std::vector<std::vector<std::string>> passes;
    if (!together) {
        for (const std::string& key : keys) {
            passes.push_back({key});
        }
        return passes;
    }
    // One per set of frames scored, in the order each set first appears.
    std::vector<int> steps;
    for (const std::string& key : keys) {
        const int step = perceptual_step(key, n_subsample);
        const auto at = std::find(steps.begin(), steps.end(), step);
        if (at == steps.end()) {
            steps.push_back(step);
            passes.push_back({key});
        } else {
            passes[static_cast<std::size_t>(at - steps.begin())].push_back(key);
        }
    }
    return passes;
}

PerceptualRoutes app_perceptual_routes() {
    PerceptualRoutes routes;
    routes.find_gpu = [](VshipBuild build, const CancelToken& cancel) {
        forget_failed_vship_probe();
        return detect_vship_device(build, cancel);
    };
    routes.gpu_check_failed = vship_check_failed;
    routes.find_crops = [](const PerceptualRequest& request, const StatusCallback& on_status,
                           const CancelToken& cancel) {
        return perceptual_crops(request, on_status, cancel);
    };
    routes.run_gpu = [](const PerceptualRequest& request, const std::vector<std::string>& keys,
                        const VshipDevice& device, const CropPair& crops, bool together, const PerceptualHooks& hooks,
                        const CancelToken& cancel) {
        return VshipTask(request, keys, device, crops.first, crops.second, together, hooks, cancel).run();
    };
    if (vship_build_bundled(VshipBuild::stock)) {
        routes.run_vship51 = [](const PerceptualRequest& request, const std::vector<std::string>& keys,
                                const VshipDevice& device, const CropPair& crops, bool together,
                                const PerceptualHooks& hooks, const CancelToken& cancel) {
            return VshipTask(request, keys, device, crops.first, crops.second, together, hooks, cancel,
                             VshipBuild::stock)
                .run();
        };
    }
    routes.run_cpu = [](const PerceptualRequest& request, const std::vector<std::string>& keys,
                        const std::optional<CropPair>& crops, const ProgressCallback& on_progress,
                        const StatusCallback& on_status, const CancelToken& cancel) {
        return run_cpu_perceptual_task(request, keys, crops, on_progress, on_status, cancel);
    };
    return routes;
}

}  // namespace vml
