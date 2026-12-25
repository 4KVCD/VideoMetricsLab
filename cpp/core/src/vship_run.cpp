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
#include "vml/direct_builtin.h"
#include "vml/run_errors.h"
#include "vml/threads.h"

namespace vml {

using namespace vship_parts;

namespace vship_parts {

// Reference-timeline end frame of the paired videos, accounting for alignment leads.
long long pair_frames(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted) {
    return std::max(0LL, options.pair_leads().pairs_end(source.estimated_frame_count(),
                                                        distorted.estimated_frame_count()));
}

// ------------------------------------------------------------------- Task execution

// Returns per-metric refusal reasons for any metric in `keys` exceeding `device`'s resolution cap.
MetricFailures size_refusals(const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                 const VshipDevice& device, const std::optional<CropBox>& source_crop,
                                 const std::optional<CropBox>& distorted_crop) {
    const std::pair<int, int> size =
        vship_scaled_sizes(request.source, request.distorted, request.options.scale_direction, source_crop,
                           distorted_crop)
            .first;
    MetricFailures refused;
    for (const std::string& key : keys) {
        // Check CVVDP against its display-resized resolution so 1080p on a 4K display
        // still respects Intel's GPU pixel limit.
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

// Executes one task's Vship metrics across one or more passes, with solo retries on shared failure.
class VshipTask {
public:
    VshipTask(const DirectMetricRequest& request, const std::vector<std::string>& keys, const VshipDevice& device,
              const CropPair& crops, bool together, const DirectTaskHooks& hooks, const CancelToken& cancel,
              VshipBuild build, const PassMaker& make_pass)
        : request_(with_resample_test_video(request, crops.first)),
          keys_(keys),
          device_(device),
          source_crop_(crops.first),
          distorted_crop_(crops.second),
          together_(together),
          hooks_(hooks),
          cancel_(cancel),
          build_(build),
          make_pass_(make_pass) {}

    DirectTaskOutput run() {
        const MetricFailures refused = refused_for_size();
        if (!refused.empty()) {
            return run_without(refused);
        }
        return run_passes();
    }

private:
    MetricFailures refused_for_size() const {
        return size_refusals(request_, keys_, device_, source_crop_, distorted_crop_);
    }

    // Runs remaining metrics not in `refused`, attaching the refusal reasons to the final result or error.
    DirectTaskOutput run_without(const MetricFailures& refused) {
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
        DirectTaskOutput output;
        try {
            output = run_vship_task(request_, keys, device_, {source_crop_, distorted_crop_}, together_, hooks_,
                                    cancel_, build_, make_pass_);
        } catch (const VshipPassesFailedError& error) {
            // Merge refused metrics' reasons with the failures from the remaining metrics.
            MetricFailures reasons = error.failures();
            for (const auto& [key, reason] : refused) {
                set_failure(reasons, key, reason);
            }
            throw VshipPassesFailedError(error.what(), reasons);
        } catch (const std::exception& error) {
            if (ends_the_run(error)) {
                throw;
            }
            MetricFailures reasons;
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

    DirectTaskOutput run_pass(const std::vector<std::string>& keys, const ProgressCallback& progress) const {
        const PassPlan plan{keys,
                            device_,
                            source_crop_,
                            distorted_crop_,
                            request_.options.gpu_decode
                                ? plan_hardware_decoding(request_.environment.decoding, request_.options.gpu_vendor,
                                                         request_.source, request_.distorted)
                                : HardwareDecoding{},
                            build_};
        if (hooks_.on_status && request_.options.gpu_decode) {
            hooks_.on_status(decoding_why_status(plan.decoding, request_.source, request_.distorted));
        }
        return make_pass_(request_, plan, progress, hooks_.on_status, cancel_);
    }

    // Runs grouped passes from vship_passes(), then retries any metric that failed in a shared
    // pass in its own solo pass (shared passes save decodes but use more VRAM).
    DirectTaskOutput run_passes() {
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
        return DirectTaskOutput{metrics_, source_crop_, distorted_crop_, frames_, failures_};
    }

    // Retries metrics that failed in a shared pass one-by-one, numbered after `passes_before`.
    void retry_alone(const std::vector<std::string>& shared, int passes_before) {
        const std::string labels = metric_labels(shared, " and ");
        logger.warning(labels + " failed in the GPU pass shared with the other metrics; calculating " +
                       (shared.size() == 1 ? "it in a pass of its own" : "them in a pass of their own"));
        if (hooks_.on_status) {
            hooks_.on_status({.text = labels + " failed in the shared GPU pass; calculating " +
                                      (shared.size() == 1 ? "it" : "each") + " in a pass of its own\xE2\x80\xA6",
                              .restart = Restart::gpu_error,
                              .restarting = shared});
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
        append(errors_, failed_before);  // Keep retry errors ahead of original shared-pass errors.
    }

    // Runs `passes` sequentially (numbered from `first + 1` of `count`), collecting scores and failures.
    void run_groups(const std::vector<std::vector<std::string>>& passes, int first, int count) {
        for (std::size_t offset = 0; offset < passes.size(); ++offset) {
            const int number = first + static_cast<int>(offset);
            const std::vector<std::string>& group = passes[offset];
            if (hooks_.on_status && count > 1) {
                hooks_.on_status({"GPU metric " + std::to_string(number + 1) + "/" + std::to_string(count) + ": " +
                                  metric_labels(group, " + ")});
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
            DirectTaskOutput output;
            try {
                output = run_pass(group, progress);
            } catch (const std::exception& error) {
                if (ends_the_run(error)) {
                    throw;  // Fatal input error; retrying other passes or CPU would fail identically.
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

    // Maps one pass's progress into cumulative task progress (`done` already completed, `left`
    // equal-length passes remaining including this one) so retries stay monotonic.
    ProgressCallback pass_progress(std::size_t slot, long long done, int left) {
        return [this, slot, done, left](long long current, long long total) {
            reached_[slot] = current;
            hooks_.on_progress(done + current, total > 0 ? done + left * total : 0);
        };
    }

    const DirectMetricRequest request_;
    std::vector<std::string> keys_;
    const VshipDevice& device_;
    std::optional<CropBox> source_crop_;
    std::optional<CropBox> distorted_crop_;
    bool together_;
    const DirectTaskHooks& hooks_;
    const CancelToken& cancel_;
    VshipBuild build_;
    const PassMaker& make_pass_;
    MetricResultSet metrics_;
    MetricFailures failures_;
    std::vector<std::exception_ptr> errors_;
    long long frames_ = 0;
    std::vector<long long> reached_;
};

}  // namespace

DirectTaskOutput vship_parts::run_vship_task(const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                                 const VshipDevice& device, const CropPair& crops, bool together,
                                                 const DirectTaskHooks& hooks, const CancelToken& cancel,
                                                 VshipBuild build, const PassMaker& make_pass) {
    return VshipTask(request, keys, device, crops, together, hooks, cancel, build, make_pass).run();
}

// ----------------------------------------------------------------- Public API

bool is_vship_metric(std::string_view key) {
    return scorer_of(key) == MetricScorer::vship_or_cpu || is_vship_only(key);
}

bool is_direct_metric(std::string_view key) {
    return scorer_of(key) == MetricScorer::structural || is_vship_metric(key);
}

bool is_vship_only(std::string_view key) { return scorer_of(key) == MetricScorer::vship_only; }

VshipRanges vship_ranges(const VmafOptions& options, const VideoInfo& source, const VideoInfo& distorted, int step,
                         const std::vector<std::string>& keys) {
    // Apply alignment leads in reference frame coordinates (with_leads).
    const Leads leads = options.pair_leads();
    const ComparedRange compared = options.compared_range();
    const bool looks_around =
        std::ranges::any_of(keys, [](const std::string& key) { return metric_definition(key).looks_around; });
    FrameRange pass = frame_range(compared, source.fps, step, looks_around);
    FrameRange cvvdp = pass;
    if (std::ranges::find(keys, "cvvdp") != keys.end() && !compared.in_seconds()) {
        // CVVDP requires whole seconds; union its rounded-second range into the pass decode range.
        cvvdp = frame_range(cvvdp_seconds(compared, source.fps, source.estimated_frame_count(),
                                          distorted.estimated_frame_count(), leads),
                            source.fps, step, true);
        pass = union_of(pass, cvvdp);
    }
    return {with_leads(pass, leads, step), with_leads(cvvdp, leads, step)};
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
    // Group metrics sharing the same subsampling step, preserving order of first appearance.
    std::vector<int> steps;
    for (const std::string& key : keys) {
        const int step = metric_subsample_step(key, n_subsample);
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

DirectTaskRoutes app_direct_routes() {
    DirectTaskRoutes routes;
    routes.find_gpu = [](VshipBuild build, const CancelToken& cancel) {
        forget_failed_vship_probe();
        return detect_vship_device(build, cancel);
    };
    routes.gpu_check_failed = vship_check_failed;
    routes.find_crops = [](const DirectMetricRequest& request, const StatusCallback& on_status,
                           const CancelToken& cancel) {
        return direct_metric_crops(request, on_status, cancel);
    };
    routes.run_gpu = [](const DirectMetricRequest& request, const std::vector<std::string>& keys,
                        const VshipDevice& device, const CropPair& crops, bool together, const DirectTaskHooks& hooks,
                        const CancelToken& cancel) {
        return run_vship_task(request, keys, device, crops, together, hooks, cancel, device.build);
    };
    if (vship_build_bundled(VshipBuild::stock)) {
        routes.run_vship51 = [](const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                const VshipDevice& device, const CropPair& crops, bool together,
                                const DirectTaskHooks& hooks, const CancelToken& cancel) {
            return run_vship_task(request, keys, device, crops, together, hooks, cancel, VshipBuild::stock);
        };
    }
    routes.run_cpu = [](const DirectMetricRequest& request, const std::vector<std::string>& keys,
                        const std::optional<CropPair>& crops, const ProgressCallback& on_progress,
                        const StatusCallback& on_status, const CancelToken& cancel) {
        return run_direct_builtin_task(request, keys, crops, on_progress, on_status, cancel);
    };
    return routes;
}

}  // namespace vml
