// Preview the scheduler's initial pass placement without starting scoring workers.
#pragma once

#include <optional>
#include <set>
#include <sstream>
#include <string>

#include "codes.h"
#include "compare_parts.h"
#include "vml/backend_probes.h"
#include "vml/geometry.h"
#include "vml/gpu_choice.h"
#include "vml/isolated.h"
#include "vml/metric_places.h"
#include "vml/metrics.h"
#include "vml/planned_gpu_checks.h"
#include "vml/platform/console.h"
#include "vml/platform/paths.h"
#include "vml/vship_run.h"

namespace vml::cli {

inline std::string preview_geometry(const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
                                     const CropPair& crops, bool saved) {
    const auto size = [](Size dimensions) {
        return std::to_string(dimensions.first) + "x" + std::to_string(dimensions.second);
    };
    const auto box = [](const std::optional<CropBox>& cut) { return cut ? cut->as_filter() : "none"; };
    const auto& [reference_crop, test_crop] = crops;
    const Size reference = content_size(source, reference_crop);
    const Size distorted = content_size(test, test_crop);
    std::ostringstream text;
    text << "  Crop  ";
    if (saved) text << "saved";
    else if (options.crop_mode == CropMode::manual) text << "manual";
    else if (options.crop_mode == CropMode::source_only) text << "automatic from reference";
    else if (options.crop_mode == CropMode::automatic) text << "automatic";
    else text << "off";
    text << "  reference " << box(reference_crop) << "  test " << box(test_crop) << "\n  Scale  ";
    if (options.resample_test) {
        const auto& target = *options.resample_test;
        if (target.width >= reference.first) throw DirectRunError(resample_not_smaller);
        const Size via = resample_via_size(source, reference_crop, target.width);
        text << size(reference) << " -> " << size(via) << " -> " << size(reference) << " with " << target.scaler;
    } else if (reference == distorted) {
        text << "none  compare at " << size(reference);
    } else {
        const auto output = analysis_dimensions(source, test, options, reference_crop, test_crop);
        const bool scale_reference = options.scale_direction == ScaleDirection::source_to_distorted;
        text << (scale_reference ? "reference " : "test ") << size(scale_reference ? reference : distorted)
             << " -> " << size(output) << " with " << options.scale_algorithm;
    }
    return text.str() + '\n';
}

inline std::string preview_decode(const VmafJob& job, const std::string& ffmpeg) {
    const auto& options = job.options;
    const auto decoding = options.gpu_decode
        ? plan_hardware_decoding(DecoderSnapshot::for_ffmpeg(ffmpeg).get(), options.gpu_vendor,
                                 job.source_info, job.distorted_info)
        : HardwareDecoding{};
    const auto route = [&](const VideoInfo& info, const std::optional<std::string>& decoder) -> std::string {
        if (decodes_on_vvdec_vulkan(info, options)) return "vvdec-vulkan";
        return decoder.value_or("CPU");
    };
    std::string text = "  Decode  reference " + route(job.source_info, decoding.source);
    if (!options.resample_test) text += "  test " + route(job.distorted_info, decoding.distorted);
    return text + '\n';
}

// The engine and Vship may pick different adapters. Report each pass's own
// answers, retaining the same selection across all comparisons in this invocation.
class PreviewDevices {
public:
    explicit PreviewDevices(const CancelToken& cancel) : cancel_(cancel) {}

    std::string for_metric(const std::string& key, const VmafOptions& options) {
        if (is_vship_metric(key)) {
            const auto device = known_vship_device(options.devices.vship_build(key));
            if (device && device->first) return "Vship " + device->first->backend + " on " + device->first->name;
        } else if (is_structural(key)) {
            if (!structural_) structural_ = structural_device();
            return *structural_;
        } else if (key == "vmaf_v1") {
            const auto probe = v1_available(cancel_);
            if (probe.available) return probe.text;
        } else {
            const auto backend = gpu_vmaf_backend(cancel_);
            if (backend.backend != GpuApi::none) return backend.text;
        }
        return "requested " + chosen_gpu().value_or("automatic") + " (adapter unconfirmed)";
    }

private:
    std::string structural_device() const {
        // Reuse an already verified Vulkan selection where possible. A structural-only
        // job needs just enumeration, never a VMAF self-test in order to name its GPU.
        GpuChecks checks;
        checks.vmaf = true;
        if (gpu_checks_ready(checks)) {
            const auto backend = gpu_vmaf_backend(cancel_);
            if (backend.backend == GpuApi::vulkan) return backend.text;
        }
        try {
            const auto answer = run_isolated("gpu-kind", "the Vulkan adapter selection", {{"name_only", true}},
                                             {}, cancel_);
            const auto name = answer.value("name", std::string{});
            if (!name.empty()) return "Vulkan on " + name;
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {
            // Selection can fail before the runtime CPU fallback.
        }
        return "Vulkan adapter unavailable, CPU fallback possible";
    }

    const CancelToken& cancel_;
    std::optional<std::string> structural_;
};

inline int print_preview(const Comparisons& comparisons, const std::string& ffmpeg, const CancelToken& cancel) {
    std::ostringstream text;
    text << "Comparison plan (estimated before runtime fallbacks)\n";
    const auto describe = [&text](const VideoInfo& info) {
        text << "  " << info.codec_name << " " << info.width << 'x' << info.height << " " << info.pix_fmt;
        if (info.fps > 0) text << " " << info.fps << " fps";
        text << '\n';
    };
    PreviewDevices devices(cancel);
    bool failed = false;
    bool has_metric_failure = false;
    for (const auto& group : comparisons) {
        text << "Reference  " << platform::path_text(group->reference);
        if (!group->planner) {
            text << "  " << group->error << '\n';
            failed = true;
            continue;
        }
        describe(group->source);
        auto& planner = *group->planner;
        // As at scoring startup, partial hits with other crops must be replanned.
        // Full hits have no job and keep their saved crop without reopening the videos.
        comparison_preview::replan_saved_crops(planner.jobs, ffmpeg, cancel);
        const auto preview = [&](const TestVideo& video, const VmafJob* job) {
            text << "Test  " << platform::path_text(video.path) << video.variant;
            if (!video.display.empty()) text << "  " << video.display;
            if (video.info) describe(*video.info);
            else text << '\n';
            for (const auto& [key, why] : video.failures) {
                text << "  Cannot calculate  " << key << ": " << why << '\n';
                has_metric_failure = true;
            }
            for (const auto& [key, outcome] : video.not_applicable) {
                text << "  Not applicable  " << key << ": " << outcome.why << '\n';
            }
            for (std::size_t i = 0; i < video.note_codes.size(); ++i) {
                if (video.note_codes[i] == codes::metric_left_out) text << "  Skipped  " << video.notes[i] << '\n';
            }
            if (!video.error.empty()) {
                text << "  Cannot compare  " << video.error << '\n';
                failed = true;
                return;
            }
            if (!job) {
                if (video.result) {
                    const auto& result = *video.result;
                    text << preview_geometry(result.source_info, result.distorted_info, video.options,
                                             {result.source_crop, result.distorted_crop}, true);
                }
                text << "  Cached  " << metric_labels(video.metrics) << '\n';
                return;
            }
            try {
                const auto crops = comparison_preview::crops(*job, ffmpeg, cancel);
                text << preview_geometry(job->source_info, job->distorted_info, job->options, crops, false);
            } catch (const Cancelled&) {
                throw;
            } catch (const std::exception& error) {
                text << "  Cannot compare  " << error.what() << '\n';
                failed = true;
                return;
            }
            text << preview_decode(*job, ffmpeg);
            if (!job->cached_metrics.empty()) text << "  Cached  " << metric_labels(job->cached_metrics.keys()) << '\n';
            int number = 0;
            for (const auto& pass : planner.passes(*job)) {
                text << "  Pass " << ++number;
                std::set<std::string> adapters;
                for (const auto& [key, device] : pass) {
                    text << "  " << key << (device == Device::gpu ? " (GPU)" : " (CPU)");
                    if (device == Device::gpu) adapters.insert(devices.for_metric(key, job->options));
                }
                text << '\n';
                for (const auto& adapter : adapters) text << "    GPU  " << adapter << '\n';
            }
        };
        for (std::size_t i = 0; i < planner.jobs.size(); ++i) preview(planner.job_target(i), &planner.jobs[i]);
        for (const auto& video : planner.videos) {
            if (video.from_cache || !video.error.empty()) preview(video, nullptr);
            for (const auto& extra : video.other_displays) {
                if (extra.from_cache || !extra.error.empty()) preview(extra, nullptr);
            }
        }
    }
    if (!platform::write_text(platform::Stream::output, text.str())) return exit_failed;
    if (failed) return exit_input;
    return has_metric_failure ? exit_failed : exit_ok;
}

}  // namespace vml::cli
