#include "vml/analysis_request.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <system_error>

#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/score_identity.h"
#include "vml/vship.h"

namespace vml {

namespace {

// Identity string for a custom VMAF model file: canonical path + size + mtime (or path alone if unreadable).
std::string custom_model_identity(const std::string& path) {
    const std::filesystem::path resolved = identity_path(platform::path_from_text(path));
    const std::optional<platform::FileStamp> stamp = platform::file_stamp(resolved);
    return platform::path_text(resolved) +
           (stamp ? ":" + std::to_string(stamp->size) + ":" + std::to_string(stamp->modified_ns) : "");
}

}  // namespace

nlohmann::json ComparisonRecipe::identity() const {
    nlohmann::json identity{
        {"crop_mode", crop_mode_text(crop_mode)},
        {"scale_direction",
         scale_direction == ScaleDirection::source_to_distorted ? "source_to_distorted" : "distorted_to_source"},
        // Keep the legacy "duration_limit" key (0.0 = to the end) so pre-range
        // saved comparisons preserve identical cache keys.
        {"duration_limit", static_cast<double>(range_end)},
        {"resample_test", resample_test ? nlohmann::json{{"width", resample_test->width},
                                                         {"label", resample_test->label}}
                                        : nlohmann::json(nullptr)},
        {"manual_source_crop", nullptr},
        {"manual_distorted_crop", nullptr}};
    if (crop_mode == CropMode::manual) {
        const auto edges = [](const CropEdges& crop) {
            return nlohmann::json{
                {"top", crop.top}, {"bottom", crop.bottom}, {"left", crop.left}, {"right", crop.right}};
        };
        identity["manual_source_crop"] = edges(manual_source_crop);
        identity["manual_distorted_crop"] = edges(manual_test_crop);
    }
    if (range_start > 0) {
        identity["range_start"] = static_cast<double>(range_start);
    }
    if (range_unit != RangeUnit::seconds) {
        // Omit for seconds so existing seconds-based saved comparisons keep their identity.
        identity["range_unit"] = range_unit_text(range_unit);
    }
    if (!resample_test && scale_algorithm != VmafOptions{}.scale_algorithm) {
        identity["scale_algorithm"] = scale_algorithm;
    }
    if (resample_test && resample_test->scaler != default_resample_scaler) {
        // Omit default scaler so existing saved resolution tests keep their identity.
        identity["resample_test"]["scaler"] = resample_test->scaler;
    }
    if (!film_grain.is_null()) {
        identity["film_grain"] = film_grain;
    }
    if (coded_at_another_size) {
        identity["coded_at_another_size"] = true;
    }
    if (monochrome_h264) {
        identity["monochrome_h264"] = true;
    }
    if (leads.any() && !resample_test) {
        // Omit when zero; keep legacy key name "lead_frames" in the cache identity hash
        // so existing saved scores with start offsets remain valid (read_lead_frames reads both).
        identity["lead_frames"] = {{"source", leads.source}, {"distorted", leads.test}};
    }
    if (test_raw) {
        // Omit for non-raw files so existing comparisons keep their identity.
        identity["test_rate"] = std::round(test_rate * 1000.0) / 1000.0;
    }
    return identity;
}

nlohmann::json MetricRequestSpec::identity() const {
    return {{"key", key},
            {"parameters", parameters},
            {"coverage", coverage ? nlohmann::json{{"mode", coverage->mode}, {"step", coverage->step}} : nullptr},
            {"implementation_compatibility_id", implementation_compatibility_id}};
}

const MetricRequestSpec* AnalysisRequest::metric(const std::string& key) const {
    const auto found = std::find_if(metrics.begin(), metrics.end(), [&key](const auto& spec) { return spec.key == key; });
    return found == metrics.end() ? nullptr : &*found;
}

std::optional<Device> chosen_backend(std::string_view key, const DeviceChoices& devices) {
    const MetricDefinition* const metric = find_metric(key);
    if (metric == nullptr || metric->scorer != MetricScorer::vship_or_cpu) {
        return std::nullopt;
    }
    return devices.on_gpu(key) ? Device::gpu : Device::cpu;
}

MetricBackends metric_backends_of(const DeviceChoices& devices) {
    MetricBackends backends;
    for (const MetricDefinition& metric : metrics()) {
        if (const std::optional<Device> device = chosen_backend(metric.key, devices)) {
            backends.emplace(metric.key, *device);
        }
    }
    return backends;
}

FrameCoverage frame_coverage(const std::string& key, const std::vector<std::string>& metric_keys, int n_subsample) {
    const bool subsampled = n_subsample > 1;
    if (!metric_definition(key).ffmpeg_binding) {
        // CVVDP always runs on every frame (full coverage).
        return key == "cvvdp" ? FrameCoverage{"full", 1}
                              : FrameCoverage{subsampled ? "sampled" : "full", n_subsample};
    }
    if (key == "xpsnr") {
        return FrameCoverage{"full", 1};
    }
    const bool libvmaf_requested = std::any_of(metric_keys.begin(), metric_keys.end(), [](const std::string& asked) {
        return metric_definition(asked).ffmpeg_binding.has_value() && asked != "xpsnr";
    });
    return libvmaf_requested && subsampled ? FrameCoverage{"sampled", n_subsample} : FrameCoverage{"full", 1};
}

AnalysisRequest analysis_request(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                                 const MetricBackends& metric_backends, const CvvdpSettings& cvvdp,
                                 const VideoInfo& source, const VideoInfo& distorted) {
    AnalysisRequest request;
    // Manual leads with no explicit range score the overlapping span (pair_setup),
    // so normalize the recipe range to match saved scores.
    VmafOptions ranged;
    if (const std::optional<ComparedRange> common =
            lead_common_range(source, distorted, options.compared_range(), options.pair_leads())) {
        ranged = options;
        ranged.set_compared_range(*common);
    }
    const VmafOptions& used = ranged.range_end > 0 ? ranged : options;
    request.recipe.crop_mode = options.crop_mode;
    request.recipe.scale_algorithm = options.scale_algorithm;
    request.recipe.scale_direction = options.scale_direction;
    request.recipe.range_start = used.range_start;
    request.recipe.range_end = used.range_end;
    request.recipe.resample_test = options.resample_test;
    // Full-video comparisons share one identity regardless of range_unit.
    request.recipe.range_unit = used.compared_range().whole() ? RangeUnit::seconds : used.range_unit;
    request.recipe.leads = options.pair_leads();
    if (options.crop_mode == CropMode::manual) {
        request.recipe.manual_source_crop = options.manual_source_crop;
        request.recipe.manual_test_crop = options.manual_test_crop;
    }
    const std::optional<std::string> source_grain = film_grain_identity(source);
    const std::optional<std::string> distorted_grain = film_grain_identity(distorted);
    if (source_grain || distorted_grain) {
        const auto text = [](const std::optional<std::string>& grain) {
            return grain ? nlohmann::json(*grain) : nlohmann::json(nullptr);
        };
        request.recipe.film_grain = {{"source", text(source_grain)}, {"distorted", text(distorted_grain)}};
    }
    request.recipe.coded_at_another_size = source.coded_at_another_size || distorted.coded_at_another_size;
    request.recipe.monochrome_h264 = source.monochrome_h264 || distorted.monochrome_h264;
    request.recipe.source_profile = source.profile;
    request.recipe.distorted_profile = distorted.profile;
    request.recipe.test_rate = distorted.fps;
    request.recipe.test_raw = distorted.is_raw_stream();
    request.metric_backends = automatic_metric_backends;
    for (const auto& [key, backend] : metric_backends) {
        if (!request.metric_backends.contains(key)) {
            throw std::invalid_argument("Unknown perceptual metric backend setting: '" + key + "'");
        }
        request.metric_backends[key] = backend;
    }
    for (const std::string& key : metric_keys) {
        const MetricDefinition& definition = metric_definition(key);
        MetricRequestSpec spec;
        spec.key = key;
        if (!definition.ffmpeg_binding) {
            spec.backend_id = "perceptual";
            // Keep Vship-fast scores separate from stock Vship 5.1.x (Vulkan/HIP/CUDA).
            const bool vship51 = vship_build_in_use(options.devices.vship_build(key)) != VshipBuild::fast;
            if (key == "cvvdp") {
                spec.parameters = cvvdp.parameters();
            }
            spec.coverage = frame_coverage(key, metric_keys, options.n_subsample);
            if (definition.scorer == MetricScorer::structural) {
                spec.implementation_compatibility_id = score_identity::structural(key);
            } else if (definition.scorer == MetricScorer::vship_only) {
                spec.implementation_compatibility_id =
                    vship51 ? score_identity::vship51_gpu(key) : score_identity::vship_gpu(key);
            } else {
                spec.implementation_compatibility_id =
                    vship51 ? score_identity::vship51_gpu_or_cpu(key) : score_identity::gpu_or_cpu(key);
            }
            request.metrics.push_back(std::move(spec));
            continue;
        }
        spec.backend_id = "ffmpeg";
        spec.coverage = frame_coverage(key, metric_keys, options.n_subsample);
        if (uses_vmaf_model(key)) {
            // Auto/custom models resolve at run time and are stored in score provenance instead.
            const std::string& choice = options.model_choice;
            const bool chosen_by_the_run = choice == auto_model_choice || choice == custom_model_choice;
            spec.parameters = {{"model", chosen_by_the_run ? std::string() : choice},
                               {"model_choice", choice},
                               {"custom_model", options.custom_model_path.empty()
                                                    ? std::string()
                                                    : custom_model_identity(options.custom_model_path)}};
        } else if (key == "vmaf_v1" || key == "vmaf_hdr") {
            const std::string& choice = key == "vmaf_v1" ? options.model_choice_v1 : options.model_choice_hdr;
            spec.parameters = {{"model", choice == auto_model_choice ? std::string() : choice}, {"model_choice", choice}};
        } else if (key == "vmaf_neg") {
            spec.parameters = {{"model", "version=vmaf_v0.6.1neg"}};
        }
        spec.implementation_compatibility_id =
            std::string(key == "xpsnr" ? score_identity::xpsnr : score_identity::libvmaf);
        request.metrics.push_back(std::move(spec));
    }
    return request;
}

std::vector<MetricRequestSpec> displayable_metric_specs(const VmafOptions& options, const CvvdpSettings& cvvdp) {
    std::vector<std::string> ffmpeg;      // all frame-based FFmpeg metrics in registry order
    std::vector<std::string> direct;      // all non-FFmpeg direct metrics (Vship and structural)
    for (const MetricDefinition& metric : metrics()) {
        if (metric.ffmpeg_binding && metric.kind == MetricKind::frame) {
            ffmpeg.emplace_back(metric.key);
        }
        if (!metric.ffmpeg_binding) {
            direct.emplace_back(metric.key);
        }
    }
    std::vector<MetricRequestSpec> specs;
    std::set<std::string> found;  // deduplicate by serialized identity
    for (const std::vector<std::string>& keys : {ffmpeg, direct}) {
        // Film grain belongs to the recipe, not individual metric specs.
        for (MetricRequestSpec& spec : analysis_request(options, keys, {}, cvvdp, VideoInfo{}, VideoInfo{}).metrics) {
            if (found.insert(spec.identity().dump()).second) {
                specs.push_back(std::move(spec));
            }
        }
    }
    return specs;
}

std::filesystem::path identity_path(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(error ? path : absolute, error);
    return error ? absolute : resolved;
}

std::optional<IdentityParts> identity_parts(const std::string& identity) {
    const std::size_t time = identity.rfind(':');
    const std::size_t size = time == std::string::npos || time == 0 ? std::string::npos : identity.rfind(':', time - 1);
    if (size == std::string::npos || size == 0) {
        return std::nullopt;
    }
    try {
        std::size_t used = 0;
        const std::string size_text = identity.substr(size + 1, time - size - 1);
        const std::string time_text = identity.substr(time + 1);
        IdentityParts parts;
        if (size_text.empty() || size_text[0] == '-') {
            return std::nullopt;  // -1 sentinel for unreadable file
        }
        parts.size = std::stoull(size_text, &used);
        if (used != size_text.size()) {
            return std::nullopt;
        }
        parts.modified_ns = std::stoll(time_text, &used);
        if (used != time_text.size() || parts.modified_ns == -1) {
            return std::nullopt;
        }
        parts.file = platform::path_from_text(identity.substr(0, size));
        return parts;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

bool same_size_and_time(const std::string& a, const std::string& b) {
    const std::optional<IdentityParts> first = identity_parts(a);
    const std::optional<IdentityParts> second = identity_parts(b);
    if (!first || !second || first->size != second->size) {
        return false;
    }
    if (first->modified_ns == second->modified_ns) {
        return true;
    }
    // Allow up to 2 s drift only when at least one timestamp has coarse (>=10 ms)
    // granularity (FAT/exFAT/HFS+/zip/1 s tools), avoiding false matches on
    // high-precision NTFS/APFS files rewritten within 2 s.
    constexpr long long grain_ns = 2'000'000'000LL;
    constexpr long long hundredth_ns = 10'000'000LL;
    const bool coarse = first->modified_ns % hundredth_ns == 0 || second->modified_ns % hundredth_ns == 0;
    return coarse && std::llabs(first->modified_ns - second->modified_ns) <= grain_ns;
}

std::string file_identity(const std::filesystem::path& path) {
    const std::filesystem::path resolved = identity_path(path);
    const std::optional<platform::FileStamp> stamp = platform::file_stamp(resolved);
    return platform::path_text(resolved) +
           (stamp ? ":" + std::to_string(stamp->size) + ":" + std::to_string(stamp->modified_ns) : ":-1:-1");
}

}  // namespace vml
