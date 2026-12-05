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

// A custom VMAF model file's identity, as the Python app files a request
// under it: its resolved path, size and modification time, or the path
// alone when the file cannot be read.
std::string custom_model_identity(const std::string& path) {
    std::error_code error;
    const std::filesystem::path given = platform::path_from_text(path);
    const std::filesystem::path absolute = std::filesystem::absolute(given, error);
    std::filesystem::path resolved = std::filesystem::weakly_canonical(error ? given : absolute, error);
    if (error) {
        resolved = absolute;
    }
    const auto size = std::filesystem::file_size(resolved, error);
    const std::optional<long long> modified = platform::modified_ns(resolved);
    if (error || !modified) {
        return platform::path_text(resolved);
    }
    return platform::path_text(resolved) + ":" + std::to_string(size) + ":" + std::to_string(*modified);
}

}  // namespace

nlohmann::json ComparisonRecipe::identity() const {
    nlohmann::json identity{
        {"crop_mode", crop_mode_text(crop_mode)},
        {"scale_direction",
         scale_direction == ScaleDirection::source_to_distorted ? "source_to_distorted" : "distorted_to_source"},
        // The range's end under the duration limit's name, a number of
        // seconds as it was (30.0; 0.0: to the end): every comparison saved
        // before ranges keeps its identity, a limit being a range from 0.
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
    if (range_in_frames) {
        // Only here: every range of seconds keeps the identity it had.
        identity["range_unit"] = "frames";
    } else if (range_in_milliseconds) {
        identity["range_unit"] = "milliseconds";
    }
    if (!resample_test && scale_algorithm != VmafOptions{}.scale_algorithm) {
        identity["scale_algorithm"] = scale_algorithm;
    }
    if (resample_test && resample_test->scaler != default_resample_scaler) {
        // Another scaling algorithm makes another test video; with the
        // default, every test saved before keeps its identity.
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
    if ((source_lead > 0 || test_lead > 0) && !resample_test) {
        // Only here: no comparison with a lead was saved before.
        identity["lead_frames"] = {{"source", source_lead}, {"distorted", test_lead}};
    }
    if (test_raw) {
        // Only here: no comparison of a raw stream was saved before.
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

AnalysisRequest analysis_request(const VmafOptions& options, const std::vector<std::string>& metric_keys,
                                 const std::map<std::string, std::string>& perceptual_backends,
                                 const CvvdpSettings& cvvdp, const VideoInfo& source, const VideoInfo& distorted) {
    AnalysisRequest request;
    // Leads by hand and no range: the shared frames after them are what the run scores (pair_setup), so they
    // are what its saved scores are found by.
    VmafOptions ranged;
    if (!options.resample_test) {
        if (const std::optional<ComparedRange> common = lead_common_range(
                source, distorted, options.compared_range(), options.source_lead_frames, options.test_lead_frames)) {
            ranged = options;
            ranged.set_compared_range(*common);
        }
    }
    const VmafOptions& used = ranged.range_end > 0 ? ranged : options;
    request.recipe.crop_mode = options.crop_mode;
    request.recipe.scale_algorithm = options.scale_algorithm;
    request.recipe.scale_direction = options.scale_direction;
    request.recipe.range_start = used.range_start;
    request.recipe.range_end = used.range_end;
    request.recipe.resample_test = options.resample_test;
    // The whole videos are one comparison however a range would be counted.
    request.recipe.range_in_frames = used.range_in_frames && !used.compared_range().whole();
    request.recipe.range_in_milliseconds = used.compared_range().in_milliseconds && !used.compared_range().whole();
    if (!options.resample_test) {
        request.recipe.source_lead = std::max(0LL, options.source_lead_frames);
        request.recipe.test_lead = std::max(0LL, options.test_lead_frames);
    }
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
    request.perceptual_backends = automatic_perceptual_backends;
    for (const auto& [key, backend] : perceptual_backends) {
        if (!request.perceptual_backends.contains(key)) {
            throw std::invalid_argument("Unknown perceptual metric backend setting: '" + key + "'");
        }
        if (backend != "gpu" && backend != "cpu") {
            throw std::invalid_argument("Unsupported " + key + " compute backend: '" + backend + "'");
        }
        request.perceptual_backends[key] = backend;
    }
    // libvmaf's metrics share its subsampling; XPSNR alone is scored every
    // frame by its own filter.
    const bool libvmaf_requested = std::any_of(metric_keys.begin(), metric_keys.end(), [](const std::string& key) {
        return metric_definition(key).ffmpeg_binding.has_value() && key != "xpsnr";
    });
    const bool subsampled = options.n_subsample > 1;
    for (const std::string& key : metric_keys) {
        const MetricDefinition& definition = metric_definition(key);
        MetricRequestSpec spec;
        spec.key = key;
        if (!definition.ffmpeg_binding) {
            if (definition.backend_id.empty()) {
                throw std::invalid_argument("No executable backend is registered for metric '" + key + "'");
            }
            spec.backend_id = std::string(definition.backend_id);
            // Vship-fast's scores apart from stock Vship's, whose Vulkan, HIP and
            // CUDA builds share theirs (score_identity.h), by the build that
            // calculates here: 5.1.2's where Vship-fast can use no GPU.
            const bool vship51 = vship_build_in_use(options.vship_build) != VshipBuild::fast;
            if (key == "cvvdp") {
                // GPU only (Vship), and every frame: the display and whether
                // frames fill it are part of what the score means.
                spec.parameters = cvvdp.parameters();
                spec.coverage = FrameCoverage{"full", 1};
                spec.implementation_compatibility_id =
                    std::string(vship51 ? score_identity::vship51_cvvdp : score_identity::cvvdp);
            } else {
                spec.coverage = FrameCoverage{subsampled ? "sampled" : "full", options.n_subsample};
                spec.implementation_compatibility_id =
                    vship51 ? score_identity::vship51_gpu_or_cpu(key) : score_identity::gpu_or_cpu(key);
            }
            request.metrics.push_back(std::move(spec));
            continue;
        }
        spec.backend_id = "ffmpeg";
        spec.coverage = libvmaf_requested && subsampled ? FrameCoverage{"sampled", options.n_subsample}
                                                        : FrameCoverage{"full", 1};
        if (uses_vmaf_model(key)) {
            // Only what decides the score: an explicit or bundled choice is
            // the model that runs, while Auto's model is known only once the
            // size compared at is, and is recorded with the score instead.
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
    std::vector<std::string> ffmpeg;      // every FFmpeg metric, in the registry's order
    std::vector<std::string> perceptual;  // SSIMULACRA2, Butteraugli, CVVDP
    for (const MetricDefinition& metric : metrics()) {
        if (metric.ffmpeg_binding && metric.kind == MetricKind::frame) {
            ffmpeg.emplace_back(metric.key);
        }
        if (metric.backend_id == "perceptual") {
            perceptual.emplace_back(metric.key);
        }
    }
    std::vector<MetricRequestSpec> specs;
    std::set<std::string> found;  // each identity once, the first time it comes
    for (const std::vector<std::string>& keys : {ffmpeg, std::vector<std::string>{"xpsnr"}, perceptual}) {
        // Only the metrics' requests, which the videos' film grain is not part of.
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
            return std::nullopt;  // -1: not read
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
    // Apart only where a disk or tool kept one to its grain: FAT, exFAT,
    // HFS+, zip and 1 s tools all stamp whole hundredths of a second, and an
    // NTFS or APFS write lands on one once in 100,000. Else a file written
    // within 2 s of the one scored (a copy saved a second later, damaged in
    // its middle) would pass.
    constexpr long long grain_ns = 2'000'000'000LL;
    constexpr long long hundredth_ns = 10'000'000LL;
    const bool coarse = first->modified_ns % hundredth_ns == 0 || second->modified_ns % hundredth_ns == 0;
    return coarse && std::llabs(first->modified_ns - second->modified_ns) <= grain_ns;
}

std::string file_identity(const std::filesystem::path& path) {
    const std::filesystem::path resolved = identity_path(path);
    std::error_code error;
    const auto size = std::filesystem::file_size(resolved, error);
    const std::optional<long long> modified = platform::modified_ns(resolved);
    const bool read = !error && modified;
    return platform::path_text(resolved) + ":" + (read ? std::to_string(size) : "-1") + ":" +
           (read ? std::to_string(*modified) : "-1");
}

}  // namespace vml
