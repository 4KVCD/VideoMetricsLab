#include "vml/options.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

#include "vml/metrics.h"
#include "vml/platform/system.h"

namespace vml {

namespace {

// The bit of `metric`, an entry of metrics(), in MetricSwitches: its place in
// the registry.
std::size_t switch_bit(const MetricDefinition& metric) {
    if (!metric.has_switch()) {
        throw std::logic_error("no option called compute_" + std::string(metric.key));
    }
    return static_cast<std::size_t>(&metric - metrics().data());
}

// The registry's entry of metric `key`, for MetricSwitches (which refuses one
// without a switch).
const MetricDefinition& switched_metric(std::string_view key) {
    if (const MetricDefinition* metric = find_metric(key)) {
        return *metric;
    }
    throw std::logic_error("no option called compute_" + std::string(key));
}

// Whether `options` ask for `metric`, an entry of metrics(): by its switch,
// or as a libvmaf feature; never a metric FFmpeg's run does not score.
bool asks_for(const VmafOptions& options, const MetricDefinition& metric) {
    if (!metric.ffmpeg_binding) {
        return false;
    }
    if (metric.has_switch()) {
        return options.switches.on(metric);
    }
    const std::vector<std::string>& features = options.extra_features;
    return std::find(features.begin(), features.end(), metric.ffmpeg_binding->libvmaf_feature) != features.end();
}

}  // namespace

MetricSwitches::MetricSwitches() { set("vmaf", true); }

bool MetricSwitches::on(std::string_view key) const { return on(switched_metric(key)); }

bool MetricSwitches::on(const MetricDefinition& metric) const { return on_.test(switch_bit(metric)); }

void MetricSwitches::set(std::string_view key, bool on) { set(switched_metric(key), on); }

void MetricSwitches::set(const MetricDefinition& metric, bool on) { on_.set(switch_bit(metric), on); }

std::string_view vship_build_value(VshipBuild build) {
    switch (build) {
    case VshipBuild::stock:
        return "vship";
    case VshipBuild::hip:
        return "vship-hip";
    case VshipBuild::cuda:
        return "vship-cuda";
    default:
        return "vship-fast";
    }
}

VshipBuild vship_build_from(std::string_view value) {
    for (const VshipBuild build : {VshipBuild::stock, VshipBuild::hip, VshipBuild::cuda}) {
        if (value == vship_build_value(build)) {
            return build;
        }
    }
    return VshipBuild::fast;
}

std::string_view vship_build_label(VshipBuild build) {
    switch (build) {
    case VshipBuild::stock:
        return "Vship 5.1.2";
    case VshipBuild::hip:
        return "Vship 5.1.1 HIP";
    case VshipBuild::cuda:
        return "Vship 5.1.2 CUDA";
    default:
        return "Vship-fast";
    }
}

std::filesystem::path synthetic_scale_direction_variant_path(const std::filesystem::path& distorted,
                                                             ScaleDirection direction) {
    std::filesystem::path name = distorted.stem();
    name += scale_direction_variant_suffix(direction);
    name += distorted.extension();
    return distorted.parent_path() / name;
}

std::string_view scale_direction_variant_suffix(ScaleDirection direction) {
    return direction == ScaleDirection::distorted_to_source ? " [upscale-distorted-to-source]"
                                                            : " [downscale-source-to-distorted]";
}

std::string_view film_grain_variant_suffix(bool with_film_grain) {
    return with_film_grain ? " [with film grain]" : " [without film grain]";
}

std::filesystem::path synthetic_film_grain_variant_path(const std::filesystem::path& distorted, bool with_film_grain) {
    std::filesystem::path name = distorted.stem();
    name += film_grain_variant_suffix(with_film_grain);
    name += distorted.extension();
    return distorted.parent_path() / name;
}

std::optional<bool> film_grain_variant_choice(const std::filesystem::path& path,
                                              const std::filesystem::path& distorted) {
    for (const bool with : {true, false}) {
        if (path == synthetic_film_grain_variant_path(distorted, with)) {
            return with;
        }
    }
    return std::nullopt;
}

namespace {

// What a display companion's name holds between the test video's name and
// its extension: " [CVVDP on " the display "]".
constexpr std::string_view cvvdp_variant_opening = " [CVVDP on ";

// Whether a file name cannot hold `c` on some system: a made-up path is
// never opened, but it is split as a path.
bool unfit_for_a_file_name(char c) { return std::string_view("/\\:*?\"<>|").find(c) != std::string_view::npos; }

}  // namespace

std::filesystem::path synthetic_cvvdp_display_variant_path(const std::filesystem::path& row_path,
                                                           const std::string& display) {
    std::string shown = display;
    std::replace_if(shown.begin(), shown.end(), unfit_for_a_file_name, '-');
    std::filesystem::path name = row_path.stem();
    name += platform::path_from_text(std::string(cvvdp_variant_opening) + shown + "]");
    name += row_path.extension();
    return row_path.parent_path() / name;
}

std::optional<std::filesystem::path> cvvdp_display_variant_parent(const std::filesystem::path& path) {
    const std::string stem = platform::path_text(path.stem());
    const std::size_t opening = stem.rfind(cvvdp_variant_opening);
    if (opening == std::string::npos || stem.back() != ']') {
        return std::nullopt;
    }
    std::filesystem::path name = platform::path_from_text(stem.substr(0, opening));
    name += path.extension();
    return path.parent_path() / name;
}

const std::vector<ResampleTarget>& resample_target_choices() {
    static const std::vector<ResampleTarget> choices{
        {2560, "1440p"},
        {1920, "1080p"},
        {1280, "720p"},
        {854, "480p"},
    };
    return choices;
}

ResampleTarget resample_target_of_width(int width) {
    for (const ResampleTarget& listed : resample_target_choices()) {
        if (listed.width == width) {
            return listed;
        }
    }
    return {width, std::to_string(width) + "w"};
}

std::vector<std::string> ticked_metrics(const VmafOptions& options, const std::set<std::string>& extra) {
    const std::vector<std::string> ffmpeg = options.requested_metrics();
    std::vector<std::string> ticked;
    const auto has = [](const std::vector<std::string>& keys, std::string_view key) {
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    };
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        if (metric.is_plane() ? has(ticked, metric.plane_of) : has(ffmpeg, key) || extra.contains(key)) {
            ticked.push_back(key);
        }
    }
    return ticked;
}

std::vector<std::string> VmafOptions::requested_metrics() const {
    std::vector<std::string> keys;
    for (const MetricDefinition& metric : metrics()) {
        if (metric.kind == MetricKind::frame && asks_for(*this, metric)) {
            keys.emplace_back(metric.key);
        }
    }
    return keys;
}

bool VmafOptions::metric_enabled(std::string_view key) const { return asks_for(*this, metric_definition(key)); }

bool VmafOptions::on_gpu_chosen(std::string_view key) const {
    if (key == "cambi") {
        return cambi_on_gpu;
    }
    if (key == "ciede2000") {
        return ciede2000_on_gpu;
    }
    if (key.starts_with("ms_ssim")) {  // MS-SSIM, MS-SSIM YUV and its planes
        return ms_ssim_on_gpu;
    }
    return vmaf_on_gpu;
}

void VmafOptions::set_metric_enabled(std::string_view key, bool enabled) {
    const MetricDefinition& metric = metric_definition(key);
    if (!metric.ffmpeg_binding) {
        throw std::invalid_argument("metric '" + std::string(key) + "' is not provided by the FFmpeg options backend");
    }
    if (metric.has_switch()) {
        switches.set(metric, enabled);
        return;
    }
    const std::string feature(metric.ffmpeg_binding->libvmaf_feature);
    if (!enabled) {
        extra_features.erase(std::remove(extra_features.begin(), extra_features.end(), feature), extra_features.end());
    } else if (std::find(extra_features.begin(), extra_features.end(), feature) == extra_features.end()) {
        extra_features.push_back(feature);
    }
}

const std::vector<std::string_view>& switched_metrics() {
    static const std::vector<std::string_view> keys = [] {
        std::vector<std::string_view> found;
        for (const MetricDefinition& metric : metrics()) {
            if (metric.has_switch() && !metric.is_plane()) {
                found.push_back(metric.key);
            }
        }
        return found;
    }();
    return keys;
}

}  // namespace vml
