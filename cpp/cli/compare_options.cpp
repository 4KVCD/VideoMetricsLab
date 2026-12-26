#include "compare_options.h"
#include "compare_parts.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

#include "path_arguments.h"
#include "vml/film_grain_scoring.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_decoders.h"
#include "vml/model_select.h"
#include "vml/option_values.h"
#include "vml/pair_job.h"
#include "vml/python_text.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml::cli {

namespace {

// What the command line asks to calculate `metric_key`: by its own option, else by that of the metric it goes with
// (MetricDefinition::chosen_with: PSNR YUV with PSNR, PSNR with VMAF), else by `--cpu` where it can be on the CPU.
std::optional<MetricDevice> asked_device(const CompareArguments& arguments, std::string_view metric_key) {
    for (std::string_view key = metric_key; !key.empty(); key = metric_definition(key).chosen_with) {
        if (const auto own = arguments.metrics_on.find(key); own != arguments.metrics_on.end()) {
            return own->second;
        }
    }
    const bool cpu = arguments.cpu && can_be_on(metric_key, MetricDevice::cpu);
    return cpu ? std::optional(MetricDevice::cpu) : std::nullopt;
}

// `devices`, with what the command line asks for over them. `--vship` is for each metric that Vship scores, is not on
// the CPU and has no option of its own.
DeviceChoices asked_devices(const CompareArguments& arguments, DeviceChoices devices) {
    for (const std::string_view key : metrics_with_a_device()) {
        if (const std::optional<MetricDevice> asked = asked_device(arguments, key)) {
            devices.set(key, *asked);
        }
        if (arguments.vship && is_vship_metric(key) && !arguments.metrics_on.contains(key) && devices.on_gpu(key)) {
            devices.set(key, device_of_build(vship_build_from(*arguments.vship)));
        }
    }
    return devices;
}

// Returns true if a decoder should run on GPU (explicit flag overrides `setting`).
bool on_gpu(const std::optional<Device>& asked, bool setting) {
    return asked ? *asked == Device::gpu : setting;
}

// Converts `--frames`, `--range`, or `--duration` into a ComparedRange (end == 0 means EOF).
ComparedRange range_of(const CompareArguments& arguments) {
    if (arguments.frames) {
        return {arguments.frames->first, arguments.frames->second, RangeUnit::frames};
    }
    if (arguments.range_ms) {
        return time_range_of(arguments.range_ms->first, arguments.range_ms->second);
    }
    return time_range_of(0, arguments.duration_ms.value_or(0));
}

// Maps `--gpu-decode` string to GpuVendor (defaults to GpuVendor::automatic).
GpuVendor gpu_maker(const std::optional<std::string>& word) {
    return word ? gpu_vendor_named(*word).value_or(GpuVendor::automatic) : GpuVendor::automatic;
}

}  // namespace

std::optional<std::string> missing_gpu_maker(const std::optional<std::string>& gpu_decode,
                                             const std::vector<GpuVendor>& found, bool listed) {
    const GpuVendor maker = gpu_maker(gpu_decode);
    if (maker == GpuVendor::automatic || !listed || std::find(found.begin(), found.end(), maker) != found.end()) {
        return std::nullopt;
    }
    std::string have;
    for (const GpuVendor vendor : found) {
        have += (have.empty() ? "" : ", ") + std::string(maker_name(vendor));
    }
    return "--gpu-decode " + *gpu_decode + ": this PC has no " + std::string(maker_name(maker)) + " GPU" +
           (have.empty() ? "." : " (it has " + have + ").");
}

std::optional<std::string> unbundled_vship_refusal(const CompareArguments& arguments) {
    std::vector<std::pair<std::string, VshipBuild>> asked;  // each option given, and its Vship
    if (arguments.vship) {
        asked.emplace_back("--vship", vship_build_from(*arguments.vship));
    }
    for (const auto& [key, device] : arguments.metrics_on) {
        asked.emplace_back(device_option(key), build_of_device(device));
    }
    for (const auto& [option, build] : asked) {
        if (build != VshipBuild::fast && !vship_build_bundled(build)) {
            return option + " " + std::string(vship_build_value(build)) + ": " + std::string(vship_build_label(build)) +
                   " is not bundled with this package.";
        }
    }
    return std::nullopt;
}

#ifdef __APPLE__
std::optional<std::string> mac_gpu_decode_refusal(const std::optional<std::string>& gpu_decode) {
    if (!gpu_decode || *gpu_decode == "auto") {
        return std::nullopt;
    }
    return "--gpu-decode " + *gpu_decode + ": a Mac decodes with its own GPU (VideoToolbox); use --gpu-decode auto.";
}
#endif

std::optional<bool> film_grain_choice(const CompareArguments& arguments, const Settings& settings) {
    if (arguments.film_grain && *arguments.film_grain != "both") {  // "both" runs default choice first, then opposite.
        return *arguments.film_grain == "with";
    }
    return film_grain_default_choice(settings.film_grain_default);
}

VmafOptions row_options(const CompareArguments& arguments, const Settings& settings,
                        const std::vector<std::string>& metric_keys) {
    VmafOptions options;
    settings.take_default_routes(options);  // Start from GUI defaults; CLI flags override below.
    // Explicit `--gpu-decode` enables GPU decoding even if Settings disabled it.
    options.gpu_decode = arguments.gpu_decode || (options.gpu_decode && !arguments.no_gpu_decode);
    options.gpu_vendor = gpu_vendor_for(options.gpu_decode, gpu_maker(arguments.gpu_decode));
    options.vvc_on_gpu = on_gpu(arguments.vvc_decoder, settings.vvc_decode_on_gpu);
    options.devices = asked_devices(arguments, options.devices);
    options.n_threads = arguments.threads.value_or(0);
    options.n_subsample = arguments.subsample;
    options.scale_algorithm = arguments.scaler;
    options.scale_direction = ScaleDirection::source_to_distorted;  // Also the primary row for `--scale-to both`.
    for (const Choice<ScaleDirection>& direction : scale_direction_choices) {
        if (direction.word == arguments.scale_to) {
            options.scale_direction = direction.value;
        }
    }
    options.set_compared_range(range_of(arguments));
    options.crop_mode = arguments.black_bars;
    options.leads = Leads{arguments.source_lead.value_or(0), arguments.test_lead.value_or(0)};
    options.source_lead_near = arguments.source_lead_near.value_or(0.0);
    options.test_lead_near = arguments.test_lead_near.value_or(0.0);
    if (arguments.source_crop || arguments.test_crop) {
        options.crop_mode = CropMode::manual;
        options.manual_source_crop = arguments.source_crop.value_or(CropEdges{});
        options.manual_test_crop = arguments.test_crop.value_or(CropEdges{});
    }
    if (const ModelChoice* model = vmaf_model_named(arguments.model)) {
        options.model_choice = model->choice;
    } else {
        options.model_choice = std::string(custom_model_choice);
        options.custom_model_path = platform::path_text(resolved_path(python_path(arguments.model)));
    }
    for (const ModelChoice& model : v1_model_choices()) {
        if (model.word == arguments.model_v1) {
            options.model_choice_v1 = model.choice;
        }
    }
    for (const ModelChoice& model : hdr_model_choices()) {
        if (model.word == arguments.model_hdr) {
            options.model_choice_hdr = model.choice;
        }
    }
    return options_for_metrics(std::move(options), metric_keys);
}

namespace {

// Builds a CvvdpDisplayChoice from `preset` with `--cvvdp-fill` applied.
CvvdpDisplayChoice on_display(const CvvdpPreset& preset, bool fill) {
    CvvdpSettings settings{preset.settings.display};
    settings.resize_to_display = fill;
    return {preset.name, settings};
}

}  // namespace

std::vector<CvvdpDisplayChoice> cvvdp_displays(const CompareArguments& arguments, const Settings& settings) {
    if (arguments.cvvdp_displays.empty()) {
        if (const std::optional<CvvdpPreset> preset =
                cvvdp_preset_named(settings.cvvdp_default_preset, settings.cvvdp_presets_json)) {
            return {on_display(*preset, arguments.cvvdp_fill)};
        }
        return {};
    }
    std::vector<CvvdpDisplayChoice> displays;
    std::set<std::string> named;
    for (const std::string& name : arguments.cvvdp_displays) {
        if (!named.insert(name).second) {
            continue;
        }
        const std::optional<CvvdpPreset> preset = cvvdp_preset_named(name, settings.cvvdp_presets_json);
        if (!preset) {
            std::string names;
            for (const CvvdpPreset& known : cvvdp_presets(settings.cvvdp_presets_json)) {
                names += (names.empty() ? "" : ", ") + python_string_repr(known.name);
            }
            throw std::invalid_argument("No CVVDP display preset is called " + python_string_repr(name) +
                                        ". The presets: " + names + ".");
        }
        displays.push_back(on_display(*preset, arguments.cvvdp_fill));
    }
    return displays;
}

CvvdpDisplayChoice display_for(const std::vector<CvvdpDisplayChoice>& displays, const VideoInfo& reference,
                               bool fill) {
    if (!displays.empty()) {
        return displays.front();
    }
    return on_display(automatic_cvvdp_preset(&reference), fill);
}

namespace {

// Checks whether `gpu` uniquely matches one adapter in `adapters`; returns an
// error explanation if it matches 0 or >1 adapters.
std::optional<std::string> gpu_name_problem(const std::string& gpu, const std::vector<platform::GpuAdapter>& adapters) {
    std::vector<std::string> names;
    for (const platform::GpuAdapter& adapter : adapters) {
        names.push_back(adapter.name);
    }
    const std::vector<std::size_t> found = gpus_named(names, gpu);
    if (found.size() == 1) {
        return std::nullopt;
    }
    std::string listed;
    for (const std::size_t index : found) {
        listed += (listed.empty() ? "" : ", ") + names[index];
    }
    if (!found.empty()) {
        return "more than one GPU here has that in its name: " + listed + ". Give more of the name.";
    }
    return "no GPU here has that name. The GPUs here: " + join(names, ", ") + "; or auto.";
}

}  // namespace

std::optional<std::string> gpu_refusal(const std::optional<std::string>& gpu,
                                       const std::vector<platform::GpuAdapter>& adapters) {
    if (!gpu || *gpu == "auto" || adapters.empty()) {
        return std::nullopt;
    }
    if (const std::optional<std::string> why = gpu_name_problem(*gpu, adapters)) {
        return "--gpu " + *gpu + ": " + *why;
    }
    return std::nullopt;
}

std::optional<std::string> chosen_gpu_problem(const std::optional<std::string>& gpu, bool from_settings,
                                              const std::vector<platform::GpuAdapter>& adapters) {
    if (!gpu || *gpu == "auto" || adapters.empty()) {
        return std::nullopt;
    }
    if (const std::optional<std::string> why = gpu_name_problem(*gpu, adapters)) {
        return std::string(from_settings ? "The GPU the settings choose, " : "The GPU VML_GPU chooses, ") + *gpu +
               ": " + *why + " No GPU is used for the GPU metrics: choose one with --gpu.";
    }
    return std::nullopt;
}

std::optional<std::string> difference_refusal(std::size_t test_count) {
    if (test_count == 2) {
        return std::nullopt;
    }
    return "argument --difference: needs exactly two test videos, got " + std::to_string(test_count);
}

std::optional<std::string> difference_videos_refusal(std::size_t video_count, const CompareArguments& arguments) {
    if (video_count == 2) {
        return std::nullopt;
    }
    std::vector<std::string> making;
    if (arguments.scale_to == "both") {
        making.emplace_back("--scale-to both");
    }
    if (arguments.film_grain == "both") {
        making.emplace_back("--film-grain both");
    }
    if (!arguments.resolution_tests.empty()) {
        making.emplace_back("--resolution-test");
    }
    std::string options;
    for (std::size_t at = 0; at < making.size(); ++at) {
        options += (at == 0 ? "" : at + 1 == making.size() ? " and " : ", ") + making[at];
    }
    const std::string count = std::to_string(video_count);
    if (making.empty()) {  // Extra videos came from `--list` entries.
        return "argument --difference: needs exactly two videos, and the list compares " + count;
    }
    return "argument --difference: needs exactly two videos, and with " + options + " the two test videos make " +
           count + " (" + (making.size() == 1 ? "leave it" : "leave them") + " out to subtract them)";
}

std::optional<std::string> model_file_wrong(const CompareArguments& arguments, const std::vector<std::string>& asked) {
    if (vmaf_model_named(arguments.model) != nullptr || std::find(asked.begin(), asked.end(), "vmaf") == asked.end()) {
        return std::nullopt;
    }
    std::error_code error;
    const std::filesystem::path path = python_path(arguments.model);
    if (std::filesystem::is_regular_file(path, error)) {
        return std::nullopt;
    }
    return "--model: no VMAF model file at " + platform::path_text(path) +
           " (give auto, standard, 4k, or a model .json file)";
}

std::vector<std::string> options_from_settings(const CompareArguments& arguments, bool gpu_from_settings) {
    std::vector<std::string> taken;
    const auto left_out = [&taken](bool given, const std::string& option) {
        if (!given) {
            taken.push_back(option);
        }
    };
    // With `--list`, metrics, film-grain choices, and CVVDP displays come from the list file.
    left_out(arguments.metrics.has_value() || arguments.list, "--metrics");
    for (const std::string_view key : metrics_with_a_device()) {
        left_out(asked_device(arguments, key).has_value(), device_option(key));
    }
    left_out(arguments.vship.has_value(), "--vship");
    left_out(arguments.more_gpu_at_once.has_value(), "--more-gpu-at-once");
    left_out(arguments.film_grain.has_value() || arguments.list, "--film-grain");
    left_out(!arguments.cvvdp_displays.empty() || arguments.list, "--cvvdp-display");
    left_out(arguments.gpu_decode || arguments.no_gpu_decode, "--gpu-decode");
    left_out(arguments.vvc_decoder || arguments.no_gpu_decode, "--vvc-decoder");
    left_out(!gpu_from_settings, "--gpu");
    left_out(arguments.frame_counts.has_value(), "--frame-counts");
    left_out(arguments.align.has_value(), "--align");
    left_out(arguments.align_whole_video.has_value(), "--align-whole-video");
    left_out(arguments.test_remuxes.has_value(), "--test-remuxes");
    left_out(arguments.profile.cache_dir || arguments.profile.no_cache, "--cache-dir");
    if (arguments.segments_saved && !arguments.segments_profile && !arguments.segments_preset) {
        taken.emplace_back("--segments");  // `--segments saved` uses the active profile.
    }
    if (arguments.notify) {
        taken.emplace_back("--notify");  // Services and message template come from Settings.
    }
    return taken;
}

}  // namespace vml::cli
