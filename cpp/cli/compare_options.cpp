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
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/option_values.h"
#include "vml/pair_job.h"
#include "vml/python_text.h"

namespace vml::cli {

namespace {

// Where the command says VMAF is calculated: --vmaf-on, else --cpu; nothing
// when it says nothing.
std::optional<std::string> vmaf_where(const CompareArguments& arguments) {
    if (arguments.vmaf_on) {
        return arguments.vmaf_on;
    }
    return arguments.cpu ? std::optional<std::string>("cpu") : std::nullopt;
}

// Whether CAMBI, CIEDE2000 or MS-SSIM is calculated on the GPU: as `own` says (--cambi-on...), else as the command
// says VMAF is (vmaf_where), else as the app's Settings (`setting`).
bool route_on_gpu(const std::optional<std::string>& own, const CompareArguments& arguments, bool setting) {
    const std::optional<std::string> where = own ? own : vmaf_where(arguments);
    return where ? *where == "gpu" : setting;
}

// The range compared (an end of 0: to the end): --frames', --range's, or
// --duration's first milliseconds, in whole seconds where they are, as
// the window's range (time_range_of); both 0: the whole videos.
ComparedRange range_of(const CompareArguments& arguments) {
    if (arguments.frames) {
        return {arguments.frames->first, arguments.frames->second, RangeUnit::frames};
    }
    if (arguments.range_ms) {
        return time_range_of(arguments.range_ms->first, arguments.range_ms->second);
    }
    return time_range_of(0, arguments.duration_ms.value_or(0));
}

// The maker --gpu-decode names: automatic for its "auto", and without it.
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

#ifdef __APPLE__
std::optional<std::string> mac_gpu_decode_refusal(const std::optional<std::string>& gpu_decode) {
    if (!gpu_decode || *gpu_decode == "auto") {
        return std::nullopt;
    }
    return "--gpu-decode " + *gpu_decode + ": a Mac decodes with its own GPU (VideoToolbox); use --gpu-decode auto.";
}
#endif

std::optional<bool> film_grain_choice(const CompareArguments& arguments, const Settings& settings) {
    if (arguments.film_grain && *arguments.film_grain != "both") {  // both: the default's, then the other
        return *arguments.film_grain == "with";
    }
    return film_grain_default_choice(settings.film_grain_default);
}

VmafOptions row_options(const CompareArguments& arguments, const Settings& settings,
                        const std::vector<std::string>& metric_keys) {
    const std::optional<std::string> vmaf_on = vmaf_where(arguments);
    VmafOptions options;
    settings.take_default_routes(options);  // as the window's new videos; each flag given overrides its route
    // --gpu-decode turns GPU decoding on, whatever Settings say.
    options.gpu_decode = arguments.gpu_decode || (options.gpu_decode && !arguments.no_gpu_decode);
    options.gpu_vendor = gpu_vendor_for(options.gpu_decode, gpu_maker(arguments.gpu_decode));
    options.vvc_on_gpu = arguments.vvc_decoder ? *arguments.vvc_decoder == "gpu" : settings.vvc_decode_on_gpu;
    options.vmaf_on_gpu = vmaf_on ? *vmaf_on == "gpu" : options.vmaf_on_gpu;
    options.cambi_on_gpu = route_on_gpu(arguments.cambi_on, arguments, options.cambi_on_gpu);
    options.ciede2000_on_gpu = route_on_gpu(arguments.ciede2000_on, arguments, options.ciede2000_on_gpu);
    options.ms_ssim_on_gpu = route_on_gpu(arguments.ms_ssim_on, arguments, options.ms_ssim_on_gpu);
    if (arguments.vship) {
        options.vship_build = vship_build_from(*arguments.vship);
    }
    options.n_threads = arguments.threads.value_or(0);
    options.n_subsample = arguments.subsample;
    options.scale_algorithm = arguments.scaler;
    options.scale_direction = ScaleDirection::source_to_distorted;  // also for both: its first row
    for (const Choice<ScaleDirection>& direction : scale_direction_choices) {
        if (direction.word == arguments.scale_to) {
            options.scale_direction = direction.value;
        }
    }
    options.set_compared_range(range_of(arguments));
    for (const Choice<CropMode>& mode : crop_mode_choices) {
        if (mode.word == arguments.black_bars) {
            options.crop_mode = mode.value;
        }
    }
    options.source_lead_frames = arguments.source_lead.value_or(0);
    options.test_lead_frames = arguments.test_lead.value_or(0);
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

// Where SSIMULACRA2 and Butteraugli run: as the window runs them, on the GPU
// where one can and on the CPU without one (so that a score of theirs saved
// from the CPU is calculated again where the GPU can); on the CPU with --cpu.
PerceptualBackends perceptual_backends(const CompareArguments& arguments) {
    if (!arguments.cpu) {
        return automatic_perceptual_backends;
    }
    return {{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}};
}

namespace {

// A preset's display, the compared frames scaled up to fill it with `fill`
// (--cvvdp-fill), else not, as for a video added to the window.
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

// What the command asks for that this C++ version cannot do yet, or
// nothing.
std::optional<std::string> not_yet(const CompareArguments& arguments, const Settings& settings,
                                   const std::vector<std::string>& asked) {
    const bool vmaf = has_vmaf_model_key(asked);
    const std::optional<std::string> vmaf_on = vmaf_where(arguments);
    const bool cpu_metrics = std::any_of(asked.begin(), asked.end(), [](const std::string& key) {
        return is_cpu_metric(key);
    });
    // The app scores VMAF on the CPU, PSNR, SSIM and XPSNR (and their 6:1:1
    // forms) itself; with FFmpeg's frames, the C++ app pairs them itself only.
    const bool vmaf_on_cpu = vmaf && !(vmaf_on ? *vmaf_on == "gpu" : settings.default_vmaf_on_gpu);
    if ((cpu_metrics || vmaf_on_cpu) &&
        ascii_lower(platform::environment_variable("VML_VMAF_PIPES").value_or("")) == "canvas") {
        return "VMAF on the CPU, PSNR, SSIM or XPSNR with FFmpeg pairing the frames (VML_VMAF_PIPES=canvas)";
    }
    return std::nullopt;
}

namespace {

// Why `gpu` names no one GPU of `adapters` (more than one, or none), or
// nothing where it names one: the reason both --gpu's refusal and a chosen
// GPU's problem give, after what chose it.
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
    for (const std::string& name : names) {
        listed += (listed.empty() ? "" : ", ") + name;
    }
    return "no GPU here has that name. The GPUs here: " + listed + "; or auto.";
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
    if (making.empty()) {  // --list: its entries
        return "argument --difference: needs exactly two videos, and the list compares " + count;
    }
    return "argument --difference: needs exactly two videos, and with " + options + " the two test videos make " +
           count + " (" + (making.size() == 1 ? "leave it" : "leave them") + " out to subtract them)";
}

// Why --model's file cannot be VMAF's model, when VMAF is asked for and it
// names one that is not there: said before anything is calculated.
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
    const auto left_out = [&taken](bool given, const char* option) {
        if (!given) {
            taken.emplace_back(option);
        }
    };
    // (--list: the list gives the metrics, film grain choices and displays)
    left_out(arguments.metrics.has_value() || arguments.list, "--metrics");
    left_out(arguments.vmaf_on || arguments.cpu, "--vmaf-on");
    left_out(arguments.cambi_on || arguments.vmaf_on || arguments.cpu, "--cambi-on");
    left_out(arguments.ciede2000_on || arguments.vmaf_on || arguments.cpu, "--ciede2000-on");
    left_out(arguments.ms_ssim_on || arguments.vmaf_on || arguments.cpu, "--ms-ssim-on");
    left_out(arguments.vship.has_value(), "--vship");
    left_out(arguments.more_gpu_at_once.has_value(), "--more-gpu-at-once");
    left_out(arguments.film_grain.has_value() || arguments.list, "--film-grain");
    left_out(!arguments.cvvdp_displays.empty() || arguments.list, "--cvvdp-display");
    left_out(arguments.gpu_decode || arguments.no_gpu_decode, "--gpu-decode");
    left_out(arguments.vvc_decoder || arguments.no_gpu_decode, "--vvc-decoder");
    left_out(!gpu_from_settings, "--gpu");
    left_out(arguments.frame_counts.has_value(), "--frame-counts");
    left_out(!arguments.align.empty(), "--align");
    left_out(arguments.align_whole_video.has_value(), "--align-whole-video");
    left_out(arguments.test_remuxes.has_value(), "--test-remuxes");
    left_out(arguments.profile.cache_dir || arguments.profile.no_cache, "--cache-dir");
    if (arguments.segments_saved && !arguments.segments_profile && !arguments.segments_preset) {
        taken.emplace_back("--segments");  // "saved": the profile in use
    }
    if (arguments.notify) {
        taken.emplace_back("--notify");  // its services and message
    }
    return taken;
}

}  // namespace vml::cli
