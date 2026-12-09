#include "compare.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <ctime>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

#include "batch_file.h"
#include "codes.h"
#include "common.h"
#include "file_names.h"
#include "notify.h"
#include "report.h"
#include "stills.h"
#include "watch.h"
#include "weak_report.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/bd_rate_report.h"
#include "vml/bitrate_stats.h"
#include "vml/bitrate_store.h"
#include "vml/cancel.h"
#include "vml/comparison_list.h"
#include "vml/comparison_list_file.h"
#include "vml/comparison_run.h"
#include "vml/run_errors.h"
#include "vml/deadlines.h"
#include "vml/metric_availability.h"
#include "vml/colour.h"
#include "vml/crop_detect.h"
#include "vml/cvvdp.h"
#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/pair_alignment.h"
#include "vml/vmaf_hdr.h"
#include "vml/file_fingerprint.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_pairing.h"
#include "vml/frame_range.h"
#include "vml/frame_sync.h"
#include "vml/geometry.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_share.h"
#include "vml/gpu_vmaf.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/job_runner.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/number_format.h"
#include "vml/pair_job.h"
#include "vml/perceptual.h"
#include "vml/platform/console.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/run_line.h"
#include "vml/settings.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"
#include "vml/vship.h"
#include "vml/vmaf_v1_gpu.h"
#include "vml/vship_run.h"

namespace vml::cli {

namespace {

using Clock = std::chrono::steady_clock;

// How many of a video's weak segments --segments prints; its files and the
// --json have them all.
constexpr std::size_t shown_segments = 20;

// ----------------------------------------------------------------- the paths

bool has_magic(std::string_view text) { return text.find_first_of("*?[") != std::string_view::npos; }

// The first character of UTF-8 text. A byte that starts no whole sequence is
// a character of its own: a name on Linux need not be UTF-8.
std::string_view first_character(std::string_view text) {
    const auto lead = static_cast<unsigned char>(text.front());
    const std::size_t length = lead < 0xC0 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    if (length > text.size()) {
        return text.substr(0, 1);
    }
    for (std::size_t i = 1; i < length; ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) {
            return text.substr(0, 1);
        }
    }
    return text.substr(0, length);
}

// Whether a character is in the set of a [seq]: its characters, and ranges
// such as a-z. (UTF-8 text sorts in the order of its code points.)
bool in_character_set(std::string_view character, std::string_view set) {
    for (std::size_t i = 0; i < set.size();) {
        const std::string_view low = first_character(set.substr(i));
        i += low.size();
        if (i + 1 < set.size() && set[i] == '-') {
            const std::string_view high = first_character(set.substr(i + 1));
            i += 1 + high.size();
            if (low <= character && character <= high) {
                return true;
            }
        } else if (character == low) {
            return true;
        }
    }
    return false;
}

// Whether `name` matches a shell pattern (* ? [seq] [!seq]), as Python's
// fnmatch matches it, character by character; both as the system compares
// names (platform::name_as_compared).
bool name_matches(std::string_view name, std::string_view pattern) {
    if (pattern.empty()) {
        return name.empty();
    }
    if (pattern.front() == '*') {
        for (std::size_t skipped = 0;; skipped += first_character(name.substr(skipped)).size()) {
            if (name_matches(name.substr(skipped), pattern.substr(1))) {
                return true;
            }
            if (skipped == name.size()) {
                return false;
            }
        }
    }
    if (name.empty()) {
        return false;
    }
    const std::string_view character = first_character(name);
    if (pattern.front() == '?') {
        return name_matches(name.substr(character.size()), pattern.substr(1));
    }
    if (pattern.front() == '[') {
        // A "]" first in the set (after any "!") is one of its characters.
        std::size_t first = 1;
        if (first < pattern.size() && pattern[first] == '!') {
            ++first;
        }
        if (first < pattern.size() && pattern[first] == ']') {
            ++first;
        }
        const std::size_t close = pattern.find(']', first);
        if (close != std::string_view::npos) {
            std::string_view set = pattern.substr(1, close - 1);
            const bool negated = set.front() == '!';
            if (negated) {
                set.remove_prefix(1);
            }
            return in_character_set(character, set) != negated &&
                   name_matches(name.substr(character.size()), pattern.substr(close + 1));
        }
    }
    return name.front() == pattern.front() && name_matches(name.substr(1), pattern.substr(1));
}

// The files and folders a pattern names, as Python's glob.glob finds them:
// a name starting with "." only for a pattern part that does too.
std::vector<std::filesystem::path> glob(const std::string& pattern) {
    const std::filesystem::path whole = python_path(pattern);
    std::vector<std::filesystem::path> found{whole.root_path()};
    for (const std::filesystem::path& part : whole.relative_path()) {
        const std::string text = platform::path_text(part);
        const std::string compared_text = platform::name_as_compared(text);
        std::vector<std::filesystem::path> next;
        for (const std::filesystem::path& folder : found) {
            // A folder really named so ("[Group] Show") is not a pattern. Python's
            // glob would read it as a set of letters, and find nothing.
            std::error_code named;
            if (!has_magic(text) || std::filesystem::exists(folder / part, named)) {
                next.push_back(folder / part);
                continue;
            }
            std::error_code error;
            const std::filesystem::path listed = folder.empty() ? std::filesystem::path(".") : folder;
            for (auto entry = std::filesystem::directory_iterator(listed, error);
                 !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
                const std::string name = platform::path_text(entry->path().filename());
                if (name.starts_with(".") && !text.starts_with(".")) {
                    continue;
                }
                if (name_matches(platform::name_as_compared(name), compared_text)) {
                    next.push_back(folder / entry->path().filename());
                }
            }
        }
        found = std::move(next);
    }
    std::erase_if(found, [](const std::filesystem::path& path) {
        std::error_code error;
        return !std::filesystem::exists(path, error);
    });
    return found;
}

// A path's text as Python compares paths: on Windows ignoring case.
std::string comparable(const std::filesystem::path& path) {
    return platform::name_as_compared(platform::path_text(path));
}

// Whether `a` sorts before `b` as Python sorts paths: part by part, so that
// enc/b.mkv comes before "enc a/a.mkv".
bool sorts_before(const std::filesystem::path& a, const std::filesystem::path& b) {
    const auto parts = [](const std::filesystem::path& path) {
        const std::string text = comparable(path);
        const char separator = static_cast<char>(std::filesystem::path::preferred_separator);
        std::vector<std::string> split;
        std::size_t start = 0;
        for (std::size_t end = text.find(separator); end != std::string::npos; end = text.find(separator, start)) {
            split.push_back(text.substr(start, end - start));
            start = end + 1;
        }
        split.push_back(text.substr(start));
        return split;
    };
    return parts(a) < parts(b);
}

// A path resolved, as Python's path.resolve() resolves it: a path that
// cannot be followed (under a folder that cannot be read, on a drive Windows
// cannot resolve) stays as it is, made absolute. weakly_canonical gives an
// empty path then, which made every such video the same one.
std::filesystem::path resolved_path(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path absolute = std::filesystem::absolute(path, error);
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(absolute, error);
    return error ? absolute : resolved;
}

}  // namespace

std::string resolved(const std::filesystem::path& path) { return comparable(resolved_path(path)); }

namespace {

// ------------------------------------------------------------------- colours

// The note for a video read without colour tags: that it was read as SDR
// (colour.h's video_colour's guess), as HDR10 without its tags is too, with
// the colour matrix the pair is read with (with_shared_matrix): its own, the
// other video's, or the reference's guess. `source` is the reference.
std::string guessed_colour_note(const VideoInfo& info, const std::string& which, const VideoInfo& source,
                                const VideoInfo& distorted) {
    const bool reference = &info == &source;
    const VideoInfo& other = reference ? distorted : source;
    const std::string guess =
        !is_untagged_tag(info.color_space)   ? "with its colour matrix, " + info.color_space
        : !is_untagged_tag(other.color_space) ? "with the other video's colour matrix, " + other.color_space
        : source.height > 650 ? std::string(reference ? "BT.709, as it is over 650 lines"
                                                      : "BT.709, as the reference is over 650 lines")
                              : std::string(reference ? "BT.601, as it is 650 lines or fewer"
                                                      : "BT.601, as the reference is 650 lines or fewer");
    return which + " has no colour tags, so it was read as SDR (" + guess +
           "): HDR10 without its tags is read as SDR too, which changes CVVDP, SSIMULACRA2 and Butteraugli. If it "
           "is HDR10, give --colour pq-bt2020.";
}

// `info` with the colours --colour gives, when it has no colour tags of its
// own: the transfer, primaries and matrix, as ffprobe names them. A matrix
// it does say is kept.
VideoInfo with_assumed_colour(VideoInfo info, const std::optional<std::string>& colour) {
    if (!colour || has_colour_tags(info)) {
        return info;
    }
    struct Colours {
        const char* transfer;
        const char* primaries;
        const char* matrix;
    };
    static const std::map<std::string, Colours, std::less<>> assumed{
        {"pq-bt2020", {"smpte2084", "bt2020", "bt2020nc"}},
        {"hlg-bt2020", {"arib-std-b67", "bt2020", "bt2020nc"}},
        {"bt709", {"bt709", "bt709", "bt709"}},
    };
    const Colours& colours = assumed.at(*colour);
    info.color_transfer = colours.transfer;
    info.color_primaries = colours.primaries;
    if (is_untagged_tag(info.color_space)) {
        info.color_space = colours.matrix;
    }
    return info;
}

// The note for a video whose result scaled one picture to the other's by a
// few lines (near_miss_crop): crops a few lines apart. None otherwise.
std::optional<std::string> near_miss_note(const TestVideo& video) {
    if (!video.result) {
        return std::nullopt;
    }
    const ComparisonResult& result = *video.result;
    const std::optional<NearMissCrop> near = near_miss_crop(result.source_info, result.distorted_info,
                                                            result.source_crop, result.distorted_crop,
                                                            result.scale_direction);
    if (!near) {
        return std::nullopt;
    }
    const auto size = [](Size of) { return std::to_string(of.first) + "x" + std::to_string(of.second); };
    return std::string(near->source_scaled ? "the reference's picture (" : "the test video's picture (") +
           size(near->scaled) + ") was scaled to the " + (near->source_scaled ? "test video's" : "reference's") +
           " (" + size(near->target) + "): the same picture cropped a few lines apart, which lowers every score. "
           "If the test video was cropped otherwise, give both crops: --source-crop and --test-crop T:B:L:R";
}

// The note for a video read with the other's colour tags, `lender`'s
// (with_shared_colours).
std::string taken_colour_note(const VideoInfo& lender, const std::string& which, const std::string& other) {
    return which + " has no colour tags, so it was taken to have " + other + "'s (transfer " + lender.color_transfer +
           ", primaries " + lender.color_primaries +
           "). CVVDP, SSIMULACRA2 and Butteraugli depend on them: --colour says what they are, if they are not "
           "those.";
}

// A video as the command reads it (ComparisonReads), or why the command does not say how to read it (`wrong`)
struct CommandRead {
    std::optional<VideoInfo> info;
    std::string wrong;
};

// ------------------------------------------------------------------- options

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
        return {arguments.frames->first, arguments.frames->second, true};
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

namespace {

// Where SSIMULACRA2 and Butteraugli run: as the window runs them, on the GPU
// where one can and on the CPU without one (so that a score of theirs saved
// from the CPU is calculated again where the GPU can); on the CPU with --cpu.
PerceptualBackends perceptual_backends(const CompareArguments& arguments) {
    if (!arguments.cpu) {
        return {automatic_perceptual_backends.begin(), automatic_perceptual_backends.end()};
    }
    return {{"ssimulacra2", "cpu"}, {"butteraugli", "cpu"}};
}

// Starts the GPU checks a run of `metrics` needs (gpu_checks_for), in the
// background while the videos are read, rather than one after another as
// they are set up, and where the videos may be decoded on the GPU, which
// decoders `ffmpeg` and the GPUs have. Their answers are kept, and a caller
// that asks while one runs waits for it. The checks still running when the
// futures go are waited for.
struct StartedGpuChecks {
    std::vector<std::shared_future<void>> checks;  // what the run waits for before it starts
    // Then, for a GPU metric, the GPU's free memory read once ahead of the first GPU task, which would wait ~0.3 s
    // for that first read (prepare_gpu_memory_reads): beside the run's start, not waited for by it.
    std::future<void> memory_reads;
    // What the run's children started ahead warm up (ChildrenAhead).
    ChildWarmUp warm_up;
};

StartedGpuChecks start_gpu_checks(const CompareArguments& arguments, const Settings& settings,
                                  const std::vector<std::string>& metrics, const std::string& ffmpeg) {
    const VmafOptions options = row_options(arguments, settings, metrics);
    StartedGpuChecks started;
    const GpuChecks gpu = gpu_checks_for(options, metrics, perceptual_backends(arguments));
    add_child_warm_up(started.warm_up, gpu);
    std::shared_future<void> checked;
    if (!gpu_checks_ready(gpu)) {
        checked = std::async(std::launch::async, [gpu] { run_gpu_checks(gpu); }).share();
        started.checks.push_back(checked);
    }
    if (gpu.gpu_kind) {
        started.memory_reads = std::async(std::launch::async, [checked] {
            if (checked.valid()) {
                checked.wait();
            }
            prepare_gpu_memory_reads();
        });
    }
    if (options.gpu_decode) {
        // The GPUs' decoders and FFmpeg's (0.05 to 0.25 s), asked while the
        // videos are read, not as the first video is planned
        started.checks.push_back(
            std::async(std::launch::async, [ffmpeg] { DecodingCapabilities::remembered(ffmpeg); }).share());
    }
    return started;
}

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

namespace {

// The note for HDR video whose CVVDP modelled the SDR display chosen as the
// app's default in Settings, or nothing.
std::optional<std::string> sdr_display_note(const CompareArguments& arguments, const VideoInfo& source,
                                            const TestVideo& video, const std::vector<CvvdpDisplayChoice>& displays) {
    const std::optional<VideoColour> colour = colour_of(source);
    // (a list names its displays: nothing to advise)
    if (std::find(video.metrics.begin(), video.metrics.end(), "cvvdp") == video.metrics.end() || arguments.list ||
        !arguments.cvvdp_displays.empty() || displays.empty() || displays.front().second.display.hdr || !colour ||
        !colour->hdr()) {
        return std::nullopt;
    }
    return "the video is HDR, and CVVDP modelled the SDR display chosen as the app's default, " +
           python_string_repr(displays.front().first) + ". --cvvdp-display " +
           python_string_repr(std::string(hdr_cvvdp_preset)) +
           " (or another HDR preset, or Automatic in the app's Settings) models an HDR one.";
}

// What the command asks for that this C++ version cannot do yet, or
// nothing.
std::optional<std::string> not_yet(const CompareArguments& arguments, const Settings& settings,
                                   const std::vector<std::string>& asked) {
    const bool vmaf = std::any_of(asked.begin(), asked.end(), [](const std::string& key) {
        return key == "vmaf" || key == "vmaf_neg" || key == "vmaf_v1";
    });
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

// What this C++ version cannot do yet of a video's VMAF on the GPU (a task
// of its own, plan_tasks), or nothing.
std::optional<std::string> gpu_not_yet(const std::vector<MetricTask>& tasks) {
    // VMAF's task alone: Vship's, in the GPU's queue too, pairs its frames
    // itself whatever VML_VMAF_PIPES says.
    if (std::none_of(tasks.begin(), tasks.end(), [](const MetricTask& task) { return task.backend == gpu_vmaf_task; })) {
        return std::nullopt;
    }
    if (ascii_lower(platform::environment_variable("VML_VMAF_PIPES").value_or("")) == "canvas") {
        return "VMAF on the GPU with FFmpeg pairing the frames (VML_VMAF_PIPES=canvas)";
    }
    return std::nullopt;
}

// ------------------------------------------------------------------- the run

// --timeout, as the run goes: a thread that checks the run's deadline
// (Deadlines) ten times a second and cancels the run when it is due, or ends
// the command outside the run. Nothing runs without the option.
// (--video-timeout is the run's own: run_comparisons.)
class RunWatch {
    using Clock = std::chrono::steady_clock;

public:
    RunWatch(const CompareArguments& arguments, CancelToken cancel, std::shared_ptr<Progress> progress,
             std::shared_ptr<std::atomic<RunStage>> stage)
        : timeout_(arguments.timeout),
          cancel_(std::move(cancel)),
          progress_(std::move(progress)),
          stage_(std::move(stage)),
          began_(Clock::now()),
          deadlines_(0.0, timeout_ ? std::optional<double>(static_cast<double>(*timeout_)) : std::nullopt,
                     std::nullopt) {
        if (timeout_) {
            thread_ = std::thread([this] { watch(); });
        }
    }
    ~RunWatch() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        woken_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    }
    RunWatch(const RunWatch&) = delete;
    RunWatch& operator=(const RunWatch&) = delete;

    // The run is over: the stage is outside it from now, set under the lock
    // the watch decides under, so that a --timeout due as the run ends has
    // either cancelled it already or ends the command.
    void run_ended() {
        const std::lock_guard lock(mutex_);
        *stage_ = RunStage::outside;
    }

    // The files' bitrate is read for the reports (read_bitrate_stats), after
    // the run: --timeout then stops the reading only. run_ended after it.
    void reading_bitrate() {
        const std::lock_guard lock(mutex_);
        *stage_ = RunStage::reading_bitrate;
    }

    // Whether --timeout cancelled the run.
    bool timed_out() const { return timed_out_; }

private:
    double seconds() const { return std::chrono::duration<double>(Clock::now() - began_).count(); }

    void watch() {
        std::unique_lock lock(mutex_);
        while (!woken_.wait_for(lock, std::chrono::milliseconds(100), [this] { return stopping_; })) {
            const TimeoutAction action =
                deadlines_.due(seconds()).run ? on_run_timeout(*stage_, cancel_.cancelled()) : TimeoutAction::nothing;
            if (action == TimeoutAction::end_command) {
                // Before the run, or while the results are written, as Ctrl+C then: the command ends at once.
                progress_->problem("Timed out after --timeout's " + std::to_string(*timeout_) + " s");
                platform::end_process_now(exit_timeout);
            }
            if (action == TimeoutAction::cancel_run) {
                timed_out_ = true;
                progress_->message("Timed out after --timeout's " + std::to_string(*timeout_) + " s: cancelling...");
                app_log::write(app_log::Level::info, "vml.job_runner", "Run: cancel requested (--timeout)");
                cancel_.cancel();
                stop_gpu_probes();
            }
            if (action == TimeoutAction::stop_reading) {
                // The run is over and not timed out: the bitrate's reading stops, and the results are given.
                progress_->message("Timed out after --timeout's " + std::to_string(*timeout_) +
                                   " s: the bitrate's reading stops");
                cancel_.cancel();
            }
        }
    }

    const std::optional<long long> timeout_;
    CancelToken cancel_;
    const std::shared_ptr<Progress> progress_;
    const std::shared_ptr<std::atomic<RunStage>> stage_;
    const Clock::time_point began_;
    std::mutex mutex_;
    std::condition_variable woken_;
    bool stopping_ = false;
    Deadlines deadlines_;
    std::atomic<bool> timed_out_ = false;
    std::thread thread_;  // last: it starts once the rest is made
};

// Each video that --video-timeout stopped (`timed_out`: each job's), as the
// results say it: what it had not finished failed with the code timed_out,
// where the run would say only that it was cancelled.
void say_timed_out_videos(const std::vector<TestVideo*>& targets, const std::vector<bool>& timed_out,
                          long long video_timeout) {
    const std::string why =
        "its run took more than --video-timeout's " + std::to_string(video_timeout) + " s, and was stopped";
    for (std::size_t index = 0; index < targets.size() && index < timed_out.size(); ++index) {
        if (!timed_out[index]) {
            continue;
        }
        TestVideo& video = *targets[index];
        if (!video.result) {
            video.error = why;
            video.error_code = codes::timed_out;
        }
        std::vector<std::pair<std::string, std::string>> failures;
        for (const std::string& key : video.metrics) {
            if (!video.result || !video.result->has_metric(key)) {
                failures.emplace_back(key, why);
                video.failure_codes[key] = codes::timed_out;
            }
        }
        video.failures = std::move(failures);
        if (video.facts) {
            for (auto& [key, outcome] : video.facts->metrics) {
                if (outcome.status == metric_failed || outcome.status == metric_cancelled) {
                    outcome = MetricOutcome{metric_failed, why, codes::timed_out};
                }
            }
        }
    }
}

// Where job `index`'s scores are saved (`folder`: the saved scores; none,
// --no-save, saves nothing), or none: a video whose save_scores is false.
std::optional<SaveTarget> save_target(const TestVideo& video, const std::optional<std::filesystem::path>& folder) {
    if (!folder || !video.save_scores) {
        return std::nullopt;
    }
    return SaveTarget{*folder, video.saved_path(), video.request.recipe, platform::path_text(video.path.stem()),
                      video.saved_metrics};
}

// Where a video answered by its saved scores alone is saved again once its
// frames are counted: under the metrics its saved scores were found by.
std::optional<SaveTarget> resave_target(const TestVideo& video, const std::optional<std::filesystem::path>& folder) {
    if (!folder || !video.save_scores) {
        return std::nullopt;
    }
    return SaveTarget{*folder, video.saved_path(), video.request.recipe, platform::path_text(video.path.stem()),
                      video.request.metrics};
}

// What the command line does with each event of the run (run_comparisons):
// each video's result, or why it or some of its metrics failed, kept in its
// TestVideo (`targets` holds each job's, `saved` each saved run's), and the
// run's progress shown (Progress). Called from the run's threads at once:
// each job's events come from one lane at a time, and what jobs share is
// locked.
class RunPrinter {
public:
    RunPrinter(const std::vector<TestVideo*>& targets, const std::vector<TestVideo*>& saved, Progress& progress,
               const CancelToken& cancel, std::optional<long long> video_timeout)
        : targets_(targets),
          saved_(saved),
          progress_(progress),
          cancel_(cancel),
          video_timeout_(video_timeout),
          timed_out_(targets.size(), false) {}

    // Each job: whether --video-timeout stopped it.
    std::vector<bool> timed_out() const {
        const std::lock_guard lock(mutex_);
        return timed_out_;
    }

    void operator()(const run_events::JobStarted& event) {
        TestVideo& target = video(event.job);
        if (progress_.jsonl()) {
            nlohmann::ordered_json who{{"path", platform::path_text(target.path)}};
            if (target.for_display_only) {
                who["cvvdp_display"] = target.display;
            }
            progress_.name_job(event.job, who);
            nlohmann::ordered_json started{{"event", "video_started"}, {"job", event.job}};
            started.update(who);  // its path, and its display (a further one)
            progress_.event(std::move(started));
            return;
        }
        progress_.message(target.label() + ": started");
    }
    void operator()(const run_events::JobProgress& event) {
        for (const TaskSnapshot& task : event.tasks) {
            note_fallback(event.job, task.step);
        }
        if (progress_.jsonl()) {
            nlohmann::ordered_json listed = nlohmann::ordered_json::array();
            for (const TaskSnapshot& task : event.tasks) {
                listed.push_back({{"metrics", task.metric_keys},
                                  {"state", task.state},
                                  {"done", task.current},
                                  {"total", task.total},
                                  {"fps", task.fps}});
            }
            progress_.job_event(event.job, {{"event", "progress"}, {"tasks", std::move(listed)}});
            return;
        }
        std::string line;
        for (const std::string& part : metric_line(event.tasks, false).parts) {
            line += (line.empty() ? "" : "; ") + part;
        }
        if (!line.empty()) {
            progress_.job(event.job, video(event.job).label() + ": " + line, line_shape(event.tasks));
        }
    }
    void operator()(const run_events::JobScores& event) {
        TestVideo& target = video(event.job);
        target.result = *event.result;
        // Every plane calculated is saved; the outputs have those asked for.
        drop_planes_not_in(target.result->metric_results, target.metrics);
        using Kind = run_events::JobScores::Kind;
        if (event.kind == Kind::so_far || event.timed_out) {
            return;  // a timed-out video was said as it was stopped
        }
        if (event.kind == Kind::partly_failed) {
            append(target.failures, event.failures.empty() ? MetricFailures{{"", event.message}} : event.failures);
            progress_.finished(event.job, target.label() + ": some metrics FAILED: " + event.message, "partial");
            return;
        }
        // A cancelled run also sends what a video had finished, which the
        // tables and the JSON call cancelled. Judged by this job's own
        // result: the jobs of its other displays run on their own threads.
        const bool whole = std::all_of(target.metrics.begin(), target.metrics.end(),
                                       [&event](const std::string& key) { return event.result->has_metric(key); });
        const bool done = whole || !cancel_.cancelled();
        progress_.finished(event.job, target.label() + (done ? ": done" : ": cancelled"), done ? "done" : "cancelled");
    }
    void operator()(const run_events::JobFailed& event) {
        TestVideo& target = video(event.job);
        target.error = event.message;
        target.error_code = event.cause == FailureCause::cut_short       ? codes::cut_short
                            : event.cause == FailureCause::decode_failed ? codes::decode_failed
                                                                         : codes::run_failed;
        if (!event.timed_out) {
            progress_.finished(event.job, target.label() + ": FAILED: " + event.message, "failed");
        }
    }
    void operator()(const run_events::JobFacts& event) {
        TestVideo& target = video(event.job);
        target.facts = *event.facts;
        append(target.facts->metrics, target.not_applicable);
    }
    void operator()(const run_events::JobTimedOut& event) {
        {
            const std::lock_guard lock(mutex_);
            timed_out_[event.job] = true;
        }
        progress_.finished(event.job,
                           video(event.job).label() + ": timed out after --video-timeout's " +
                               std::to_string(video_timeout_.value_or(0)) + " s, stopped",
                           "timed_out");
    }
    void operator()(const run_events::ScoresSaved&) {}
    void operator()(const run_events::SaveFailed& event) {
        // With -q too: the run looks right, and nothing would say they are not kept.
        progress_.problem(video(event.job).label() + ": the scores could not be saved (" + event.error + ")");
    }
    void operator()(const run_events::RunCancelled&) {}  // said as the run ends
    void operator()(const run_events::CountingSaved&) {}
    void operator()(const run_events::SavedCounted& event) {
        if (event.counts) {
            saved_[event.saved]->result->frames_short = event.counts;
        }
        if (event.scored_bit_rate) {
            saved_[event.saved]->result->scored_bit_rate = event.scored_bit_rate;
        }
    }

private:
    TestVideo& video(std::size_t index) const { return *targets_[index]; }

    // A metric that fell back from the GPU, to the CPU or to stock Vship
    // 5.1.2, as its task's status says, or a video the app's own decoder
    // failed or refused and the pass decoded another way: a note, so that the
    // results (and the JSON) say where it was calculated or how it was
    // decoded, and why, not the CPU column alone.
    void note_fallback(std::size_t index, const RunStatus& step) {
        const std::optional<std::string> code = fallback_note_code(step.kind);
        if (!code) {
            return;
        }
        // The status as it is, less its "...": it names the metrics or the
        // pass, and why, where it knows.
        std::string note = fallback_note(step.text);
        if (note.find(" (") == std::string::npos) {
            note += " (the log, -v, says why)";
        }
        const std::lock_guard lock(mutex_);
        if (video(index).note(code->c_str(), note)) {
            if (progress_.jsonl()) {
                progress_.event({{"event", "note"},
                                 {"code", *code},
                                 {"text", note},
                                 {"videos", {platform::path_text(video(index).path)}}});
            } else {
                progress_.message(video(index).label() + ": " + note);
            }
        }
    }

    const std::vector<TestVideo*>& targets_;
    const std::vector<TestVideo*>& saved_;
    Progress& progress_;
    const CancelToken& cancel_;
    const std::optional<long long> video_timeout_;
    mutable std::mutex mutex_;  // guards the notes and timed_out_
    std::vector<bool> timed_out_;
};

// Runs the jobs and counts the saved runs' frames (run_comparisons),
// keeping each video's result, or why it or some of its metrics failed, in
// its TestVideo (`targets` holds each job's, `saved` each saved run's), and
// showing the run's progress (Progress). It returns once the run's saves are
// written, with whether --video-timeout stopped each job.
std::vector<bool> run(Session& session, RunRequest request, const std::vector<TestVideo*>& targets,
                      const std::vector<TestVideo*>& saved, Progress& progress, const CancelToken& cancel,
                      std::optional<long long> video_timeout) {
    // The line being redrawn is drawn with new figures once a second while
    // the jobs last, and ends with the run, however the run ends: after its
    // saves, which the results written next, and the run's time, follow. A
    // run that only counts saved videos' frames draws none.
    struct EndsTheLine {
        Progress* progress;
        ~EndsTheLine() {
            if (progress != nullptr) {
                progress->done();
            }
        }
    } const ends_the_line{request.jobs.empty() ? nullptr : &progress};
    if (ends_the_line.progress != nullptr) {
        progress.start();
    }
    RunPrinter printer(targets, saved, progress, cancel, video_timeout);
    run_comparisons(
        session, std::move(request), [&printer](const RunEvent& event) { std::visit(printer, event); }, cancel);
    return printer.timed_out();
}

// The window's warning before SSIMULACRA2 or Butteraugli on the CPU for a
// long video (MainWindow::confirm_long_cpu_perceptual), as a note: the run
// goes on, as nothing is asked on the command line.
std::string long_cpu_run_note(const LongCpuRun& run) {
    std::string metrics;
    for (const std::string& key : run.keys) {
        metrics += (metrics.empty() ? "" : " and ") + std::string(metric_definition(key).label);
    }
    const auto [count, unit] = rough_time(run.scoring_seconds);
    return metrics + " on the CPU (no GPU found for " + (run.keys.size() == 1 ? "it" : "them") + ") for " +
           format_hms(run.video_seconds) +
           " of video: about " + std::to_string(count) + " " + std::string(unit) + (count == 1 ? "" : "s") +
           " of scoring on a 24-core CPU. Not recommended for over 10 minutes; --range scores a part.";
}

// Adds the job that calculates what `video` asks for, less what is saved
// under `cache_folder` (when `use_saved`; a saved comparison's files are
// recorded there when `save`); with everything saved, takes the
// saved result and adds none (the Python app's cli._queue). `setup` is
// pair_setup's (pair_job.h). Returns what this version cannot do yet of the
// job's VMAF on the GPU (gpu_not_yet), or nothing.
std::optional<std::string> queue(TestVideo& video, const VideoInfo& source, PairSetup setup,
                                 const PerceptualBackends& backends, const CvvdpSettings& cvvdp, bool use_saved,
                                 bool save, const std::filesystem::path& cache_folder, std::vector<VmafJob>& jobs) {
    // The request the window makes for a row: what the saved scores are
    // looked up and saved under, so that the window and vml-cli find each other's.
    const std::map<std::string, std::string> chosen(backends.begin(), backends.end());
    const auto asks = [&video](std::string_view key) {
        return std::find(video.metrics.begin(), video.metrics.end(), key) != video.metrics.end();
    };
    const auto on_gpu = [&asks, &chosen](const char* key) {
        const auto backend = chosen.find(key);
        return asks(key) && (backend == chosen.end() || backend->second == "gpu");
    };
    if (video.options.vship_build == VshipBuild::fast && vship_build_bundled(VshipBuild::stock) &&
        (asks("cvvdp") || on_gpu("ssimulacra2") || on_gpu("butteraugli"))) {
        // Vship-fast's probe, started with the run (start_gpu_checks),
        // answered first: where only 5.1.2 found a GPU, the request asks for
        // 5.1.2's scores (vship_build_in_use), which is what is calculated.
        detect_vship_device(VshipBuild::fast, gpu_probes_token());
    }
    video.request = analysis_request(video.options, video.metrics, chosen, cvvdp, source, *video.info);
    video.saved_metrics =
        analysis_request(video.options, with_planes(video.metrics), chosen, cvvdp, source, *video.info).metrics;
    std::optional<ComparisonResult> saved;
    if (use_saved) {
        // With PSNR YUV's and SSIM YUV's Y, which let them calculate their U and V alone (keep_exact_lumas).
        std::vector<MetricRequestSpec> lumas;
        std::copy_if(video.saved_metrics.begin(), video.saved_metrics.end(), std::back_inserter(lumas),
                     [](const MetricRequestSpec& spec) { return spec.key == "psnr_yuv_y" || spec.key == "ssim_yuv_y"; });
        if (auto found = load_result(cache_folder, source.path, video.saved_path(), video.request.recipe,
                                     video.request.metrics, video.request.perceptual_backends, lumas)) {
            saved = std::move(found->first);
            // The videos as read now, as the window takes them
            // (on_saved_found): saved scores keep fewer details (the lead-in
            // the frame counts follow from), and an older version may have
            // taken the whole file's bitrate. A resolution test's test video
            // is the reference.
            saved->source_info.take_current_reading(source);
            saved->distorted_info.take_current_reading(*video.info);
            // Saved by an older version: its files recorded now, so that it
            // is found when they move (not with --no-save).
            if (save) {
                record_saved_files(cache_folder, source.path, video.saved_path(), video.request.recipe);
            }
        }
    }
    // The saved scores the run keeps, by the window's rule.
    MetricResultSet kept;
    if (saved) {
        // A metric set to the GPU keeps a CPU score only without a GPU the
        // video's Vship build can use; the probe runs only if a score needs
        // that answer.
        const VshipBuild build = video.options.vship_build;
        kept = kept_scores(
            *saved, video.request.metrics, video.metrics, chosen,
            [build](const std::string&) { return detect_vship_device(build, gpu_probes_token()).first.has_value(); },
            colour_tags(source, *video.info));
    }
    if (std::all_of(video.metrics.begin(), video.metrics.end(), [&kept](const std::string& key) { return kept.has(key); })) {
        // Everything asked for is saved: nothing to run, as the window runs
        // nothing for a row that has its scores.
        video.result = std::move(saved);
        drop_planes_not_in(video.result->metric_results, video.metrics);  // a Y loaded for keep_exact_lumas
        video.from_cache = true;
        RunFacts facts;
        facts.settings = VideoSettings{source, *video.info, setup.options, video.metrics, backends, cvvdp};
        for (const std::string& key : video.metrics) {
            facts.metrics.emplace_back(key, MetricOutcome{metric_saved, ""});
        }
        append(facts.metrics, video.not_applicable);
        video.facts = std::move(facts);
        return std::nullopt;
    }
    std::vector<std::string> calculated = video.metrics;
    std::erase_if(calculated, [&kept](const std::string& key) { return kept.has(key); });
    if (const std::optional<LongCpuRun> run = long_cpu_run(calculated, source, *video.info, setup.options);
        run && !detect_vship_device(setup.options.vship_build, gpu_probes_token()).first.has_value()) {
        video.note(codes::long_cpu_run, long_cpu_run_note(*run));
    }
    if (kept.empty()) {
        saved.reset();
    }
    jobs.push_back(pair_job(source, *video.info, std::move(setup), video.metrics, backends, cvvdp, std::move(saved),
                            std::move(kept), video.path));
    return gpu_not_yet(jobs.back().tasks);
}

std::string ffmpeg_problem(const ToolsStatus& status) {
    std::string text = "FFmpeg cannot be used:";
    for (const std::string& problem : status.problems()) {
        text += "\n  " + problem;
    }
#ifdef _WIN32
    // The window downloads it into a folder this program uses too (the
    // settings' FFmpeg folder).
    return text + "\nOpen the VideoMetricsLab window once and click \"Download FFmpeg\", put ffmpeg and ffprobe on "
                  "PATH, or set FFmpeg's folder in the app's Settings tab.";
#else
    return text + "\nPut ffmpeg and ffprobe on PATH, or set FFmpeg's folder in the app's Settings tab.";
#endif
}

}  // namespace

std::filesystem::path python_path(const std::string& text) {
#ifdef _WIN32
    constexpr char separator = '\\';
    std::string normal = text;
    std::replace(normal.begin(), normal.end(), '/', '\\');
#else
    constexpr char separator = '/';
    const std::string& normal = text;
#endif
    // The root (a drive, \\server\share, or a separator) is kept as it is;
    // after it, empty and "." parts are dropped.
    std::string root;
    std::size_t at = 0;
#ifdef _WIN32
    if (normal.size() >= 2 && normal[1] == ':') {
        root = normal.substr(0, 2);
        at = 2;
    } else if (normal.starts_with("\\\\") && normal.size() > 2 && normal[2] != '\\') {
        const std::size_t server_end = normal.find('\\', 2);
        const std::size_t share_end =
            server_end == std::string::npos ? std::string::npos : normal.find('\\', server_end + 1);
        root = normal.substr(0, share_end);
        at = share_end == std::string::npos ? normal.size() : share_end;
    }
#else
    if (normal.starts_with("//") && !normal.starts_with("///")) {
        root = "/";  // Python keeps exactly two leading slashes
    }
#endif
    if (at < normal.size() && normal[at] == separator) {
        root += separator;
        while (at < normal.size() && normal[at] == separator) {
            ++at;
        }
    }
    std::string rest;
    while (at < normal.size()) {
        std::size_t end = normal.find(separator, at);
        if (end == std::string::npos) {
            end = normal.size();
        }
        const std::string part = normal.substr(at, end - at);
        if (!part.empty() && part != ".") {
            rest += (rest.empty() ? "" : std::string(1, separator)) + part;
        }
        at = end + 1;
    }
    const std::string whole = root + rest;
    return platform::path_from_text(whole.empty() ? "." : whole);
}

std::vector<std::filesystem::path> expand_tests(const std::vector<std::string>& patterns,
                                                const std::filesystem::path& reference) {
    return expand_videos(patterns, reference);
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

std::optional<std::string> not_in_scores_file(const std::string& video, const ComparisonResult& result) {
    const RateRefusal refusal = rate_refusal(result);
    if (refusal == RateRefusal::none) {
        return std::nullopt;
    }
    return video + ": not in the scores file: " + rate_refusal_reason(refusal);
}

std::optional<std::string> another_take_left_out(const TestVideo& video) {
    if (video.variant.empty()) {
        return std::nullopt;
    }
    return video.name() + ": not in the scores file: another take of " + platform::path_text(video.path.filename()) +
           ", one point per file";
}

std::vector<std::filesystem::path> expand_videos(const std::vector<std::string>& patterns,
                                                 const std::optional<std::filesystem::path>& excluded) {
    std::vector<std::filesystem::path> found;
    std::set<std::string> found_files;  // each path found, resolved()
    const auto add = [&found, &found_files](const std::filesystem::path& path, const std::string& file) {
        if (found_files.insert(file).second) {
            found.push_back(path);
        }
    };
    const std::optional<std::string> excluded_file = excluded ? std::optional(resolved(*excluded)) : std::nullopt;
    for (const std::string& text : patterns) {
        const std::filesystem::path path = python_path(text);
        std::error_code error;
        if (std::filesystem::exists(path, error) || !has_magic(text)) {
            add(path, resolved(path));
            continue;
        }
        std::vector<std::filesystem::path> matches;
        for (const std::filesystem::path& match : glob(text)) {
            if (std::filesystem::is_regular_file(match, error)) {
                matches.push_back(python_path(platform::path_text(match)));
            }
        }
        std::sort(matches.begin(), matches.end(), sorts_before);
        if (matches.empty()) {
            found.push_back(path);  // named in the results as not read (found_nothing)
        }
        for (const std::filesystem::path& match : matches) {
            if (const std::string file = resolved(match); file != excluded_file) {
                add(match, file);
            }
        }
    }
    // Made absolute: the paths are recorded (the saved scores' context.json,
    // the saved bitrate, the JSON) and read again from other folders.
    for (std::filesystem::path& path : found) {
        path = absolute_path(path);
    }
    return found;
}

std::optional<std::string> found_nothing(const std::filesystem::path& path) {
    std::error_code error;
    if (has_magic(platform::path_text(path)) && !std::filesystem::exists(path, error)) {
        return "no file matches it";
    }
    return std::nullopt;
}

namespace {

// Ctrl+C: outside the run, the command ends at once with exit code 130 and
// nothing more, as the Python app's KeyboardInterrupt ends it. An FFmpeg
// check or ffprobe under way ends with it, as this process's job ends.
// During the run (RunStage::running), the run is cancelled and what finished is
// reported, and the GPU checks started with the command are ended (a task
// of the run may be waiting for one: nothing after the run asks for one);
// a second Ctrl+C (or SIGTERM) ends the command at once, for a
// run whose cancel does not come back (a GPU driver that hangs). Closing the
// console window (or End task on it) is a Ctrl+C. Set up
// first: the checks and probes before the run can take a while (60 s for
// ffprobe on a slow share). The handler outlives the command, so it shares
// what it uses.
// Returns the same, for other ends of the run (--cancel-on-stdin-eof),
// taking what to say ("Cancelling..." for Ctrl+C).
std::function<void(const std::string&)> cancel_on_interrupt(CancelToken cancel,
                                                            const std::shared_ptr<Progress>& progress,
                                                            const std::shared_ptr<std::atomic<RunStage>>& stage) {
    auto asked = std::make_shared<std::atomic<bool>>(false);
    const std::function<void(const std::string&)> interrupt = [cancel, progress, stage,
                                                               asked](const std::string& saying) mutable {
        // While the bitrate is read after the run, as during it: the reading stops, and the results are given.
        if ((*stage != RunStage::running && *stage != RunStage::reading_bitrate) || asked->exchange(true)) {
            platform::end_process_now(exit_cancelled);
        }
        progress->message(saying);
        app_log::write(app_log::Level::info, "vml.job_runner", "Run: cancel requested");
        cancel.cancel();
        stop_gpu_probes();
    };
    platform::on_interrupt([interrupt] { interrupt("Cancelling..."); });
    return interrupt;
}

// --cancel-on-stdin-eof: standard input read to its end on a thread of its
// own, which then cancels the run as Ctrl+C does (`interrupt`): unless the
// results are given already (`stage`), when a program that has read them
// closes it and the command ends as the run did. Whatever is written to it
// is read and dropped.
void cancel_at_end_of_input(const std::function<void(const std::string&)>& interrupt,
                            const std::shared_ptr<std::atomic<RunStage>>& stage) {
    std::thread([interrupt, stage] {
        char buffer[4096];
        while (std::fread(buffer, 1, sizeof buffer, stdin) > 0) {
        }
        if (*stage != RunStage::results_given) {
            interrupt("Standard input ended: cancelling...");
        }
    }).detach();
}

// Whether looking for `video`'s film grain failed (scan_stream_start).
bool film_grain_not_known(const VideoInfo& video) {
    const std::string codec = ascii_lower(video.codec_name);
    return !video.film_grain && (codec == "h264" || codec == "hevc" || codec == "vvc" || codec == "av1");
}

// Plans each test video's comparison with the reference: the metrics it can
// be compared on, notes on what the reader should know, and the jobs that
// calculate what is not saved: its own, and one of CVVDP alone for each
// further display.
class ComparisonPlanner {
public:
    ComparisonPlanner(const CompareArguments& arguments, const Settings& settings, const VideoInfo& source,
                      const std::vector<CvvdpDisplayChoice>& displays, std::vector<std::string> asked,
                      bool metrics_named, const SavedScoresUse& saved)
        : arguments_(arguments),
          settings_(settings),
          source_(source),
          displays_(displays),
          asked_(std::move(asked)),
          metrics_named_(metrics_named),
          backends_(perceptual_backends(arguments)),
          // The saved scores know a video by its file, not by the colours it
          // was read with, so --colour scores are neither read nor saved.
          use_saved_(saved.read && !arguments.colour),
          save_(saved.save),
          cache_folder_(saved.folder),
          read_alignment_(saved.read) {
        note_argument_use(source);
    }

    // The command's videos: plans the comparisons of the video at `path`
    // (as `read` gives it: it throws ProbeError where the video cannot be
    // read), each way the command compares it, added to `list`; kept in
    // `videos` with why it is not compared, if it is not. Returns what the
    // command line cannot do yet of it, or nothing.
    std::optional<std::string> plan(const std::filesystem::path& path, const std::function<CommandRead()>& read,
                                    const std::string& ffmpeg);
    // Plans each --resolution-test (the reference with itself, scaled down
    // and back), after the test videos, added to `list`. Returns what the
    // command line cannot do yet of it, or nothing.
    std::optional<std::string> plan_resolution_tests(const std::string& ffmpeg);
    // --list: plans `given`'s entries as they are, in order, each video
    // read once: `read(i)` reads `tests[i]`. Returns what the command line
    // cannot do yet of it, or nothing.
    std::optional<std::string> plan_list(const ComparisonList& given,
                                         const std::function<CommandRead(std::size_t)>& read,
                                         const std::vector<std::filesystem::path>& tests, const std::string& ffmpeg);
    // Each job's video, once every video is planned (the lists no longer grow).
    std::vector<TestVideo*> job_targets();
    // What --align on checks a pair whose lengths differ with: ffprobe, where it says
    // so, and what stops it. Unset, no pair is checked (the lengths' refusal stands).
    // While a check runs, the command is in its run (`stage`): Ctrl+C, --cancel-on-stdin-eof and
    // --timeout cancel it as they cancel a run, and the results are still given.
    void use_for_alignment(std::string ffprobe, Progress* progress, CancelToken cancel,
                           std::shared_ptr<std::atomic<RunStage>> stage) {
        ffprobe_ = std::move(ffprobe);
        progress_ = progress;
        cancel_ = std::move(cancel);
        stage_ = std::move(stage);
    }
    // What the command asked for that no video used (--fps with no raw
    // stream, say), once every video is planned: about the command, not
    // about any video's scores, so not among its notes. Nothing when no test
    // video was read (its error says why).
    std::vector<std::string> unused_argument_notes() const;

    std::vector<TestVideo> videos;
    std::vector<VmafJob> jobs;
    // What is compared, entry by entry (--save-list writes it): the
    // command's, or --list's.
    ComparisonList list;
    // Why the command is wrong, once a test video turns out to be a raw
    // stream or raw YUV file that it does not give what it needs for
    // (ComparisonReads).
    std::optional<std::string> command_wrong;

private:
    void leave_out_unavailable(TestVideo& video, const VmafOptions& options) const;
    void add_colour_notes(TestVideo& video) const;
    void add_film_grain_notes(TestVideo& video) const;
    // The comparison every entry starts from: the command's options,
    // metrics and CVVDP display, for the video at `path`.
    ComparisonEntry entry_for(const std::filesystem::path& path) const;
    std::vector<ComparisonEntry> entries_of(const std::filesystem::path& path, const VideoInfo& info);
    // The test video at `path` as `read` gives it, the crops given checked
    // against it; none where it is not compared (kept in `videos` with why).
    std::optional<VideoInfo> read_test(const std::filesystem::path& path, const std::function<CommandRead()>& read,
                                       const CropEdges& source_crop, const CropEdges& test_crop);
    // `entry` added to `list` and planned, and after it CVVDP on each further
    // display of the command's (the further entries' too).
    std::optional<std::string> add_and_plan(const ComparisonEntry& entry, const VideoInfo* info,
                                            const std::optional<std::string>& width_note, const std::string& ffmpeg);
    // Plans `entry` by its kind: a resolution test (`width_note` said first,
    // where given), CVVDP on another display, or a video read as `info`.
    std::optional<std::string> plan_listed(const ComparisonEntry& entry, const VideoInfo* info,
                                           const std::optional<std::string>& width_note, const std::string& ffmpeg);
    std::optional<std::string> plan_entry(const ComparisonEntry& entry, const VideoInfo& info,
                                          const std::string& ffmpeg);
    std::optional<std::string> plan_resolution_test(const ComparisonEntry& entry,
                                                    const std::optional<std::string>& width_note,
                                                    const std::string& ffmpeg);
    std::optional<std::string> queue_jobs(TestVideo& video, const ComparisonEntry& entry, const std::string& ffmpeg);
    void plan_other_display(const ComparisonEntry& entry);
    // Whether `video`'s scores may be read from the saved scores: those it
    // would save (TestVideo::save_scores).
    bool reads_saved(const TestVideo& video) const { return use_saved_ && video.save_scores; }
    // Marks the arguments that only some videos use as used by `video`.
    void note_argument_use(const VideoInfo& video);
    // --align on: a pair whose lengths alone differ, lined up by content (pair_alignment.h).
    // The entry to plan instead (its common length) where they line up from the start; none
    // where they do not, `video`'s error then saying what was found.
    std::optional<ComparisonEntry> aligned_entry(TestVideo& video, const ComparisonEntry& entry,
                                                 const std::string& ffmpeg);

    const CompareArguments& arguments_;
    const Settings& settings_;
    const VideoInfo& source_;
    const std::vector<CvvdpDisplayChoice>& displays_;
    const std::vector<std::string> asked_;
    // Whether the metrics were asked for by name (-m, or the list's): one
    // that cannot be calculated is then a failure, else a note.
    const bool metrics_named_;
    const PerceptualBackends backends_;
    const bool use_saved_;
    const bool save_;  // scores and records saved (not with --no-save or --no-cache)
    const std::filesystem::path cache_folder_;
    const bool read_alignment_;  // a pair's saved alignment read (not with --no-cache; saved as save_ says)
    std::string ffprobe_;
    Progress* progress_ = nullptr;
    CancelToken cancel_;
    std::shared_ptr<std::atomic<RunStage>> stage_;
    // Each job's video: its index, and for CVVDP on a further display, which.
    std::vector<std::pair<std::size_t, std::optional<std::size_t>>> job_videos_;
    // The entries whose CVVDP is queued, by path: their videos' indexes, which
    // CVVDP on a further display is planned with.
    std::map<std::filesystem::path, std::size_t> cvvdp_queued_;
    // Whether the reference or a test video read so far is a raw stream or
    // raw YUV file (--fps), a raw YUV file (--size, --pix-fmt), or has film
    // grain (--film-grain); and whether any test video was read.
    bool raw_stream_used_ = false;
    bool raw_yuv_used_ = false;
    bool film_grain_used_ = false;
    bool vvc_used_ = false;
    // Whether --scale-to both or --film-grain both compared any file twice.
    bool scale_paired_ = false;
    bool film_grain_paired_ = false;
    bool test_video_read_ = false;
};

// What the command could ask for when the two videos last differently: the
// end that compares to the shorter video's end, its last second partial
// (end_second_of), from the range's start where it has one (a range with
// no end is all it can have here), or any part of both. A range of frames
// ends at the shorter video's last frame.
std::string different_durations_hint(const VideoInfo& source, const VideoInfo& test, const ComparedRange& range) {
    if (source.fps <= 0 || source.duration <= 0 || test.duration <= 0) {
        return " Here: --duration SECONDS, --range START-END or --frames FIRST-LAST.";
    }
    const long long shorter_frames = std::min(source.estimated_frame_count(), test.estimated_frame_count());
    if (range.in_frames) {
        return " Here: --frames " + std::to_string(range.start) + "-" + std::to_string(shorter_frames - 1) +
               " compares to the shorter video's last frame.";
    }
    // The range's start as --range reads it: whole seconds, or seconds to the millisecond (11.5).
    std::string start = std::to_string(range.start);
    if (range.in_milliseconds) {
        std::string decimals = std::to_string(1000 + range.start % 1000).substr(1);
        decimals.erase(decimals.find_last_not_of('0') + 1);
        start = std::to_string(range.start / 1000) + (decimals.empty() ? "" : "." + decimals);
    }
    const long long end = end_second_of(shorter_frames, source.fps);
    const std::string to_the_end = range.start > 0 ? "--range " + start + "-" + std::to_string(end)
                                                   : "--duration " + std::to_string(end);
    return " Here: " + to_the_end + " compares to the shorter video's end; --range START-END compares a part of both.";
}

std::optional<VideoInfo> ComparisonPlanner::read_test(const std::filesystem::path& path,
                                                      const std::function<CommandRead()>& read,
                                                      const CropEdges& source_crop, const CropEdges& test_crop) {
    TestVideo& video = videos.emplace_back();
    video.path = path;
    if (std::optional<std::string> nothing = found_nothing(path)) {
        video.error = *std::move(nothing);
        video.error_code = codes::no_match;
        return std::nullopt;
    }
    try {
        CommandRead found = read();
        if (!found.info) {
            video.error = "the command does not say how to read it";
            command_wrong = std::move(found.wrong);
            return std::nullopt;
        }
        video.info = with_assumed_colour(std::move(*found.info), arguments_.colour);
    } catch (const ProbeError& error) {
        video.error = std::string("it could not be read: ") + error.what();
        video.error_code = codes::unreadable;
        return std::nullopt;
    }
    try {  // the crops given, refused before anything runs where they cannot be cut
        box_from_edges(source_crop, source_, "the reference");
        box_from_edges(test_crop, *video.info, platform::path_text(path.filename()));
    } catch (const CropEntryError& error) {
        video.error = error.what();
        command_wrong = error.what();
        return std::nullopt;
    }
    // Read once: each way it is compared is a video of its own from here.
    VideoInfo info = *std::move(video.info);
    videos.pop_back();
    return info;
}

std::optional<std::string> ComparisonPlanner::plan(const std::filesystem::path& path,
                                                   const std::function<CommandRead()>& read,
                                                   const std::string& ffmpeg) {
    const std::optional<VideoInfo> info =
        read_test(path, read, arguments_.source_crop.value_or(CropEdges{}), arguments_.test_crop.value_or(CropEdges{}));
    if (!info) {
        list.entries.push_back(entry_for(path));  // compared again, it is refused again
        return std::nullopt;
    }
    for (ComparisonEntry& entry : entries_of(path, *info)) {
        // The film grain choice it is read with (--film-grain, else Settings'),
        // held by the entry, so that the list is scored alike on any computer.
        if (!entry.with_film_grain) {
            entry.with_film_grain = info->with_film_grain;
        }
        if (std::optional<std::string> missing = add_and_plan(entry, &*info, std::nullopt, ffmpeg)) {
            return missing;
        }
    }
    return std::nullopt;
}

std::optional<std::string> ComparisonPlanner::add_and_plan(const ComparisonEntry& entry, const VideoInfo* info,
                                                           const std::optional<std::string>& width_note,
                                                           const std::string& ffmpeg) {
    list.entries.push_back(entry);
    if (std::optional<std::string> missing = plan_listed(entry, info, width_note, ffmpeg)) {
        return missing;
    }
    if (std::ranges::find(entry.metrics, "cvvdp") == entry.metrics.end()) {
        return std::nullopt;
    }
    for (std::size_t display = 1; display < displays_.size(); ++display) {
        if (std::optional<ComparisonEntry> other =
                cvvdp_display_entry(entry, displays_[display].first, displays_[display].second.display)) {
            list.entries.push_back(*other);
            plan_other_display(*other);
        }
    }
    return std::nullopt;
}

std::optional<std::string> ComparisonPlanner::plan_listed(const ComparisonEntry& entry, const VideoInfo* info,
                                                          const std::optional<std::string>& width_note,
                                                          const std::string& ffmpeg) {
    // (a resolution test's CVVDP on another display is still a resolution
    // test: it is the display entry, planned with the test it is for)
    if (entry.cvvdp_display_of) {
        plan_other_display(entry);
        return std::nullopt;
    }
    if (entry.options.resample_test) {
        return plan_resolution_test(entry, width_note, ffmpeg);
    }
    return plan_entry(entry, *info, ffmpeg);
}

std::optional<std::string> ComparisonPlanner::plan_list(const ComparisonList& given,
                                                        const std::function<CommandRead(std::size_t)>& read,
                                                        const std::vector<std::filesystem::path>& tests,
                                                        const std::string& ffmpeg) {
    list = given;
    std::map<std::filesystem::path, std::optional<VideoInfo>> infos;  // each video's, as read once
    for (const ComparisonEntry& entry : given.entries) {
        const VideoInfo* info = nullptr;
        if (!entry.options.resample_test && !entry.cvvdp_display_of) {
            const std::filesystem::path& file = entry.identity_path();
            auto [found, first] = infos.try_emplace(file);
            if (first) {
                const std::size_t test = std::ranges::find(tests, file) - tests.begin();
                const bool manual = entry.options.crop_mode == CropMode::manual;
                found->second = read_test(
                    file, [&read, test] { return read(test); }, manual ? entry.options.manual_source_crop : CropEdges{},
                    manual ? entry.options.manual_test_crop : CropEdges{});
                if (command_wrong) {
                    return std::nullopt;
                }
            }
            if (!found->second) {
                continue;  // its video is not compared, said once
            }
            info = &*found->second;
        }
        if (std::optional<std::string> missing = plan_listed(entry, info, std::nullopt, ffmpeg)) {
            return missing;
        }
    }
    return std::nullopt;
}

ComparisonEntry ComparisonPlanner::entry_for(const std::filesystem::path& path) const {
    ComparisonEntry entry;
    entry.path = path;
    entry.options = row_options(arguments_, settings_, asked_);
    entry.metrics = asked_;
    entry.backends = backends_;
    if (displays_.empty()) {
        // Automatic: the reference's display, once it is read as compared
        // (with the test video's colour tags where it has none).
        entry.cvvdp_automatic = true;
        entry.cvvdp.resize_to_display = arguments_.cvvdp_fill;
    } else {
        entry.cvvdp_preset = displays_.front().first;
        entry.cvvdp = displays_.front().second;
    }
    return entry;
}

// The comparisons of `info`'s video: its own, and with --scale-to both a
// video of another size also the other way, and with --film-grain both a
// video whose grain can be scored either way also with the other choice
// (each way of both, with both), as the window's "Test both directions"
// and film grain twin rows: in the order compared, its own, its twin, the
// other direction, that one's twin.
std::vector<ComparisonEntry> ComparisonPlanner::entries_of(const std::filesystem::path& path, const VideoInfo& info) {
    std::vector<ComparisonEntry> entries{entry_for(path)};
    if (arguments_.scale_to == "both") {
        if (std::optional<ComparisonEntry> opposite = opposite_direction_entry(entries.front(), info, source_)) {
            scale_paired_ = true;
            entries.push_back(*std::move(opposite));
        }
    }
    if (arguments_.film_grain == "both") {
        std::vector<ComparisonEntry> with_twins;
        for (ComparisonEntry& entry : entries) {
            std::optional<ComparisonEntry> twin = film_grain_twin_entry(entry, info);
            with_twins.push_back(std::move(entry));
            if (twin) {
                film_grain_paired_ = true;
                with_twins.push_back(*std::move(twin));
            }
        }
        entries = std::move(with_twins);
    }
    return entries;
}

// What `entry`'s name adds to its file's, as the reports name it: the other
// scale direction's, then the other film grain choice's (" [without film
// grain]").
std::string variant_suffix(const ComparisonEntry& entry) {
    std::string variant;
    if (entry.scale_direction_pinned) {
        variant += scale_direction_variant_suffix(entry.options.scale_direction);
    }
    if (entry.film_grain_twin_of) {
        variant += film_grain_variant_suffix(*entry.with_film_grain);
    }
    return variant;
}

// Plans `entry`, its video read as `info`.
std::optional<std::string> ComparisonPlanner::plan_entry(const ComparisonEntry& entry, const VideoInfo& info,
                                                         const std::string& ffmpeg) {
    TestVideo& video = videos.emplace_back();
    video.path = entry.identity_path();
    video.info = info;
    if (entry.with_film_grain) {
        video.info->with_film_grain = entry.with_film_grain;
    }
    video.variant = variant_suffix(entry);
    video.source = source_;
    // Each video keeps its own tags, as the window keeps them: the engine
    // reads an untagged one with the other's (with_shared_colours), and its
    // scores are saved under its own.
    if (!arguments_.colour) {
        if (!has_colour_tags(*video.info) && has_colour_tags(source_)) {
            video.colours_taken = "the test video";
        } else if (!has_colour_tags(source_) && has_colour_tags(*video.info)) {
            video.colours_taken = "the reference";
        }
    }
    // A raw test stream's scores are saved under the rate it was read at
    // (ComparisonRecipe::test_rate); a raw reference's are not, nor a raw YUV
    // file's, read at a size and pixel format the saved scores do not know.
    video.save_scores = !arguments_.colour && !source_.timed_raw && video.info->format_name != "rawvideo";
    note_argument_use(*video.info);
    test_video_read_ = true;
    add_film_grain_notes(video);
    video.metrics = entry.metrics;
    leave_out_unavailable(video, entry.options);
    if (video.metrics.empty()) {
        video.error = "none of the metrics asked for can be calculated for it";
        video.error_code = codes::no_metric;
        return std::nullopt;
    }
    add_colour_notes(video);
    if (const std::optional<std::string> note = sdr_display_note(arguments_, video.source, video, displays_)) {
        video.note(codes::sdr_display, *note);
    }
    std::optional<ComparisonEntry> aligned;
    const bool aligning = arguments_.align.empty() ? settings_.align_by_content : arguments_.align == "on";
    // Leads given in frames (--source-lead, --test-lead) say how the two line up: no check. A lead given as a
    // time says roughly where: checked around it, whatever the lengths and --align, as asked.
    const bool near = entry.options.lead_center(source_.fps).has_value();
    if (progress_ != nullptr && !entry.options.resample_test &&
        (near ? entry.options.compared_range().whole()
              : aligning && !arguments_.source_lead && !arguments_.test_lead && !entry.options.has_lead() &&
                    needs_alignment_check(source_, *video.info, entry.options.compared_range(),
                                          entry.options.resample_test.has_value()))) {
        aligned = aligned_entry(video, entry, ffmpeg);
        if (!aligned) {
            return std::nullopt;
        }
    }
    try {
        return queue_jobs(video, aligned ? *aligned : entry, ffmpeg);
    } catch (const std::exception& error) {
        video.error = error.what();
        video.error_code = codes::not_comparable;
        if (video.error.starts_with("Durations do not match")) {
            video.error += different_durations_hint(video.source, *video.info, entry.options.compared_range());
        }
        return std::nullopt;
    }
}

std::optional<ComparisonEntry> ComparisonPlanner::aligned_entry(TestVideo& video, const ComparisonEntry& entry,
                                                                const std::string& ffmpeg) {
    // Said as it starts (the check may take a while: whole films are read where their frames'
    // numbers cannot be proved from a seek); what it found is said as the video's note or error.
    const std::string name = name_of(video.path);
    progress_->message(name + ": " + alignment_check_note(source_, *video.info));
    if (progress_->jsonl()) {
        progress_->event({{"event", "alignment"}, {"path", platform::path_text(video.path)}, {"state", "checking"}});
    }
    PairAlignmentRequest request;
    request.ffmpeg = ffmpeg;
    request.ffprobe = ffprobe_;
    request.reference = source_;
    request.test = *video.info;
    request.crops = entry.options.crop_choice();
    request.scale_algorithm = entry.options.scale_algorithm;
    request.saved_folder = cache_folder_;
    request.read_saved = read_alignment_;
    request.save = save_;
    request.whole_reads =
        arguments_.align_whole_video ? *arguments_.align_whole_video == "on" : settings_.align_whole_video;
    request.center = entry.options.lead_center(source_.fps);
    request.gpu_decode = entry.options.gpu_decode;
    request.gpu_vendor = entry.options.gpu_vendor;
    // Ends with the check, whichever way: back outside the run.
    struct InRun {
        std::atomic<RunStage>* stage;
        explicit InRun(std::atomic<RunStage>* at) : stage(at) {
            if (stage != nullptr) {
                *stage = RunStage::running;
            }
        }
        ~InRun() {
            if (stage != nullptr) {
                *stage = RunStage::outside;
            }
        }
        InRun(const InRun&) = delete;
        InRun& operator=(const InRun&) = delete;
    };
    try {
        if (cancel_.cancelled()) {
            throw Cancelled();  // cancelled during an earlier video's check: no more
        }
        const InRun in_run(stage_.get());
        const PairAlignment found = check_pair_alignment(request, cancel_);
        video.alignment = alignment_json(found.alignment);
        video.alignment["from_saved"] = found.from_saved;
        if (progress_->jsonl()) {
            progress_->event({{"event", "alignment"},
                              {"path", platform::path_text(video.path)},
                              {"state", "done"},
                              {"outcome", outcome_word(found.alignment.outcome)},
                              {"message", found.message},
                              {"from_saved", found.from_saved}});
        }
        // What it found is the video's note or error, said with the others' once they are planned.
        if (found.common) {
            ComparisonEntry common = entry;
            common.options.set_compared_range(*found.common);
            common.options.source_lead_frames = found.leads.source;
            common.options.test_lead_frames = found.leads.test;
            video.note(codes::aligned_by_content, found.message);
            return common;
        }
        video.error = found.message;
        if (found.whole_search_off) {
            video.error += " It may be a part of the reference from further in: give where it starts in the "
                           "reference (--source-lead 8:00, say), or --align-whole-video on to search the whole "
                           "reference.";
        }
        // Not sure, but what matched matched from the start: the user may score the common length.
        if (const std::optional<ComparedRange> anyway =
                common_length_range(found.alignment, source_, *video.info)) {
            video.error += " On the command line: --frames 0-" + std::to_string(anyway->end - 1) + ".";
        }
    } catch (const Cancelled&) {
        // Cancelled (Ctrl+C, --timeout): this video is not compared, and the run that follows ends at once.
        video.error = "Its length differs from the reference's, and lining them up was cancelled.";
    } catch (const WholeReadNeeded& error) {
        video.error = std::string("Its length differs from the reference's, and it isn't lined up: ") + error.what() +
                      " (--align-whole-video on reads it, or give a range within both videos).";
    } catch (const std::exception& error) {
        video.error = std::string("Its length differs from the reference's, and lining them up failed: ") +
                      error.what();
    }
    video.error_code = codes::not_aligned;
    return std::nullopt;
}

std::optional<std::string> ComparisonPlanner::plan_resolution_tests(const std::string& ffmpeg) {
    const Size reference(source_.width, source_.height);
    const ComparisonEntry base = entry_for(source_.path);
    for (const auto& [width, scaler] : arguments_.resolution_tests) {
        // As the window's dialog takes a width: even, within the widths
        // this reference can have, which may not be the one typed.
        const ResolutionTest test = resolution_test_entry(base, source_, width, scaler);
        const ComparisonEntry& entry = test.entry;
        if (std::ranges::any_of(list.entries,
                                [&entry](const ComparisonEntry& other) { return other.path == entry.path; })) {
            continue;  // another width given that is tested at the same one
        }
        std::optional<std::string> width_note;
        if (test.tested != width) {
            width_note = "--resolution-test " + std::to_string(width) + ": tested at " + std::to_string(test.tested) +
                         " pixels wide, as a resolution test of this reference is even and from " +
                         std::to_string(resample_smallest_width(reference)) + " to " +
                         std::to_string(resample_largest_width(reference)) + " wide";
        }
        if (std::optional<std::string> missing = add_and_plan(entry, nullptr, width_note, ffmpeg)) {
            return missing;
        }
    }
    return std::nullopt;
}

std::optional<std::string> ComparisonPlanner::plan_resolution_test(const ComparisonEntry& entry,
                                                                   const std::optional<std::string>& width_note,
                                                                   const std::string& ffmpeg) {
    TestVideo& video = videos.emplace_back();
    video.path = entry.path;
    video.media_path = entry.media_path;
    video.resample_test = entry.options.resample_test;
    video.info = source_;
    video.source = source_;
    if (!resolution_test_possible(source_)) {
        video.error = "the reference is too small for a resolution test";
        video.error_code = codes::not_comparable;
        return std::nullopt;
    }
    if (width_note) {
        video.note(codes::resolution_test_width, *width_note);
    }
    // Saved as the reference's own scores are kept: not those read with
    // --colour, nor of a raw stream or raw YUV file.
    video.save_scores = !arguments_.colour && !source_.timed_raw && source_.format_name != "rawvideo";
    add_film_grain_notes(video);
    video.metrics = entry.metrics;
    leave_out_unavailable(video, entry.options);
    if (video.metrics.empty()) {
        video.error = "none of the metrics asked for can be calculated for it";
        video.error_code = codes::no_metric;
        return std::nullopt;
    }
    add_colour_notes(video);
    if (const std::optional<std::string> note = sdr_display_note(arguments_, video.source, video, displays_)) {
        video.note(codes::sdr_display, *note);
    }
    try {
        return queue_jobs(video, entry, ffmpeg);
    } catch (const std::exception& error) {
        video.error = error.what();
        video.error_code = codes::not_comparable;
    }
    return std::nullopt;
}

std::vector<TestVideo*> ComparisonPlanner::job_targets() {
    std::vector<TestVideo*> targets;
    for (const auto& [index, display] : job_videos_) {
        TestVideo& video = videos[index];
        targets.push_back(display ? &video.other_displays[*display] : &video);
    }
    return targets;
}

// The metrics of `video` that cannot be calculated with `options` left out
// (metric_unavailable), each as its reason is told: CVVDP's (--subsample
// above 1, no GPU its Vship build can use) a failure of the run where it was
// asked for by name, a note where the settings tick it; HDR VMAF's (a pair
// that is not PQ, a resolution test) "not applicable", however it was asked
// for: the other metrics are the video's (metric_not_applicable).
void ComparisonPlanner::leave_out_unavailable(TestVideo& video, const VmafOptions& options) const {
    const auto vship_usable = [](VshipBuild build) {
        return detect_vship_device(build, gpu_probes_token()).first.has_value();
    };
    const std::vector<std::string> asked = video.metrics;
    for (const std::string& key : asked) {
        const std::optional<MetricUnavailable> unavailable =
            metric_unavailable(key, options, &video.source, &*video.info, vship_usable);
        if (!unavailable) {
            continue;
        }
        std::erase(video.metrics, key);
        std::string why = unavailable->detail;
        const char* code = codes::needs_every_frame;
        switch (unavailable->why) {
        case MetricUnavailable::Why::needs_every_frame:
            why = "CVVDP needs every frame: it is not calculated with --subsample above 1";
            break;
        case MetricUnavailable::Why::no_gpu:
            why = "CVVDP is calculated on the GPU only, and no GPU that " +
                  std::string(vship_build_label(options.vship_build)) + " can use was found";
            code = codes::no_gpu;
            break;
        case MetricUnavailable::Why::not_pq:
            video.not_applicable.emplace_back(key, MetricOutcome{metric_not_applicable, why, codes::hdr_vmaf_colours});
            video.note(codes::not_applicable, "HDR VMAF is not calculated: " + why);
            continue;
        case MetricUnavailable::Why::resolution_test:
            video.not_applicable.emplace_back(
                key, MetricOutcome{metric_not_applicable, why, codes::hdr_vmaf_resolution_test});
            video.note(codes::not_applicable, why);
            continue;
        }
        if (metrics_named_) {
            video.failures.emplace_back(key, why);
            video.failure_codes[key] = code;
        } else {
            video.note(codes::metric_left_out, why);
        }
    }
}

// What the reader should know about how the colours were read, where a
// perceptual metric depends on them: a video's taken from the other video,
// or guessed.
void ComparisonPlanner::add_colour_notes(TestVideo& video) const {
    if (arguments_.colour ||
        std::none_of(video.metrics.begin(), video.metrics.end(), [](const std::string& key) {
            return is_perceptual_metric(key);
        })) {
        return;
    }
    const struct {
        const VideoInfo* info;
        const VideoInfo* lender;  // the other video
        const char* which;
        const char* other;
    } sides[] = {{&video.source, &*video.info, "the reference", "the test video"},
                 {&*video.info, &video.source, "the test video", "the reference"}};
    for (const auto& side : std::span(sides).first(video.resample_test ? 1 : 2)) {
        if (video.colours_taken == side.which) {
            video.note(codes::colours_taken, taken_colour_note(*side.lender, side.which, side.other));
        } else if (!has_colour_tags(*side.info)) {
            video.note(codes::colours_guessed, guessed_colour_note(*side.info, side.which, video.source, *video.info));
        }
    }
}

// Film grain asked for but left out (FilmGrainScoring::why_without).
void ComparisonPlanner::add_film_grain_notes(TestVideo& video) const {
    const std::pair<const VideoInfo*, const char*> sides[] = {{&video.source, "the reference"},
                                                              {&*video.info, "the test video"}};
    // A resolution test's test video is the reference.
    for (const auto& [info, which] : std::span(sides).first(video.resample_test ? 1 : 2)) {
        if (film_grain_not_known(*info)) {
            video.note(codes::film_grain_unknown, std::string("the film grain of ") + which +
                                  " could not be looked for (FFmpeg failed or took too long): whether its score "
                                  "includes any is not known");
        }
        const FilmGrainScoring grain = effective_film_grain(*info);
        if (!grain.why_without.empty()) {
            video.note(codes::film_grain_left_out,
                       std::string("the film grain of ") + which + " is left out: " + grain.why_without);
        }
    }
}

void ComparisonPlanner::note_argument_use(const VideoInfo& video) {
    raw_stream_used_ = raw_stream_used_ || video.is_raw_stream();
    raw_yuv_used_ = raw_yuv_used_ || video.format_name == "rawvideo";
    film_grain_used_ = film_grain_used_ || effective_film_grain(video).scoring != GrainScoring::none ||
                       film_grain_not_known(video);
    vvc_used_ = vvc_used_ || ascii_lower(video.codec_name) == "vvc";
}

std::vector<std::string> ComparisonPlanner::unused_argument_notes() const {
    std::vector<std::string> notes;
    if (!test_video_read_) {
        return notes;
    }
    if (arguments_.fps && !raw_stream_used_) {
        notes.emplace_back("--fps is not used: it is for raw streams and raw YUV files, and neither the reference "
                           "nor any test video is one.");
    }
    if ((arguments_.size || arguments_.pix_fmt) && !raw_yuv_used_) {
        notes.emplace_back("--size and --pix-fmt are not used: they are for raw YUV files, and neither the "
                           "reference nor any test video is one.");
    }
    const auto asked = [this](const char* metric) {
        return std::find(asked_.begin(), asked_.end(), metric) != asked_.end();
    };
    if ((!arguments_.cvvdp_displays.empty() || arguments_.cvvdp_fill) && !asked("cvvdp")) {
        notes.emplace_back("--cvvdp-display and --cvvdp-fill are not used: CVVDP is not among the metrics.");
    }
    if (arguments_.model_v1 != "auto" && !asked("vmaf_v1")) {
        notes.emplace_back("--model-v1 is not used: VMAF v1 is not among the metrics.");
    }
    if (arguments_.model_hdr != "auto" && !asked("vmaf_hdr")) {
        notes.emplace_back("--model-hdr is not used: HDR VMAF is not among the metrics.");
    }
    if (arguments_.film_grain && !film_grain_used_) {
        notes.emplace_back("--film-grain is not used: neither the reference nor any test video has film grain.");
    } else if (arguments_.film_grain == "both" && !film_grain_paired_) {
        notes.emplace_back("--film-grain both compared no video twice: no test video has film grain that can be "
                           "scored both with and without it.");
    }
    if (arguments_.scale_to == "both" && !scale_paired_) {
        notes.emplace_back("--scale-to both compared no video twice: every test video is the reference's size.");
    }
    if (arguments_.vvc_decoder == "gpu" && vvc_used_ && !decoder_available(vvdec_decoder)) {
        notes.emplace_back("--vvc-decoder gpu is not used: this package has no vvdec-vulkan, so VVC is decoded on the "
                           "CPU.");
    }
    return notes;
}

// Queues the jobs that compare `video`, checked against the reference
// first: its own, unless everything is saved, and CVVDP on each further
// display. `ffmpeg` is asked which decoders this PC has, where a video may be
// decoded on the GPU. Returns what the command line cannot do yet of its own
// job, or nothing; throws when the two videos cannot be compared as asked.
std::optional<std::string> ComparisonPlanner::queue_jobs(TestVideo& video, const ComparisonEntry& entry,
                                                         const std::string& ffmpeg) {
    video.options = options_for_metrics(entry.options, video.metrics);
    // Its options with the model resolved go to the job; video.options
    // (none) stay what its saved scores are looked up by.
    PairSetup setup = pair_setup(video.source, *video.info, video.options, ffmpeg);
    const bool cvvdp = std::find(video.metrics.begin(), video.metrics.end(), "cvvdp") != video.metrics.end();
    // By the reference as it is read here: with the test video's tags where
    // it has none, or --colour's.
    const CvvdpDisplayChoice display = entry.cvvdp_automatic
                                           ? display_for({}, video.source, entry.cvvdp.resize_to_display)
                                           : CvvdpDisplayChoice(entry.cvvdp_preset, entry.cvvdp);
    if (cvvdp) {
        video.display = display.first;
    }
    const std::size_t queued = jobs.size();
    if (std::optional<std::string> missing = queue(video, video.source, std::move(setup), entry.backends,
                                                   display.second, reads_saved(video), save_, cache_folder_, jobs)) {
        return missing;
    }
    if (jobs.size() > queued) {
        job_videos_.emplace_back(videos.size() - 1, std::nullopt);
    }
    if (cvvdp) {
        cvvdp_queued_[entry.path] = videos.size() - 1;
    }
    return std::nullopt;
}

// CVVDP on a further display (cvvdp_display_entry): a comparison of its own,
// of CVVDP alone, named and saved as the video of the entry it is for, where
// that one's CVVDP is queued (not where it failed or left CVVDP out).
void ComparisonPlanner::plan_other_display(const ComparisonEntry& entry) {
    const auto parent = cvvdp_queued_.find(*entry.cvvdp_display_of);
    if (parent == cvvdp_queued_.end()) {
        return;
    }
    TestVideo& video = videos[parent->second];
    TestVideo& other = video.other_displays.emplace_back();
    other.path = video.path;
    other.info = video.info;
    other.source = video.source;
    other.colours_taken = video.colours_taken;
    other.metrics = entry.metrics;
    other.display = entry.cvvdp_preset;
    other.for_display_only = true;
    other.save_scores = video.save_scores;
    other.variant = video.variant;
    other.resample_test = video.resample_test;
    other.media_path = video.media_path;
    other.options = options_for_metrics(entry.options, other.metrics);
    const std::size_t before = jobs.size();
    // CVVDP alone: no model, and nothing decoded for another metric to share.
    queue(other, other.source, PairSetup{other.options, false}, entry.backends, entry.cvvdp, reads_saved(other), save_,
          cache_folder_, jobs);
    if (jobs.size() > before) {
        job_videos_.emplace_back(parent->second, video.other_displays.size() - 1);
    }
}

// What the planning found for each video: why it is not compared, its
// notes, or that every score is saved.
// Videos as a note names them: up to three by name, then how many more
// ("a.mkv, b.mkv, c.mkv and 7 more").
std::string videos_named(const std::vector<const TestVideo*>& videos) {
    constexpr std::size_t named = 3;
    std::string text;
    for (std::size_t v = 0; v < videos.size() && v < named; ++v) {
        text += (v == 0 ? "" : v + 1 == videos.size() ? " and " : ", ") + videos[v]->name();
    }
    if (videos.size() > named) {
        text += " and " + std::to_string(videos.size() - named) + " more";
    }
    return text;
}

void report_plans(const std::vector<TestVideo>& videos, Progress& progress) {
    // Each note once, with the videos it is of, in the order first said: the
    // same note of ten videos (their colour tags, say) is one line.
    std::vector<std::pair<std::string, std::string>> notes;  // text and code
    std::map<std::string, std::vector<const TestVideo*>> of;
    for (const TestVideo& video : videos) {
        for (std::size_t n = 0; n < video.notes.size(); ++n) {
            std::vector<const TestVideo*>& listed = of[video.notes[n]];
            if (listed.empty()) {
                notes.emplace_back(video.notes[n], n < video.note_codes.size() ? video.note_codes[n] : "");
            }
            listed.push_back(&video);
        }
    }
    for (const TestVideo& video : videos) {
        if (!video.error.empty()) {
            progress.message(video.name() + ": not compared: " + video.error);
        }
    }
    for (const auto& [text, code] : notes) {
        const std::vector<const TestVideo*>& listed = of[text];
        if (progress.jsonl()) {
            nlohmann::ordered_json paths = nlohmann::ordered_json::array();
            for (const TestVideo* video : listed) {
                paths.push_back(platform::path_text(video->path));
            }
            progress.event({{"event", "note"}, {"code", code}, {"text", text}, {"videos", std::move(paths)}});
        } else {
            progress.message(videos_named(listed) + ": " + text);
        }
    }
    for (const TestVideo& video : videos) {
        if (video.from_cache) {
            progress.message(video.name() + ": every score is saved; nothing to calculate");
        }
    }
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

// One reference's comparisons: the command's REFERENCE and TESTs, or the
// rows of one reference in a --batch list. It does not move once made: its
// planner keeps a reference to `source`.
struct Comparison {
    std::filesystem::path reference;
    std::vector<std::filesystem::path> tests;
    // --list's entries, which `tests` are the videos of (each once, in order).
    std::optional<ComparisonList> list;
    // Each test file's row in the --batch list, by its index in `tests`;
    // empty without --batch. Not by the planner's videos: a file can be
    // several (--scale-to both, --film-grain both), and resolution tests
    // follow. Each video holds its own (TestVideo::batch_row).
    std::vector<const BatchRow*> rows;
    VideoInfo source;
    std::optional<ComparisonPlanner> planner;  // once the reference is read
    std::string error;  // why it is not compared (--batch: the others still are)
    std::string error_code{};  // error's (codes.h)
};

// The bitrate statistics of each test video compared and of its reference
// (bitrate_stats.h), for the reports that write them (--json,
// --score-summary, --run-dir): set on each result, as a saved run keeps
// them. Read as the Bitrate Viewer reads a file, its packets as saved
// with the saved scores first, and saved there once read
// (saved_or_read_bitrate); each file once. A resolution test has no test
// file of its own. One that cannot be read is null, with a note; Ctrl+C
// stops the reading, and what is left is null.
void read_bitrate_stats(const std::vector<std::unique_ptr<Comparison>>& comparisons, const std::string& ffprobe,
                        const SavedScoresUse& saved, Progress& progress, const CancelToken& cancel) {
    struct Read {
        std::optional<BitrateStats> stats;
        std::string why;  // why not, where it could not be read
    };
    std::map<std::filesystem::path, Read> read;
    const Read none;
    bool said = false;
    const auto stats_of = [&](const VideoInfo& info) -> const Read& {
        auto found = read.find(info.path);
        if (found != read.end()) {
            return found->second;
        }
        Read file;
        if (cancel.cancelled()) {
            return read.emplace(info.path, file).first->second;  // not read, nor said to have failed
        }
        if (!said) {
            progress.message(
                "Reading the bitrate of each video for its statistics (--bitrate-stats off skips "
                "this; Ctrl+C stops it):");
            said = true;
        }
        const auto started = std::chrono::steady_clock::now();
        try {
            const StoredBitrate stored =
                saved_or_read_bitrate(ffprobe, info, saved.folder, saved.read, saved.save, cancel);
            file.stats = bitrate_stats(stored.data);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            progress.message("  " + platform::path_text(info.path.filename()) + ": " +
                             (stored.from_saved ? std::string("saved before") : format_fixed(seconds, 1) + " s"));
        } catch (const Cancelled&) {
            progress.message("  " + platform::path_text(info.path.filename()) + ": stopped");
        } catch (const std::exception& error) {
            file.why = error.what();
            progress.problem(platform::path_text(info.path.filename()) +
                             ": its bitrate could not be read: " + file.why);
        }
        return read.emplace(info.path, std::move(file)).first->second;
    };
    const auto take = [&](TestVideo& video, const VideoInfo& source) {
        if (!video.result) {
            return;
        }
        const Read& reference = is_raw_yuv(source.path) ? none : stats_of(source);
        video.result->source_bitrate = reference.stats;
        if (!reference.why.empty()) {
            video.note(codes::bitrate_unreadable, "The reference's bitrate could not be read: " + reference.why);
        }
        // A raw YUV file has pictures and no encoded packets, so no bitrate: null, as nothing failed.
        if (video.resample_test || !video.info || is_raw_yuv(video.path)) {
            return;
        }
        VideoInfo test = *video.info;
        test.path = video.path;
        const Read& own = stats_of(test);
        video.result->distorted_bitrate = own.stats;
        if (!own.why.empty()) {
            video.note(codes::bitrate_unreadable, "Its bitrate could not be read: " + own.why);
        }
    };
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            take(video, comparison->source);
            for (TestVideo& other : video.other_displays) {
                take(other, comparison->source);
            }
        }
    }
}

// With --test-remuxes on (or Settings'), each test video calculated and
// saved, its stream and its reference's read once more after the results are
// written, for a remux of either to keep its scores and a reference to be
// told from another with the same pictures (record_streams): said first, as
// it takes as long as reading the files (each once), and stopped by Ctrl+C.
// So is each one whose saved scores were found without those streams
// recorded (saved by an older version: streams_wanted).
void record_test_streams(const std::vector<std::unique_ptr<Comparison>>& comparisons,
                         const std::filesystem::path& cache_folder, Progress& progress, const CancelToken& cancel) {
    std::vector<const TestVideo*> recorded;
    std::set<std::filesystem::path> paths;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (comparison->planner) {
            for (const TestVideo& video : comparison->planner->videos) {
                const bool calculated = video.save_scores && video.result && !video.from_cache;
                const bool found_without_one = video.result && video.from_cache &&
                                               streams_wanted(cache_folder, video.saved_path());
                if ((calculated || found_without_one) && paths.insert(video.saved_path()).second) {
                    recorded.push_back(&video);
                }
            }
        }
    }
    if (recorded.empty()) {
        return;
    }
    progress.message("Reading the stream of each test video calculated, or scored by an older version, and of its "
                     "reference, so that a remux of either keeps its saved scores (--test-remuxes off skips this; "
                     "Ctrl+C stops it):");
    for (const TestVideo* video : recorded) {
        if (cancel.cancelled()) {
            return;
        }
        const auto started = std::chrono::steady_clock::now();
        bool read = false;
        try {
            read = record_streams(cache_folder, video->saved_path(), cancel);
        } catch (const std::exception&) {
            // a record only: the scores are saved
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        progress.message("  " + platform::path_text(video->saved_path().filename()) + ": " +
                         (cancel.cancelled() ? std::string("stopped")
                          : read             ? format_fixed(seconds, 1) + " s"
                                             : std::string("recorded before")));
    }
}

using Comparisons = std::vector<std::unique_ptr<Comparison>>;

// Every comparison's reference and test videos, read ahead on the process's
// reader (Session::videos), by the window's rules, rather than one after
// another as each is reached: a read mostly waits for ffprobe and FFmpeg
// runs, 0.05 to 0.5 s each. They are taken in the command's order
// (plan_comparison, ComparisonPlanner::plan), so its messages, errors and
// exit codes are those of reading each as it is reached, once every read and
// rate sample has ended: planning copies the videos' details.
class ComparisonReads {
public:
    ComparisonReads(VideoReader& reader, const Comparisons& comparisons, const CompareArguments& arguments,
                    const Settings& settings, const ToolPaths& tools)
        // --list: each entry holds its own choice (and the list the reference's)
        : grain_(arguments.list ? std::nullopt : film_grain_choice(arguments, settings)) {
        std::vector<std::filesystem::path> paths;
        const auto add = [this, &paths](const std::filesystem::path& path, std::string which) {
            videos_.push_back({paths.size(), path, std::move(which)});
            paths.push_back(path);
        };
        for (const std::unique_ptr<Comparison>& comparison : comparisons) {
            firsts_.push_back(videos_.size());
            add(comparison->reference, "The reference, " + platform::path_text(comparison->reference.filename()) + ",");
            for (const std::filesystem::path& test : comparison->tests) {
                if (found_nothing(test)) {  // (ComparisonPlanner::plan says what was found)
                    videos_.push_back({std::nullopt, test, {}});
                } else {
                    add(test, platform::path_text(test.filename()));
                }
            }
        }
        ReadRules rules;
        rules.ffprobe = tools.ffprobe;
        rules.ffmpeg = tools.ffmpeg;
        // The command waits for every video's facts before its run: a rate's sample read with the rest is one wave
        // of ffprobes, not two.
        rules.rate_sample_now = true;
        rules.fps = arguments.fps;
        rules.size = arguments.size;
        rules.pix_fmt = arguments.pix_fmt;
        rules.timestamps_repeat = true;  // asked again as each video's run starts: answered by then
        reads_ = reader.read(std::move(paths), std::move(rules));
    }
    // A command that ends early waits only for the reads under way, ended.
    ~ComparisonReads() {
        reads_->cancel();
        reads_->wait();
    }
    ComparisonReads(const ComparisonReads&) = delete;
    ComparisonReads& operator=(const ComparisonReads&) = delete;

    // Comparison `comparison`'s reference, and its test video `test`, as
    // the command reads them; ProbeError thrown where they could not be read.
    CommandRead reference(std::size_t comparison) { return take(firsts_[comparison]); }
    CommandRead test(std::size_t comparison, std::size_t test) { return take(firsts_[comparison] + 1 + test); }

private:
    struct Video {
        std::optional<std::size_t> read;  // its place among the reads; none for a test that finds nothing
        std::filesystem::path path;
        std::string which;  // how its errors name it
    };

    CommandRead take(std::size_t index) {
        reads_->wait();
        const Video& video = videos_[index];
        CommandRead taken;
        if (!video.read) {
            return taken;
        }
        const VideoRead& read = reads_->result(*video.read);
        if (read.failure) {
            try {
                std::rethrow_exception(read.failure);
            } catch (const RawYuvDetailsMissing&) {
                taken.wrong = video.which +
                              " is a raw YUV file, which records no picture size, pixel format or frame rate: give "
                              "them with --size, --pix-fmt and --fps, such as --size 1920x1080 --pix-fmt yuv420p10le "
                              "--fps 24000/1001.";
                return taken;
            }  // anything else is thrown on, as it was thrown
        }
        if (read.info->frame_rate_unknown()) {
            taken.wrong = raw_stream_needs_fps(video.which, *read.info);
            return taken;
        }
        taken.info = read.info;
        if (!is_raw_yuv(video.path)) {  // raw pictures have no film grain to score with or without
            taken.info->with_film_grain = grain_;  // as film_grain_choice says
        }
        return taken;
    }

    std::optional<bool> grain_;
    std::vector<Video> videos_;         // each comparison's reference, then its test videos
    std::vector<std::size_t> firsts_;   // where each comparison's videos start in videos_
    std::shared_ptr<VideoReads> reads_;
};

// A --batch group's test videos, each with its row: each row's pattern found
// as TEST's are (expand_tests), a file found twice taken once.
std::unique_ptr<Comparison> batch_comparison(const BatchGroup& group) {
    auto comparison = std::make_unique<Comparison>();
    comparison->reference = group.reference;
    std::set<std::string> files;  // each test video's, resolved()
    for (const BatchRow& row : group.rows) {
        for (std::filesystem::path& path : expand_tests({row.test}, group.reference)) {
            if (files.insert(resolved(path)).second) {
                comparison->tests.push_back(std::move(path));
                comparison->rows.push_back(&row);
            }
        }
    }
    return comparison;
}

// The comparison --list's file holds (read_comparison_list): its test
// videos each once, in the order compared, where and with what it runs as
// the command and `settings` say. Throws ComparisonListError.
std::unique_ptr<Comparison> listed_comparison(const CompareArguments& arguments, const Settings& settings) {
    auto comparison = std::make_unique<Comparison>();
    const ComparisonList& list = comparison->list.emplace(read_comparison_list(
        python_path(*arguments.list), row_options(arguments, settings, {}), perceptual_backends(arguments)));
    comparison->reference = list.reference;
    for (const ComparisonEntry& entry : list.entries) {
        const std::filesystem::path& file = entry.identity_path();
        if (!entry.options.resample_test && !entry.cvvdp_display_of &&
            std::ranges::find(comparison->tests, file) == comparison->tests.end()) {
            comparison->tests.push_back(file);
        }
    }
    return comparison;
}

// The metrics --list's entries compare, each once, in the order first asked.
std::vector<std::string> listed_metrics(const ComparisonList& list) {
    std::vector<std::string> keys;
    for (const ComparisonEntry& entry : list.entries) {
        for (const std::string& key : entry.metrics) {
            if (std::ranges::find(keys, key) == keys.end()) {
                keys.push_back(key);
            }
        }
    }
    return keys;
}

// The comparisons the command asks for, their test videos found (which reads
// only the file system): --list's, those of --batch's list (`groups` keeps
// its rows), or REFERENCE's. Throws ComparisonListError for a --list file,
// and std::runtime_error for a --batch list, that cannot be read.
Comparisons comparisons_asked(const CompareArguments& arguments, const Settings& settings,
                              std::vector<BatchGroup>& groups) {
    Comparisons comparisons;
    if (arguments.list) {
        comparisons.push_back(listed_comparison(arguments, settings));
        return comparisons;
    }
    if (!arguments.batch) {
        auto comparison = std::make_unique<Comparison>();
        comparison->reference = absolute_path(python_path(*arguments.reference));
        comparison->tests = expand_tests(arguments.tests, comparison->reference);
        comparisons.push_back(std::move(comparison));
        return comparisons;
    }
    const std::filesystem::path list = python_path(*arguments.batch);
    groups = read_batch_file(read_whole_file(list), absolute_path(list).parent_path(), platform::path_text(list));
    for (const BatchGroup& group : groups) {
        comparisons.push_back(batch_comparison(group));
    }
    return comparisons;
}

// The files compare writes that its options name (each video's files go in
// folders, under names of their own).
std::vector<OutputFile> output_files(const CompareArguments& arguments) {
    return {{"--json", arguments.json_path},
            {"--scores-csv", arguments.scores_csv},
            {"--segments-report", arguments.segments_report},
            {"--log-file", arguments.log_file},
            {"--save-list", arguments.save_list}};
}

// The files compare reads but its videos: --list, --batch, --model's file and --settings.
std::vector<InputFile> files_read(const CompareArguments& arguments) {
    std::vector<InputFile> inputs;
    if (arguments.list) {
        inputs.emplace_back(python_path(*arguments.list), "the --list file");
    }
    if (arguments.batch) {
        inputs.emplace_back(python_path(*arguments.batch), "the --batch list");
    }
    if (vmaf_model_named(arguments.model) == nullptr) {
        inputs.emplace_back(python_path(arguments.model), "the --model file");
    }
    add_settings_input(inputs, arguments.profile);
    return inputs;
}

// Why an output file the command names would replace one of the files it
// reads, the videos compared among them, or nothing.
std::optional<std::string> output_names_a_file_read(const CompareArguments& arguments,
                                                    const Comparisons& comparisons) {
    std::vector<InputFile> inputs = files_read(arguments);
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        inputs.emplace_back(comparison->reference, "one of the videos");
        for (const std::filesystem::path& test : comparison->tests) {
            inputs.emplace_back(test, "one of the videos");
        }
    }
    return output_names_an_input(output_files(arguments), inputs);
}

// What the command asked for that no comparison used (unused_argument_notes),
// of those that read a test video.
std::vector<std::string> unused_argument_notes(const Comparisons& comparisons) {
    std::optional<std::vector<std::string>> unused;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        const auto was_read = [](const TestVideo& video) { return video.info.has_value(); };
        if (!comparison->planner || std::ranges::none_of(comparison->planner->videos, was_read)) {
            continue;
        }
        std::vector<std::string> notes = comparison->planner->unused_argument_notes();
        if (!unused) {
            unused = std::move(notes);
        } else {
            std::erase_if(*unused, [&notes](const std::string& note) { return std::ranges::count(notes, note) == 0; });
        }
    }
    return unused.value_or(std::vector<std::string>{});
}

// --scores-csv: a row for each test video with a result, in the columns
// bdrate reads (rate_encode: its sequence, its rate in kb/s and each metric's
// score), then the test video, its reference and its --batch row's other
// cells; the row's sequence is its list's where the list gives one. A video
// whose scores have no rate is left out, with its reason (rate_refusal, as
// the BD-rate tab says it), and so is a file's second take
// (another_take_left_out). False, said, when the file cannot be written.
bool write_scores_csv(const std::filesystem::path& file, const Comparisons& comparisons, Progress& progress) {
    RateTable table;
    std::vector<std::string> list_columns;  // the --batch list's other columns, in the order first met
    const auto is_scores_column = [](const std::string& column) {
        return column == "kbps" || find_metric(column) != nullptr;
    };
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (!comparison->planner) {
            continue;
        }
        for (const TestVideo& video : comparison->planner->videos) {
            if (!video.result) {
                continue;  // the tables say why
            }
            if (const std::optional<std::string> left_out = another_take_left_out(video)) {
                progress.problem(*left_out);
                continue;
            }
            if (const std::optional<std::string> left_out = not_in_scores_file(video.name(), *video.result)) {
                progress.problem(*left_out);
                continue;
            }
            std::optional<RateTable::Encode> encode = rate_encode(*video.result);  // one, as nothing refuses it
            std::erase_if(encode->scores,
                          [&video](const auto& score) { return std::ranges::count(video.metrics, score.first) == 0; });
            encode->text["test"] = platform::path_text(video.path);
            encode->text["reference"] = encode->reference;
            if (const BatchRow* row = video.batch_row) {
                if (!row->sequence.empty()) {
                    encode->sequence = row->sequence;
                }
                for (const auto& [column, cell] : row->text) {
                    if (is_scores_column(column)) {
                        continue;  // the scores' own
                    }
                    encode->text[column] = cell;
                    if (std::ranges::count(list_columns, column) == 0) {
                        list_columns.push_back(column);
                    }
                }
            }
            table.encodes.push_back(std::move(*encode));
        }
    }
    for (const MetricDefinition& metric : metrics()) {
        const std::string key(metric.key);
        const auto has_it = [&key](const RateTable::Encode& encode) { return encode.scores.contains(key); };
        if (std::ranges::any_of(table.encodes, has_it)) {
            table.metric_keys.push_back(key);
        }
    }
    table.columns = {"sequence", "kbps"};
    append(table.columns, table.metric_keys);
    append(table.columns, std::vector<std::string>{"test", "reference"});
    append(table.columns, list_columns);
    if (const std::optional<std::string> failure = write_bytes_file(file, rate_table_csv(table))) {
        print_error("The scores file could not be written: " + *failure);
        return false;
    }
    progress.message("Rates and scores for bdrate in " + platform::path_text(file));
    return true;
}

}  // namespace

// --name: each test video's files named after `name`, its fields those of
// the run (`fields`), the video, its reference and its --batch row (whose
// sequence, where the list gives none, is the reference's name, as
// --scores-csv's is; a resolution test, which no row lists, has the
// reference's name too).
void name_files(std::vector<TestVideo>& videos, const std::filesystem::path& reference, const std::string& name,
                NameFields fields) {
    fields.reference = platform::path_text(reference.stem());
    for (TestVideo& video : videos) {
        fields.test = platform::path_text(video.path.stem());
        const BatchRow* row = video.batch_row;
        fields.sequence = row != nullptr && !row->sequence.empty() ? row->sequence : *fields.reference;
        video.file_name = expand_names(name, fields);
    }
}

namespace {

// One comparison's results: its run, CSV and segment files written
// (`written` false where one could not be), its tables added to `tables`
// and its JSON returned.
nlohmann::ordered_json comparison_results(const CompareArguments& arguments, Comparison& comparison, bool cancelled,
                                          const RunRecord& record, const NameFields& fields,
                                          StillsFfmpeg& stills_ffmpeg, std::string& tables, bool& written,
                                          Progress& progress) {
    std::vector<TestVideo>& videos = comparison.planner->videos;
    const std::vector<Summaries> summaries = summarize(videos);
    const std::optional<nlohmann::ordered_json> difference =
        arguments.difference ? difference_metrics(videos, summaries) : std::nullopt;
    if (arguments.difference && !difference) {
        const auto missing = std::find_if(videos.begin(), videos.end(), [](const TestVideo& v) { return !v.result; });
        progress.problem("No difference: " + (missing != videos.end() ? missing->name() : "a video") +
                         " has no result.");
    }
    const auto message = [&progress](const std::string& text) { progress.message(text); };
    const auto failed = [&progress](const std::string& text) { progress.problem(text); };
    if (arguments.name) {
        name_files(videos, comparison.reference, *arguments.name, fields);
    }
    if (arguments.run_dir) {
        written = write_run_files(videos, python_path(*arguments.run_dir), message, failed) && written;
    }
    if (arguments.frames_json) {
        written = write_csvs(videos, python_path(*arguments.frames_json), message, failed, true) && written;
    }
    if (arguments.score_summary) {
        written = write_score_summary(videos, comparison.reference, python_path(*arguments.score_summary), arguments,
                                      message, failed) &&
                  written;
    }
    if (arguments.csv) {
        const std::filesystem::path folder = python_path(*arguments.csv);
        written = write_csvs(videos, folder, message, failed) && written;
        if (arguments.difference) {
            written = write_difference_csv(videos, folder, message, failed) && written;
        }
    }
    const SegmentRules rules = segment_rules(arguments);
    if (!rules.conditions.empty() && arguments.segments_dir) {
        written = write_segment_files(videos, rules, python_path(*arguments.segments_dir), message, failed) && written;
    }
    // The quality gate (--require, --fail-on-segments): each video's checks,
    // which its JSON and the text after the tables give.
    if (!arguments.require.empty() || arguments.fail_on_segments) {
        const bool on_segments = arguments.fail_on_segments && !rules.conditions.empty();
        for (std::size_t v = 0; v < videos.size(); ++v) {
            TestVideo& video = videos[v];
            video.checks =
                gate_checks(gate_video(video), summaries[v], arguments.require, on_segments ? &rules : nullptr);
            if (!gate_passed(video.checks)) {
                std::string failing;
                for (const GateCheck& check : video.checks) {
                    if (check.passed && !*check.passed) {
                        failing += (failing.empty() ? "" : ", ") + check.rule;
                    }
                }
                progress.message(video.name() + ": quality gate FAILED: " + failing);
            }
        }
    }
    if (arguments.stills) {
        written = write_stills(videos, stills_ffmpeg, arguments.stills_from.value_or("worst"),
                               static_cast<std::size_t>(arguments.stills_count.value_or(5)), rules,
                               python_path(*arguments.stills), message, failed) &&
                  written;
    }
    // After the CSV files: it says where each one went.
    nlohmann::ordered_json document =
        results_document(comparison.source, videos, summaries, cancelled, difference, &record);
    if (!rules.conditions.empty()) {
        add_segments_json(document, videos, rules);
    }
    if (arguments.log_file) {
        document["log_file"] = platform::path_text(python_path(*arguments.log_file));
    }
    tables += (tables.empty() ? "" : "\n") +
              results_table(comparison.source, videos, summaries, cancelled, difference);
    if (arguments.worst) {
        tables += "\n" + worst_text(videos, static_cast<std::size_t>(*arguments.worst));
    }
    if (!rules.conditions.empty()) {
        tables += "\n" + segments_text(videos, rules, shown_segments);
    }
    if (const std::string gates = gate_text(videos); !gates.empty()) {
        tables += "\n" + gates;
    }
    return document;
}

// Gives the results: printed as tables, or as JSON alone for "--json -",
// which is for a program to read; and written to the CSV files, the scores
// file and the JSON file asked for (the tables are printed as well then).
// With --batch, each reference's in turn, and the JSON a list of them. False
// when a file could not be written.
bool write_results(const CompareArguments& arguments, const Comparisons& comparisons, bool cancelled,
                   const std::optional<bool>& timed_out, const RunRecord& record,
                   const nlohmann::ordered_json& profile, const NameFields& fields,
                   StillsFfmpeg& stills_ffmpeg, Progress& progress) {
    bool written = true;
    std::string tables;
    nlohmann::ordered_json batch = nlohmann::ordered_json::array();
    nlohmann::ordered_json document;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (!comparison->error.empty()) {
            const std::string reference = platform::path_text(comparison->reference);
            tables += (tables.empty() ? "" : "\n") + reference + ": not compared: " + comparison->error + "\n";
            batch.push_back(
                {{"reference", reference}, {"error", comparison->error}, {"error_code", comparison->error_code}});
            if (!arguments.batch) {
                document = error_document(reference, comparison->error, comparison->error_code, &record);
                document["profile"] = profile;
            }
            continue;
        }
        document = comparison_results(arguments, *comparison, cancelled, record, fields, stills_ffmpeg, tables,
                                      written, progress);
        document["profile"] = profile;
        if (timed_out) {
            document["timed_out"] = *timed_out;  // --timeout or --video-timeout given
        }
        batch.push_back(document);
    }
    if (arguments.batch) {
        document = {{"batch", std::move(batch)}};
    }
    if (arguments.scores_csv) {
        written = write_scores_csv(python_path(*arguments.scores_csv), comparisons, progress) && written;
    }
    if (arguments.segments_report) {
        // Every reference's test videos, in one report.
        std::vector<std::pair<const TestVideo*, std::filesystem::path>> videos;
        for (const std::unique_ptr<Comparison>& comparison : comparisons) {
            if (comparison->error.empty() && comparison->planner) {
                for (const TestVideo& video : comparison->planner->videos) {
                    videos.emplace_back(&video, comparison->reference);
                }
            }
        }
        const std::filesystem::path file = python_path(*arguments.segments_report);
        if (const std::optional<std::string> failure = write_segments_report(videos, segment_rules(arguments), file)) {
            progress.problem("The weak segments report could not be written: " + *failure);
            written = false;
        } else {
            progress.message("Weak segments of every test video in " + platform::path_text(file));
        }
    }
    const std::optional<std::filesystem::path> json_file =
        arguments.json_path ? std::optional(python_path(*arguments.json_path)) : std::nullopt;
    if (json_file && platform::path_text(*json_file) == "-") {
        return print_results(python_json_dumps(document) + "\n") && written;
    }
    written = print_results(tables + "\n") && written;
    if (json_file) {
        if (const std::optional<std::string> failure = write_json_file(*json_file, document)) {
            print_error("The JSON file could not be written: " + *failure);
            return false;
        }
        progress.message("Results as JSON in " + platform::path_text(*json_file));
    }
    return written;
}

// --notify: the run as its notification tells it (notify.h): how it ended
// (cancelled; with failures where a video or a metric failed; else
// finished), how long the command took, the references, and each test video
// compared; sent as Settings > Notifications say, and said on `progress`.
void notify_of_run(const Settings& settings, const Comparisons& comparisons, bool cancelled, bool every_ok,
                   double seconds, Progress& progress) {
    NotifiedRun run;
    run.outcome = run_outcome(cancelled, !every_ok);
    run.outcome_text = cancelled ? "Cancelled" : every_ok ? "Finished" : "Finished with failures";
    run.seconds = seconds;
    run.app = std::string("VideoMetricsLab ") + VML_VERSION;
    const std::tm now = platform::local_time(std::time(nullptr));
    char finished[32];
    std::strftime(finished, sizeof finished, "%Y-%m-%d %H:%M", &now);
    run.finished_at = finished;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        run.reference += (run.reference.empty() ? "" : ", ") + platform::path_text(comparison->reference.filename());
        if (!comparison->planner) {
            continue;
        }
        for (const TestVideo& video : comparison->planner->videos) {
            if (!video.for_display_only) {
                run.videos.push_back(notified_video(video, cancelled, settings.metric_order));
            }
        }
    }
    for (const NotifyLine& line : notify_run_end(settings, run, utc_text(std::chrono::system_clock::now()))) {
        if (line.problem) {
            progress.problem(line.text);
        } else {
            progress.message(line.text);
        }
    }
}

// The fields of --json's, --scores-csv's and --log-file's paths replaced
// (file_names.h): the run's, and with one test video its own and its
// reference's. Why one cannot be (a video's field with several test videos,
// or {sequence}), or nothing.
std::optional<std::string> name_paths(CompareArguments& arguments, const Comparisons& comparisons,
                                      NameFields fields) {
    const bool one_video = comparisons.size() == 1 && comparisons.front()->tests.size() == 1;
    if (one_video) {
        fields.reference = platform::path_text(comparisons.front()->reference.stem());
        fields.test = platform::path_text(comparisons.front()->tests.front().stem());
    }
    const std::pair<std::optional<std::string>*, const char*> paths[] = {
        {&arguments.json_path, "--json"},
        {&arguments.scores_csv, "--scores-csv"},
        {&arguments.segments_report, "--segments-report"},
        {&arguments.log_file, "--log-file"}};
    for (const auto& [path, option] : paths) {
        if (!*path || **path == "-") {
            continue;
        }
        if (const std::optional<std::string> field = video_field_in(**path)) {
            if (*field == "{sequence}") {
                return std::string(option) + " " + **path + ": {sequence} names a test video's files (--name), not "
                                                            "the run's";
            }
            if (!one_video) {
                return std::string(option) + " " + **path + ": " + *field +
                       " is a test video's, and this run compares more than one";
            }
        }
        **path = expand_names(**path, fields);
    }
    return std::nullopt;
}

// --log-file: the app's log written to `file` as the window writes its own,
// headed as each of its sessions is, with the command line, and where it
// goes said. False, said, when the file cannot be opened.
bool start_log_file(const std::filesystem::path& file, const std::vector<std::string>& command_line,
                    Progress& progress) {
    if (!app_log::start_logging_to(file)) {
        print_error("--log-file: " + platform::path_text(file) + " could not be opened");
        return false;
    }
    progress.message("The log in " + platform::path_text(file));
    const app_log::Logger log("vml.cli");
    log.info("==== VideoMetricsLab-cli" + std::string(app_log::session_start));
    for (const std::string& line : app_log::environment_lines(VML_VERSION)) {
        log.info(line);
    }
    std::string words;
    for (const std::string& word : command_line) {
        const bool quoted = word.empty() || word.find(' ') != std::string::npos;
        words += (words.empty() ? "" : " ") + (quoted ? "\"" + word + "\"" : word);
    }
    log.info("Command line: " + words);
    return true;
}

// Takes `comparison`'s reference as read (reads, the comparison's `index`)
// and plans its test videos. Returns the exit code of a wrong command, or
// nothing. A reference that cannot be read is the comparison's error (with
// --batch, the others are still made), which the results give.
std::optional<int> plan_comparison(Comparison& comparison, std::size_t index, ComparisonReads& reads,
                                   const CompareArguments& arguments, const Settings& settings,
                                   const ToolsStatus& tools, const std::vector<CvvdpDisplayChoice>& displays,
                                   const std::vector<std::string>& asked, const SavedScoresUse& saved,
                                   Progress& progress, const CancelToken& cancel,
                                   const std::shared_ptr<std::atomic<RunStage>>& stage) {
    try {
        CommandRead read = reads.reference(index);
        if (!read.info) {
            print_error(read.wrong);
            return exit_usage;
        }
        comparison.source = with_assumed_colour(std::move(*read.info), arguments.colour);
        if (comparison.list && !is_raw_yuv(comparison.reference)) {
            comparison.source.with_film_grain = comparison.list->reference_film_grain;
        }
    } catch (const ProbeError& error) {
        comparison.error = std::string("The reference could not be read: ") + error.what();
        comparison.error_code = codes::reference_unreadable;
        progress.problem(platform::path_text(comparison.reference) + ": not compared: " + comparison.error);
        return std::nullopt;
    }
    const bool metrics_named = comparison.list ? comparison.list->metrics_named : arguments.metrics.has_value();
    ComparisonPlanner& planner =
        comparison.planner.emplace(arguments, settings, comparison.source, displays, asked, metrics_named, saved);
    planner.use_for_alignment(tools.ffprobe.path, &progress, cancel, stage);
    const auto cannot_yet = [](const std::string& missing) {
        print_error("The C++ command line cannot do this yet: " + missing + ".");
        return exit_usage;
    };
    if (comparison.list) {
        const auto read = [&reads, index](std::size_t test) { return reads.test(index, test); };
        if (const std::optional<std::string> missing =
                planner.plan_list(*comparison.list, read, comparison.tests, tools.ffmpeg.path)) {
            return cannot_yet(*missing);
        }
        if (planner.command_wrong) {
            print_error(*planner.command_wrong);
            return exit_usage;
        }
    } else {
        planner.list.reference = comparison.reference;
        planner.list.reference_film_grain = comparison.source.with_film_grain;
        planner.list.metrics_named = metrics_named;
        for (std::size_t test = 0; test < comparison.tests.size(); ++test) {
            const auto read = [&reads, index, test] { return reads.test(index, test); };
            const std::size_t first = planner.videos.size();
            if (const std::optional<std::string> missing =
                    planner.plan(comparison.tests[test], read, tools.ffmpeg.path)) {
                return cannot_yet(*missing);
            }
            // Its row goes with each video the file gives (each way it is compared).
            if (!comparison.rows.empty()) {
                for (std::size_t video = first; video < planner.videos.size(); ++video) {
                    planner.videos[video].batch_row = comparison.rows[test];
                }
            }
            if (planner.command_wrong) {
                print_error(*planner.command_wrong);
                return exit_usage;
            }
        }
        if (const std::optional<std::string> missing = planner.plan_resolution_tests(tools.ffmpeg.path)) {
            return cannot_yet(*missing);
        }
    }
    if (planner.videos.empty()) {
        if (!arguments.batch) {
            print_error("No test videos: the patterns find only the reference.");
            return exit_usage;
        }
        comparison.error = "its rows find only the reference";
        comparison.error_code = codes::no_test_video;
        comparison.planner.reset();
        progress.problem(platform::path_text(comparison.reference) + ": not compared: " + comparison.error);
        return std::nullopt;
    }
    if (arguments.difference) {  // two files checked before they were read; now their videos, before the run
        if (const std::optional<std::string> refused = difference_videos_refusal(planner.videos.size(), arguments)) {
            print_error(*refused);
            return exit_usage;
        }
    }
    report_plans(planner.videos, progress);
    return std::nullopt;
}

}  // namespace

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

// --save-list: what `comparison` planned, written to `file` before it runs
// (a run cancelled still leaves it); its videos' paths absolute, so that it
// can be run from any folder. False, said, where it was not written: the
// run goes on, as for every file the command writes.
bool save_list(const std::filesystem::path& file, const Comparison& comparison) {
    if (!comparison.planner) {
        print_error("--save-list: no list was written: " + comparison.error);
        return false;
    }
    ComparisonList list = comparison.planner->list;
    make_paths_absolute(list);
    try {
        write_comparison_list(file, list);
        return true;
    } catch (const ComparisonListError& error) {
        print_error("--save-list: " + platform::path_text(file) + " could not be written: " + error.what());
        return false;
    }
}

namespace {

// Whether the file already looks like a JSON document: after a UTF-8 byte
// order mark and white space, its first byte is `{`. A video never does; a
// file that cannot be read does not. One small read.
bool looks_like_a_json_document(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::array<char, 4096> bytes{};
    file.read(bytes.data(), bytes.size());
    std::string_view text(bytes.data(), static_cast<std::size_t>(std::max<std::streamsize>(file.gcount(), 0)));
    if (text.starts_with("\xEF\xBB\xBF")) {
        text.remove_prefix(3);
    }
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    return first != std::string_view::npos && text[first] == '{';
}

}  // namespace

void write_error_json(const CompareArguments& given, const std::string& error, const std::string& code) {
    CompareArguments arguments = given;
    const NameFields fields = run_fields(platform::local_time(std::time(nullptr)));
    if (!arguments.json_path || name_paths(arguments, {}, fields)) {
        return;
    }
    // Not over a file the command reads: the --settings file that could not be read, say, or one of the
    // videos (an error before the videos are checked): those on the command line, or those the --list file or
    // the --batch list names, found as the run finds them. A --json file not there (or -) is none of them, so
    // the videos are not looked for. Where they cannot be found (a list that cannot be read), an existing
    // file is written over only if it already looks like a JSON document: it may be any of them otherwise.
    // Held back, the document is said not to be written, so that a script does not read an earlier run's.
    std::vector<InputFile> inputs = files_read(arguments);
    std::error_code missing;
    const bool there = *arguments.json_path != "-" &&
                       std::filesystem::status(python_path(*arguments.json_path), missing).type() !=
                           std::filesystem::file_type::not_found;
    std::optional<std::string> unchecked;  // why the videos could not be found
    if (there && (arguments.batch || arguments.list || arguments.reference)) {
        try {
            std::vector<BatchGroup> groups;
            for (const std::unique_ptr<Comparison>& comparison :
                 comparisons_asked(arguments, Settings::defaults(), groups)) {
                inputs.emplace_back(comparison->reference, "one of the videos");
                for (const std::filesystem::path& test : comparison->tests) {
                    inputs.emplace_back(test, "one of the videos");
                }
            }
        } catch (const std::exception&) {
            unchecked = arguments.list    ? "the --list file could not be read"
                        : arguments.batch ? "the --batch list could not be read"
                                          : "the videos could not be found";
        }
    }
    if (const std::optional<std::string> wrong = output_names_an_input({{"--json", arguments.json_path}}, inputs)) {
        print_error(*wrong + "; the error document was not written");
        return;
    }
    if (unchecked && !looks_like_a_json_document(python_path(*arguments.json_path))) {
        print_error("--json " + *arguments.json_path + ": the error document was not written: the file there is not "
                    "a JSON document, and " + *unchecked + " to make sure it is not one of the videos");
        return;
    }
    const std::optional<std::string> reference =
        arguments.batch || !arguments.reference
            ? std::nullopt
            : std::optional(platform::path_text(absolute_path(python_path(*arguments.reference))));
    const nlohmann::ordered_json document = error_document(reference, error, code);
    if (*arguments.json_path == "-") {
        print_results(python_json_dumps(document) + "\n");
    } else if (const std::optional<std::string> failure =
                   write_json_file(python_path(*arguments.json_path), document)) {
        print_error("The JSON file could not be written: " + *failure);
    }
}

int compare(const CompareArguments& given, const ChosenSettings& chosen, bool gpu_from_settings, Session& session) {
    // The command's start, for the results' record and the files' names
    const std::chrono::system_clock::time_point start = std::chrono::system_clock::now();
    const std::string started_utc = utc_text(start);
    const NameFields fields = run_fields(platform::local_time(std::chrono::system_clock::to_time_t(start)));
    const Clock::time_point began = Clock::now();
    CancelToken cancel;
    const auto progress = std::make_shared<Progress>(given.quiet, given.progress == "jsonl");
    // --progress jsonl: every line on standard error an event, the app's log
    // (its failures, everything with -v) and the errors said as well, until
    // the command returns.
    const struct LinesAsEvents {
        bool on;
        ~LinesAsEvents() {
            if (on) {
                app_log::console_lines_to({});
                print_errors_to({});
            }
        }
    } lines_as_events{progress->jsonl()};
    if (progress->jsonl()) {
        app_log::console_lines_to([progress](std::string_view level, std::string_view name, std::string_view text) {
            progress->event(
                {{"event", "log"}, {"level", std::string(level)}, {"logger", std::string(name)}, {"text", std::string(text)}});
        });
        print_errors_to([progress](const std::string& text) { progress->problem(text); });
    }
    const auto stage = std::make_shared<std::atomic<RunStage>>(RunStage::outside);
    const std::function<void(const std::string&)> interrupt = cancel_on_interrupt(cancel, progress, stage);
    if (given.cancel_on_stdin_eof) {
        cancel_at_end_of_input(interrupt, stage);
    }
    RunWatch watch(given, cancel, progress, stage);  // --timeout, --video-timeout
    // The test videos, found first (it reads only the file system), so that
    // a wrong command is said before any work.
    std::vector<BatchGroup> groups;  // --batch's rows, which the comparisons point to
    // An output over the --list file or the --batch list, before either is
    // read (an unreadable one's error document would replace it). The videos
    // are checked once found, below; a path with a video's field waits for them.
    {
        CompareArguments named = given;
        if (!name_paths(named, {}, fields)) {
            if (const std::optional<std::string> wrong = output_names_an_input(output_files(named), files_read(named))) {
                print_error(*wrong);
                return exit_usage;
            }
        }
    }
    Comparisons comparisons;
    try {
        comparisons = comparisons_asked(given, chosen.settings, groups);
    } catch (const ComparisonListError& error) {
        const std::string why = "--list: " + *given.list + ": " + error.what();
        print_error(why);
        write_error_json(given, why, codes::list_unreadable);
        return exit_input;
    } catch (const std::runtime_error& error) {
        const std::string why = "--batch: " + std::string(error.what());
        print_error(why);
        write_error_json(given, why, codes::batch_unreadable);
        return exit_input;
    }
    CompareArguments arguments = given;  // with the fields in its paths replaced
    if (const std::optional<std::string> wrong = name_paths(arguments, comparisons, fields)) {
        print_error(*wrong);
        return exit_usage;
    }
    if (const std::optional<std::string> wrong = output_names_a_file_read(arguments, comparisons)) {
        print_error(*wrong);
        return exit_usage;
    }
    if (arguments.difference) {
        if (const std::optional<std::string> refused = difference_refusal(comparisons.front()->tests.size())) {
            print_error(*refused);
            return exit_usage;
        }
    }
    if (const std::optional<std::string> refused = gpu_refusal(arguments.gpu, platform::gpu_adapters())) {
        print_error(*refused);
        return exit_usage;
    }
    if (!arguments.gpu) {
        if (const std::optional<std::string> problem =
                chosen_gpu_problem(chosen_gpu(), gpu_from_settings, platform::gpu_adapters())) {
            progress->problem(*problem);
        }
    }
    const Settings& settings = chosen.settings;
    arguments.score_summary_columns = settings.saved_details_columns;  // --score-summary' columns, as the window's
    arguments.cvvdp_presets_json = settings.cvvdp_presets_json;
    const SavedScoresUse saved = saved_scores_use(arguments.profile, settings);
    // Saved scores read unless asked to calculate again (--recalculate, or
    // the settings' "Reuse a saved result when a video is added again" off);
    // the black bars found are still read: they are not scores.
    const bool read_scores = saved.read && !arguments.recalculate && settings.use_cache;
    session.use_saved_scores(saved);  // the black bars found, kept with the saved scores as they are used
    SavedScoresUse scores = saved;  // the scores': read as read_scores says
    scores.read = read_scores;
    const std::filesystem::path& cache_folder = saved.folder;
    // FFmpeg's and ffprobe's -version, the only way to know they run, are asked while the videos' reads start;
    // answered before anything else uses them (the GPU checks).
    const ToolPaths tool_paths = find_tools(settings);
    std::future<ToolsStatus> checked_tools =
        std::async(std::launch::async, [tool_paths] { return check_found_tools(tool_paths); });
    // A remuxed or moved reference, and a remuxed test video with
    // --test-remuxes on (or Settings'), keep their saved scores.
    session.recognise_test_remuxes(arguments.test_remuxes ? *arguments.test_remuxes == "on"
                                                          : settings.recognise_test_remuxes);
    session.use_tools(tool_paths.ffmpeg, tool_paths.ffprobe);
    std::vector<CvvdpDisplayChoice> displays;
    try {
        displays = cvvdp_displays(arguments, settings);
    } catch (const std::invalid_argument& error) {
        print_error(error.what());
        return exit_usage;
    }
    // VMAF with VMAF YUV, which is made from its score.
    const std::vector<std::string> asked =
        with_metric_inputs(comparisons.front()->list ? listed_metrics(*comparisons.front()->list)
                                                     : arguments.metrics.value_or(default_metric_keys(settings)));
    if (const std::optional<std::string> wrong = model_file_wrong(arguments, asked)) {
        print_error(*wrong);
        return exit_usage;
    }
    std::vector<std::string> saved_left_out;  // --segments saved's conditions on metrics not compared
    std::optional<WeakCondition> saved_fallback;  // the one taken for a profile with none on them
    if (arguments.segments_saved) {
        try {
            saved_left_out = take_saved_segments(arguments, settings, asked, &saved_fallback);
        } catch (const std::invalid_argument& error) {
            print_error(error.what());
            return exit_usage;
        }
    }
    if (const std::optional<std::string> refused = segments_refusal(arguments.segments, asked)) {
        print_error(*refused);
        return exit_usage;
    }
    for (const GateRule& rule : arguments.require) {
        if (std::find(asked.begin(), asked.end(), rule.metric) == asked.end()) {
            print_error("--require: " + rule.metric + " is not one of the metrics compared (-m)");
            return exit_usage;
        }
    }
    if (arguments.vship && !vship_build_bundled(vship_build_from(*arguments.vship))) {
        print_error("--vship " + *arguments.vship + ": " +
                    std::string(vship_build_label(vship_build_from(*arguments.vship))) +
                    " is not bundled with this package.");
        return exit_usage;
    }
#ifdef __APPLE__
    if (const std::optional<std::string> refused = mac_gpu_decode_refusal(arguments.gpu_decode)) {
        print_error(*refused);
        return exit_usage;
    }
#endif
    if (const std::optional<std::string> missing =
            missing_gpu_maker(arguments.gpu_decode, detected_gpu_vendors(), platform::lists_gpus())) {
        print_error(*missing);
        return exit_usage;
    }
    if (const std::optional<std::string> missing = not_yet(arguments, settings, asked)) {
        print_error("The C++ command line cannot do this yet: " + *missing + ".");
        return exit_usage;
    }
    if (arguments.log_file && !start_log_file(python_path(*arguments.log_file), arguments.command_line, *progress)) {
        return exit_usage;
    }
    ComparisonReads reads(session.videos(), comparisons, arguments, settings, tool_paths);  // started now, taken below
    const ToolsStatus tools = checked_tools.get();
    if (!tools.ok()) {
        print_error(ffmpeg_problem(tools));
        return exit_usage;
    }
    const StartedGpuChecks gpu_checks = start_gpu_checks(arguments, settings, asked, tools.ffmpeg.path);
    // The first pass's process starts and loads its GPU drivers while the videos are read; ended where saved scores
    // answer every video.
    std::optional<ChildrenAhead> children_ahead;
    children_ahead.emplace(cancel, gpu_checks.warm_up);

    {
        // The saved scores' lookups may read a test video's or a reference's
        // whole stream to tell a remux of a saved one, or confirm a file
        // moved, renamed or copied (said first): a run saved by it takes
        // longer than the reading.
        const StreamReads whole_streams(cancel, true, [&progress](const std::filesystem::path& file) {
            progress->message("Checking whether " + platform::path_text(file.filename()) +
                              " is a video already scored (moved, renamed or remuxed): reading its stream...");
        });
        for (std::size_t index = 0; index < comparisons.size(); ++index) {
            if (const std::optional<int> wrong = plan_comparison(*comparisons[index], index, reads, arguments,
                                                                 settings, tools, displays, asked, scores,
                                                                 *progress, cancel, stage)) {
                return *wrong;
            }
        }
    }
    const bool list_saved = !arguments.save_list || save_list(python_path(*arguments.save_list), *comparisons.front());
    for (const std::string& note : unused_argument_notes(comparisons)) {
        progress->message(note);
    }
    for (const std::string& note : arguments.notes) {
        progress->message(note);
    }
    if (arguments.parallel) {
        progress->message("note: --parallel is no longer used: the CPU's metrics are calculated one video at a time");
    }
    for (const std::string& condition : saved_left_out) {
        progress->message("note: --segments " + segments_source(arguments) + ": " + condition +
                          " is left out: its metric is not compared (-m)");
    }
    if (saved_fallback) {
        progress->message(starting_condition_note(arguments, *saved_fallback));
    }
    // Every comparison's jobs in one run: one start of the GPU's work for all.
    std::vector<VmafJob> jobs;
    std::vector<TestVideo*> targets;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (comparison->planner) {
            append(targets, comparison->planner->job_targets());
            std::vector<VmafJob>& planned = comparison->planner->jobs;
            jobs.insert(jobs.end(), std::make_move_iterator(planned.begin()), std::make_move_iterator(planned.end()));
            planned.clear();
        }
    }

    // A video answered by its saved scores alone had no job to count its
    // frames in (frame_pairing.h): the run counts them after its jobs, and
    // saves them with its scores (RunRequest::saved).
    const std::optional<std::filesystem::path> saved_in = scores.save ? std::optional(cache_folder) : std::nullopt;
    std::vector<SavedRun> saved_runs;
    std::vector<TestVideo*> saved_targets;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            // Its frames to count, or the bitrate of the part its scores are of to read (KI-31).
            const bool to_count = video.result && video.result->frames_short && video.result->frames_short->to_count();
            const bool rate_to_read =
                video.result && !video.result->scored_bit_rate && scored_test_frames(*video.result).has_value();
            if (video.from_cache && (to_count || rate_to_read)) {
                saved_runs.push_back(
                    {std::make_shared<const ComparisonResult>(*video.result), resave_target(video, saved_in)});
                saved_targets.push_back(&video);
            }
        }
    }
    if (progress->jsonl()) {
        progress->event({{"event", "run_started"}, {"jobs", jobs.size()}});
    }
    // A video with fewer frame pairs scored than its length holds has its
    // files' frames counted (frame_pairing.h); whole files read only when asked.
    const bool read_whole_files =
        arguments.frame_counts ? *arguments.frame_counts == "on" : settings.check_frame_counts;
    bool cancelled = false;
    std::vector<bool> jobs_timed_out;  // each job: whether --video-timeout stopped it
    const bool has_jobs = !jobs.empty();
    if (!has_jobs) {
        // Nothing to calculate: the GPU checks started with the command
        // would only be waited for as it ends, and no pass takes the child started ahead.
        stop_gpu_probes();
        children_ahead.reset();
    }
    if (has_jobs || !saved_runs.empty()) {
        const Clock::time_point started = Clock::now();
        *stage = RunStage::running;
        // What runs ended outright (End task, a crash) left in the temporary
        // folder goes while this one runs; waited for as the block ends.
        const std::future<void> leftovers = !has_jobs ? std::future<void>() : std::async(std::launch::async, [] {
            std::error_code error;
            const std::filesystem::path folder = std::filesystem::temp_directory_path(error);
            if (!error) {
                remove_leftovers(folder);
            }
        });
        // The run reads the GPU checks' kept answers (the GPU's kind: known_small_integrated_gpu): those still
        // running are waited for, as the plans before waited for most of them.
        for (const std::shared_future<void>& check : gpu_checks.checks) {
            check.wait();
        }
        RunRequest request;
        request.gpu_metrics_together = arguments.vship_pass == "one";
        request.more_gpu_metrics_at_once =
            arguments.more_gpu_at_once ? *arguments.more_gpu_at_once == "on" : settings.more_gpu_metrics_at_once;
        request.read_whole_files = read_whole_files;
        // A part scored is rated by its own bitrate (KI-31): the test video's packets, saved as the saved
        // scores are (bitrate's own saved packets read where saved ones are).
        request.saved_bitrate_folder = saved.save ? cache_folder : std::filesystem::path();
        request.read_saved_bitrate = saved.read;
        if (arguments.video_timeout) {
            request.video_timeout = static_cast<double>(*arguments.video_timeout);
        }
        for (std::size_t index = 0; index < jobs.size(); ++index) {
            request.jobs.push_back({std::move(jobs[index]), save_target(*targets[index], saved_in)});
        }
        request.saved = std::move(saved_runs);
        request.environment = run_environment(tools, request.jobs);
        jobs_timed_out =
            run(session, std::move(request), targets, saved_targets, *progress, cancel, arguments.video_timeout);
        cancelled = cancel.cancelled();
        if (has_jobs) {
            if (arguments.video_timeout) {
                say_timed_out_videos(targets, jobs_timed_out, *arguments.video_timeout);
            }
            const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
            progress->message(std::string(cancelled ? "Cancelled" : "Finished") + " after " + format_hms(seconds));
        }
    }

    // Until the results are given, Ctrl+C or --timeout marks the run
    // cancelled, and the results are still given.
    *stage = RunStage::running;
    bool every_ok = true;
    bool input_unread = false;  // a reference or a test video could not be read, or a pattern found nothing
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        every_ok = every_ok && comparison->error.empty();
        // (one whose --batch rows find only the reference is a failure: without
        // --batch, a wrong command)
        input_unread = input_unread || comparison->error_code == codes::reference_unreadable;
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            input_unread =
                input_unread || video.error_code == codes::no_match || video.error_code == codes::unreadable;
            if (const std::optional<std::string> note = near_miss_note(video)) {
                video.note(codes::near_miss_crop, *note);
            }
            if (video.result && video.result->frames_short && !video.result->frames_short->in_step()) {
                video.note(codes::frame_counts, frames_short_text(*video.result->frames_short));
            }
            every_ok = every_ok && video_status(video, false) == "ok";
        }
    }
    watch.run_ended();
    cancelled = cancelled || cancel.cancelled();  // right after the run
    // The command line cannot pause: no paused time
    RunRecord record{UserInterface::command_line,
                     arguments.command_line,
                     started_utc,
                     utc_text(std::chrono::system_clock::now()),
                     std::chrono::duration<double>(Clock::now() - began).count(),
                     0.0,
                     1,
                     this_machine(tools.ffmpeg.path, format_version(tools.ffmpeg.version), tools.ffmpeg.build)};
    const bool timed_out = watch.timed_out() || std::ranges::count(jobs_timed_out, true) > 0;
    // The files' bitrate statistics, for the reports that write them: after the run's record, as the run's own
    // time is the scores'.
    // Ctrl+C, the input's end or --timeout stop it, the run left as it ended.
    if (!cancelled && arguments.bitrate_stats.value_or("on") == "on" &&
        (arguments.json_path || arguments.score_summary || arguments.run_dir)) {
        watch.reading_bitrate();
        read_bitrate_stats(comparisons, tools.ffprobe.path, saved, *progress, cancel);
        watch.run_ended();
    }
    StillsFfmpeg stills_ffmpeg(tools.ffmpeg);  // the FFmpeg this run used
    const bool written = write_results(arguments, comparisons, cancelled,
                                       arguments.timeout || arguments.video_timeout ? std::optional(timed_out)
                                                                                    : std::nullopt,
                                       record,
                                       profile_json(chosen, scores, options_from_settings(arguments, gpu_from_settings)),
                                       fields, stills_ffmpeg, *progress);
    *stage = RunStage::results_given;
    // A video below a --require bar, or with a weak segment (--fail-on-segments): its checks are made as the
    // results are written.
    bool gate_failed = false;
    for (const std::unique_ptr<Comparison>& comparison : comparisons) {
        if (comparison->planner) {
            for (const TestVideo& video : comparison->planner->videos) {
                gate_failed = gate_failed || !gate_passed(video.checks);
            }
        }
    }
    if (arguments.notify) {
        notify_of_run(settings, comparisons, cancelled, every_ok, record.wall_seconds.value_or(0.0), *progress);
    }
    if (session.recognises_test_remuxes() && scores.save && !cancelled) {
        record_test_streams(comparisons, cache_folder, *progress, cancel);  // after the results: nothing waits
    }
    const int exit_code = cancelled                              ? (watch.timed_out() ? exit_timeout : exit_cancelled)
                          : timed_out                            ? exit_timeout
                          : input_unread                         ? exit_input
                          : !every_ok || !written || !list_saved ? exit_failed
                          : gate_failed                          ? exit_gate_failed
                                                                 : exit_ok;
    app_log::Logger("vml.cli").info("Command line finished: exit code " + std::to_string(exit_code));
    if (progress->jsonl()) {
        progress->event(
            {{"event", "run_done"}, {"exit_code", exit_code}, {"cancelled", cancelled}, {"timed_out", timed_out}});
    }
    return exit_code;
}

}  // namespace vml::cli
