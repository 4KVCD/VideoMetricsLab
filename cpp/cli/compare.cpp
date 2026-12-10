#include "compare.h"
#include "compare_parts.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <ctime>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

#include "batch_file.h"
#include "codes.h"
#include "common.h"
#include "file_names.h"
#include "report.h"
#include "stills.h"
#include "vml/gpu_decoders.h"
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
#include "vml/colour.h"
#include "vml/cvvdp.h"
#include "vml/ffmpeg_run.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_pairing.h"
#include "vml/gpu_choice.h"
#include "vml/gpu_share.h"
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
#include "vml/python_text.h"
#include "vml/run_line.h"
#include "vml/settings.h"
#include "vml/temp_files.h"
#include "vml/time_format.h"
#include "vml/vship.h"

namespace vml::cli {

namespace {

using Clock = std::chrono::steady_clock;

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

namespace {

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

// What this C++ version cannot do yet of a video's VMAF on the GPU (a task
// of its own, plan_tasks), or nothing.
std::optional<std::string> gpu_not_yet(const std::vector<MetricTask>& tasks) {
    // VMAF's task alone: Vship's, in the GPU's queue too, pairs its frames
    // itself whatever VML_VMAF_PIPES says.
    if (std::none_of(tasks.begin(), tasks.end(),
                     [](const MetricTask& task) { return task.kind == TaskKind::gpu_vmaf; })) {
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

    // The latest the command may end with --timeout, past which nothing waits: 2 s after the timeout, which ends
    // the run first (about 0.6 s after it on an RTX 5090).
    std::optional<Clock::time_point> latest_end() const {
        if (!timeout_) {
            return std::nullopt;
        }
        return began_ + std::chrono::seconds(*timeout_) + std::chrono::seconds(2);
    }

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
                                  {"state", task_status_text(task.state)},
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

}  // namespace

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
    const auto asks = [&video](std::string_view key) {
        return std::find(video.metrics.begin(), video.metrics.end(), key) != video.metrics.end();
    };
    const auto on_gpu = [&asks, &backends](const char* key) {
        const auto chosen = backends.find(key);
        return asks(key) && (chosen == backends.end() || chosen->second == Device::gpu);
    };
    if (video.options.vship_build == VshipBuild::fast && vship_build_bundled(VshipBuild::stock) &&
        (asks("cvvdp") || on_gpu("ssimulacra2") || on_gpu("butteraugli"))) {
        // Vship-fast's probe, started with the run (start_gpu_checks),
        // answered first: where only 5.1.2 found a GPU, the request asks for
        // 5.1.2's scores (vship_build_in_use), which is what is calculated.
        detect_vship_device(VshipBuild::fast, gpu_probes_token());
    }
    video.request = analysis_request(video.options, video.metrics, backends, cvvdp, source, *video.info);
    video.saved_metrics =
        analysis_request(video.options, with_planes(video.metrics), backends, cvvdp, source, *video.info).metrics;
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
            *saved, video.request.metrics, video.metrics, backends,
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

namespace {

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

}  // namespace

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

namespace {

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

namespace {

// The compare command, in its phases. Each phase that can end the command returns its exit code; run() calls them
// in order.
//
// What owns a thread or a future that waits as it ends (the console's events, the interrupt handler, --timeout's
// watch, the tools' check, the reads, the GPU checks, the children started ahead) is a local of run(), lent to the
// phases: they end in the reverse of their order there, before run() returns, and the command's data they use
// outlive them. The members hold plain data.
class CompareCommand {
public:
    CompareCommand(const CompareArguments& given, const ChosenSettings& chosen, bool gpu_from_settings,
                   Session& session)
        : given_(given),
          chosen_(chosen),
          settings_(chosen.settings),
          gpu_from_settings_(gpu_from_settings),
          session_(session),
          start_(std::chrono::system_clock::now()),
          started_utc_(utc_text(start_)),
          fields_(run_fields(platform::local_time(std::chrono::system_clock::to_time_t(start_)))),
          progress_(std::make_shared<Progress>(given.quiet, given.progress == "jsonl")),
          stage_(std::make_shared<std::atomic<RunStage>>(RunStage::outside)) {}

    int run();

private:
    std::optional<int> find_comparisons();
    std::optional<int> refuse_wrong_difference_or_gpu();
    void take_saved_scores_use();
    std::optional<int> refuse_wrong_arguments();
    std::optional<int> plan_comparisons(ComparisonReads& reads);
    void say_notes();
    // Where the scores are saved, unless they are not.
    std::optional<std::filesystem::path> saved_in() const;
    void gather_jobs();
    void run_jobs(const StartedGpuChecks& gpu_checks);
    void tally();
    void write_outputs(RunWatch& watch);
    void let_gpu_processes_end(const RunWatch& watch);
    int exit_code(const RunWatch& watch) const;

    const CompareArguments& given_;
    const ChosenSettings& chosen_;
    const Settings& settings_;
    const bool gpu_from_settings_;
    Session& session_;
    // The command's start, for the results' record and the files' names
    const std::chrono::system_clock::time_point start_;
    const std::string started_utc_;
    const NameFields fields_;
    const Clock::time_point began_ = Clock::now();
    CancelToken cancel_;
    const std::shared_ptr<Progress> progress_;
    const std::shared_ptr<std::atomic<RunStage>> stage_;

    std::vector<BatchGroup> groups_;  // --batch's rows, which the comparisons point to
    Comparisons comparisons_;
    CompareArguments arguments_;  // given, with the fields in its paths replaced
    SavedScoresUse saved_;
    SavedScoresUse scores_;  // the scores': read as asked (saved_, less --recalculate and the settings' choice)
    ToolPaths tool_paths_;
    ToolsStatus tools_;
    std::vector<CvvdpDisplayChoice> displays_;
    std::vector<std::string> asked_;               // the metrics compared
    std::vector<std::string> saved_left_out_;      // --segments saved's conditions on metrics not compared
    std::optional<WeakCondition> saved_fallback_;  // the one taken for a profile with none on them
    bool list_saved_ = true;                       // --save-list's file written, where asked

    // Every comparison's jobs in one run, and the videos answered by saved scores alone with something to add
    std::vector<VmafJob> jobs_;
    std::vector<TestVideo*> targets_;
    std::vector<SavedRun> saved_runs_;
    std::vector<TestVideo*> saved_targets_;
    bool has_jobs_ = false;
    bool cancelled_ = false;
    std::vector<bool> jobs_timed_out_;  // each job: whether --video-timeout stopped it

    bool every_ok_ = true;
    bool input_unread_ = false;  // a reference or a test video could not be read, or a pattern found nothing
    bool timed_out_ = false;
    bool written_ = true;
    bool gate_failed_ = false;
};

int CompareCommand::run() {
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
    } lines_as_events{progress_->jsonl()};
    if (progress_->jsonl()) {
        app_log::console_lines_to([progress = progress_](std::string_view level, std::string_view name,
                                                         std::string_view text) {
            progress->event(
                {{"event", "log"}, {"level", std::string(level)}, {"logger", std::string(name)}, {"text", std::string(text)}});
        });
        print_errors_to([progress = progress_](const std::string& text) { progress->problem(text); });
    }
    const std::function<void(const std::string&)> interrupt = cancel_on_interrupt(cancel_, progress_, stage_);
    if (given_.cancel_on_stdin_eof) {
        cancel_at_end_of_input(interrupt, stage_);
    }
    RunWatch watch(given_, cancel_, progress_, stage_);  // --timeout, --video-timeout
    if (const std::optional<int> code = find_comparisons()) {
        return *code;
    }
    if (const std::optional<int> code = refuse_wrong_difference_or_gpu()) {
        return *code;
    }
    take_saved_scores_use();
    // FFmpeg's and ffprobe's -version, the only way to know they run, are asked while the videos' reads start;
    // answered before anything else uses them (the GPU checks).
    tool_paths_ = find_tools(settings_);
    std::future<ToolsStatus> checked_tools =
        std::async(std::launch::async, [tool_paths = tool_paths_] { return check_found_tools(tool_paths); });
    // A remuxed or moved reference, and a remuxed test video with
    // --test-remuxes on (or Settings'), keep their saved scores.
    session_.recognise_test_remuxes(arguments_.test_remuxes ? *arguments_.test_remuxes == "on"
                                                            : settings_.recognise_test_remuxes);
    session_.use_tools(tool_paths_.ffmpeg, tool_paths_.ffprobe);
    if (const std::optional<int> code = refuse_wrong_arguments()) {
        return *code;
    }
    ComparisonReads reads(session_.videos(), comparisons_, arguments_, settings_, tool_paths_);  // started now
    tools_ = checked_tools.get();
    if (!tools_.ok()) {
        print_error(ffmpeg_problem(tools_));
        return exit_usage;
    }
    const StartedGpuChecks gpu_checks = start_gpu_checks(arguments_, settings_, asked_, tools_.ffmpeg.path);
    // The first pass's process starts and loads its GPU drivers while the videos are read; ended where saved scores
    // answer every video.
    std::optional<ChildrenAhead> children_ahead;
    children_ahead.emplace(cancel_, gpu_checks.warm_up);
    if (const std::optional<int> code = plan_comparisons(reads)) {
        return *code;
    }
    list_saved_ = !arguments_.save_list || save_list(python_path(*arguments_.save_list), *comparisons_.front());
    say_notes();
    gather_jobs();
    if (!has_jobs_) {
        // Nothing to calculate: the GPU checks started with the command
        // would only be waited for as it ends, and no pass takes the child started ahead.
        stop_gpu_probes();
        children_ahead.reset();
    }
    if (has_jobs_ || !saved_runs_.empty()) {
        run_jobs(gpu_checks);
    }
    // Until the results are given, Ctrl+C or --timeout marks the run
    // cancelled, and the results are still given.
    *stage_ = RunStage::running;
    tally();
    write_outputs(watch);
    let_gpu_processes_end(watch);
    const int code = exit_code(watch);
    app_log::Logger("vml.cli").info("Command line finished: exit code " + std::to_string(code));
    if (progress_->jsonl()) {
        progress_->event(
            {{"event", "run_done"}, {"exit_code", code}, {"cancelled", cancelled_}, {"timed_out", timed_out_}});
    }
    return code;
}

// The test videos, found first (it reads only the file system), so that a wrong command is said before any work,
// and the outputs checked against the files read.
std::optional<int> CompareCommand::find_comparisons() {
    // An output over the --list file or the --batch list, before either is
    // read (an unreadable one's error document would replace it). The videos
    // are checked once found, below; a path with a video's field waits for them.
    {
        CompareArguments named = given_;
        if (!name_paths(named, {}, fields_)) {
            if (const std::optional<std::string> wrong = output_names_an_input(output_files(named), files_read(named))) {
                print_error(*wrong);
                return exit_usage;
            }
        }
    }
    try {
        comparisons_ = comparisons_asked(given_, settings_, groups_);
    } catch (const ComparisonListError& error) {
        const std::string why = "--list: " + *given_.list + ": " + error.what();
        print_error(why);
        write_error_json(given_, why, codes::list_unreadable);
        return exit_input;
    } catch (const std::runtime_error& error) {
        const std::string why = "--batch: " + std::string(error.what());
        print_error(why);
        write_error_json(given_, why, codes::batch_unreadable);
        return exit_input;
    }
    arguments_ = given_;
    if (const std::optional<std::string> wrong = name_paths(arguments_, comparisons_, fields_)) {
        print_error(*wrong);
        return exit_usage;
    }
    if (const std::optional<std::string> wrong = output_names_a_file_read(arguments_, comparisons_)) {
        print_error(*wrong);
        return exit_usage;
    }
    return std::nullopt;
}

// --difference with other than two test videos, or a --gpu this PC does not have. A GPU the settings or VML_GPU
// choose that it does not have is said, and the command goes on.
std::optional<int> CompareCommand::refuse_wrong_difference_or_gpu() {
    if (arguments_.difference) {
        if (const std::optional<std::string> refused = difference_refusal(comparisons_.front()->tests.size())) {
            print_error(*refused);
            return exit_usage;
        }
    }
    if (const std::optional<std::string> refused = gpu_refusal(arguments_.gpu, platform::gpu_adapters())) {
        print_error(*refused);
        return exit_usage;
    }
    if (!arguments_.gpu) {
        if (const std::optional<std::string> problem =
                chosen_gpu_problem(chosen_gpu(), gpu_from_settings_, platform::gpu_adapters())) {
            progress_->problem(*problem);
        }
    }
    return std::nullopt;
}

void CompareCommand::take_saved_scores_use() {
    arguments_.score_summary_columns = settings_.saved_details_columns;  // --score-summary' columns, as the window's
    arguments_.cvvdp_presets_json = settings_.cvvdp_presets_json;
    saved_ = saved_scores_use(arguments_.profile, settings_);
    // Saved scores read unless asked to calculate again (--recalculate, or
    // the settings' "Reuse a saved result when a video is added again" off);
    // the black bars found are still read: they are not scores.
    const bool read_scores = saved_.read && !arguments_.recalculate && settings_.use_cache;
    session_.use_saved_scores(saved_);  // the black bars found, kept with the saved scores as they are used
    scores_ = saved_;
    scores_.read = read_scores;
}

// The rest of what makes a wrong command, said before the videos are read: CVVDP's displays, the metrics' models
// and segments, --require, --vship, the decoders asked for, what the command line cannot do yet, and a log file
// that cannot be written. Takes the metrics compared.
std::optional<int> CompareCommand::refuse_wrong_arguments() {
    try {
        displays_ = cvvdp_displays(arguments_, settings_);
    } catch (const std::invalid_argument& error) {
        print_error(error.what());
        return exit_usage;
    }
    // VMAF with VMAF YUV, which is made from its score.
    asked_ =
        with_metric_inputs(comparisons_.front()->list ? listed_metrics(*comparisons_.front()->list)
                                                      : arguments_.metrics.value_or(default_metric_keys(settings_)));
    if (const std::optional<std::string> wrong = model_file_wrong(arguments_, asked_)) {
        print_error(*wrong);
        return exit_usage;
    }
    if (arguments_.segments_saved) {
        try {
            saved_left_out_ = take_saved_segments(arguments_, settings_, asked_, &saved_fallback_);
        } catch (const std::invalid_argument& error) {
            print_error(error.what());
            return exit_usage;
        }
    }
    if (const std::optional<std::string> refused = segments_refusal(arguments_.segments, asked_)) {
        print_error(*refused);
        return exit_usage;
    }
    for (const GateRule& rule : arguments_.require) {
        if (std::find(asked_.begin(), asked_.end(), rule.metric) == asked_.end()) {
            print_error("--require: " + rule.metric + " is not one of the metrics compared (-m)");
            return exit_usage;
        }
    }
    if (arguments_.vship && !vship_build_bundled(vship_build_from(*arguments_.vship))) {
        print_error("--vship " + *arguments_.vship + ": " +
                    std::string(vship_build_label(vship_build_from(*arguments_.vship))) +
                    " is not bundled with this package.");
        return exit_usage;
    }
#ifdef __APPLE__
    if (const std::optional<std::string> refused = mac_gpu_decode_refusal(arguments_.gpu_decode)) {
        print_error(*refused);
        return exit_usage;
    }
#endif
    if (const std::optional<std::string> missing =
            missing_gpu_maker(arguments_.gpu_decode, detected_gpu_vendors(), platform::lists_gpus())) {
        print_error(*missing);
        return exit_usage;
    }
    if (const std::optional<std::string> missing = not_yet(arguments_, settings_, asked_)) {
        print_error("The C++ command line cannot do this yet: " + *missing + ".");
        return exit_usage;
    }
    if (arguments_.log_file &&
        !start_log_file(python_path(*arguments_.log_file), arguments_.command_line, *progress_)) {
        return exit_usage;
    }
    return std::nullopt;
}

// Each comparison's videos read, and their jobs planned, or the videos answered by saved scores.
std::optional<int> CompareCommand::plan_comparisons(ComparisonReads& reads) {
    // The saved scores' lookups may read a test video's or a reference's
    // whole stream to tell a remux of a saved one, or confirm a file
    // moved, renamed or copied (said first): a run saved by it takes
    // longer than the reading.
    const StreamReads whole_streams(cancel_, true, [progress = progress_](const std::filesystem::path& file) {
        progress->message("Checking whether " + platform::path_text(file.filename()) +
                          " is a video already scored (moved, renamed or remuxed): reading its stream...");
    });
    for (std::size_t index = 0; index < comparisons_.size(); ++index) {
        if (const std::optional<int> wrong =
                plan_comparison(*comparisons_[index], index, reads, arguments_, settings_, tools_, displays_, asked_,
                                scores_, *progress_, cancel_, stage_)) {
            return *wrong;
        }
    }
    return std::nullopt;
}

void CompareCommand::say_notes() {
    for (const std::string& note : unused_argument_notes(comparisons_)) {
        progress_->message(note);
    }
    for (const std::string& note : arguments_.notes) {
        progress_->message(note);
    }
    if (arguments_.parallel) {
        progress_->message("note: --parallel is no longer used: the CPU's metrics are calculated one video at a time");
    }
    for (const std::string& condition : saved_left_out_) {
        progress_->message("note: --segments " + segments_source(arguments_) + ": " + condition +
                           " is left out: its metric is not compared (-m)");
    }
    if (saved_fallback_) {
        progress_->message(starting_condition_note(arguments_, *saved_fallback_));
    }
}

std::optional<std::filesystem::path> CompareCommand::saved_in() const {
    return scores_.save ? std::optional(saved_.folder) : std::nullopt;
}

// Every comparison's jobs in one run: one start of the GPU's work for all.
void CompareCommand::gather_jobs() {
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (comparison->planner) {
            append(targets_, comparison->planner->job_targets());
            std::vector<VmafJob>& planned = comparison->planner->jobs;
            jobs_.insert(jobs_.end(), std::make_move_iterator(planned.begin()), std::make_move_iterator(planned.end()));
            planned.clear();
        }
    }
    // A video answered by its saved scores alone had no job to count its
    // frames in (frame_pairing.h): the run counts them after its jobs, and
    // saves them with its scores (RunRequest::saved).
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            // Its frames to count, or the bitrate of the part its scores are of to read (KI-31).
            const bool to_count = video.result && video.result->frames_short && video.result->frames_short->to_count();
            const bool rate_to_read =
                video.result && !video.result->scored_bit_rate && scored_test_frames(*video.result).has_value();
            if (video.from_cache && (to_count || rate_to_read)) {
                saved_runs_.push_back(
                    {std::make_shared<const ComparisonResult>(*video.result), resave_target(video, saved_in())});
                saved_targets_.push_back(&video);
            }
        }
    }
    if (progress_->jsonl()) {
        progress_->event({{"event", "run_started"}, {"jobs", jobs_.size()}});
    }
    has_jobs_ = !jobs_.empty();
}

// The jobs, and the videos answered by saved scores that have frames to count or a part's bitrate to read.
void CompareCommand::run_jobs(const StartedGpuChecks& gpu_checks) {
    const Clock::time_point started = Clock::now();
    *stage_ = RunStage::running;
    // What runs ended outright (End task, a crash) left in the temporary
    // folder goes while this one runs; waited for as the block ends.
    const std::future<void> leftovers = !has_jobs_ ? std::future<void>() : std::async(std::launch::async, [] {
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
    request.gpu_metrics_together = arguments_.vship_pass == "one";
    request.more_gpu_metrics_at_once =
        arguments_.more_gpu_at_once ? *arguments_.more_gpu_at_once == "on" : settings_.more_gpu_metrics_at_once;
    // A video with fewer frame pairs scored than its length holds has its
    // files' frames counted (frame_pairing.h); whole files read only when asked.
    request.read_whole_files =
        arguments_.frame_counts ? *arguments_.frame_counts == "on" : settings_.check_frame_counts;
    // A part scored is rated by its own bitrate (KI-31): the test video's packets, saved as the saved
    // scores are (bitrate's own saved packets read where saved ones are).
    request.saved_bitrate_folder = saved_.save ? saved_.folder : std::filesystem::path();
    request.read_saved_bitrate = saved_.read;
    if (arguments_.video_timeout) {
        request.video_timeout = static_cast<double>(*arguments_.video_timeout);
    }
    for (std::size_t index = 0; index < jobs_.size(); ++index) {
        request.jobs.push_back({std::move(jobs_[index]), save_target(*targets_[index], saved_in())});
    }
    request.saved = std::move(saved_runs_);
    request.environment = run_environment(tools_, request.jobs);
    jobs_timed_out_ = cli::run(session_, std::move(request), targets_, saved_targets_, *progress_, cancel_,
                               arguments_.video_timeout);  // (cli::run: the class's own run() hides it)
    cancelled_ = cancel_.cancelled();
    if (has_jobs_) {
        if (arguments_.video_timeout) {
            say_timed_out_videos(targets_, jobs_timed_out_, *arguments_.video_timeout);
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        progress_->message(std::string(cancelled_ ? "Cancelled" : "Finished") + " after " + format_hms(seconds));
    }
}

// Whether every comparison and video came out well, and whether an input could not be read; each video's notes
// of black bars that nearly matched and of frames out of step.
void CompareCommand::tally() {
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        every_ok_ = every_ok_ && comparison->error.empty();
        // (one whose --batch rows find only the reference is a failure: without
        // --batch, a wrong command)
        input_unread_ = input_unread_ || comparison->error_code == codes::reference_unreadable;
        if (!comparison->planner) {
            continue;
        }
        for (TestVideo& video : comparison->planner->videos) {
            input_unread_ =
                input_unread_ || video.error_code == codes::no_match || video.error_code == codes::unreadable;
            if (const std::optional<std::string> note = near_miss_note(video)) {
                video.note(codes::near_miss_crop, *note);
            }
            if (video.result && video.result->frames_short && !video.result->frames_short->in_step()) {
                video.note(codes::frame_counts, frames_short_text(*video.result->frames_short));
            }
            every_ok_ = every_ok_ && video_status(video, false) == "ok";
        }
    }
}

// The results (the files' bitrate statistics first, where they are written), then the quality gates, the
// notification and the test streams recognised.
void CompareCommand::write_outputs(RunWatch& watch) {
    watch.run_ended();
    cancelled_ = cancelled_ || cancel_.cancelled();  // right after the run
    // The command line cannot pause: no paused time
    RunRecord record{UserInterface::command_line,
                     arguments_.command_line,
                     started_utc_,
                     utc_text(std::chrono::system_clock::now()),
                     std::chrono::duration<double>(Clock::now() - began_).count(),
                     0.0,
                     1,
                     this_machine(tools_.ffmpeg.path, format_version(tools_.ffmpeg.version), tools_.ffmpeg.build)};
    timed_out_ = watch.timed_out() || std::ranges::count(jobs_timed_out_, true) > 0;
    // The files' bitrate statistics, for the reports that write them: after the run's record, as the run's own
    // time is the scores'.
    // Ctrl+C, the input's end or --timeout stop it, the run left as it ended.
    if (!cancelled_ && arguments_.bitrate_stats.value_or("on") == "on" &&
        (arguments_.json_path || arguments_.score_summary || arguments_.run_dir)) {
        watch.reading_bitrate();
        read_bitrate_stats(comparisons_, tools_.ffprobe.path, saved_, *progress_, cancel_);
        watch.run_ended();
    }
    StillsFfmpeg stills_ffmpeg(tools_.ffmpeg);  // the FFmpeg this run used
    written_ =
        write_results(arguments_, comparisons_, cancelled_,
                      arguments_.timeout || arguments_.video_timeout ? std::optional(timed_out_) : std::nullopt, record,
                      profile_json(chosen_, scores_, options_from_settings(arguments_, gpu_from_settings_)), fields_,
                      stills_ffmpeg, *progress_);
    *stage_ = RunStage::results_given;
    // A video below a --require bar, or with a weak segment (--fail-on-segments): its checks are made as the
    // results are written.
    for (const std::unique_ptr<Comparison>& comparison : comparisons_) {
        if (comparison->planner) {
            for (const TestVideo& video : comparison->planner->videos) {
                gate_failed_ = gate_failed_ || !gate_passed(video.checks);
            }
        }
    }
    if (arguments_.notify) {
        notify_of_run(settings_, comparisons_, cancelled_, every_ok_, record.wall_seconds.value_or(0.0), *progress_);
    }
    if (session_.recognises_test_remuxes() && scores_.save && !cancelled_) {
        record_test_streams(comparisons_, saved_.folder, *progress_, cancel_);  // after the results: nothing waits
    }
}

// Before the command ends, which ends every process it started: a GPU process a Cancel asked to stop (isolated.h's
// ChildGpu) is given the time to close its GPU work, as one ended mid-close makes an NVIDIA GPU log an error: up to
// the grace it has to answer, and with --timeout at most until 2 s past it (RunWatch::latest_end). A second Ctrl+C
// still ends the command at once. The GPU processes still ending after that, which end with the command, are said.
void CompareCommand::let_gpu_processes_end(const RunWatch& watch) {
    auto deadline = std::chrono::steady_clock::now() + ChildEndWaits{}.grace + std::chrono::seconds(1);
    if (const std::optional<std::chrono::steady_clock::time_point> latest = watch.latest_end()) {
        deadline = std::min(deadline, *latest);
    }
    const app_log::Logger logger("vml.cli");
    if (!wait_for_asked_children(deadline)) {
        logger.warning("A GPU process asked to stop is still closing its GPU work as the command ends; it ends with "
                       "the command");
    }
    if (const int ending = gpu_work_ending(); ending > 0) {
        logger.info("GPU processes still ending as the command ends: " + std::to_string(ending) +
                    " (they end with it)");
    }
}

int CompareCommand::exit_code(const RunWatch& watch) const {
    return cancelled_                                ? (watch.timed_out() ? exit_timeout : exit_cancelled)
           : timed_out_                              ? exit_timeout
           : input_unread_                           ? exit_input
           : !every_ok_ || !written_ || !list_saved_ ? exit_failed
           : gate_failed_                            ? exit_gate_failed
                                                     : exit_ok;
}

}  // namespace

int compare(const CompareArguments& given, const ChosenSettings& chosen, bool gpu_from_settings, Session& session) {
    return CompareCommand(given, chosen, gpu_from_settings, session).run();
}

}  // namespace vml::cli
