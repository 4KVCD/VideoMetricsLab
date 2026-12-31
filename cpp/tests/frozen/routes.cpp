// Temporary: the route recorder. It writes down, for a set of comparisons, where every metric is scored and exactly
// what each pass is asked for, so that work on the code between the two can show it changed neither. It runs the app's
// own run_vmaf, run_resample_test and run_direct_metric_task with itself in three places: as the program the passes run
// in, as FFmpeg and as the GPU's checks. Nothing is decoded or scored: no video and no scoring lock is needed.
//
//   cmake --build cpp/build/windows --config Release --parallel --target vml_routes     (in no ordinary build)
//   <a Python, such as .venv's> cpp/tests/frozen/routes.py                  (5 to 30 s; exit code 1: a difference)
//
// Keep expected/ as the original recorder history (22561ceb through ffea64a9). Compare with expected-v35/.
// Reconcile protocol-only changes in routes_protocol.cpp. Review every changed route before updating a baseline.
//
// Changes since the historical answers:
//   991a93b1: the Vulkan engine takes PSNR, SSIM, XPSNR and PSNR-HVS-M, including their planes.
//   8b0f7bae, 1e2f79f9, 68b4bd15: structural metrics, their GPU defaults and shared decoding.
//   1b2daf64: per-metric device choices replace grouped switches and the task-wide VMAF CPU flag.
//   5e47fea7: the first shared HDR pass carries the HDR request, including at range edges.
//   e6f6feeb: pass requests carry the CPU thread choice. 2112a2d5: omit empty seek proofs.
//
// Not seen here: the scores, AMD's and Intel's decoders, the order of the passes of one comparison (two may run side by
// side, so they are listed by their text), and the perceptual metrics' results (their passes always fail, which shows
// every way they are tried). Only on Windows with an NVIDIA GPU, as CUDA is not asked for elsewhere. The FFmpeg on the
// PATH answers the check that it scales as the app's decoders do (both baselines used 9.0.1, gyan.dev's full
// build): one that does not sends the resolution test another way.
//
// The whole folder (tests/frozen) goes when the refactor ends.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "plan_text.h"
#include "routes_protocol.h"
#include "../device_groups.h"
#include "vml/cancel.h"
#include "vml/ffmpeg_run.h"
#include "vml/film_grain_detect.h"
#include "vml/isolated.h"
#include "vml/job_runner.h"
#include "vml/metrics.h"
#include "vml/direct_metrics.h"
#include "vml/platform/console.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/run_json.h"
#include "vml/vship_run.h"

namespace vml::routes {
namespace {

using Json = nlohmann::json;
using Words = std::vector<std::string>;

constexpr int frames = 240;  // of each made-up video

// What routes.py says, in the environment, so that the stand-ins see it too.
std::string said(const char* name) { return platform::environment_variable(name).value_or(""); }
std::filesystem::path notes_file() { return platform::path_from_text(said("ROUTES_NOTES")); }

void write_line(const std::filesystem::path& file, const std::string& line) {
    std::ofstream out(file, std::ios::binary | std::ios::app);
    out << line << "\n";
    out.close();
    if (!out) {
        throw std::runtime_error("the notes could not be written");
    }
}

void note(const std::string& line) { write_line(notes_file(), line); }

// ---------------------------------------------------------------- the stand-ins, each a process of its own

// Two parts of a run ask at once, so each stand-in leaves its line in a file of its own. The pipe a video is fed to
// FFmpeg by has a random name, left out here as the lines are sorted.
void note_asked(const std::string& line) {
    static const std::regex pipe_name("vml-feed-[0-9A-Za-z-]+-feed");
    std::filesystem::path file = notes_file();
    file += ".asked" + std::to_string(platform::process_id());
    write_line(file, std::regex_replace(line, pipe_name, "vml-feed"));
}

Gpu gpu_said() {
    const std::string gpu = said("ROUTES_GPU");
    return gpu == "vulkan" ? Gpu::vulkan : gpu == "cuda" ? Gpu::cuda : Gpu::none;
}

int stand_in_for_a_task(const std::string& task, const std::filesystem::path& request_file) {
    std::ifstream file(request_file, std::ios::binary);
    const Json request = Json::parse(file);
    const Work work = work_of(task);
    if (work == Work::check) {
        if (!answer_check(task, request, gpu_said())) {
            note_asked("    an unknown task: " + task);
            return 1;
        }
        return 0;
    }
    note_asked("    " + task + " " + asked(task, request).dump());
    if (work == Work::pictures) {
        answer_pictures(frames);
        return 0;
    }
    if (work == Work::perceptual || said("ROUTES_FAIL").find(task) != std::string::npos) {
        fail_pass();
        return 1;
    }
    answer_pass(request, request_file.parent_path(), frames);
    return 0;
}

// The app's check that FFmpeg scales as its decoders do (decode_plan.cpp's check_picture) is FFmpeg's own to answer:
// without its picture, no scaled comparison and no resolution test would take the app's route.
bool is_scale_check(const Words& arguments) {
    return std::any_of(arguments.begin(), arguments.end(), [](const std::string& word) {
        return word.starts_with("color=c=black") && word.find("vstack") != std::string::npos;
    });
}

int make_scale_check(const Words& arguments) {
    Words command{said("ROUTES_FFMPEG")};
    command.insert(command.end(), arguments.begin(), arguments.end());
    platform::ChildProcess ffmpeg = platform::ChildProcess::start(command);
    const std::string picture = platform::read_to_end(ffmpeg);
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::fwrite(picture.data(), 1, picture.size(), stdout);
    return ffmpeg.wait();
}

// What libvmaf's log names the scores that the filters `graph` ask it for.
Words logged_scores(const std::string& graph) {
    Words names;
    static const std::regex models("libvmaf=.*:model=(.*?):n_threads=");
    if (std::smatch found; std::regex_search(graph, found, models) && found[1] != "''") {
        std::istringstream each(found[1]);
        for (std::string model; std::getline(each, model, '|');) {
            const std::size_t name = model.rfind("name=");
            names.push_back(name == std::string::npos ? "vmaf" : model.substr(name + 5));
        }
    }
    for (const auto& [feature, name] : {std::pair{"name=psnr", "psnr_y"}, std::pair{"name=float_ssim", "float_ssim"}}) {
        if (graph.find(feature) != std::string::npos) {
            names.emplace_back(name);
        }
    }
    return names;
}

// The logs of an FFmpeg that scored, made up, in the folder it runs in, which is the run's.
void write_logs(const std::string& graph) {
    Json scores = Json::object();
    for (const std::string& name : logged_scores(graph)) {
        scores[name] = 50.0;
    }
    if (!scores.empty()) {
        Json each = Json::array();
        for (int frame = 0; frame < frames; ++frame) {
            each.push_back({{"frameNum", frame}, {"metrics", scores}});
        }
        std::ofstream("vmaf_log.json", std::ios::binary) << Json{{"frames", each}};
    }
    if (graph.find("xpsnr=stats_file=") != std::string::npos) {
        std::ofstream log("xpsnr_log.txt", std::ios::binary);
        for (int frame = 1; frame <= frames; ++frame) {
            log << "n: " << frame << "  XPSNR y: 50.0  XPSNR u: 50.0  XPSNR v: 50.0\n";
        }
    }
}

// Scores, but fails where it would decode on the GPU, which shows how each decoder is given up. It never fails the
// run: of two FFmpegs side by side, the one whose partner failed first would be stopped before or after it was noted.
int stand_in_for_ffmpeg(const Words& arguments) {
    note_asked("    program " + Json(arguments).dump());
    if (is_scale_check(arguments)) {
        return make_scale_check(arguments);
    }
    const auto graph = std::find(arguments.begin(), arguments.end(), "-lavfi");
    if (graph == arguments.end() || std::find(arguments.begin(), arguments.end(), "-hwaccel") != arguments.end()) {
        return 1;
    }
    write_logs(*std::next(graph));
    return 0;
}

// ---------------------------------------------------------------- the recorder

// Notes what the stand-ins were asked since the last time, in the order of its text.
void note_what_was_asked() {
    const std::filesystem::path notes = notes_file();
    const std::string prefix = platform::path_text(notes.filename()) + ".asked";
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(notes.parent_path())) {
        if (platform::path_text(entry.path().filename()).starts_with(prefix)) {
            files.push_back(entry.path());
        }
    }
    Words lines;
    for (const std::filesystem::path& path : files) {
        {
            std::ifstream file(path, std::ios::binary);
            for (std::string line; std::getline(file, line);) {
                lines.push_back(line);
            }
        }
        std::filesystem::remove(path);
    }
    std::sort(lines.begin(), lines.end());
    for (const std::string& line : lines) {
        note(line);
    }
}

// One comparison: its metrics, and how it differs from two whole 1080p 10-bit HDR10 HEVC videos of 240 frames, decoded
// in software, with nothing cut and everything else as Options starts.
struct Case {
    std::string name;
    Words metrics;
    std::function<void(VmafOptions&, VideoInfo& source, VideoInfo& test)> differs =
        [](VmafOptions&, VideoInfo&, VideoInfo&) {};
};

const std::vector<Case>& cases() {
    static const std::vector<Case> all{
        {"VMAF", {"vmaf"}},
        {"VMAF, NEG and v1", {"vmaf", "vmaf_neg", "vmaf_v1"}},
        {"v1 alone", {"vmaf_v1"}},
        {"VMAF on the CPU", {"vmaf", "psnr"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) { test::put(options.devices, "vmaf", MetricDevice::cpu); }},
        {"VMAF, PSNR, SSIM and XPSNR", {"vmaf", "psnr", "ssim", "xpsnr"}},
        {"PSNR", {"psnr"}},
        {"XPSNR of every 3rd frame", {"xpsnr"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) { options.n_subsample = 3; }},
        {"XPSNR at 8 bits", {"xpsnr"},
         [](VmafOptions&, VideoInfo& source, VideoInfo& test) { source.pix_fmt = test.pix_fmt = "yuv420p"; }},
        {"the engine's metrics", {"ms_ssim", "cambi", "ciede2000"}},
        {"the engine's metrics, CAMBI on the CPU", {"ms_ssim", "cambi", "ciede2000"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) { test::put(options.devices, "cambi", MetricDevice::cpu); }},
        {"VMAF with its U and V", {"vmaf", "vmaf_yuv_u", "vmaf_yuv_v", "psnr_yuv"}},
        {"HDR VMAF", {"vmaf_hdr"}},
        {"HDR VMAF beside the others", {"vmaf", "vmaf_v1", "vmaf_hdr", "psnr", "cambi", "vmaf_yuv_u", "vmaf_yuv_v"}},
        {"HDR VMAF of SDR", {"vmaf", "vmaf_hdr"},
         [](VmafOptions&, VideoInfo& source, VideoInfo& test) {
             source.color_transfer = test.color_transfer = "bt709";
         }},
        {"an odd size", {"vmaf", "ciede2000", "psnr"},
         [](VmafOptions&, VideoInfo& source, VideoInfo& test) { source.width = test.width = 1919; }},
        {"the 4K model chosen", {"vmaf", "vmaf_neg"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) {
             options.model = options.model_choice = "version=vmaf_4k_v0.6.1";
         }},
        {"5 threads", {"vmaf", "psnr", "vmaf_hdr"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) { options.n_threads = 5; }},
        {"decoded by NVIDIA's decoder", {"vmaf", "psnr", "xpsnr"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) { options.gpu_decode = true; }},
        {"4K, every VMAF model", {"vmaf", "vmaf_v1", "vmaf_hdr", "cambi"},
         [](VmafOptions&, VideoInfo& source, VideoInfo& test) {
             source.width = test.width = 3840;
             source.height = test.height = 2160;
         }},
        {"a 4K reference against 1080p, the bars cut by hand", {"vmaf", "vmaf_v1", "psnr", "cambi"},
         [](VmafOptions& options, VideoInfo& source, VideoInfo&) {
             source.width = 3840;
             source.height = 2160;
             options.crop_mode = CropMode::manual;
             options.manual_source_crop = {276, 280, 0, 0};
             options.manual_test_crop = {138, 140, 0, 0};
         }},
        {"a 1080p test scaled to its 4K reference", {"vmaf", "vmaf_v1", "vmaf_hdr", "xpsnr"},
         [](VmafOptions& options, VideoInfo& source, VideoInfo&) {
             source.width = 3840;
             source.height = 2160;
             options.scale_direction = ScaleDirection::distorted_to_source;
             options.scale_algorithm = "lanczos";
         }},
        {"a range and a lead", {"vmaf", "psnr", "ssim"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) {
             options.set_compared_range({48, 144, RangeUnit::frames});
             options.leads.test = 36;
         }},
        {"VVC's film grain, added and left out", {"vmaf", "psnr"},
         [](VmafOptions& options, VideoInfo& source, VideoInfo& test) {
             options.gpu_decode = options.vvc_on_gpu = true;
             source.codec_name = test.codec_name = "vvc";
             source.film_grain = test.film_grain = film_grain_h274;
             test.with_film_grain = false;
         }},
        {"AV1's film grain, left out and added", {"vmaf", "psnr"},
         [](VmafOptions&, VideoInfo& source, VideoInfo& test) {
             source.codec_name = test.codec_name = "av1";
             source.film_grain = test.film_grain = film_grain_av1;
             source.with_film_grain = false;
         }},
        {"a resolution test", {"vmaf", "psnr", "cambi"},
         [](VmafOptions& options, VideoInfo&, VideoInfo&) { options.resample_test = ResampleTarget{1280, "720p"}; }},
    };
    return all;
}

VideoInfo usual_video(const std::string& case_name, const char* file) {
    VideoInfo info;
    // A folder of its own for each case: the app remembers things about a file for as long as it runs.
    info.path = platform::path_from_text("C:/no/such/" + case_name + "/" + file);
    info.width = 1920;
    info.height = 1080;
    info.pix_fmt = "yuv420p10le";
    info.codec_name = "hevc";
    info.format_name = "matroska,webm";
    info.fps = info.nominal_fps = info.average_fps = 24.0;
    info.duration = frames / 24.0;
    info.nb_frames = frames;
    info.color_transfer = "smpte2084";
    info.color_primaries = "bt2020";
    info.color_space = "bt2020nc";
    info.color_range = "tv";
    return info;
}

VmafOptions usual_options(const Words& metric_keys) {
    VmafOptions options;
    options.gpu_decode = false;
    options.crop_mode = CropMode::none;
    options.set_metric_enabled("vmaf", false);
    for (const std::string& key : metric_keys) {
        options.set_metric_enabled(key, true);
    }
    return options;
}

// A PC with an NVIDIA GPU and 16 threads, on which this program is FFmpeg.
RunEnvironment this_environment() {
    RunEnvironment environment;
    environment.ffmpeg = environment.ffprobe = platform::path_text(platform::executable_path());
    environment.ffmpeg_version = "9.0.2";
    environment.cores = 16;
    environment.decoding.hwaccels = {"cuda"};
    environment.decoding.vendors = {GpuVendor::nvidia};
    return environment;
}

void note_plan(const std::string& name, const VideoInfo& source, const VideoInfo& test, const VmafOptions& options,
               const Words& keys, const MetricBackends& backends, bool share_decode) {
    const std::vector<MetricTask> tasks = plan_tasks({.source = source,
                                                      .test = test,
                                                      .options = options,
                                                      .metric_keys = keys,
                                                      .metric_backends = backends,
                                                      .saved = {},
                                                      .share_decode = share_decode,
                                                      .gpu = plan_gpu_answers(options, keys, backends)});
    note("    " + name + ": " + frozen::plan_text(tasks));
}

void note_result(const ComparisonResult& result) {
    note("    = scored with: " + Json{{"model", result.model},
                                      {"model v1", result.model_v1},
                                      {"model HDR", result.model_hdr},
                                      {"crops", {crop_json(result.source_crop), crop_json(result.distorted_crop)}},
                                      {"frames", result.compared_frame_count},
                                      {"leads", {result.leads.source, result.leads.test}}}
                                     .dump());
    for (const std::string& key : result.metric_results.keys()) {
        // Not made_by and implementation_build, which name this build and this FFmpeg.
        const MetricProvenance& made = result.metric_results.frame(key)->provenance;
        note("    = " + key + ": " + made.implementation + ", " + made.implementation_version + ", " +
             made.compute_backend + ", " + made.implementation_compatibility_id + ", " + Json(made.parameters).dump());
    }
    for (const auto& [key, why] : result.metric_failures) {
        note("    = " + key + " failed: " + why);
    }
}

// `run`, what it asked for, and what `note_end` notes of its end or why it threw.
template <typename Run, typename NoteEnd>
void record(const std::string& name, const Run& run, const NoteEnd& note_end) {
    note(name);
    try {
        const auto result = run();
        note_what_was_asked();
        note_end(result);
    } catch (const std::exception& error) {
        note_what_was_asked();
        note(std::string("    = threw: ") + error.what());
    }
}

void record_comparisons(const RunEnvironment& environment) {
    for (const Case& item : cases()) {
        VmafOptions options = usual_options(item.metrics);
        VideoInfo source = usual_video(item.name, "reference.mkv");
        VideoInfo test = usual_video(item.name, "test.mkv");
        item.differs(options, source, test);
        record(
            item.name,
            [&] {
                const auto sharing = decode_sharing(source, test, options, environment.decoding, std::nullopt);
                note_plan("planned", source, options.resample_test ? source : test, options, item.metrics, {},
                          sharing.cpu_metrics);
                return options.resample_test
                           ? run_resample_test(environment, source, options, nullptr, nullptr, CancelToken())
                           : run_vmaf(environment, source, test, options, nullptr, nullptr, CancelToken());
            },
            note_result);
    }
}

// Every metric at once, VMAF v1 too, whose GPU check the unit tests cannot answer (frozen_answers_test.cpp).
void record_plans() {
    Words keys;
    for (const MetricDefinition& metric : metrics()) {
        keys.emplace_back(metric.key);
    }
    const VideoInfo source = usual_video("plans", "reference.mkv");
    const VideoInfo test = usual_video("plans", "test.mkv");
    VmafOptions options = usual_options({});
    note("Every metric planned");
    note_plan("on the GPU", source, test, options, keys, {}, false);
    note_plan("on the GPU, decoded once", source, test, options, keys, {}, true);
    // Include every selectable metric. GPU-only CVVDP retains its device.
    options.devices.set_all(MetricDevice::cpu);
    note_plan("on the CPU", source, test, options, keys, {{"ssimulacra2", Device::cpu}, {"butteraugli", Device::cpu}},
              false);
}

void record_perceptual(const RunEnvironment& environment) {
    struct Choice {
        std::string name;
        MetricBackends backends;
        std::function<void(DirectMetricRequest&)> differs = [](DirectMetricRequest&) {};
    };
    const std::vector<Choice> choices{
        {"Vship's metrics", {}},
        {"Vship's metrics, SSIMULACRA2 on the CPU", {{"ssimulacra2", Device::cpu}}},
        {"Vship's metrics of a 4K reference against 1080p, cut by hand, of every 2nd frame of a range", {},
         [](DirectMetricRequest& request) {
             request.source.width = 3840;
             request.source.height = 2160;
             request.options.crop_mode = CropMode::manual;
             request.options.manual_source_crop = {276, 280, 0, 0};
             request.options.manual_test_crop = {138, 140, 0, 0};
             request.options.n_subsample = 2;
             request.options.set_compared_range({48, 144, RangeUnit::frames});
         }},
    };
    for (const Choice& choice : choices) {
        for (const bool together : {false, true}) {
            const std::string name = choice.name + (together ? ", in one pass" : "");
            DirectMetricRequest request;
            request.environment = environment;
            request.source = usual_video(name, "reference.mkv");
            request.distorted = usual_video(name, "test.mkv");
            request.options = usual_options({});
            request.backends = choice.backends;
            choice.differs(request);
            record(
                name,
                [&] {
                    return run_direct_metric_task(request, {"ssimulacra2", "butteraugli", "cvvdp"}, together, {},
                                               CancelToken());
                },
                [](const DirectTaskOutput& output) {
                    for (const auto& [key, why] : output.failures) {
                        note("    = " + key + " failed: " + why);
                    }
                });
        }
    }
}

}  // namespace
}  // namespace vml::routes

int main(int argc, char** argv) {
    using namespace vml;
    const std::vector<std::string> words = platform::utf8_arguments(argc, argv);
    if (words.size() == 3 && words[0] == isolated_argument) {
        return routes::stand_in_for_a_task(words[1], platform::path_from_text(words[2]));
    }
    if (!words.empty()) {
        return routes::stand_in_for_ffmpeg(words);
    }
    if (routes::said("ROUTES_NOTES").empty()) {
        platform::write_text(platform::Stream::error, "Run by routes.py.\n");
        return 2;
    }
    set_isolation_program(platform::executable_path());
    const RunEnvironment environment = routes::this_environment();
    routes::record_comparisons(environment);
    if (routes::said("ROUTES_FAIL").empty()) {  // neither depends on it
        routes::record_plans();
        routes::record_perceptual(environment);
    }
    return 0;
}
