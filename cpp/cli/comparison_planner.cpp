#include "compare_parts.h"

#include <algorithm>
#include <atomic>
#include <ctime>
#include <cstdio>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

#include "codes.h"
#include "common.h"
#include "report.h"
#include "watch.h"
#include "vml/cancel.h"
#include "vml/analysis_request.h"
#include "vml/append.h"
#include "vml/comparison_list.h"
#include "vml/metric_availability.h"
#include "vml/metric_cache.h"
#include "vml/colour.h"
#include "vml/crop_detect.h"
#include "vml/cvvdp.h"
#include "vml/ffprobe.h"
#include "vml/pair_alignment.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_range.h"
#include "vml/geometry.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/isolated.h"
#include "vml/pair_job.h"
#include "vml/perceptual.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/settings.h"
#include "vml/time_format.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml::cli {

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
// recorded there when `save`), looked for with `stream_reads`; with everything saved, takes the
// saved result and adds none (the Python app's cli._queue). `setup` is
// pair_setup's (pair_job.h). Returns what this version cannot do yet of the
// job's VMAF on the GPU (gpu_not_yet), or nothing.
std::optional<std::string> queue(TestVideo& video, const VideoInfo& source, PairSetup setup,
                                 const PerceptualBackends& backends, const CvvdpSettings& cvvdp, bool use_saved,
                                 bool save, const std::filesystem::path& cache_folder, StreamReads& stream_reads,
                                 std::vector<VmafJob>& jobs) {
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
                                     video.request.metrics, video.request.perceptual_backends, lumas, {},
                                     &stream_reads)) {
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
                record_saved_files(cache_folder, source.path, video.saved_path(), video.request.recipe, &stream_reads);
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

}  // namespace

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

namespace {

// The note for a video read with the other's colour tags, `lender`'s
// (with_shared_colours).
std::string taken_colour_note(const VideoInfo& lender, const std::string& which, const std::string& other) {
    return which + " has no colour tags, so it was taken to have " + other + "'s (transfer " + lender.color_transfer +
           ", primaries " + lender.color_primaries +
           "). CVVDP, SSIMULACRA2 and Butteraugli depend on them: --colour says what they are, if they are not "
           "those.";
}

// Whether looking for `video`'s film grain failed (scan_stream_start).
bool film_grain_not_known(const VideoInfo& video) {
    const std::string codec = ascii_lower(video.codec_name);
    return !video.film_grain && (codec == "h264" || codec == "hevc" || codec == "vvc" || codec == "av1");
}

}  // namespace

namespace {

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
    if (range.in_frames()) {
        return " Here: --frames " + std::to_string(range.start) + "-" + std::to_string(shorter_frames - 1) +
               " compares to the shorter video's last frame.";
    }
    // The range's start as --range reads it: whole seconds, or seconds to the millisecond (11.5).
    std::string start = std::to_string(range.start);
    if (range.in_milliseconds()) {
        std::string decimals = std::to_string(1000 + range.start % 1000).substr(1);
        decimals.erase(decimals.find_last_not_of('0') + 1);
        start = std::to_string(range.start / 1000) + (decimals.empty() ? "" : "." + decimals);
    }
    const long long end = end_second_of(shorter_frames, source.fps);
    const std::string to_the_end = range.start > 0 ? "--range " + start + "-" + std::to_string(end)
                                                   : "--duration " + std::to_string(end);
    return " Here: " + to_the_end + " compares to the shorter video's end; --range START-END compares a part of both.";
}

}  // namespace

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
            plan_other_display(*other, ffmpeg);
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
        plan_other_display(entry, ffmpeg);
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

namespace {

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

// `video` is not compared, `entry`'s comparison being refused with `why`.
void refuse(TestVideo& video, const ComparisonEntry& entry, const std::string& why) {
    video.error = why;
    video.error_code = codes::not_comparable;
    if (video.error.starts_with("Durations do not match")) {
        video.error += different_durations_hint(video.source, *video.info, entry.options.compared_range());
    }
}

}  // namespace

VmafOptions with_queued_part(VmafOptions options, const VmafOptions& asked, const VmafOptions& queued) {
    const auto part = [](const VmafOptions& of) {
        return std::tuple(of.range_start, of.range_end, of.range_unit, of.source_lead_frames, of.test_lead_frames,
                          of.source_lead_near, of.test_lead_near);
    };
    if (part(options) != part(asked) || !(options.crop_choice() == asked.crop_choice())) {
        if (options.source_lead_near > 0 || options.test_lead_near > 0) {
            throw std::runtime_error(
                "a lead given as a time is looked for with its video, which is compared otherwise: give both the same "
                "lead, range and black bars, or this display its lead in frames");
        }
        return options;
    }
    options.set_compared_range(queued.compared_range());
    options.source_lead_frames = queued.source_lead_frames;
    options.test_lead_frames = queued.test_lead_frames;
    return options;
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
    video.metrics = with_metric_inputs(entry.metrics);  // VMAF with VMAF YUV, which is made from its score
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
        return queue_jobs(video, entry, aligned ? *aligned : entry, ffmpeg);
    } catch (const std::exception& error) {
        refuse(video, entry, error.what());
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
    video.metrics = with_metric_inputs(entry.metrics);  // VMAF with VMAF YUV, which is made from its score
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
        return queue_jobs(video, entry, entry, ffmpeg);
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

// Queues the job that compares `video`, checked against the reference first,
// unless everything is saved. `ffmpeg` is asked which decoders this PC has,
// where a video may be decoded on the GPU. Returns what the command line
// cannot do yet of its job, or nothing; throws when the two videos cannot be
// compared as asked.
std::optional<std::string> ComparisonPlanner::queue_jobs(TestVideo& video, const ComparisonEntry& asked,
                                                         const ComparisonEntry& entry, const std::string& ffmpeg) {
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
                                                   display.second, reads_saved(video), save_, cache_folder_,
                                                   stream_reads_, jobs)) {
        return missing;
    }
    if (jobs.size() > queued) {
        job_videos_.emplace_back(videos.size() - 1, std::nullopt);
    }
    if (cvvdp) {
        cvvdp_queued_[entry.path] = {videos.size() - 1, asked.options, entry.options};
    }
    return std::nullopt;
}

// CVVDP on a further display (cvvdp_display_entry): a comparison of its own,
// of CVVDP alone, named and saved as the video of the entry it is for, where
// that one's CVVDP is queued (not where it failed or left CVVDP out), and over
// the same part of it. One that cannot be compared as asked says so, and fails
// alone.
void ComparisonPlanner::plan_other_display(const ComparisonEntry& entry, const std::string& ffmpeg) {
    const auto parent = cvvdp_queued_.find(*entry.cvvdp_display_of);
    if (parent == cvvdp_queued_.end()) {
        return;
    }
    TestVideo& video = videos[parent->second.video];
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
    const std::size_t before = jobs.size();
    try {
        other.options = options_for_metrics(
            with_queued_part(entry.options, parent->second.asked, parent->second.queued), other.metrics);
        PairSetup setup = pair_setup(other.source, *other.info, other.options, ffmpeg);
        setup.share_decode = false;  // CVVDP alone: nothing decoded for another metric to share
        queue(other, other.source, std::move(setup), entry.backends, entry.cvvdp, reads_saved(other), save_,
              cache_folder_, stream_reads_, jobs);
    } catch (const std::exception& error) {
        refuse(other, entry, error.what());
        return;
    }
    if (jobs.size() > before) {
        job_videos_.emplace_back(parent->second.video, video.other_displays.size() - 1);
    }
}

}  // namespace vml::cli
