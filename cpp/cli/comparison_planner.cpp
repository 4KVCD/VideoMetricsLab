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

#include "align.h"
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
#include "vml/direct_metrics.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/settings.h"
#include "vml/time_format.h"
#include "vml/vship.h"
#include "vml/vship_run.h"

namespace vml::cli {

namespace {

// ------------------------------------------------------------------- colours

// Builds a note for a video without colour tags, explaining that it was assumed to be SDR (via
// colour.h's `video_colour` and `with_shared_matrix`), using its own matrix, the other video's
// matrix, or a resolution-based guess from the reference (`source`).
std::string guessed_colour_note(const VideoInfo& info, const std::string& which, const VideoInfo& source,
                                const VideoInfo& distorted) {
    const bool reference = &info == &source;
    const VideoInfo& other = reference ? distorted : source;
    const std::string guess =
        !is_untagged_tag(info.color_space)   ? "with its color matrix, " + info.color_space
        : !is_untagged_tag(other.color_space) ? "with the other video's color matrix, " + other.color_space
        : source.height > 650 ? std::string(reference ? "BT.709, as it is over 650 lines"
                                                      : "BT.709, as the reference is over 650 lines")
                              : std::string(reference ? "BT.601, as it is 650 lines or fewer"
                                                      : "BT.601, as the reference is 650 lines or fewer");
    return which + " has no color tags, so it was read as SDR (" + guess +
           "): HDR10 without its tags is read as SDR too, which changes CVVDP, SSIMULACRA2 and Butteraugli. If it "
           "is HDR10, give --color pq-bt2020.";
}

// Returns a note when HDR video is scored by CVVDP with an SDR display preset inherited from Settings.
std::optional<std::string> sdr_display_note(const CompareArguments& arguments, const VideoInfo& source,
                                            const TestVideo& video, const std::vector<CvvdpDisplayChoice>& displays) {
    const std::optional<VideoColour> colour = colour_of(source);
    // A comparison list specifies its own displays, so no advisory note is needed.
    if (std::find(video.metrics.begin(), video.metrics.end(), "cvvdp") == video.metrics.end() || arguments.list ||
        !arguments.cvvdp_displays.empty() || displays.empty() || displays.front().second.display.hdr || !colour ||
        !colour->hdr()) {
        return std::nullopt;
    }
    return "the video is HDR, and CVVDP modeled the SDR display chosen as the app's default, " +
           python_string_repr(displays.front().first) + ". --cvvdp-display " +
           python_string_repr(std::string(hdr_cvvdp_preset)) +
           " (or another HDR preset, or Automatic in the app's Settings) models an HDR one.";
}

// Formats the GUI's long CPU perceptual-scoring warning (`MainWindow::confirm_long_cpu_metrics`)
// as a non-blocking CLI note.
std::string long_cpu_run_note(const LongCpuRun& run) {
    std::string metrics;
    for (const std::string& key : run.keys) {
        metrics += (metrics.empty() ? "" : " and ") + std::string(metric_definition(key).label);
    }
    const auto [count, unit] = rough_time(run.scoring_seconds);
    const std::string why =
        run.no_gpu ? std::string(" (no GPU found for ") + (run.keys.size() == 1 ? "it" : "them") + ")" : "";
    return metrics + " on the CPU" + why + " for " +
           format_hms(run.video_seconds) +
           " of video: about " + std::to_string(count) + " " + std::string(unit) + (count == 1 ? "" : "s") +
           " of scoring on a 24-core CPU. Not recommended for over 10 minutes; --range scores a part.";
}

// Queues a scoring job for `video` covering any requested metrics not already cached under `cache_folder`
// (when `use_saved` is true). When `save` is true, updates file-location records for older cache entries.
// If every requested metric is already cached, populates `video.result` directly and queues nothing.
// `setup` comes from `pair_setup` (pair_job.h).
void queue(TestVideo& video, const VideoInfo& source, PairSetup setup, const CvvdpSettings& cvvdp, bool use_saved,
           bool save, const std::filesystem::path& cache_folder,
           StreamReads& stream_reads, std::vector<VmafJob>& jobs) {
    // Build the same request key the GUI uses so CLI and GUI share cached scores.
    const MetricBackends backends = metric_backends_of(video.options.devices);
    const auto on_vship_fast = [&video](const std::string& key) {
        return is_vship_metric(key) && video.options.devices.of(key) == MetricDevice::gpu;
    };
    if (vship_build_bundled(VshipBuild::stock) && std::ranges::any_of(video.metrics, on_vship_fast)) {
        // Wait for the Vship-fast probe started by `start_gpu_checks` before building the request:
        // if only Vship 5.1.2 found a GPU, `vship_build_in_use` switches the request to 5.1.2.
        detect_vship_device(VshipBuild::fast, gpu_probes_token());
    }
    video.request = analysis_request(video.options, video.metrics, backends, cvvdp, source, *video.info);
    auto planes = metric_specs(video.options, companion_planes(video.metrics), cvvdp);
    std::optional<ComparisonResult> saved;
    if (use_saved) {
        // Also load cached Y planes for PSNR YUV and SSIM YUV so U and V can be computed alone (`keep_exact_lumas`).
        std::vector<MetricRequestSpec> lumas;
        std::copy_if(planes.begin(), planes.end(), std::back_inserter(lumas),
                     [](const MetricRequestSpec& spec) { return spec.key == "psnr_yuv_y" || spec.key == "ssim_yuv_y"; });
        if (auto found = load_result(cache_folder, source.path, video.saved_path(), video.request.recipe,
                                     video.request.metrics, video.request.metric_backends, lumas, {},
                                     &stream_reads)) {
            saved = std::move(found->first);
            // Refresh metadata from the current probe (matching the GUI's `on_saved_found`): older
            // cache entries lack lead-in metadata or stored container bitrate instead of stream bitrate.
            // For resolution tests, the test video is the reference itself.
            saved->source_info.take_current_reading(source);
            saved->distorted_info.take_current_reading(*video.info);
            // Backfill file paths for cache entries saved by an older version so they survive file moves (skipped with --no-save).
            if (save) {
                record_saved_files(cache_folder, source.path, video.saved_path(), video.request.recipe, &stream_reads);
            }
        }
    }
    // Filter cached scores using the same rules as the GUI.
    MetricResultSet kept;
    if (saved) {
        // A GPU-configured metric reuses a cached CPU score only if no GPU is available for its Vship build;
        // the probe runs lazily only when a cached score actually requires that check.
        const DeviceChoices& devices = video.options.devices;
        kept = kept_scores(
            *saved, video.request.metrics, video.metrics, backends,
            [&devices](const std::string& key) {
                return detect_vship_device(devices.vship_build(key), gpu_probes_token()).first.has_value();
            },
            colour_tags(source, *video.info));
    }
    if (std::all_of(video.metrics.begin(), video.metrics.end(), [&kept](const std::string& key) { return kept.has(key); })) {
        // All requested metrics are cached: reuse them directly without queuing a job.
        video.result = std::move(saved);
        drop_planes_not_in(video.result->metric_results, video.metrics);  // Drop extra Y planes loaded for keep_exact_lumas.
        video.from_cache = true;
        RunFacts facts;
        facts.settings = VideoSettings{source, *video.info, setup.options, video.metrics, backends, cvvdp};
        for (const std::string& key : video.metrics) {
            facts.metrics.emplace_back(key, MetricOutcome{metric_saved, ""});
        }
        append(facts.metrics, video.not_applicable);
        video.facts = std::move(facts);
        return;
    }
    std::vector<std::string> calculated = video.metrics;
    std::erase_if(calculated, [&kept](const std::string& key) { return kept.has(key); });
    const auto gpu_can_score = [](VshipBuild build) {
        return detect_vship_device(build, gpu_probes_token()).first.has_value();
    };
    if (const std::optional<LongCpuRun> run =
            long_cpu_run(calculated, source, *video.info, setup.options, gpu_can_score)) {
        video.note(codes::long_cpu_run, long_cpu_run_note(*run));
    }
    if (kept.empty()) {
        saved.reset();
    }
    // Save computed planes as well. A fully cached run backfills only the requested scores.
    for (auto& plane : planes) {
        video.request.metrics.push_back(std::move(plane));
    }
    jobs.push_back(pair_job(source, *video.info, std::move(setup), video.metrics, backends, cvvdp, std::move(saved),
                            std::move(kept), video.path));
}

}  // namespace

// Applies --colour overrides (transfer, primaries, and matrix in ffprobe naming) when `info` has no
// colour tags of its own. Preserves an existing colour matrix tag if present.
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

// Returns a note if one video was scaled by only a few lines to match the other (`near_miss_crop`),
// indicating slightly mismatched crops. Returns std::nullopt otherwise.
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

// Returns a note if the test video's crop was shifted by a few lines relative to the reference
// (`compared_picture_shift`), detailing which black-bar lines were kept and which picture lines are missing.
std::optional<std::string> shifted_crop_note(const TestVideo& video) {
    if (!video.result || video.options.resample_test) {
        return std::nullopt;
    }
    const ComparisonResult& result = *video.result;
    const std::optional<PictureShift> shift =
        compared_picture_shift(video.options.crop_mode, result.source_info, result.distorted_info, result.source_crop,
                               result.distorted_crop);
    if (!shift) {
        return std::nullopt;
    }
    const auto sides = [](const BarEdges& edges) {
        std::string text;
        for (const auto& [side, lines] : {std::pair{"top", edges.top}, std::pair{"bottom", edges.bottom},
                                          std::pair{"left", edges.left}, std::pair{"right", edges.right}}) {
            if (lines > 0) {
                text += (text.empty() ? "" : ", ") + std::to_string(lines) + " at the " + side;
            }
        }
        return text;
    };
    const CropBox& compared = *result.source_crop;
    return "the test video was cut a few lines off the reference's picture when it was encoded: it keeps lines of "
           "the reference's black bars (" + sides(shift->kept) + ") and lacks lines of its picture (" +
           sides(shift->lacked) + "). Only the picture both show was compared (" + std::to_string(compared.w) + "x" +
           std::to_string(compared.h) + "); the lines it lacks are not scored.";
}

namespace {

// Builds a note explaining that an untagged video borrowed its colour tags from `lender` (`with_shared_colours`).
std::string taken_colour_note(const VideoInfo& lender, const std::string& which, const std::string& other) {
    return which + " has no color tags, so it was taken to have " + other + "'s (transfer " + lender.color_transfer +
           ", primaries " + lender.color_primaries +
           "). CVVDP, SSIMULACRA2 and Butteraugli depend on them: --color says what they are, if they are not "
           "those.";
}

// Returns true if film-grain detection (`scan_stream_start`) failed on a codec that can carry film grain.
bool film_grain_not_known(const VideoInfo& video) {
    const std::string codec = ascii_lower(video.codec_name);
    return !video.film_grain && (codec == "h264" || codec == "hevc" || codec == "vvc" || codec == "av1");
}

}  // namespace

namespace {

// Suggests CLI flags (--duration, --range, or --frames) to compare up to the shorter video's end
// when reference and test durations differ.
std::string different_durations_hint(const VideoInfo& source, const VideoInfo& test, const ComparedRange& range) {
    if (source.fps <= 0 || source.duration <= 0 || test.duration <= 0) {
        return " Here: --duration SECONDS, --range START-END or --frames FIRST-LAST.";
    }
    const long long shorter_frames = std::min(source.estimated_frame_count(), test.estimated_frame_count());
    if (range.in_frames()) {
        return " Here: --frames " + std::to_string(range.start) + "-" + std::to_string(shorter_frames - 1) +
               " compares to the shorter video's last frame.";
    }
    // Format range start as --range expects: whole seconds or decimal seconds down to milliseconds.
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
    try {  // Reject invalid manual crops before queuing any jobs.
        box_from_edges(source_crop, source_, "the reference");
        box_from_edges(test_crop, *video.info, platform::path_text(path.filename()));
    } catch (const CropEntryError& error) {
        video.error = error.what();
        command_wrong = error.what();
        return std::nullopt;
    }
    // Remove the temporary entry now that probing succeeded; each comparison variant gets its own TestVideo.
    VideoInfo info = *std::move(video.info);
    videos.pop_back();
    return info;
}

void ComparisonPlanner::plan(const std::filesystem::path& path, const std::function<CommandRead()>& read,
                             const std::string& ffmpeg) {
    const std::optional<VideoInfo> info =
        read_test(path, read, arguments_.source_crop.value_or(CropEdges{}), arguments_.test_crop.value_or(CropEdges{}));
    if (!info) {
        list.entries.push_back(entry_for(path));  // Keep in the list so replaying it reports the same refusal.
        return;
    }
    for (ComparisonEntry& entry : entries_of(path, *info)) {
        // Persist the resolved film-grain setting (--film-grain or Settings) in the entry so the list
        // produces identical comparisons on any machine.
        if (!entry.with_film_grain) {
            entry.with_film_grain = info->with_film_grain;
        }
        add_and_plan(entry, &*info, std::nullopt, ffmpeg);
    }
}

void ComparisonPlanner::add_and_plan(const ComparisonEntry& entry, const VideoInfo* info,
                                     const std::optional<std::string>& width_note, const std::string& ffmpeg) {
    list.entries.push_back(entry);
    plan_listed(entry, info, width_note, ffmpeg);
    if (std::ranges::find(entry.metrics, "cvvdp") == entry.metrics.end()) {
        return;
    }
    for (std::size_t display = 1; display < displays_.size(); ++display) {
        if (std::optional<ComparisonEntry> other =
                cvvdp_display_entry(entry, displays_[display].first, displays_[display].second.display)) {
            list.entries.push_back(*other);
            plan_other_display(*other, ffmpeg);
        }
    }
}

void ComparisonPlanner::plan_listed(const ComparisonEntry& entry, const VideoInfo* info,
                                    const std::optional<std::string>& width_note, const std::string& ffmpeg) {
    // A CVVDP display variant of a resolution test is still handled as a display entry paired with its parent test.
    if (entry.cvvdp_display_of) {
        plan_other_display(entry, ffmpeg);
    } else if (entry.options.resample_test) {
        plan_resolution_test(entry, width_note, ffmpeg);
    } else {
        plan_entry(entry, *info, ffmpeg);
    }
}

void ComparisonPlanner::plan_list(const ComparisonList& given, const std::function<CommandRead(std::size_t)>& read,
                                  const std::vector<std::filesystem::path>& tests, const std::string& ffmpeg) {
    list = given;
    std::map<std::filesystem::path, std::optional<VideoInfo>> infos;  // Cached probe results per unique video path.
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
                    return;
                }
            }
            if (!found->second) {
                continue;  // Probe already failed and recorded an error for this video.
            }
            info = &*found->second;
        }
        plan_listed(entry, info, std::nullopt, ffmpeg);
    }
}

ComparisonEntry ComparisonPlanner::entry_for(const std::filesystem::path& path) const {
    ComparisonEntry entry;
    entry.path = path;
    entry.options = row_options(arguments_, settings_, asked_);
    entry.metrics = asked_;
    if (displays_.empty()) {
        // Automatic display selection defers until the reference has any borrowed colour tags applied.
        entry.cvvdp_automatic = true;
        entry.cvvdp.resize_to_display = arguments_.cvvdp_fill;
    } else {
        entry.cvvdp_preset = displays_.front().first;
        entry.cvvdp = displays_.front().second;
    }
    return entry;
}

// Expands a test video into all requested comparison entries: the base entry, plus opposite scale
// direction (--scale-to both) and/or opposite film-grain mode (--film-grain both), matching the GUI's
// "Test both directions" and film-grain twin rows in order: base, base twin, opposite, opposite twin.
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

// Builds the report suffix identifying a variant entry (scale direction, then film-grain twin).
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

// Records `video` as refused with reason `why`, appending a duration-mismatch hint when applicable.
void refuse(TestVideo& video, const ComparisonEntry& entry, const std::string& why) {
    video.error = why;
    video.error_code = codes::not_comparable;
    const ComparedRange range = entry.options.compared_range();
    if (const std::optional<PairProblem> problem =
            pair_problem(video.source, *video.info, range, entry.options.pair_leads());
        problem && problem->lengths_alone && problem->text == why) {
        video.error += different_durations_hint(video.source, *video.info, range);
    }
}

}  // namespace

VmafOptions with_queued_part(VmafOptions options, const VmafOptions& asked, const VmafOptions& queued) {
    const auto part = [](const VmafOptions& of) {
        return std::tuple(of.range_start, of.range_end, of.range_unit, of.leads, of.source_lead_near,
                          of.test_lead_near);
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
    options.leads = queued.leads;
    return options;
}

// Plans `entry` using its already-probed metadata `info`.
void ComparisonPlanner::plan_entry(const ComparisonEntry& entry, const VideoInfo& info, const std::string& ffmpeg) {
    TestVideo& video = videos.emplace_back();
    video.path = entry.identity_path();
    video.info = info;
    if (entry.with_film_grain) {
        video.info->with_film_grain = entry.with_film_grain;
    }
    video.variant = variant_suffix(entry);
    video.source = source_;
    // Keep each video's original tags so scores are cached under them; the engine borrows tags from
    // the other video at scoring time (`with_shared_colours`).
    if (!arguments_.colour) {
        if (!has_colour_tags(*video.info) && has_colour_tags(source_)) {
            video.colours_taken = "the test video";
        } else if (!has_colour_tags(source_) && has_colour_tags(*video.info)) {
            video.colours_taken = "the reference";
        }
    }
    // Raw test streams cache under their assumed rate (`ComparisonRecipe::test_rate`), but raw
    // references, raw YUV files (size/pix_fmt not in the cache key), and --colour overrides are not cached.
    video.save_scores = !arguments_.colour && !source_.timed_raw && video.info->format_name != "rawvideo";
    note_argument_use(*video.info);
    test_video_read_ = true;
    if (!choose_metrics(video, entry)) {
        return;
    }
    std::optional<ComparisonEntry> aligned;
    const bool aligning = arguments_.align.value_or(settings_.align_by_content);
    // Exact frame leads (--source-lead/--test-lead) skip alignment checks; time-based leads trigger
    // a search centered around the given time regardless of duration match or --align.
    const bool near = entry.options.lead_center(source_.fps).has_value();
    if (progress_ != nullptr && !entry.options.resample_test &&
        (near ? entry.options.compared_range().whole()
              : aligning && !arguments_.source_lead && !arguments_.test_lead && !entry.options.leads.any() &&
                    needs_alignment_check(source_, *video.info,
                                          arguments_.align.value_or(false) ? ComparedRange{} : entry.options.compared_range(),
                                          entry.options.resample_test.has_value()))) {
        aligned = aligned_entry(video, entry, ffmpeg);
        if (!aligned) {
            return;
        }
    }
    try {
        queue_jobs(video, entry, aligned ? *aligned : entry, ffmpeg);
    } catch (const std::exception& error) {
        refuse(video, entry, error.what());
    }
}

std::optional<ComparisonEntry> ComparisonPlanner::aligned_entry(TestVideo& video, const ComparisonEntry& entry,
                                                                const std::string& ffmpeg) {
    // Emit progress before starting because alignment may read whole videos if seeks cannot prove frame numbers.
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
    request.whole_reads = arguments_.align_whole_video.value_or(settings_.align_whole_video);
    request.center = entry.options.lead_center(source_.fps);
    request.gpu_decode = entry.options.gpu_decode;
    request.gpu_vendor = entry.options.gpu_vendor;
    // RAII guard marking the run stage as active while alignment runs.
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
            throw Cancelled();  // Cancelled during an earlier video's alignment check; stop immediately.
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
        // Record the alignment outcome as a video note or error for later reporting.
        if (found.common) {
            ComparisonEntry common = entry;
            ComparedRange selected = *found.common;
            if (!entry.options.compared_range().whole()) {
                const auto [first, end] = compared_frames(entry.options.compared_range(), source_.fps);
                if (first < selected.start || first >= selected.end || (end && *end > selected.end)) {
                    video.error = "The requested range lies outside the aligned reference frames " +
                                  std::to_string(selected.start) + "-" + std::to_string(selected.end - 1) + ".";
                    video.error_code = codes::not_comparable;
                    return std::nullopt;
                }
                selected = ComparedRange{first, end.value_or(selected.end), RangeUnit::frames};
            }
            common.options.set_compared_range(selected);
            common.options.leads = found.leads;
            const std::string note = entry.options.compared_range().whole()
                                         ? found.message
                                         : "Aligned by content. Scoring reference frames " +
                                               std::to_string(selected.start) + "-" + std::to_string(selected.end - 1) +
                                               " with test frames " + std::to_string(selected.start + found.leads.shift()) +
                                               "-" + std::to_string(selected.end - 1 + found.leads.shift()) + ".";
            video.note(codes::aligned_by_content, note);
            return common;
        }
        video.error = found.message + lead_hint(found.alignment);
        // Alignment was inconclusive, but matched frames started at frame 0; suggest scoring the common prefix.
        if (const std::optional<ComparedRange> anyway =
                common_length_range(found.alignment, source_, *video.info)) {
            video.error += " On the command line: --frames 0-" + std::to_string(anyway->end - 1) + ".";
        }
    } catch (const Cancelled&) {
        // Cancelled via Ctrl+C or --timeout; skip this video and let the run exit.
        video.error = "Its length differs from the reference's, and lining them up was canceled.";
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

void ComparisonPlanner::plan_resolution_tests(const std::string& ffmpeg) {
    const Size reference(source_.width, source_.height);
    const ComparisonEntry base = entry_for(source_.path);
    for (const auto& [width, scaler] : arguments_.resolution_tests) {
        // Clamp requested width to an even value within the reference's valid range, matching the GUI dialog.
        const ResolutionTest test = resolution_test_entry(base, source_, width, scaler);
        const ComparisonEntry& entry = test.entry;
        if (std::ranges::any_of(list.entries,
                                [&entry](const ComparisonEntry& other) { return other.path == entry.path; })) {
            continue;  // Another requested width clamped to the same tested width.
        }
        std::optional<std::string> width_note;
        if (test.tested != width) {
            width_note = "--resolution-test " + std::to_string(width) + ": tested at " + std::to_string(test.tested) +
                         " pixels wide, as a resolution test of this reference is even and from " +
                         std::to_string(resample_smallest_width(reference)) + " to " +
                         std::to_string(resample_largest_width(reference)) + " wide";
        }
        add_and_plan(entry, nullptr, width_note, ffmpeg);
    }
}

void ComparisonPlanner::plan_resolution_test(const ComparisonEntry& entry, const std::optional<std::string>& width_note,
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
        return;
    }
    if (width_note) {
        video.note(codes::resolution_test_width, *width_note);
    }
    // Match reference caching rules: skip saving for --colour overrides, raw streams, and raw YUV files.
    video.save_scores = !arguments_.colour && !source_.timed_raw && source_.format_name != "rawvideo";
    if (!choose_metrics(video, entry)) {
        return;
    }
    try {
        queue_jobs(video, entry, entry, ffmpeg);
    } catch (const std::exception& error) {
        video.error = error.what();
        video.error_code = codes::not_comparable;
    }
}

std::vector<TestVideo*> ComparisonPlanner::job_targets() {
    std::vector<TestVideo*> targets;
    for (const auto& [index, display] : job_videos_) {
        TestVideo& video = videos[index];
        targets.push_back(display ? &video.other_displays[*display] : &video);
    }
    return targets;
}

bool ComparisonPlanner::choose_metrics(TestVideo& video, const ComparisonEntry& entry) const {
    add_film_grain_notes(video);
    video.metrics = with_metric_inputs(entry.metrics);  // Include VMAF when VMAF YUV needs its luma score.
    leave_out_unavailable(video, entry.options);
    if (video.metrics.empty()) {
        video.error = "none of the requested metrics can be calculated for this video";
        video.error_code = codes::no_metric;
        return false;
    }
    add_colour_notes(video);
    if (const std::optional<std::string> note = sdr_display_note(arguments_, video.source, video, displays_)) {
        video.note(codes::sdr_display, *note);
    }
    return true;
}

// Removes metrics that cannot run with `options` (`metric_unavailable`). CVVDP unavailability
// (subsampling or no GPU) is a failure when requested explicitly, or a note when inherited from Settings.
// HDR VMAF on non-PQ content or resolution tests is always marked not applicable without failing the video.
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
            why = std::string(metric_definition(key).label) + " is calculated on the GPU only, and no GPU that " +
                  std::string(vship_build_label(options.devices.vship_build(key))) + " can use was found";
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

// Adds notes explaining borrowed or guessed colour tags when any perceptual metric is enabled.
void ComparisonPlanner::add_colour_notes(TestVideo& video) const {
    if (arguments_.colour ||
        std::none_of(video.metrics.begin(), video.metrics.end(), [](const std::string& key) {
            return is_direct_metric(key);
        })) {
        return;
    }
    const struct {
        const VideoInfo* info;
        const VideoInfo* lender;  // The other video in the pair.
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

// Adds notes when film-grain detection failed or requested film grain was omitted (`FilmGrainScoring::why_without`).
void ComparisonPlanner::add_film_grain_notes(TestVideo& video) const {
    const std::pair<const VideoInfo*, const char*> sides[] = {{&video.source, "the reference"},
                                                              {&*video.info, "the test video"}};
    // Resolution tests compare the reference against itself, so only inspect the reference once.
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
    if (arguments_.vvc_decoder == Device::gpu && vvc_used_ && !decoder_available(vvdec_decoder)) {
        notes.emplace_back("--vvc-decoder gpu is not used: this package has no vvdec-vulkan, so VVC is decoded on the "
                           "CPU.");
    }
    return notes;
}

// Validates `video` against its reference and queues a scoring job unless all metrics are cached.
// `ffmpeg` is used to probe available GPU decoders when needed. Throws if the pair cannot be compared.
void ComparisonPlanner::queue_jobs(TestVideo& video, const ComparisonEntry& asked, const ComparisonEntry& entry,
                                   const std::string& ffmpeg) {
    video.options = options_for_metrics(entry.options, video.metrics);
    // Pass options with resolved models to the job; keep `video.options` unresolved for cache lookup.
    PairSetup setup = pair_setup(video.source, *video.info, video.options, video.metrics, ffmpeg);
    const bool cvvdp = std::find(video.metrics.begin(), video.metrics.end(), "cvvdp") != video.metrics.end();
    // Pick the automatic CVVDP display from the reference as read (including any borrowed or --colour tags).
    const CvvdpDisplayChoice display = entry.cvvdp_automatic
                                           ? display_for({}, video.source, entry.cvvdp.resize_to_display)
                                           : CvvdpDisplayChoice(entry.cvvdp_preset, entry.cvvdp);
    if (cvvdp) {
        video.display = display.first;
    }
    const std::size_t queued = jobs.size();
    queue(video, video.source, std::move(setup), display.second, reads_saved(video), save_,
          cache_folder_, stream_reads_, jobs);
    if (jobs.size() > queued) {
        job_videos_.emplace_back(videos.size() - 1, std::nullopt);
    }
    if (cvvdp) {
        cvvdp_queued_[entry.path] = {videos.size() - 1, asked.options, entry.options};
    }
}

// Plans an additional CVVDP-only display comparison (`cvvdp_display_entry`) linked to its parent entry
// (skipped if the parent failed or omitted CVVDP), reusing the parent's aligned range/leads.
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
        PairSetup setup = pair_setup(other.source, *other.info, other.options, other.metrics, ffmpeg);
        setup.share_decode = false;  // CVVDP runs alone here, so there is no other metric to share decode with.
        queue(other, other.source, std::move(setup), entry.cvvdp, reads_saved(other), save_,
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
