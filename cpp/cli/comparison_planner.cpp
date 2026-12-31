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
#include "vml/metrics.h"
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

bool vship_usable(VshipBuild build) {
    return detect_vship_device(build, gpu_probes_token()).first.has_value();
}

}  // namespace

bool ComparisonPlanner::queue(TestVideo& video, PairSetup setup, const CvvdpSettings& cvvdp) {
    const VideoInfo& source = video.source;
    const DeviceChoices& devices = video.options.devices;
    const auto on_vship_fast = [&devices](const std::string& key) {
        return is_vship_metric(key) && devices.of(key) == MetricDevice::gpu;
    };
    if (std::ranges::any_of(video.metrics, on_vship_fast) && vship_build_bundled(VshipBuild::stock)) {
        // Wait for the Vship-fast probe started by `start_gpu_checks` before building the request:
        // if only Vship 5.1.2 found a GPU, `vship_build_in_use` switches the request to 5.1.2.
        detect_vship_device(VshipBuild::fast, gpu_probes_token());
    }
    video.request = analysis_request(video.options, video.metrics, metric_backends_of(devices), cvvdp, source, *video.info);
    const auto& backends = video.request.metric_backends;
    auto planes = metric_specs(video.options, companion_planes(video.metrics), cvvdp);
    std::optional<ComparisonResult> saved;
    if (use_saved_ && video.save_scores) {
        // Also load cached Y planes for PSNR YUV and SSIM YUV so U and V can be computed alone (`keep_exact_lumas`).
        const std::vector<MetricRequestSpec> lumas = reusable_luma_specs(planes);
        if (auto found = load_result(cache_folder_, source.path, video.saved_path(), video.request.recipe,
                                     video.request.metrics, backends, lumas, {}, &stream_reads_, save_)) {
            saved = std::move(found->first);
            // Refresh metadata from the current probe (matching the GUI's `on_saved_found`): older
            // cache entries lack lead-in metadata or stored container bitrate instead of stream bitrate.
            // For resolution tests, the test video is the reference itself.
            saved->source_info.take_current_reading(source);
            saved->distorted_info.take_current_reading(*video.info);
        }
    }
    // Filter cached scores using the same rules as the GUI.
    MetricResultSet kept;
    if (saved) {
        // A GPU-configured metric reuses a cached CPU score only if no GPU is available for its Vship build;
        // the probe runs lazily only when a cached score actually requires that check.
        kept = kept_scores(
            *saved, video.request.metrics, video.metrics, backends,
            [&devices](const std::string& key) { return vship_usable(devices.vship_build(key)); },
            colour_tags(source, *video.info));
    }
    if (std::all_of(video.metrics.begin(), video.metrics.end(), [&kept](const std::string& key) { return kept.has(key); })) {
        // All requested metrics are cached: reuse them directly without queuing a job.
        video.result = std::move(saved);
        drop_planes_not_in(video.result->metric_results, video.metrics);  // Drop extra Y planes loaded for keep_exact_lumas.
        video.from_cache = true;
        video.facts = saved_run_facts(source, *video.info, setup.options, video.metrics, backends, cvvdp, *video.result,
                                      video.not_applicable);
        return false;
    }
    const std::vector<std::string> calculated = metrics_to_calculate(video.metrics, kept);
    if (const std::optional<LongCpuRun> run =
            long_cpu_run(calculated, source, *video.info, setup.options, vship_usable)) {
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
    return true;
}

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
    const auto failed = [&](std::string message, std::string code = {}) -> TestVideo& {
        auto& video = videos.emplace_back();
        video.path = path;
        video.error = std::move(message);
        video.error_code = std::move(code);
        return video;
    };
    if (auto nothing = found_nothing(path)) {
        failed(std::move(*nothing), codes::no_match);
        return std::nullopt;
    }
    std::optional<VideoInfo> info;
    try {
        CommandRead found = read();
        if (!found.info) {
            failed("the command does not say how to read it");
            command_wrong = std::move(found.wrong);
            return std::nullopt;
        }
        info = with_assumed_colour(std::move(*found.info), arguments_.colour);
        if (!source_crop.none()) box_from_edges(source_crop, source_, "the reference");
        if (!test_crop.none()) box_from_edges(test_crop, *info, platform::path_text(path.filename()));
        return info;
    } catch (const ProbeError& error) {
        failed(std::string("it could not be read: ") + error.what(), codes::unreadable);
    } catch (const CropEntryError& error) {
        command_wrong = error.what();
        failed(*command_wrong).info = std::move(info);
    }
    return std::nullopt;
}

void ComparisonPlanner::plan(const std::filesystem::path& path, const std::function<CommandRead()>& read,
                             const std::string& ffmpeg) {
    const std::optional<VideoInfo> info =
        read_test(path, read, arguments_.source_crop.value_or(CropEdges{}), arguments_.test_crop.value_or(CropEdges{}));
    if (!info) {
        list.entries.push_back(entry_for(path));  // Keep in the list so replaying it reports the same refusal.
        return;
    }
    // Generate variants in list order. Creating a grain twin pins its parent's
    // effective choice, so both entries are ready before planning either.
    auto entry = entry_for(path);
    entry.with_film_grain = info->with_film_grain;
    auto opposite = arguments_.scale_to == "both" ? opposite_direction_entry(entry, *info, source_) : std::nullopt;
    const auto add_direction = [&](ComparisonEntry& row) {
        auto twin = arguments_.film_grain == "both" ? film_grain_twin_entry(row, *info) : std::nullopt;
        add_and_plan(std::move(row), &*info, std::nullopt, ffmpeg);
        if (twin) {
            film_grain_paired_ = true;
            add_and_plan(std::move(*twin), &*info, std::nullopt, ffmpeg);
        }
    };
    add_direction(entry);
    if (opposite) {
        scale_paired_ = true;
        add_direction(*opposite);
    }
}

void ComparisonPlanner::add_and_plan(ComparisonEntry&& entry, const VideoInfo* info,
                                     const std::optional<std::string>& width_note, const std::string& ffmpeg) {
    const auto parent = list.entries.size();
    list.entries.push_back(std::move(entry));
    plan_listed(list.entries.back(), info, width_note, ffmpeg);
    const auto& metrics = list.entries.back().metrics;
    if (std::ranges::find(metrics, "cvvdp") == metrics.end()) return;
    for (std::size_t display = 1; display < displays_.size(); ++display) {
        const auto& [preset, settings] = displays_[display];
        if (auto other = cvvdp_display_entry(list.entries[parent], preset, settings.display)) {
            list.entries.push_back(std::move(*other));
            plan_other_display(list.entries.back(), ffmpeg);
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

void ComparisonPlanner::plan_list(ComparisonList given, const std::function<CommandRead(std::size_t)>& read,
                                  const std::string& ffmpeg) {
    list = std::move(given);
    std::map<std::filesystem::path, std::optional<VideoInfo>> infos;  // Cached probe results per unique video path.
    for (const ComparisonEntry& entry : list.entries) {
        const VideoInfo* info = nullptr;
        if (needs_test_probe(entry)) {
            const std::filesystem::path& file = entry.identity_path();
            auto [found, first] = infos.try_emplace(file);
            if (first) {
                const std::size_t test = infos.size() - 1;  // Failed probes also own an input slot.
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
    ComparisonEntry entry = defaults_;
    entry.path = path;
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
    if (arguments_.resolution_tests.empty()) return;
    const Size reference(source_.width, source_.height);
    const ComparisonEntry base = entry_for(source_.path);
    for (const auto& [width, scaler] : arguments_.resolution_tests) {
        // Clamp requested width to an even value within the reference's valid range, matching the GUI dialog.
        ResolutionTest test = resolution_test_entry(base, source_, width, scaler);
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
        add_and_plan(std::move(test.entry), nullptr, width_note, ffmpeg);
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

std::vector<PassPlacement> ComparisonPlanner::passes(const VmafJob& job) const {
    const bool more = arguments_.more_gpu_at_once.value_or(settings_.more_gpu_metrics_at_once);
    return preview_passes(job, arguments_.vship_one_pass, gpu_run_capacity(more, known_small_integrated_gpu()));
}

TestVideo& ComparisonPlanner::job_target(std::size_t job) {
    const auto& [index, display] = job_videos_.at(job);
    TestVideo& video = videos[index];
    return display ? video.other_displays[*display] : video;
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
    std::erase_if(video.metrics, [&](const std::string& key) {
        const std::optional<MetricUnavailable> unavailable =
            metric_unavailable(key, options, &video.source, &*video.info, vship_usable);
        if (!unavailable) {
            return false;
        }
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
            return true;
        case MetricUnavailable::Why::resolution_test:
            video.not_applicable.emplace_back(
                key, MetricOutcome{metric_not_applicable, why, codes::hdr_vmaf_resolution_test});
            video.note(codes::not_applicable, why);
            return true;
        }
        if (metrics_named_) {
            video.failures.emplace_back(key, why);
            video.failure_codes[key] = code;
        } else {
            video.note(codes::metric_left_out, why);
        }
        return true;
    });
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
    if (queue(video, std::move(setup), display.second)) {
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
    try {
        other.options = options_for_metrics(
            with_queued_part(entry.options, parent->second.asked, parent->second.queued), other.metrics);
        PairSetup setup = pair_setup(other.source, *other.info, other.options, other.metrics, ffmpeg);
        setup.allow_shared_decode = false;  // CVVDP runs alone here, so there is no other metric to share decode with.
        if (!queue(other, std::move(setup), entry.cvvdp)) {
            return;
        }
    } catch (const std::exception& error) {
        refuse(other, entry, error.what());
        return;
    }
    job_videos_.emplace_back(parent->second.video, video.other_displays.size() - 1);
}

}  // namespace vml::cli
