#include "vml/stills.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <utility>

#include "vml/cancel.h"
#include "vml/crop_detect.h"
#include "vml/ffprobe.h"
#include "vml/ffmpeg_run.h"
#include "vml/geometry.h"
#include "vml/pair_alignment.h"
#include "vml/still_pairs.h"
#include "vml/export_csv.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_extract.h"
#include "vml/metrics.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"
#include "vml/temp_files.h"

namespace vml {

namespace {

using Json = nlohmann::ordered_json;

// `frame` as the files' names have it: six digits, as Video Compare's.
std::string frame_digits(int frame) {
    char text[16];
    std::snprintf(text, sizeof(text), "%06d", frame);
    return text;
}

// The two pictures side by side, the reference on the left, made by FFmpeg
// from the two files (the same size: both are as the metrics compared them).
void write_side_by_side(const std::string& ffmpeg, const std::filesystem::path& reference,
                        const std::filesystem::path& test, const std::filesystem::path& out) {
    std::vector<std::string> command = ffmpeg_command_start(ffmpeg, {"-loglevel", "error", "-y"});
    command.insert(command.end(), {"-i", platform::path_text(reference), "-i", platform::path_text(test),
                                   "-filter_complex", "hstack=inputs=2", "-frames:v", "1", "-compression_level", "2",
                                   "-pred", "paeth", platform::path_text(out)});
    platform::ChildProcess process = platform::ChildProcess::start(command);
    platform::read_to_end(process);
    if (process.wait() != 0) {
        const std::string error(python_strip(replace_invalid_utf8(process.standard_error())));
        throw std::runtime_error("FFmpeg could not put them side by side: " + error);
    }
}

}  // namespace

std::vector<StillFrame> still_frames(const ComparisonResult& result, const std::string& from, std::size_t count,
                                     const SegmentRules& rules) {
    std::map<int, StillFrame> frames;
    if (from == "segments") {
        const SegmentRules used = scored_rules(result.metric_results, rules);
        const std::vector<WeakSegment> segments = weak_segments(result, used);
        // Each condition's samples, taken once
        std::vector<std::optional<ScoreSamples>> samples_of;
        for (const WeakCondition& condition : used.conditions) {
            samples_of.push_back(score_samples(result.metric_results, condition.key));
        }
        // Each segment's worst frame, by the first condition with scores
        std::vector<StillFrame> found;
        for (std::size_t index = 0; index < segments.size(); ++index) {
            for (std::size_t c = 0; c < used.conditions.size(); ++c) {
                const WeakCondition& condition = used.conditions[c];
                const std::optional<WorstFrame> worst =
                    samples_of[c] ? segment_worst(*samples_of[c], condition.comparison == '>', segments[index])
                                  : std::nullopt;
                if (!worst) {
                    continue;
                }
                found.push_back(StillFrame{
                    worst->frame, worst->time, "segment", {condition.key}, worst->score, static_cast<int>(index)});
                break;
            }
        }
        // The weakest: by how far past its condition's threshold
        const auto margin = [&used](const StillFrame& still) {
            const auto condition = std::find_if(used.conditions.begin(), used.conditions.end(),
                                                [&still](const WeakCondition& c) { return c.key == still.metrics[0]; });
            const double past = *still.score - condition->threshold;
            return condition->comparison == '>' ? -past : past;
        };
        std::stable_sort(found.begin(), found.end(),
                         [&margin](const StillFrame& a, const StillFrame& b) { return margin(a) < margin(b); });
        found.resize(std::min(found.size(), count));
        for (StillFrame& still : found) {
            frames.emplace(still.frame, std::move(still));
        }
    } else {
        for (const MetricDefinition& metric : metrics()) {
            const std::string key(metric.key);
            const std::optional<ScoreSamples> samples = score_samples(result.metric_results, key);
            if (!samples || samples->frame.empty()) {
                continue;
            }
            for (const WorstFrame& worst : worst_frames(*samples, metric.direction, count)) {
                auto [at, added] = frames.try_emplace(worst.frame);
                if (added) {
                    at->second = StillFrame{worst.frame, worst.time, "worst", {key}, worst.score, std::nullopt};
                } else {
                    at->second.metrics.push_back(key);
                }
            }
        }
    }
    std::vector<StillFrame> ordered;
    for (auto& [frame, still] : frames) {
        ordered.push_back(std::move(still));
    }
    return ordered;
}

void write_video_stills(const ComparisonResult& result, const std::string& file_stem, const std::string& ffmpeg,
                        const std::vector<StillFrame>& frames, const std::filesystem::path& folder,
                        std::set<std::filesystem::path>& reserved, std::vector<VideoStill>& stills) {
    const FrameComparison comparison = FrameComparison::from_result(result);
    // As Video Compare's Export frame as PNG: HDR mapped to SDR white
    // (100 nits), SDR as it is; a file outlives the display.
    const PreviewColorSettings colors{PreviewColorMode::display_aware, std::nullopt, std::nullopt};
    for (const StillFrame& frame : frames) {
        const std::string label = file_stem + ".frame" + frame_digits(frame.frame);
        const std::vector<std::filesystem::path> paths =
            unique_output_paths(folder, label, {".reference.png", ".test.png", ".side-by-side.png"}, reserved);
        for (const auto& [side, path] :
             {std::pair{FrameSide::source, paths[0]}, std::pair{FrameSide::distorted, paths[1]}}) {
            write_file_whole(path, extract_frame_png(ffmpeg, comparison, side, frame.frame, CancelToken(), colors,
                                                     PngEncoding::compressed));
        }
        write_side_by_side(ffmpeg, paths[0], paths[1], paths[2]);
        stills.push_back(VideoStill{frame, paths[0], paths[1], paths[2]});
    }
}

Json stills_json(const std::vector<VideoStill>& stills) {
    Json list = Json::array();
    for (const VideoStill& still : stills) {
        const StillFrame& frame = still.frame;
        Json entry{{"frame", frame.frame},
                   {"time", frame.time},
                   {"from", frame.from},
                   {"metrics", frame.metrics},
                   {"score", json_number(frame.score)}};
        entry["segment"] = frame.segment ? Json(*frame.segment) : Json(nullptr);
        entry["reference"] = platform::path_text(still.reference);
        entry["test"] = platform::path_text(still.test);
        entry["side_by_side"] = platform::path_text(still.side_by_side);
        list.push_back(std::move(entry));
    }
    return list;
}

FrameComparison unscored_pair(const UnscoredPairRequest& request,
                              const std::function<void(const std::string&)>& say) {
    VideoInfo reference;
    VideoInfo test;
    try {
        reference = probe_video(request.reference, request.ffprobe);
        test = probe_video(request.test, request.ffprobe);
        reference.path = request.reference;
        test.path = request.test;
    } catch (const std::exception& error) {
        throw PairNotRead(std::string("A video could not be read: ") + error.what());
    }
    // As compare refuses such a pair: frames cannot be paired by number. A length alone is left to the
    // alignment.
    if (const std::optional<std::string> problem = pair_problem(reference, test, ComparedRange{});
        problem && !problem->starts_with("Durations do not match")) {
        throw std::runtime_error("Not a pair: " + *problem);
    }
    FrameComparison comparison;
    comparison.source_info = reference;
    comparison.distorted_info = test;
    read_with_shared_colours(comparison);
    comparison.fps = comparison.distorted_info.fps;
    VmafOptions options;
    if (request.source_lead || request.test_lead) {
        options.source_lead_frames = request.source_lead.value_or(0);
        options.test_lead_frames = request.test_lead.value_or(0);
    } else if (request.align && needs_alignment_check(reference, test, ComparedRange{}, false)) {
        if (reference.is_raw_stream() || test.is_raw_stream()) {
            throw std::runtime_error("Not lined up: a raw stream's frames cannot be lined up by content yet.");
        }
        PairAlignmentRequest check;
        check.ffmpeg = request.ffmpeg;
        check.ffprobe = request.ffprobe;
        check.reference = reference;
        check.test = test;
        check.crops = CropChoice(request.crops);
        check.scale_algorithm = std::string(default_scaler);
        check.saved_folder = request.saved_folder;
        check.read_saved = request.read_saved;
        check.save = request.save;
        check.whole_reads = request.whole_reads;
        if (say) {
            say(alignment_check_note(reference, test));
        }
        PairAlignment found;
        try {
            found = check_pair_alignment(check, CancelToken(), say);
        } catch (const Cancelled&) {
            throw;
        } catch (const WholeReadNeeded&) {
            throw;  // the caller says how to allow whole reads
        } catch (const std::exception& error) {
            throw std::runtime_error(std::string("The alignment check failed: ") + error.what());
        }
        if (!found.common && found.whole_search_off) {
            throw WholeReadNeeded(found.message +
                                  " It may be a part of the reference from further in, which only searching the "
                                  "whole reference finds.");
        }
        if (!found.common) {
            throw std::runtime_error("Not lined up: " + found.message);
        }
        options.source_lead_frames = found.leads.source;
        options.test_lead_frames = found.leads.test;
    }
    comparison.source_lead = std::max(0LL, options.source_lead_frames);
    comparison.distorted_lead = std::max(0LL, options.test_lead_frames);
    comparison.frame_count = whole_video_frames(comparison, options);
    // Leads past a video's end leave nothing to pair: said now, not as a
    // frame that can't be made, or a pair made of the test's first frame.
    if (comparison.frame_count <= comparison.source_lead) {
        throw std::invalid_argument("The leads leave no frames to pair: the reference has " +
                                    std::to_string(estimate_total_frames(reference, VmafOptions{}, nullptr)) +
                                    " frames, the test video " +
                                    std::to_string(estimate_total_frames(test, VmafOptions{}, nullptr)) + ".");
    }
    return comparison;
}

void find_black_bars(FrameComparison& comparison, const std::string& ffmpeg, CropMode crops) {
    if (crops == CropMode::none || crops == CropMode::manual) {
        return;
    }
    const auto bars_of = [&ffmpeg](const VideoInfo& info) -> std::optional<CropBox> {
        try {
            return detect_crop(ffmpeg, info, CancelToken(), std::nullopt, "");
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception&) {
            return std::nullopt;
        }
    };
    const std::optional<CropBox> source_bars = bars_of(comparison.source_info);
    const std::optional<CropBox> test_bars =
        crops == CropMode::source_only ? std::nullopt : bars_of(comparison.distorted_info);
    std::tie(comparison.source_crop, comparison.distorted_crop) = crops_of_files(
        crops, comparison.source_info, comparison.distorted_info, source_bars, test_bars, &ffmpeg);
    comparison.test_full_frame = crops == CropMode::source_only;
}

}  // namespace vml
