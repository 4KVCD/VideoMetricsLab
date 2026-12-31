// Advisory and diagnostic notes for CLI comparison planning: untagged/borrowed
// colour tags, CVVDP SDR display warnings, long CPU perceptual runs, near-miss
// crop scaling, film grain notes, and unused CLI argument warnings.
#include "compare_parts.h"

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "codes.h"
#include "vml/colour.h"
#include "vml/cvvdp.h"
#include "vml/direct_metrics.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/metrics.h"
#include "vml/python_text.h"
#include "vml/time_format.h"

namespace vml::cli {

namespace {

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
    return metrics + " on the CPU" + why + " for " + format_hms(run.video_seconds) +
           " of video: about " + std::to_string(count) + " " + std::string(unit) + (count == 1 ? "" : "s") +
           " of scoring on a 24-core CPU. Not recommended for over 10 minutes; --range scores a part.";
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
            video.note(codes::film_grain_unknown,
                       std::string("the film grain of ") + which +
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
        return std::ranges::find(defaults_.metrics, metric) != defaults_.metrics.end();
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

}  // namespace vml::cli
