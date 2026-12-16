#include "vship_pass_parts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

#include "vml/app_log.h"
#include "vml/build_info.h"
#include "vml/colour.h"
#include "vml/decode_plan.h"
#include "vml/geometry.h"
#include "vml/score_identity.h"
#include "vml/vship_run.h"

namespace vml::vship_parts {

namespace {

// The id a score of `key` is saved under (score_identity.h): Vship-fast's,
// or Vship 5.1's for stock Vship's builds.
std::string score_id(VshipBuild build, const std::string& key) {
    return build != VshipBuild::fast ? score_identity::vship51_gpu(key) : score_identity::vship_gpu(key);
}

// CVVDP's score, with each second's JOD at the second's first frame. A
// ranged run's seconds before the range (its warm-up) are left out, and
// its score is pooled from its seconds' JODs as they are saved (float),
// as a range cut from a saved result is pooled: the same score either
// way. Its frames are saved with it (range_frames; a whole run's reach
// in cvvdp_frames_reached).
SequenceMetricResult cvvdp_result(const PerceptualRequest& request, const PassPlan& plan, const FrameRange& range,
                                  const std::string& build_name, const PassScores::Cvvdp& scored) {
    std::vector<CvvdpWindow> windows;
    for (const CvvdpWindow& window : scored.windows) {
        if (window.first >= range.start && (!range.end || window.first < *range.end)) {
            windows.push_back(window);
        }
    }
    if (!range.whole()) {
        for (CvvdpWindow& window : windows) {
            window.jod = static_cast<float>(window.jod);
        }
    }
    SequenceMetricResult result;
    result.key = "cvvdp";
    result.score = windows.empty() ? std::nan("") : pool_cvvdp_windows(windows);
    result.provenance = {"Vship/cvvdp",
                         build_name,
                         "gpu",
                         score_id(plan.build, "cvvdp"),
                         {{"gpu_backend", nlohmann::json(plan.device.backend).dump()},
                          {"gpu_name", nlohmann::json(plan.device.name).dump()},
                          {"display", scored.settings.display.identity().dump()},
                          {"resize_to_display", nlohmann::json(scored.settings.resize_to_display).dump()},
                          {"timeline", nlohmann::json("JOD of each second of video").dump()},
                          {"color_tags", nlohmann::json(score_identity::vship_colour_tags).dump()}},
                         build_stamp()};
    if (!windows.empty()) {
        // Where its run reached, which the length of its last second
        // needs: a ranged run's in its range_frames, a whole run's on its
        // own, for a range to be cut from it (metric_cache.cpp).
        const long long reached = windows.back().first + windows.back().frames;
        if (request.options.compared_range().whole()) {
            result.provenance.parameters["cvvdp_frames_reached"] = nlohmann::json(reached).dump();
        } else {
            // A range's score, marked as one even where its nearest
            // seconds are the whole videos' ("frame 5 to the end" at 24
            // fps): a range's saved scores are only taken marked.
            mark_range(result.provenance, FrameRange{range.start, reached, 0, std::nullopt}, reached);
        }
    }
    for (const CvvdpWindow& window : windows) {
        result.frame.push_back(static_cast<int>(window.first));
        result.time.push_back(static_cast<double>(static_cast<int>(window.first)) / std::max(request.source.fps, 1.0));
        result.values.push_back(static_cast<float>(window.jod));
    }
    return result;
}

}  // namespace

std::array<VideoPlan, 2> plan_videos(const PerceptualRequest& request, const PassPlan& plan) {
    const auto [source_size, distorted_size] = vship_scaled_sizes(
        request.source, request.distorted, request.options.scale_direction, plan.source_crop, plan.distorted_crop);
    const auto [source_siting, distorted_siting] =
        shared_chroma_location(request.source.chroma_location, request.distorted.chroma_location);
    if (chroma_location_shared(request.source.chroma_location, request.distorted.chroma_location)) {
        logger.info("Vship: one video gives no chroma siting; both are read as " + source_siting);
    }
    const auto [source_read, distorted_read] = with_shared_colours(request.source, request.distorted);
    if (matrix_shared(request.source, request.distorted)) {
        logger.info("Vship: the videos are read with one colour matrix, " + source_read.color_space);
    }
    std::array<VideoPlan, 2> videos;
    for (const VideoSide side : {VideoSide::source, VideoSide::distorted}) {
        const bool source = side == VideoSide::source;
        VideoPlan& video = videos[source ? 0 : 1];
        video.info = source ? source_read : distorted_read;
        video.crop = source ? plan.source_crop : plan.distorted_crop;
        video.side = side;
        video.label = source ? "reference" : "test video";
        video.hwaccel = source ? plan.decoding.source : plan.decoding.distorted;
        video.size = source ? source_size : distorted_size;
        video.passthrough = passthrough_format(video.info, video.hwaccel);
        // NV12 only where FFmpeg does not scale the video: swscale scales
        // 8-bit 4:2:0 into NV12 otherwise than into the planes every other
        // decoding scales it into (other pictures, other scores). P010
        // comes out of it the same as planes.
        if (video.passthrough && video.passthrough->second == "nv12" &&
            (video.info.resample_via || content_size(video.info, video.crop) != video.size)) {
            video.passthrough.reset();
        }
        video.image = video.passthrough ? video.passthrough->first : vship_image_format(video.info);
        video.layout = video.image.frame_layout(video.size.first, video.size.second);
        VideoInfo described = video.info;
        described.chroma_location = source ? source_siting : distorted_siting;
        video.colour = vship_colorspace(described, video.image, video.size.first, video.size.second);
    }
    return videos;
}

std::optional<std::string> vmaf_form_refusal(const VideoInfo& video, bool scaled, int bit_depth) {
    const std::optional<std::pair<int, ChromaLayout>> format = decoded_format(video.pix_fmt);
    if (!format || (format->first != 8 && format->first != 10)) {
        return "its pictures are " + video.pix_fmt;
    }
    if (scaled && format->second != ChromaLayout::yuv420) {
        return "a " + video.pix_fmt + " video is scaled";
    }
    const bool eight_bits = format->first == 8;
    if (eight_bits && bit_depth > 8 && (scaled || video.full_range())) {
        return std::string(scaled ? "an 8-bit video that is scaled" : "a full-range 8-bit video") + " is compared at " +
               std::to_string(bit_depth) + " bits";
    }
    return std::nullopt;
}

VideoPlan in_vmaf_form(VideoPlan video, int bit_depth) {
    if (bit_depth > 8 && vml::bit_depth(video.info.pix_fmt) <= 8) {
        VideoInfo widened = video.info;
        const bool full_columns = video.image.subw == 0, full_rows = video.image.subh == 0;
        widened.pix_fmt = full_columns ? "yuv444p10le" : full_rows ? "yuv422p10le" : "yuv420p10le";
        video.image = vship_image_format(widened);
        video.layout = video.image.frame_layout(video.size.first, video.size.second);
        video.colour.sample = video.image.sample;
    }
    return video;
}

PassFrames plan_frames(const PerceptualRequest& request, const std::vector<std::string>& keys) {
    PassFrames frames;
    frames.step = request.step_of(keys.front());
    if (std::ranges::any_of(keys, [&](const std::string& key) { return request.step_of(key) != frames.step; })) {
        throw VshipUnavailableError("Perceptual metrics in one task must use the same frame coverage.");
    }
    const VshipRanges ranges = vship_ranges(request.options, request.source, request.distorted, frames.step, keys);
    frames.range = ranges.pass;
    frames.cvvdp_range = ranges.cvvdp;
    const long long pairs = pair_frames(request.options, request.source, request.distorted);
    frames.expected =
        std::max(1LL, std::min(pairs, frames.range.decode_end.value_or(pairs)) - frames.range.decode_start);
    frames.total_units = std::max(1LL, (frames.expected + frames.step - 1) / frames.step) * frames.step;
    return frames;
}

bool takes_frame(const PassFrames& frames, long long frame) {
    const FrameRange& range = frames.range;
    return frame >= range.decode_start && (!range.decode_end || frame < *range.decode_end) &&
           (frame - range.decode_start) % frames.step == 0;
}

std::pair<long long, long long> pairs_in_range(const PassFrames& frames, long long pairs) {
    const auto place_of = [&frames](long long frame) {  // the first pair at or after it
        return std::max(0LL, (frame - frames.range.decode_start + frames.step - 1) / frames.step);
    };
    const long long first = std::min(pairs, place_of(frames.range.start));
    const long long last = frames.range.end ? std::min(pairs, place_of(*frames.range.end)) : pairs;
    return {first, std::max(first, last)};
}

MetricResultSet pass_results(const PerceptualRequest& request, const PassPlan& plan, const PassFrames& frames,
                             const std::string& build_name, const PassScores& scores) {
    const auto [first, last] = pairs_in_range(frames, scores.pairs);
    std::vector<int> frame_numbers;
    std::vector<double> times;
    for (long long index = first; index < last; ++index) {
        const auto number = static_cast<int>(frames.range.decode_start + index * frames.step);
        frame_numbers.push_back(number);
        times.push_back(static_cast<double>(number) / std::max(request.source.fps, 1.0));
    }
    // How the frames reached Vship and how the videos' colour tags were read (each value as JSON text).
    const std::map<std::string, std::string> parameters{
        {"gpu_backend", nlohmann::json(plan.device.backend).dump()},
        {"gpu_name", nlohmann::json(plan.device.name).dump()},
        {"input", nlohmann::json("ffmpeg frames (hardware-decoded NV12/P010 split into planes); "
                                 "native range/transfer and primaries")
                      .dump()},
        {"coverage_step", std::to_string(frames.step)},
        {"butteraugli_norm", nlohmann::json("3-norm").dump()},
        {"color_tags", nlohmann::json(score_identity::vship_colour_tags).dump()},
    };
    MetricResultSet found;
    for (const auto& [key, values] : scores.by_metric) {
        MetricProvenance provenance{"Vship/" + key, build_name, "gpu", score_id(plan.build, key), parameters,
                                    build_stamp()};
        mark_range(provenance, frames.range);
        found.add(FrameMetricResult{key, frame_numbers, times,
                                    std::vector<float>(values.begin() + first, values.begin() + last),
                                    std::move(provenance)});
    }
    if (scores.cvvdp) {
        found.add(cvvdp_result(request, plan, frames.cvvdp_range, build_name, *scores.cvvdp));
    }
    return found;
}

}  // namespace vml::vship_parts
