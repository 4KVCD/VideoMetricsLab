#include "vml/scored_part.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "vml/bitrate.h"
#include "vml/compared_range.h"
#include "vml/frame_range.h"
#include "vml/video.h"

namespace vml {

bool metric_covers_whole_test(const ComparisonResult& result, const std::string& key) {
    const long long shift = result.test_lead_frames - result.source_lead_frames;
    // The metric's frames (range_frames: [start, end], null to the end) from the test video's first to its
    // last within durations_match's tolerance (a tenth of a second or two frames): an aligned pair's common
    // length, where the test is the shorter video, is all of it. CVVDP scores whole seconds, so its part of
    // that range is its nearest seconds (cvvdp_seconds), as in a run with no range: that is all of it too.
    const FrameMetricResult* scored = result.metric_results.frame(key);
    const SequenceMetricResult* whole = scored == nullptr ? result.metric_results.sequence(key) : nullptr;
    if (scored == nullptr && whole == nullptr) {
        return false;
    }
    const MetricProvenance& provenance = scored != nullptr ? scored->provenance : whole->provenance;
    const auto marked = provenance.parameters.find("range_frames");
    if (marked == provenance.parameters.end()) {
        return shift <= 0;  // the whole video, unless the test video's lead passes over its start
    }
    const VideoInfo& test = result.distorted_info;
    const double fps = test.fps > 0 ? test.fps : result.fps;
    const nlohmann::json range = nlohmann::json::parse(marked->second, nullptr, false);
    if (fps <= 0 || !range.is_array() || range.size() != 2 || !range[0].is_number_integer()) {
        return false;
    }
    // The whole test video in the reference's frames, which the scores' are: `shift` before its own (its leads).
    const long long frames = test.estimated_frame_count();
    long long first = -shift;
    long long end = frames - shift;
    if (key == "cvvdp" && result.test_lead_frames <= 0) {
        // The seconds are the reference's, which the test video need not start or end on. They go to the test
        // video's end: a reference that ends first leaves a part of it unscored.
        const double source_fps = result.source_info.fps > 0 ? result.source_info.fps : fps;
        const auto [second_start, second_end] =
            compared_frames(cvvdp_seconds(ComparedRange{first, end, RangeUnit::frames}, source_fps, end, frames,
                                          result.source_lead_frames, 0),
                            source_fps);
        first = std::max(first, second_start);
        end = std::min(end, second_end.value_or(end));
    }
    if (range[0].get<long long>() > first) {
        return false;
    }
    if (!range[1].is_number_integer()) {
        return true;  // to the end
    }
    const long long tolerance = std::max(2LL, std::llround(0.1 * fps));
    return range[1].get<long long>() >= end - tolerance;
}

bool scores_cover_whole_test(const ComparisonResult& result) {
    const std::vector<std::string> keys = result.metric_results.keys();
    return !keys.empty() && std::ranges::all_of(keys, [&result](const std::string& key) {
        return metric_covers_whole_test(result, key);
    });
}

RateRefusal rate_refusal(const ComparisonResult& result) {
    if (result.resample_target) {
        return RateRefusal::resolution_test;
    }
    // Each metric judged by its own range (CVVDP's whole seconds): one run's scores are of one range, so
    // a score of only a part of the video makes the result a part's, as a whole.
    // Of a part (a range, or a lead): rated by that part's own bitrate, where it was read.
    if (scored_test_frames(result)) {
        return result.scored_bit_rate.value_or(0) > 0 ? RateRefusal::none : RateRefusal::range;
    }
    return result.distorted_info.bit_rate > 0 ? RateRefusal::none : RateRefusal::no_bitrate;
}

std::optional<std::pair<long long, long long>> scored_test_frames(const ComparisonResult& result) {
    if (result.resample_target) {
        return std::nullopt;
    }
    return frames_scored_of_test(result);
}

std::optional<std::pair<long long, long long>> frames_scored_of_test(const ComparisonResult& result) {
    // Each metric judged by its own range, in the test video's frames (scores_cover_whole_test); with no
    // scores, by the leads alone.
    const long long shift = result.test_lead_frames - result.source_lead_frames;
    if (result.metric_results.keys().empty() ? shift <= 0 : scores_cover_whole_test(result)) {
        return std::nullopt;
    }
    const VideoInfo& test = result.distorted_info;
    const double fps = test.fps > 0 ? test.fps : result.fps;
    const long long frames = test.estimated_frame_count();
    // The frame metrics' range where there is one (they share it), else CVVDP's seconds.
    std::optional<std::pair<long long, std::optional<long long>>> range;
    for (const std::string& key : result.metric_results.keys()) {
        const FrameMetricResult* scored = result.metric_results.frame(key);
        const MetricProvenance& provenance =
            scored != nullptr ? scored->provenance : result.metric_results.sequence(key)->provenance;
        const auto marked = provenance.parameters.find("range_frames");
        if (marked == provenance.parameters.end()) {
            if (scored != nullptr) {
                range = std::pair(0LL, std::nullopt);  // the whole (after the lead)
                break;
            }
            continue;
        }
        const nlohmann::json frames_json = nlohmann::json::parse(marked->second, nullptr, false);
        if (!frames_json.is_array() || frames_json.size() != 2 || !frames_json[0].is_number_integer()) {
            continue;
        }
        const std::optional<long long> end =
            frames_json[1].is_number_integer() ? std::optional(frames_json[1].get<long long>()) : std::nullopt;
        if (scored != nullptr) {
            range = std::pair(frames_json[0].get<long long>(), end);
            break;
        }
        if (!range && fps > 0) {
            if (const std::optional<std::pair<long long, long long>> seconds = scored_seconds(provenance, fps)) {
                const auto [first, after] = compared_frames(ComparedRange{seconds->first, seconds->second}, fps);
                range = std::pair(first, after);
            }
        }
    }
    if (!range) {
        range = std::pair(0LL, std::nullopt);
    }
    // The scores' frames are the reference's: the test video's own are `shift` on (frame_range.h).
    const long long first = std::max(0LL, range->first + shift);
    const long long end = range->second ? *range->second + shift : frames;
    if (end <= first) {
        return std::nullopt;
    }
    return std::pair(first, frames > 0 ? std::min(end, std::max(frames, first + 1)) : end);
}

double first_frame_time(const BitrateData& data) {
    const bool hidden = !data.times.empty() && data.times.front() < 0;
    for (const double time : data.times) {
        if (!hidden || time >= 0) {
            return time;
        }
    }
    return data.times.empty() ? 0.0 : data.times.front();
}

std::optional<long long> part_bit_rate(const BitrateData& data, long long first, long long end, double fps,
                                       std::optional<double> first_frame_time_given) {
    first = std::max(0LL, first);
    if (end <= first) {
        return std::nullopt;
    }
    const double base = first_frame_time_given.value_or(first_frame_time(data));
    // The packets in presentation order (by their times), from the first frame shown.
    std::vector<std::size_t> order(data.times.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(order, [&data](std::size_t a, std::size_t b) { return data.times[a] < data.times[b]; });
    const auto shown = std::ranges::find_if(order, [&data, base](std::size_t i) { return data.times[i] >= base; });
    std::vector<std::size_t> frames_shown(shown, order.end());
    // Each packet's frame: by its place (the whole stream, as scoring counts frames: a variable frame rate
    // too), or by its time where `data` is some of the stream's packets.
    const auto frame_of = [&](std::size_t place) {
        return first_frame_time_given && fps > 0
                   ? std::llround((data.times[frames_shown[place]] - base) * fps)
                   : static_cast<long long>(place);
    };
    long long bytes = 0;
    std::optional<std::size_t> part_first;
    std::optional<std::size_t> after_part;  // the place of the first frame after the part
    for (std::size_t place = 0; place < frames_shown.size(); ++place) {
        const long long frame = frame_of(place);
        if (frame >= end) {
            after_part = place;
            break;
        }
        if (frame >= first) {
            part_first = part_first.value_or(place);
            bytes += data.sizes[frames_shown[place]];
        }
    }
    if (!part_first) {
        return std::nullopt;
    }
    // From its first frame's time to the next frame's: a container's times may be rounded (Matroska holds them
    // to the millisecond), once over the part, where its durations were rounded once a frame (0.042 s for
    // 1/24 s put a part 0.8 % low). The stream's last frame lasts a frame at a known rate, else its duration.
    const double start = data.times[frames_shown[*part_first]];
    double seconds = 0;
    if (after_part) {
        seconds = data.times[frames_shown[*after_part]] - start;
    } else {
        const std::size_t last = frames_shown.back();
        seconds = data.times[last] - start + (fps > 0 ? 1.0 / fps : data.durations[last]);
    }
    if (seconds <= 0) {
        return std::nullopt;
    }
    return std::llround(static_cast<double>(bytes) * 8 / seconds);
}

long long frames_at_times(const BitrateData& data, long long first, long long end, double fps,
                          double first_frame_time) {
    if (fps <= 0) {
        return 0;
    }
    return static_cast<long long>(std::ranges::count_if(data.times, [&](double time) {
        const long long frame = std::llround((time - first_frame_time) * fps);
        return time >= first_frame_time && frame >= first && frame < end;
    }));
}

std::string rate_refusal_reason(RateRefusal refusal) {
    switch (refusal) {
        case RateRefusal::resolution_test:
            return "it is a resolution test, the reference resized, with no bitrate of its own";
        case RateRefusal::range:
            return "it was scored over part of its length, and that part's bitrate has not been read";
        case RateRefusal::no_bitrate:
            return "its bitrate is not known";
        case RateRefusal::none:
            break;
    }
    return {};
}

long long rate_of_scores(const ComparisonResult& result) {
    if (rate_refusal(result) != RateRefusal::none) {
        return 0;
    }
    return scored_test_frames(result) ? result.scored_bit_rate.value_or(0) : result.distorted_info.bit_rate;
}

}  // namespace vml
