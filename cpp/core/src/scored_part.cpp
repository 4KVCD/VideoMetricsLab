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
    const long long shift = result.leads.shift();
    // Check whether the metric's range_frames spans the full test video within
    // durations_match tolerance (0.1 s or 2 frames), accounting for CVVDP's whole-second rounding.
    const FrameMetricResult* scored = result.metric_results.frame(key);
    const SequenceMetricResult* whole = scored == nullptr ? result.metric_results.sequence(key) : nullptr;
    if (scored == nullptr && whole == nullptr) {
        return false;
    }
    const MetricProvenance& provenance = scored != nullptr ? scored->provenance : whole->provenance;
    const auto marked = provenance.parameters.find("range_frames");
    if (marked == provenance.parameters.end()) {
        return shift <= 0;  // whole video unless a positive test lead skips its start
    }
    const VideoInfo& test = result.distorted_info;
    const double fps = test.fps > 0 ? test.fps : result.fps;
    const nlohmann::json range = nlohmann::json::parse(marked->second, nullptr, false);
    if (fps <= 0 || !range.is_array() || range.size() != 2 || !range[0].is_number_integer()) {
        return false;
    }
    // Map the test video's [0, frames) span into reference frame coordinates.
    const long long frames = test.estimated_frame_count();
    long long first = -shift;
    long long end = frames - shift;
    if (key == "cvvdp" && result.leads.test <= 0) {
        // CVVDP rounds to whole reference seconds; clamp to the test video's bounds.
        const double source_fps = result.source_info.fps > 0 ? result.source_info.fps : fps;
        const auto [second_start, second_end] =
            compared_frames(cvvdp_seconds(ComparedRange{first, end, RangeUnit::frames}, source_fps, end, frames,
                                          result.leads),
                            source_fps);
        first = std::max(first, second_start);
        end = std::min(end, second_end.value_or(end));
    }
    if (range[0].get<long long>() > first) {
        return false;
    }
    if (!range[1].is_number_integer()) {
        return true;  // open-ended range runs to EOF
    }
    const long long tolerance = std::max(2LL, std::llround(0.1 * fps));
    return range[1].get<long long>() >= end - tolerance;
}

bool scores_cover_whole_test(const ComparisonResult& result) {
    const auto& keys = result.metric_results.keys();
    return !keys.empty() && std::ranges::all_of(keys, [&result](const std::string& key) {
        return metric_covers_whole_test(result, key);
    });
}

ScoredRate scored_rate(const ComparisonResult& result) {
    if (result.resample_target) return {RateRefusal::resolution_test, 0, false};
    // A partial range needs its own measured bitrate.
    const bool partial = scored_test_frames(result).has_value();
    const long long rate = partial ? result.scored_bit_rate.value_or(0) : result.distorted_info.bit_rate;
    if (rate > 0) return {RateRefusal::none, rate, partial};
    return {partial ? RateRefusal::range : RateRefusal::no_bitrate, 0, partial};
}

std::optional<std::pair<long long, long long>> scored_test_frames(const ComparisonResult& result) {
    if (result.resample_target) {
        return std::nullopt;
    }
    return frames_scored_of_test(result);
}

std::optional<std::pair<long long, long long>> frames_scored_of_test(const ComparisonResult& result) {
    // Return nullopt when the full test video was scored (or no positive lead when unscored).
    const long long shift = result.leads.shift();
    if (result.metric_results.keys().empty() ? shift <= 0 : scores_cover_whole_test(result)) {
        return std::nullopt;
    }
    const VideoInfo& test = result.distorted_info;
    const double fps = test.fps > 0 ? test.fps : result.fps;
    const long long frames = test.estimated_frame_count();
    // Prefer a frame metric's range_frames (all frame metrics share it); fall back to CVVDP seconds.
    std::optional<std::pair<long long, std::optional<long long>>> range;
    for (const std::string& key : result.metric_results.keys()) {
        const FrameMetricResult* scored = result.metric_results.frame(key);
        const MetricProvenance& provenance =
            scored != nullptr ? scored->provenance : result.metric_results.sequence(key)->provenance;
        const auto marked = provenance.parameters.find("range_frames");
        if (marked == provenance.parameters.end()) {
            if (scored != nullptr) {
                range = std::pair(0LL, std::nullopt);  // whole stream from lead onward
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
    // Shift from reference frame indices back to test-video frame indices.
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
    const double base = first_frame_time_given ? *first_frame_time_given : first_frame_time(data);
    // PacketList already supplies presentation order. Only build a permutation for
    // unordered input, keeping packets with equal timestamps in their original order.
    std::vector<std::size_t> order;
    if (std::ranges::adjacent_find(data.times, [](double a, double b) { return !(a <= b); }) != data.times.end()) {
        order.resize(data.times.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::ranges::stable_sort(order, [&data](std::size_t a, std::size_t b) { return data.times[a] < data.times[b]; });
    }
    const auto packet = [&order](std::size_t i) { return order.empty() ? i : order[i]; };
    const auto count = data.times.size();
    std::size_t shown = 0;
    while (shown < count && !(data.times[packet(shown)] >= base)) ++shown;

    // Whole-stream data uses presentation indices (including VFR), partial reads use PTS.
    long long bytes = 0;
    std::optional<double> start;
    std::size_t i = shown;
    for (; i < count; ++i) {
        const auto index = packet(i);
        const double time = data.times[index];
        const long long frame = first_frame_time_given && fps > 0 ? std::llround((time - base) * fps)
                                                                 : static_cast<long long>(i - shown);
        if (frame >= end) break;
        if (frame < first) continue;
        if (!start) start = time;
        bytes += data.sizes[index];
    }
    if (!start) return std::nullopt;
    // Use the next packet's PTS to avoid accumulating rounded container durations.
    // At EOF only the final frame needs an estimated duration.
    const auto last = packet(count - 1);
    const double seconds = i < count ? data.times[packet(i)] - *start
                                     : data.times[last] - *start + (fps > 0 ? 1.0 / fps : data.durations[last]);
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

}  // namespace vml
