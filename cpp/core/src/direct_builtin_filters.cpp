// FFmpeg filter chains, worker/thread scheduling, Butteraugli 3-norm reduction,
// frame range sizing, and DirectScores container for built-in direct metrics.
#include "vml/direct_builtin.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "direct_builtin_parts.h"
#include "vml/append.h"
#include "vml/build_info.h"
#include "vml/butteraugli.h"
#include "vml/colour.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_sync.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/python_text.h"
#include "vml/score_identity.h"
#include "vml/size_changes.h"
#include "vml/ssimulacra2.h"
#include "vml/stats.h"

namespace vml {

namespace {

// Fraction of available RAM that CPU perceptual workers may occupy together.
constexpr double memory_share = 0.6;

// What a worker holds beyond engine scratch memory: the pair it scores, two RGB48 frames (6 bytes/px each).
constexpr std::size_t in_app_picture_bytes_per_pixel = 12;

// Cap FFmpeg decoder threads at 8: its default (up to 16) allocates ~50 MB/thread at 4K
// while CPU perceptual scoring is far slower than 8 decode threads.
constexpr const char* decoder_threads = "8";

// Cap muxer queue at 1 packet (default 8 wastes ~400 MB at 4K) because the app's
// StreamReader pipe already buffers `read_ahead_pairs` ahead.
constexpr const char* muxer_queue_packets = "1";

// Returns the crop filter if `crop` actually trims the frame, otherwise empty.
std::vector<std::string> crop_filter(const std::optional<CropBox>& crop, const VideoInfo& info) {
    if (!crop || crop->is_noop(info.frame_size().first, info.frame_size().second)) {
        return {};
    }
    return {crop->as_filter()};
}

// Builds crop and scale filters in the video's native pixel format (matching Vship).
// RGB conversion happens later in to_rgb() after color tags are applied so untagged HD
// videos are not converted with swscale's default BT.601 matrix.
std::vector<std::string> prepare(const std::optional<CropBox>& crop, const VideoInfo& info,
                                 const std::optional<Size>& target, const std::string& scale_algorithm) {
    std::vector<std::string> filters;
    if (const std::optional<std::string> scale = size_change_scale(info, scale_algorithm)) {
        filters.push_back(*scale);
    }
    for (std::string& filter : crop_filter(crop, info)) {
        filters.push_back(std::move(filter));
    }
    const auto scale_to = [&](const Size& size) {
        filters.push_back("scale=" + std::to_string(size.first) + ":" + std::to_string(size.second) +
                          ":flags=" + scale_algorithm);
    };
    if (info.resample_via) {
        scale_to(*info.resample_via);  // resolution test: downscale then upscale back
        scale_to(target.value_or(content_size(info, crop)));
    } else if (target) {
        scale_to(*target);
    }
    if (target || info.resample_via) {
        filters.push_back("format=" + info.pix_fmt);
    }
    return filters;
}

// Converts color frames to rgb48le using Vship's inferred color matrix and range (colour.h).
// Explicit accurate_rnd bypasses swscale's 8-bit table fast path (~2/255 darker on 8-bit
// 4:2:0/4:2:2), keeping 8-bit and 10-bit inputs aligned when compared together.
std::vector<std::string> to_rgb(const VideoInfo& info) {
    std::vector<std::string> filters;
    if (const std::optional<VideoColour> colour = colour_of(info)) {
        if (const std::optional<std::string_view> matrix = ffmpeg_matrix_name(colour->matrix)) {
            filters.push_back("setparams=colorspace=" + std::string(*matrix) +
                              ":range=" + (colour->full_range ? "pc" : "tv"));
        }
    }
    filters.push_back("scale=flags=bicubic+accurate_rnd");
    filters.push_back("format=rgb48le");
    return filters;
}

// Builds per-video FFmpeg filter chains from decoded input frames to raw RGB48 or gray16.
class ImageChains {
public:
    ImageChains(const VideoInfo& source_info, const VideoInfo& distorted_info, const VmafOptions& options,
                const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop, int step,
                bool gray)
        // Infer shared color tags to match Vship's color interpretation.
        : gray_(gray),
          videos_(with_shared_colours(source_info, distorted_info)),
          source_crop_(source_crop),
          distorted_crop_(distorted_crop),
          scale_algorithm_(options.scale_algorithm),
          seeks_(options.range_seeks),
          // Trim to the decoded range, renumber at the test video's frame rate for pairing,
          // then subsample before cropping/scaling so dropped frames do no pixel work.
          range_(cpu_range(options, videos_.first, step)),
          numbering_(numbering_filters(frame_rate(videos_.second))) {
        const Size source_size = content_size(videos_.first, source_crop);
        const Size distorted_size = content_size(videos_.second, distorted_crop);
        if (source_size != distorted_size) {
            if (options.scale_direction == ScaleDirection::distorted_to_source) {
                distorted_target_ = source_size;
            } else {
                source_target_ = distorted_size;
            }
        }
        if (step > 1) {
            sample_.push_back("select=not(mod(n\\," + std::to_string(step) + "))");
        }
    }

    // Filter chain for the distorted (test) video from `input` to `output`.
    std::string distorted(const std::string& input, const std::string& output) const {
        return chain(input, output, distorted_crop_, videos_.second, distorted_target_, seeks_.distorted,
                     test_frames(range_));
    }

    // Filter chain for the source (reference) video.
    std::string source(const std::string& input, const std::string& output) const {
        return chain(input, output, source_crop_, videos_.first, source_target_, seeks_.source,
                     source_frames(range_));
    }

private:
    std::string chain(const std::string& input, const std::string& output, const std::optional<CropBox>& crop,
                      const VideoInfo& info, const std::optional<Size>& target,
                      const std::optional<RangeSeek>& seek, const FrameRange& own) const {
        // `own`: this video's range adjusted for pair leads (frame_range.h).
        std::vector<std::string> filters;
        if (const std::optional<std::string> trim = range_trim_filter(own, seek)) {
            filters.push_back(*trim);
        }
        append(filters, numbering_);
        append(filters, sample_);
        append(filters, prepare(crop, info, target, scale_algorithm_));
        if (gray_) {
            const auto colour = colour_of(info);
            const auto range = colour && colour->full_range ? "pc" : "tv";
            filters.push_back(own_luma_filter(info) + "scale=flags=bicubic+accurate_rnd:in_range=" + range +
                              ":out_range=pc");
            filters.push_back("format=gray16le");
        } else {
            append(filters, to_rgb(info));
        }
        return "[" + input + "]" + join(filters, ",") + "[" + output + "]";
    }

    bool gray_;
    std::pair<VideoInfo, VideoInfo> videos_;  // (source, distorted) with shared color tags
    std::optional<CropBox> source_crop_;
    std::optional<CropBox> distorted_crop_;
    std::string scale_algorithm_;
    RangeSeeks seeks_;
    FrameRange range_;
    std::vector<std::string> numbering_;
    std::optional<Size> source_target_;     // scale target for source, if needed
    std::optional<Size> distorted_target_;  // scale target for distorted, if needed
    std::vector<std::string> sample_;       // select filter for subsampling (step > 1)
};

// Builds FFmpeg input arguments for `video`: either a fed pipe (grain_feed.h) or file input.
std::vector<std::string> input_options(const VideoInfo& video, const std::optional<std::vector<std::string>>& fed,
                                       const std::optional<RangeSeek>& seek) {
    if (fed) {
        return *fed;
    }
    std::vector<std::string> input = with_seek(video.decode_options(), seek);
    input.insert(input.end(), {"-threads", decoder_threads, as_stored, "-i", input_path(video.path)});
    return input;
}

// Common FFmpeg prefix using watched_log_level so mid-stream resolution changes are detected.
std::vector<std::string> command_start(const std::string& ffmpeg) {
    return {ffmpeg, "-nostdin", "-hide_banner", "-loglevel", watched_log_level, "-nostats", "-y"};
}

}  // namespace

InAppSchedule in_app_schedule(int width, int height, const std::vector<std::string>& metrics, unsigned cores,
                              std::optional<unsigned long long> free_memory, std::size_t pairs) {
    const std::size_t task_cores = std::max(1u, cores);
    // Structural kernels parallelize across frames, with no internal thread pool.
    const bool structural = !metrics.empty() && std::ranges::all_of(metrics, [](const auto& key) {
        return scorer_of(key) == MetricScorer::structural;
    });
    const auto sharing = [task_cores, structural](std::size_t workers) {
        return InAppSchedule{workers, structural ? 1 : task_cores / workers};
    };
    // Scale structural workers to 3/4 of logical cores on >=12-thread CPUs (matching CPU MS-SSIM:
    // 12 workers on 8c/16t typical PCs, 18 on 24-core CPUs), while keeping <=8 on <=10-core CPUs.
    const std::size_t structural_workers =
        task_cores >= 12 ? (task_cores * 3) / 4 : std::min<std::size_t>(task_cores, 8);
    // A pair at a time for every 12 cores. On Apple, one for every 5 when Butteraugli is scored: its threads meet
    // after every step, and on an M1 Pro (10 cores) 2 pairs x 5 threads were 5 % (4K) to 6.5 % (1080p) faster than
    // 1 x 10, for +349 MB at 4K. 8-core Macs keep one pair (not measured).
    constexpr bool apple =
#if defined(__APPLE__)
        true;
#else
        false;
#endif
    const bool butteraugli = std::ranges::find(metrics, "butteraugli") != metrics.end();
    const std::size_t cores_per_pair = apple && butteraugli ? 5 : 12;
    InAppSchedule schedule =
        sharing(std::clamp<std::size_t>(structural ? structural_workers : task_cores / cores_per_pair, 1,
                                        std::max<std::size_t>(1, pairs)));
    if (free_memory) {
        const auto columns = static_cast<std::size_t>(std::max(1, width));
        const auto rows = static_cast<std::size_t>(std::max(1, height));
        const auto budget = static_cast<std::size_t>(static_cast<double>(*free_memory) * memory_share);
        // Engine scratch memory scales with threads per worker, so recompute as workers decrease.
        const auto worker_bytes = [&](std::size_t threads) {
            std::size_t bytes = columns * rows * in_app_picture_bytes_per_pixel;
            bool accounted = false;
            for (const std::string& metric : metrics) {
                if (scorer_of(metric) == MetricScorer::structural) {
                    if (!accounted) {
                        const auto has = [&](std::string_view k) {
                            return std::ranges::find(metrics, k) != metrics.end();
                        };
                        if (has("3ssim") || has("hdr_ssim") || has("hdr_ms_ssim")) {
                            const bool multi = has("hdr_ms_ssim");
                            const auto pixels = std::max<std::size_t>(
                                has("3ssim") ? 8 * columns : 0,
                                2 * columns + (multi ? (columns / 2) * (structural_strip_rows / 2) : 0));
                            bytes += 8 * (pixels + 16);
                            // Twelve rows of four float32 moments, reusing expired rows for output.
                            for (unsigned i = 0; i < (multi ? 5u : 1u); ++i)
                                bytes += 4 * 48 * ((columns >> i) + 15);
                        }
                    }
                    accounted = true;
                    continue;
                }
                bytes += (metric == "butteraugli" ? Butteraugli::memory_bytes : Ssimulacra2::memory_bytes)(
                    columns, rows, threads);
            }
            return bytes;
        };
        while (schedule.workers > 1 && schedule.workers * worker_bytes(schedule.threads) > budget) {
            schedule = sharing(schedule.workers - 1);
        }
    }
    return schedule;
}

double butteraugli_norm3_top_row_first(std::span<const float> distortion_map, std::size_t width,
                                       Butteraugli* engine) {
    const std::size_t rows = width == 0 ? 0 : distortion_map.size() / width;
    // The values in bottom-to-top row order (matching original libjxl/numpy reference), cubed as std::pow(..., 3.0)
    // does to stay bit-identical to saved numpy scores.
    const auto sum_of_block = [distortion_map, width, rows](std::size_t begin, std::size_t end) {
        std::array<float, 128> values;
        for (std::size_t at = begin; at < end;) {
            const std::size_t row = at / width;
            const std::size_t count = std::min(end, (row + 1) * width) - at;
            const std::size_t first = (rows - 1 - row) * width + at % width;
            std::ranges::copy(distortion_map.subspan(first, count), values.data() + (at - begin));
            at += count;
        }
        return sum_of_cubes(values.data(), end - begin);
    };
    const std::size_t count = distortion_map.size();
    const double sum = numpy_sum_of_blocks(count, sum_of_block, [engine](std::size_t parts, const auto& fn) {
        if (engine) {
            engine->run_each(parts, fn);
        } else {
            for (std::size_t i = 0; i < parts; ++i)
                fn(i);
        }
    });
    // Pairwise-summed mean matching numpy.mean (NaN if empty).
    const double mean = sum / static_cast<double>(count);
    return std::pow(mean, 1.0 / 3.0);
}

FrameRange cpu_range(const VmafOptions& options, const VideoInfo& source, int step) {
    const bool looks_around = std::ranges::any_of(metrics(), [](const MetricDefinition& metric) {
        return metric.scorer == MetricScorer::vship_or_cpu && metric.looks_around;
    });
    return with_leads(frame_range(options.compared_range(), source.fps, step, looks_around), options.pair_leads(),
                      step);
}

long long expected_frames(const VideoInfo& source, const VideoInfo& distorted, const FrameRange& range) {
    // Effective pair count after applying lead offsets (frame_range.h).
    const long long frames =
        range.leads.pairs_end(source.estimated_frame_count(), distorted.estimated_frame_count());
    return std::max(1LL, std::min(frames, range.decode_end.value_or(frames)) - range.decode_start);
}

std::string image_filtergraph(const VideoInfo& source_info, const VideoInfo& distorted_info,
                              const VmafOptions& options, const std::optional<CropBox>& source_crop,
                              const std::optional<CropBox>& distorted_crop, int step) {
    const ImageChains chains(source_info, distorted_info, options, source_crop, distorted_crop, step, false);
    return chains.distorted("0:" + std::string(video_stream), "distorted") + ";" +
           chains.source("1:" + std::string(video_stream), "reference");
}

std::vector<std::vector<std::string>> rgb_stream_commands(
    const std::string& ffmpeg, const VideoInfo& source, const VideoInfo& distorted, const VmafOptions& options,
    const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop, int step,
    const std::string& test_pipe, const std::string& source_pipe,
    const std::optional<std::vector<std::string>>& distorted_fed,
    const std::optional<std::vector<std::string>>& source_fed, bool gray) {
    const ImageChains chains(source, distorted, options, source_crop, distorted_crop, step, gray);
    const std::string input = "0:" + std::string(video_stream);  // each FFmpeg process has one input
    const auto command = [&ffmpeg, gray](std::vector<std::string> reading, const std::string& graph,
                                         const std::string& pipe) {
        std::vector<std::string> made = command_start(ffmpeg);
        append(made, reading);
        made.insert(made.end(), {"-filter_complex", graph, "-map", "[frames]", "-fps_mode", "passthrough",
                                 "-flush_packets", "1", "-thread_queue_size", muxer_queue_packets, "-f", "rawvideo",
                                 "-pix_fmt", gray ? "gray16le" : "rgb48le", pipe});
        return made;
    };
    return {command(input_options(distorted, distorted_fed, options.range_seeks.distorted),
                    chains.distorted(input, "frames"), test_pipe),
            command(input_options(source, source_fed, options.range_seeks.source), chains.source(input, "frames"),
                    source_pipe)};
}

DirectScores::DirectScores(const std::vector<std::string>& keys) {
    columns_.reserve(keys.size());
    for (const auto& key : keys)
        columns_.push_back({key, structural_field(key), {}});
}

void DirectScores::Column::set(std::size_t index, double value) {
    if (index >= values.size())
        values.resize(index + 1);
    values[index] = static_cast<float>(value);
}

void DirectScores::keep(std::size_t index, std::span<const double> row) {
    if (row.size() != columns_.size())
        throw std::logic_error("Wrong number of direct metric scores");
    for (std::size_t i = 0; i < row.size(); ++i)
        columns_[i].set(index, row[i]);
}

void DirectScores::keep(std::size_t index, const StructuralScores& row) {
    for (auto& column : columns_) {
        if (!column.field)
            throw std::logic_error("No structural score for " + column.key);
        column.set(index, row.*column.field);
    }
}

MetricResultSet DirectScores::take_results(int step, double fps, bool hdr, const FrameRange& range,
                                           const std::optional<std::pair<int, int>>& resample_via, bool gpu,
                                           bool native) && {
    const auto total = static_cast<long long>(size());
    std::vector<int> frames;
    std::vector<double> times;
    frames.reserve(size());
    times.reserve(size());
    const double rate = frame_rate_or_one(fps);
    for (long long index = 0; index < total; ++index) {
        const long long frame = range.decode_start + index * step;
        if (frame < range.start) {
            continue;  // pre-range frame decoded only to align the subsampling grid
        }
        frames.push_back(static_cast<int>(frame));
        times.push_back(static_cast<double>(frame) / rate);
    }
    // Only the leading pairs used to align the sampling grid were skipped.
    const std::size_t first = size() - frames.size();
    MetricResultSet results;
    for (auto& column : columns_) {
        const auto& key = column.key;
        auto& values = column.values;
        if (first)
            values.erase(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(first));
        // Record provenance matching Vship's color tags, Butteraugli 3-norm, and intensity target.
        std::map<std::string, std::string> parameters{
            {"intermediate", nlohmann::json("png/rgb48le").dump()},
            {"coverage_step", std::to_string(step)},
            {"color_tags", nlohmann::json(score_identity::cpu_colour_tags).dump()},
        };
        if (key == "butteraugli") {
            parameters["butteraugli_norm"] = nlohmann::json("3-norm").dump();
            parameters["intensity_target"] =
                hdr ? nlohmann::json("picture's own").dump() : nlohmann::json(butteraugli_intensity_nits).dump();
        }
        if (resample_via) {
            parameters[std::string(score_identity::cpu_resample_via)] =
                nlohmann::json::array({resample_via->first, resample_via->second}).dump();
        }
        const bool structural = scorer_of(key) == MetricScorer::structural;
        if (structural) {
            const auto format = key == "3ssim" ? (native ? "Y" : "gray16le") : (native ? "YUV420" : "rgb48le");
            parameters["intermediate"] = nlohmann::json(format).dump();
        }
        MetricProvenance provenance{
            key,
            std::string(structural ? direct_builtin_parts::structural_version(key, gpu, native)
                                   : in_app_scoring_version),
            gpu ? "gpu" : "cpu",
            structural ? score_identity::structural(key) : score_identity::libjxl_cpu(key),
            std::move(parameters),
            build_stamp()};
        if (structural && gpu) provenance.adapter = adapter;
        mark_range(provenance, range);
        const bool last = &column == &columns_.back();
        results.add(FrameMetricResult{key, last ? std::move(frames) : frames, last ? std::move(times) : times,
                                      std::move(values), std::move(provenance)});
    }
    return results;
}

}  // namespace vml
