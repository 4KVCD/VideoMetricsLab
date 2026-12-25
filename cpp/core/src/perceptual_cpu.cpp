#include "vml/perceptual_cpu.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/build_info.h"
#include "vml/butteraugli.h"
#include "vml/colour.h"
#include "vml/ffmpeg_tools.h"
#include "vml/frame_sync.h"
#include "vml/geometry.h"
#include "vml/gpu_vmaf.h"
#include "vml/gpu_frames.h"
#include "vml/grain_feed.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_decoders.h"
#include "vml/decoder_choice.h"
#include "vml/isolated.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/decode_fallback.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/run_json.h"
#include "vml/run_status.h"
#include "vml/ssimulacra2.h"
#include "vml/structural.h"
#include "vml/structural_gpu.h"
#include "vml/stats.h"
#include "vml/score_identity.h"
#include "vml/size_changes.h"
#include "vml/temp_files.h"
#include "vml/threads.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.perceptual_cpu");

// Frames held by one GPU feed process: 4 decoder pool slots plus 1 download buffer.
constexpr unsigned long long gpu_feed_pictures = 5;

// Fraction of available RAM that CPU perceptual workers may occupy together.
constexpr double memory_share = 0.6;

// Minimum interval between progress updates after the first scored pair.
constexpr std::chrono::milliseconds progress_interval{250};

// What a worker holds beyond engine scratch memory: the pair it scores, two RGB48 frames (6 bytes/px each).
constexpr std::size_t in_app_picture_bytes_per_pixel = 12;

// Normalizes CRLF/CR line endings to LF and replaces invalid UTF-8 bytes.
std::string as_text(std::string_view output) {
    std::string text;
    text.reserve(output.size());
    for (std::size_t at = 0; at < output.size(); ++at) {
        if (output[at] == '\r') {
            text.push_back('\n');
            if (at + 1 < output.size() && output[at + 1] == '\n') {
                ++at;
            }
        } else {
            text.push_back(output[at]);
        }
    }
    return replace_invalid_utf8(text);
}

// ------------------------------------------------------------ Frame filter chains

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
                const std::optional<CropBox>& source_crop, const std::optional<CropBox>& distorted_crop, int step, bool gray)
        // Infer shared color tags to match Vship's color interpretation.
        : gray_(gray), videos_(with_shared_colours(source_info, distorted_info)),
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
            filters.push_back(std::string("scale=flags=bicubic+accurate_rnd:in_range=") + range + ":out_range=pc");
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

// Thread-safe collector for per-pair CPU metric scores, progress reporting, and first failure.
class ScoreBook {
public:
    ScoreBook(int step, long long total_units, ProgressCallback on_progress)
        : step_(step), total_units_(total_units), on_progress_(std::move(on_progress)) {}
    ScoreBook(const ScoreBook&) = delete;
    ScoreBook& operator=(const ScoreBook&) = delete;

    // Stores scores for pair `number` (in metric key order) and throttles progress updates.
    void keep(long long number, std::vector<double> values) {
        const std::lock_guard lock(mutex_);
        if (by_pair_.size() <= static_cast<std::size_t>(number)) {
            by_pair_.resize(static_cast<std::size_t>(number) + 1);
        }
        by_pair_[static_cast<std::size_t>(number)] = std::move(values);
        ++finished_;
        const auto now = std::chrono::steady_clock::now();
        if (on_progress_ && (finished_ == 1 || now - reported_ >= progress_interval)) {
            reported_ = now;
            const long long units = finished_ * step_;
            on_progress_(units, whole_so_far(units, total_units_));
        }
    }

    // Records the first exception and signals all workers to stop.
    void fail(std::exception_ptr error) {
        const std::lock_guard lock(mutex_);
        if (!failure_) {
            failure_ = std::move(error);
        }
        stop_ = true;
    }

    // True once a worker has recorded a failure.
    const std::atomic<bool>& stopping() const { return stop_; }

    std::exception_ptr failure() const {
        const std::lock_guard lock(mutex_);
        return failure_;
    }

    // Transfers collected per-pair scores once all workers have joined.
    std::vector<std::vector<double>> take() { return std::move(by_pair_); }

private:
    const int step_;
    const long long total_units_;
    const ProgressCallback on_progress_;
    mutable std::mutex mutex_;
    std::vector<std::vector<double>> by_pair_;
    long long finished_ = 0;
    std::exception_ptr failure_;
    std::atomic<bool> stop_{false};
    std::chrono::steady_clock::time_point reported_{};
};

}  // namespace

// ----------------------------------------------------------------- Public API

InAppSchedule in_app_schedule(int width, int height, const std::vector<std::string>& metrics, unsigned cores,
                              std::optional<unsigned long long> free_memory, std::size_t pairs) {
    const std::size_t task_cores = std::max(1u, cores);
    // Structural kernels parallelize across frames, with no internal thread pool.
    const bool structural = !metrics.empty() && std::ranges::all_of(metrics, [](const auto& key) {
        return scorer_of(key) == MetricScorer::structural_cpu;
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
                if (scorer_of(metric) == MetricScorer::structural_cpu) {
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

namespace {

// Cap FFmpeg decoder threads at 8: its default (up to 16) allocates ~50 MB/thread at 4K
// while CPU perceptual scoring is far slower than 8 decode threads.
constexpr const char* decoder_threads = "8";

// Cap muxer queue at 1 packet (default 8 wastes ~400 MB at 4K) because the app's
// StreamReader pipe already buffers `read_ahead_pairs` ahead.
constexpr const char* muxer_queue_packets = "1";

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

namespace {

// Returns the shared subsampling step for `keys`, or throws if they differ.
int common_step(const PerceptualRequest& request, const std::vector<std::string>& keys) {
    std::set<int> steps;
    for (const std::string& key : keys) {
        steps.insert(request.step_of(key));
    }
    if (steps.size() != 1) {
        throw PerceptualRunError("Perceptual metrics in one task must use the same frame coverage.");
    }
    return *steps.begin();
}

// Formats a video's color tags for unsupported-color error messages.
std::string colour_tags_text(const VideoInfo& video) {
    const auto tag = [](const std::string& value) { return value.empty() ? std::string("untagged") : value; };
    return "matrix " + tag(video.color_space) + ", transfer " + tag(video.color_transfer) + ", primaries " +
           tag(video.color_primaries) + ", range " + tag(video.color_range);
}

// Resolves color spaces for both videos (borrowing tags from the peer when untagged).
// Throws PerceptualRunError if either video has unsupported color tags, matching Vship.
std::pair<VideoColour, VideoColour> scored_colours(const VideoInfo& source, const VideoInfo& distorted) {
    const auto [source_read, distorted_read] = with_shared_colours(source, distorted);
    const std::optional<VideoColour> source_colour = colour_of(source_read);
    const std::optional<VideoColour> distorted_colour = colour_of(distorted_read);
    if (source_colour && distorted_colour) {
        return {*source_colour, *distorted_colour};
    }
    const auto named = [](const VideoInfo& video, const VideoInfo& read) {
        return platform::path_text(video.path.filename()) + " (" + colour_tags_text(read) + ")";
    };
    std::string refused;
    if (!source_colour) refused = named(source, source_read);
    if (!distorted_colour) refused += (refused.empty() ? "" : " and ") + named(distorted, distorted_read);
    throw PerceptualRunError("SSIMULACRA2 and Butteraugli do not support the colors of " + refused + ".");
}

// ------------------------------------------------- In-process CPU scoring

// Pairs read from the pipes beyond those being scored; FFmpeg waits when they are there.
constexpr std::size_t read_ahead_pairs = 2;

// Byte size of one rgb48le frame (6 bytes per pixel).
std::size_t rgb48_bytes(int width, int height) {
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 6;
}

using StructuralSetup = std::shared_future<std::unique_ptr<StructuralGpu>>;
void keep_structural(ScoreBook& book, const std::vector<std::string>& keys, long long number,
                     const StructuralScores& result) {
    std::vector<double> values;
    values.reserve(keys.size());
    for (const auto& key : keys)
        values.push_back(key == "3ssim"      ? result.three
                         : key == "hdr_psnr" ? result.psnr
                         : key == "hdr_ssim" ? result.ssim
                                             : result.multi);
    if (!number)
        logger.mark("Structural frame zero scored");
    book.keep(number, std::move(values));
}

// Configuration for an in-process CPU perceptual scoring pass.
struct InAppScoring {
    const std::vector<std::string>& keys;
    VideoColour source_colour;
    VideoColour distorted_colour;
    int width;
    int height;
    InAppSchedule schedule;
    const StructuralSetup* gpu = nullptr;
    std::optional<StructuralOptions> borrowed;
    bool gray = false;
    // A worker keeps its pair in the readers' buffers while it scores. The GPU's takes a copy: its second pair is read
    // while the GPU initializes.
    std::size_t reader_frames() const { return gpu ? 2 : schedule.workers + (borrowed ? 1 : read_ahead_pairs); }
};

// Pulls paired RGB48 or gray16 frames from two FFmpeg pipes and scores them across
// `scoring.schedule.workers` threads using CpuPairScorer. Stops both pipes on failure.
class InAppPairs {
public:
    // Starts both pipe readers and spawns worker threads.
    InAppPairs(const InAppScoring& scoring, ScoreBook& book)
        : scoring_(scoring),
          book_(book),
          frame_bytes_(rgb48_bytes(scoring.width, scoring.height) / (scoring.gray ? 3 : 1)),
          test_("perceptual-test", frame_bytes_, StreamReader::Framing::raw, scoring.reader_frames()),
          source_("perceptual-source", frame_bytes_, StreamReader::Framing::raw, scoring.reader_frames()) {
        test_.start();
        source_.start();
        try {
            for (std::size_t worker = 0; worker < scoring.schedule.workers; ++worker) {
                workers_.emplace_back([this] { work(); });
            }
        } catch (...) {
            fail(std::current_exception());  // thread spawn failed: stop pipes and existing workers
        }
    }

    // Cleanup guard if an exception escapes before finish().
    ~InAppPairs() {
        stop_pipes();
        join_workers();
    }

    InAppPairs(const InAppPairs&) = delete;
    InAppPairs& operator=(const InAppPairs&) = delete;

    // Pipe paths written to by command 0 (distorted) and command 1 (source).
    const std::string& test_pipe() const { return test_.path(); }
    const std::string& source_pipe() const { return source_.path(); }

    // Returns inherited pipe writer descriptors for run_ffmpeg_pair().
    std::vector<int> take_descriptors(std::size_t command) {
        const int writer = reader(command).take_writer();
        return writer >= 0 ? std::vector<int>{writer} : std::vector<int>{};
    }

    // True if the app intentionally closed command's pipe before EOF (e.g. shorter peer ended).
    bool closed_by_app(std::size_t command) { return reader(command).stopped_while_reading(); }

    // Joins workers and pipe readers after both FFmpeg processes exit; returns any
    // framing/truncation error from the pipes.
    std::exception_ptr finish(bool ffmpeg_succeeded) {
        if (ffmpeg_succeeded) {
            test_.ffmpeg_ended();
            source_.ffmpeg_ended();
        } else {
            stop_pipes();
        }
        join_workers();
        std::exception_ptr error;
        for (StreamReader* stream : {&test_, &source_}) {
            try {
                stream->join();
            } catch (...) {
                if (!error) {
                    error = std::current_exception();
                }
            }
        }
        return error;
    }

    // Total number of frame pairs dispatched to workers.
    long long pairs() const { return handed_; }

private:
    StreamReader& reader(std::size_t command) { return command == 0 ? test_ : source_; }

    static const std::uint16_t* samples_of(const std::vector<std::uint8_t>& frame) {
        return reinterpret_cast<const std::uint16_t*>(frame.data());
    }

    // The GPU queue has one owner and returns results in submission order.
    // Drain once even for an odd length or a one-frame comparison.
    void work_gpu() {
        StructuralGpu* gpu = nullptr;
        long long completed = 0;
        while (!book_.stopping()) {
            std::vector<std::uint8_t>* test_frame = nullptr;
            std::vector<std::uint8_t>* source_frame = nullptr;
            if (!take_pair(test_frame, source_frame))
                break;
            if (!handed_)
                logger.mark("Structural first decoded pair ready");
            ++handed_;
            // Decoder launch and the first two pipe reads overlap Vulkan
            // device creation. Only this worker ever submits to the queue.
            if (!gpu)
                gpu = scoring_.gpu->get().get();
            auto result = gpu->push(source_frame->data(), test_frame->data());
            test_.release(test_frame);
            source_.release(source_frame);
            if (result)
                keep_structural(book_, scoring_.keys, completed++, *result);
        }
        if (gpu) {
            if (auto last = gpu->drain())
                keep_structural(book_, scoring_.keys, completed++, *last);
        }
        if (completed != handed_)
            throw PerceptualRunError("Incomplete structural GPU scores");
    }

    void work() {
        StructuralScratch scratch;
        std::optional<CpuPairScorer> scorer;
        try {
            if (scoring_.gpu)
                return work_gpu();
            if (!scoring_.borrowed)
                scorer.emplace(scoring_.keys, scoring_.source_colour, scoring_.distorted_colour, scoring_.width,
                               scoring_.height, scoring_.schedule.threads);
        } catch (...) {
            fail(std::current_exception());
            return;
        }
        while (!book_.stopping()) {
            std::vector<std::uint8_t>* test_frame = nullptr;
            std::vector<std::uint8_t>* source_frame = nullptr;
            long long number = 0;
            {
                const std::lock_guard lock(pairs_mutex_);
                if (ended_ || !take_pair(test_frame, source_frame)) {
                    return;
                }
                if (!handed_ && scoring_.borrowed)
                    logger.mark("Structural first decoded pair ready");
                number = handed_++;
            }
            // The pair stays in the readers' buffers until it is scored; they read on into the others. After a failure
            // it is not given back: fail() stops the readers.
            const auto give_back = [&] {
                test_.release(test_frame);
                source_.release(source_frame);
            };
            try {
                if (scoring_.borrowed) {
                    const auto result = structural_rgb48(*scoring_.borrowed, source_frame->data(), test_frame->data(),
                                                         scoring_.width, scoring_.height, scratch);
                    give_back();
                    keep_structural(book_, scoring_.keys, number, result);
                } else {
                    std::vector<double> scores = scorer->score(samples_of(*source_frame), samples_of(*test_frame));
                    give_back();
                    book_.keep(number, std::move(scores));
                }
            } catch (...) {
                fail(std::current_exception());
                return;
            }
        }
    }

    // Pulls the next matched pair (multi-worker callers hold pairs_mutex_); returns false when either stream
    // ends (draining the remaining stream so FFmpeg exits cleanly).
    bool take_pair(std::vector<std::uint8_t>*& test_frame, std::vector<std::uint8_t>*& source_frame) {
        try {
            test_frame = test_.pull();
            source_frame = test_frame != nullptr ? source_.pull() : nullptr;
        } catch (const std::exception&) {
            source_frame = nullptr;
        }
        if (source_frame == nullptr) {
            if (test_frame != nullptr) {
                test_.release(test_frame);
            }
            ended_ = true;
            test_.drop_rest();
            source_.drop_rest();
            return false;
        }
        return true;
    }

    // Records the first worker failure and closes both pipes to stop FFmpeg and workers.
    void fail(std::exception_ptr error) {
        book_.fail(std::move(error));
        stop_pipes();
    }

    void stop_pipes() {
        test_.stop();
        source_.stop();
    }

    void join_workers() {
        for (std::thread& worker : workers_) {
            if (worker.joinable()) {
                worker.join();
            }
        }
    }

    const InAppScoring& scoring_;
    ScoreBook& book_;
    const std::size_t frame_bytes_;
    StreamReader test_;
    StreamReader source_;
    std::mutex pairs_mutex_;
    bool ended_ = false;                // set once either video reaches EOF
    std::atomic<long long> handed_{0};  // pairs dispatched to workers
    std::vector<std::thread> workers_;  // declared last so threads join before members destroy
};

// Runs the two FFmpeg extraction commands and scores all pairs in-process.
// Retries once on transient Windows pipe write refusal (refused_frame_write).
// Throws Cancelled, VideoSizeChanged, or PerceptualRunError.
std::vector<std::vector<double>> score_in_app(
    const InAppScoring& scoring,
    const std::function<std::vector<std::vector<std::string>>(const std::string&, const std::string&)>& make_commands,
    const std::vector<std::filesystem::path>& videos, const std::function<std::unique_ptr<ScoreBook>()>& new_book,
    const std::filesystem::path& folder, const StatusCallback& on_status, const CancelToken& cancel) {
    for (bool retried = false;; retried = true) {
        const std::unique_ptr<ScoreBook> book = new_book();  // fresh progress book on retry
        InAppPairs pairs(scoring, *book);
        FfmpegOutcome outcome;
        try {
            const std::vector<std::vector<std::string>> commands =
                make_commands(pairs.test_pipe(), pairs.source_pipe());
            for (const std::vector<std::string>& command : commands) {
                logger.info("FFmpeg: " + python_list2cmdline(command));
            }
            outcome = run_ffmpeg_pair(
                commands, videos, [&pairs](std::size_t command) { return pairs.take_descriptors(command); },
                [&pairs](std::size_t command) { return pairs.closed_by_app(command); }, 0, nullptr, cancel, folder);
        } catch (const platform::ProcessError& error) {
            throw PerceptualRunError(std::string("FFmpeg could not be started: ") + error.what());
        }
        const bool succeeded = outcome.exit_code == 0;
        const std::exception_ptr stream_error = pairs.finish(succeeded);
        const auto ffmpeg_errors = [&outcome] {
            return last_characters(python_strip(as_text(error_lines_of(outcome.errors))), 2000);
        };
        // A worker failure closed the pipes and killed FFmpeg, so report it first.
        if (const std::exception_ptr failure = book->failure()) {
            std::rethrow_exception(failure);
        }
        if (!succeeded) {
            if (!retried && refused_frame_write(outcome.exit_code, outcome.errors)) {
                const std::string why = "FFmpeg's write into the app's pipe was refused; the frames are made again";
                logger.warning(why);
                if (on_status) {
                    on_status({.text = why, .restart = Restart::read_problem});
                }
                continue;
            }
            // Ignore truncated pipe frames when FFmpeg itself failed.
            throw PerceptualRunError("FFmpeg could not prepare lossless perceptual-metric frames.", ffmpeg_errors());
        }
        if (stream_error) {
            throw PerceptualRunError("FFmpeg's frames could not be read: " + message_of(stream_error),
                                     ffmpeg_errors());
        }
        if (pairs.pairs() == 0) {
            throw PerceptualRunError("FFmpeg produced no frame pairs for perceptual metrics.", ffmpeg_errors());
        }
        return book->take();
    }
}

}  // namespace

MetricResultSet cpu_results(const std::vector<std::string>& keys, const std::vector<std::vector<double>>& by_pair,
                            int step, double fps, bool hdr, const FrameRange& range,
                            const std::optional<std::pair<int, int>>& resample_via, bool gpu, bool native) {
    const auto total = static_cast<long long>(by_pair.size());
    std::vector<int> frames;
    std::vector<double> times;
    std::vector<std::size_t> kept;  // pair indices falling within [range.start, ...)
    for (long long index = 0; index < total; ++index) {
        const long long frame = range.decode_start + index * step;
        if (frame < range.start) {
            continue;  // pre-range frame decoded only to align the subsampling grid
        }
        frames.push_back(static_cast<int>(frame));
        times.push_back(static_cast<double>(frame) / std::max(fps, 1.0));
        kept.push_back(static_cast<std::size_t>(index));
    }
    MetricResultSet results;
    for (std::size_t position = 0; position < keys.size(); ++position) {
        const std::string& key = keys[position];
        std::vector<float> values;
        for (const std::size_t pair : kept) {
            values.push_back(static_cast<float>(by_pair[pair][position]));
        }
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
        const bool structural = scorer_of(key) == MetricScorer::structural_cpu;
        if (structural) {
            const auto format = key == "3ssim" ? (native ? "Y" : "gray16le") : (native ? "YUV420" : "rgb48le");
            parameters["intermediate"] = nlohmann::json(format).dump();
        }
        const auto version = key == "3ssim" ? "structural-v2" : "structural-v1";
        MetricProvenance provenance{key,
                                    structural ? version : std::string(in_app_scoring_version),
                                    gpu ? "gpu" : "cpu",
                                    gpu          ? score_identity::structural_gpu(key)
                                    : structural ? score_identity::structural_cpu(key)
                                                 : score_identity::libjxl_cpu(key),
                                    std::move(parameters),
                                    build_stamp()};
        mark_range(provenance, range);
        results.add(FrameMetricResult{key, frames, times, std::move(values), std::move(provenance)});
    }
    return results;
}

namespace {

// Logs and records a GPU feed failure before retrying the pass with FFmpeg software decoding.
void report_gpu_feed_failed(const GpuFeedFailed& error, const VideoInfo& source, const VideoInfo& distorted,
                            const HardwareDecoding& fed, const StatusCallback& on_status) {
    if (error.kind() == DecodeFailure::timestamps_repeat) {
        refuse_app_decoding(source.path, distorted.path, on_status);  // skip app decoding in later passes too
    }
    if (!error.gpu_decoder()) {
        // Startup or container read failure (not a GPU decoder fault): log per video.
        for (const auto& [info, accel] : {std::pair{&distorted, fed.distorted}, std::pair{&source, fed.source}}) {
            if (accel) {
                logger.info(platform::path_text(info->path.filename()) +
                            ": decoded by FFmpeg, not the GPU's decoder (" + error.what() + ")");
            }
        }
        return;
    }
    fall_back_to_ffmpeg(error, "The GPU's decoder failed for perceptual metrics", logger, on_status);
    if (!gpu_decoding_distrusted()) {
        distrust_failed_decoder(error, on_status);  // feed process crashed before marking decoder distrusted
    }
}

// Each worker holds at most one picture from each decoder. Software frames
// stay borrowed until scoring ends. Hardware downloads reuse the worker's
// two native-size buffers and release the decoder slots immediately.
static std::vector<std::vector<double>> score_cpu_planes(GpuFrameStream& a, GpuFrameStream& b,
                                                         const std::vector<std::string>& keys, const FrameRange& range,
                                                         int step, long long total_units,
                                                         const ProgressCallback& on_progress, const CancelToken& cancel,
                                                         StructuralOptions config, std::array<StructuralYuv, 2> layout,
                                                         std::size_t width, std::size_t height, std::size_t workers) {
    ScoreBook book(step, total_units, on_progress);
    std::mutex input, down_a, down_b;
    long long number = 0;
    bool ended = false;
    auto skipA = source_frames(range).decode_start, skipB = test_frames(range).decode_start;
    struct PinnedBuffer {
        GpuFrameStream* owner = nullptr;
        std::mutex* lock = nullptr;
        std::unique_ptr<std::uint8_t[]> data;
        bool pinned = false;
        void ensure(GpuFrameStream& stream, std::mutex& stream_lock, std::size_t bytes) {
            if (!data) {
                data = std::make_unique_for_overwrite<std::uint8_t[]>(bytes);
                owner = &stream;
                lock = &stream_lock;
                pinned = stream.pin(data.get(), bytes);
            }
        }
        ~PinnedBuffer() {
            if (pinned && owner && lock && data) {
                const std::lock_guard guard(*lock);
                owner->unpin(data.get());
            }
        }
    };
    const auto get = [&](GpuFrameStream& decoder, std::mutex& down_mutex, int slot, StructuralYuv& frame,
                         PinnedBuffer& buf) {
        if (decoder.gives_planes()) {
            const auto planes = decoder.slot_planes(slot);
            for (std::size_t p = 0; p < (config.luma_only() ? 1u : 3u); ++p) {
                frame.data[p] = planes[p].data;
                frame.pitch[p] = planes[p].stride;
            }
        } else {
            const auto pitch = width * (frame.wide ? 2 : 1);
            const auto y = pitch * height;
            const auto bytes = config.luma_only() ? y : y + y / 2;
            {
                const std::lock_guard down_lock(down_mutex);
                buf.ensure(decoder, down_mutex, bytes);
                decoder.download(slot, {buf.data.get(), bytes});
                decoder.release(slot);
            }
            frame.data[0] = buf.data.get();
            if (!config.luma_only()) {
                frame.data[1] = buf.data.get() + y;
                frame.data[2] = buf.data.get() + y + y / 4;
            }
            const auto stride = static_cast<std::ptrdiff_t>(pitch);
            frame.pitch = {stride, stride / 2, stride / 2};
        }
    };
    auto run = [&, layout, config]() mutable {
        try {
            StructuralScratch scratch;
            PinnedBuffer leftData, rightData;
            while (!book.stopping()) {
                std::unique_lock lock(input);
                if (ended || book.stopping() ||
                    (range.decode_end && number * step >= *range.decode_end - range.decode_start))
                    return;
                if ((skipA && !a.skip(skipA, cancel)) || (skipB && !b.skip(skipB, cancel))) {
                    ended = true;
                    return;
                }
                skipA = skipB = step - 1;
                auto left = a.next(cancel);
                if (!left) {
                    ended = true;
                    return;
                }
                auto right = b.next(cancel);
                if (!right) {
                    a.release(left->slot);
                    ended = true;
                    return;
                }
                const auto index = number++;
                if (!index)
                    logger.mark("Structural first decoded pair ready");
                if (a.gives_planes())
                    get(a, down_a, left->slot, layout[0], leftData);
                if (b.gives_planes())
                    get(b, down_b, right->slot, layout[1], rightData);
                lock.unlock();
                if (!a.gives_planes())
                    get(a, down_a, left->slot, layout[0], leftData);
                if (!b.gives_planes())
                    get(b, down_b, right->slot, layout[1], rightData);
                const auto result = structural_yuv420(config, layout, width, height, scratch);
                if (a.gives_planes())
                    a.release(left->slot);
                if (b.gives_planes())
                    b.release(right->slot);
                keep_structural(book, keys, index, result);
            }
        } catch (...) {
            book.fail(std::current_exception());
        }
    };
    logger.info("Structural CPU native YUV420: " + a.backend() + " / " + b.backend() + ", " + std::to_string(workers) +
                " workers");
    a.start();
    b.start();
    {
        std::vector<std::jthread> threads;
        for (std::size_t i = 1; i < workers; ++i)
            threads.emplace_back(run);
        run();
    }
    if (auto failure = book.failure())
        std::rethrow_exception(failure);
    return book.take();
}

// The streams stay open until the scorer has released both imported buffers.
static std::vector<std::vector<double>> score_planes(GpuFrameStream& a, GpuFrameStream& b,
                                                     std::future<std::unique_ptr<StructuralGpu>>& setup,
                                                     const std::vector<std::string>& keys, const FrameRange& range,
                                                     int step, long long total_units,
                                                     const ProgressCallback& on_progress, const CancelToken& cancel) {
    ScoreBook book(step, total_units, on_progress);
    long long count = 0, completed = 0;
    std::unique_ptr<StructuralGpu> scorer;
    auto skipA = source_frames(range).decode_start, skipB = test_frames(range).decode_start;
    // With full-rate, phase-aligned inputs both FIFO pools advance in lockstep.
    // Keep the copy path when skipping could exhaust or desynchronize the slots.
    const bool direct = step == 1 && (skipA & 1) == (skipB & 1) && a.accepts_output_slots() && b.accepts_output_slots();
    if (direct) {
        scorer = setup.get();
        scorer->bind(a, b, true);
    }
    a.start();
    b.start();
    int held = -1;
    for (auto at = range.decode_start; !range.decode_end || at < *range.decode_end; at += step) {
        if ((skipA && !a.skip(skipA, cancel)) || (skipB && !b.skip(skipB, cancel)))
            break;
        skipA = skipB = step - 1;
        auto left = a.next(cancel);
        if (!left)
            break;
        auto right = b.next(cancel);
        if (!right) {
            a.release(left->slot);
            break;
        }
        if (!count) {
            logger.mark("Structural first decoded pair ready");
            if (!direct) {
                scorer = setup.get();
                scorer->bind(a, b);
            }
            logger.info("Structural Vulkan scoring on " + scorer->name() + " for " + join(keys, ", "));
        }
        auto result = scorer->push_planes(left->slot, right->slot);
        if (direct) {
            // push_planes waited for the preceding fence. Only that pair
            // can be returned to the decoder while this submission runs.
            if (held >= 0) {
                a.release(held);
                b.release(held);
            }
            held = left->slot;
        } else {
            a.release(left->slot);
            b.release(right->slot);
        }
        ++count;
        if (result)
            keep_structural(book, keys, completed++, *result);
    }
    if (scorer) {
        if (auto result = scorer->drain())
            keep_structural(book, keys, completed++, *result);
        if (held >= 0) {
            a.release(held);
            b.release(held);
        }
        if (completed != count)
            throw PerceptualRunError("Incomplete structural plane scores");
        return book.take();
    }
    return {};
}

// Runs a CPU perceptual task in-process using pre-resolved `crops` and optional `gpu_feed`.
PerceptualTaskOutput score_cpu_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                    const CropPair& crops, HardwareDecoding gpu_feed,
                                    const ProgressCallback& on_progress, const StatusCallback& on_status,
                                    const CancelToken& cancel) {
    const VideoInfo& source = request.source;
    VmafOptions options = request.options;
    const int step = common_step(request, keys);
    const auto& [source_crop, distorted_crop] = crops;
    const VideoInfo distorted = with_resample_test_video(request, source_crop).distorted;
    const FrameRange range = cpu_range(options, source, step);
    for (const auto& [video, seek, own, fed] :
         {std::tuple{&source, &options.range_seeks.source, source_frames(range), &gpu_feed.source},
          std::tuple{&distorted, &options.range_seeks.distorted, test_frames(range), &gpu_feed.distorted}}) {
        *seek = ffmpeg_range_seek(*video, own.decode_start, request.environment.ffmpeg, request.environment.ffprobe,
                                  cancel);
        if (*seek) {
            // Disable GPU feed when FFmpeg can seek to a late range; feeds always decode from frame 0.
            fed->reset();
        }
    }
    const bool structural_only =
        std::ranges::all_of(keys, [](const auto& k) { return scorer_of(k) == MetricScorer::structural_cpu; });
    const bool use_vulkan = options.structural_on_gpu && structural_only;
    const bool borrow = structural_only && !use_vulkan;
    const auto* progress_text = use_vulkan ? "Calculating perceptual metrics on the GPU as frames are extracted"
                                           : "Calculating perceptual metrics on the CPU as frames are extracted";
    const long long expected = expected_frames(source, distorted, range);
    const long long total_units = std::max(1LL, (expected + step - 1) / step) * step;
    if (on_status) {
        on_status(decoding_status(progress_text, gpu_feed, Restart::none, "\xE2\x80\xA6"));
    }
    const auto [width, height] =
        compared_dimensions(source, distorted, options.scale_direction, source_crop, distorted_crop);
    // Subtract RGB pipe buffers and GPU feed frame pools (up to 3 B/px for 4:2:0, 6 B/px for 4:4:4)
    // from available RAM before sizing worker count.
    std::optional<unsigned long long> free_memory = platform::available_memory();
    // The CPU worker estimate already includes one pair per worker.
    unsigned long long pipes = 2 * (borrow ? 1 : read_ahead_pairs) * rgb48_bytes(width, height);
    for (const auto& [info, accel] : {std::pair{&source, gpu_feed.source}, std::pair{&distorted, gpu_feed.distorted}}) {
        if (accel) {
            const unsigned long long pixel_bytes = downloads_from_gpu(info->pix_fmt, info->width, info->height) ? 3 : 6;
            pipes += gpu_feed_pictures * pixel_bytes * static_cast<unsigned long long>(info->width) *
                     static_cast<unsigned long long>(info->height);
        }
    }
    if (free_memory) {
        *free_memory = *free_memory > pipes ? *free_memory - pipes : 0;
    }
    StructuralSetup gpu;
    const auto [source_colour, distorted_colour] = scored_colours(source, distorted);
    const auto has = [&](std::string_view key) { return std::ranges::find(keys, key) != keys.end(); };
    StructuralOptions config{has("3ssim"),           has("hdr_psnr"),         has("hdr_ssim"),
                             has("hdr_ms_ssim"),     source_colour.primaries, source_colour.matrix,
                             distorted_colour.matrix};
    std::vector<std::vector<double>> by_pair;
    // Consume native decoder planes only when no resampling or geometry change is required.
    // Keep FFmpeg's existing path for other chroma locations and color matrices.
    const auto eligible = [&](const VideoInfo& info, const VideoColour& color, const std::optional<CropBox>& crop) {
        return content_size(info, crop) == Size{width, height} && !info.marked_interlaced() && !info.resample_via &&
               (info.pix_fmt == "yuv420p" || info.pix_fmt == "yuv420p10le") &&
               (info.chroma_location == "left" || info.chroma_location == "center" || info.chroma_location.empty() ||
                info.chroma_location == "unspecified") &&
               (color.matrix == 9 || color.matrix == 1 || color.matrix == 5 || color.matrix == 6);
    };
    const bool software = borrow && !options.gpu_decode && !options.range_seeks.source &&
                          !options.range_seeks.distorted && !source.scaled_to && !distorted.scaled_to &&
                          !fed_to_ffmpeg(source) && !fed_to_ffmpeg(distorted);
    if (structural_only && ((gpu_feed.source && gpu_feed.distorted) || software) && width % 8 == 0 && height % 2 == 0 &&
        height >= 16 && eligible(source, source_colour, source_crop) &&
        eligible(distorted, distorted_colour, distorted_crop) &&
        (!software || (app_decoders(source, distorted, gpu_feed) &&
                       !packets_repeat_timestamps(request.environment.ffprobe, source, distorted)))) {
        try {
            const auto first =
                software ? std::optional(std::string(software_decoder)) : gpu_feed_decoder(source, gpu_feed.source);
            const auto second = software ? std::optional(std::string(software_decoder))
                                         : gpu_feed_decoder(distorted, gpu_feed.distorted);
            if (!first || !second)
                throw PerceptualRunError("No matching in-app decoder");
            const auto workers =
                use_vulkan ? std::size_t{1}
                           : std::min<std::size_t>(
                                 static_cast<std::size_t>(total_units / step),
                                 in_app_schedule(width, height, keys, platform::logical_cores(), free_memory).workers);
            const bool two_slots = use_vulkan && step == 1 && *first == nvidia_decoder && *second == nvidia_decoder &&
                                   range.leads.shift() % 2 == 0;
            const auto open = [&](const VideoInfo& info, const std::optional<CropBox>& crop,
                                  const std::string& backend) {
                auto plan = plan_decode(info, crop, 6, config.luma_only(), std::nullopt, std::string(default_scaler),
                                        !config.luma_only());
                const auto y = static_cast<std::size_t>(width) * height * (info.pix_fmt == "yuv420p" ? 1 : 2);
                const auto bytes = config.luma_only() ? y : y + y / 2;
                if (plan.crop_w != width || plan.crop_h != height || plan.frame_bytes() != bytes || plan.software_only)
                    throw PerceptualRunError("Unexpected native plane layout");
                auto stream = std::make_unique<GpuFrameStream>(
                    info, plan, 0,
                    two_slots  ? 2
                    : software ? static_cast<int>(workers + 1)
                               : 6,
                    backend, request.environment.ffmpeg, request.environment.ffprobe,
                    borrow && backend == nvidia_decoder, std::nullopt, two_slots);
                return stream;
            };
            if (borrow) {
                auto a = open(source, source_crop, *first);
                auto b = open(distorted, distorted_crop, *second);
                std::array<StructuralYuv, 2> layout{};
                layout[0].wide = source.pix_fmt == "yuv420p10le";
                layout[0].full = source_colour.full_range;
                layout[0].matrix = source_colour.matrix;
                layout[1].wide = distorted.pix_fmt == "yuv420p10le";
                layout[1].full = distorted_colour.full_range;
                layout[1].matrix = distorted_colour.matrix;
                by_pair = score_cpu_planes(*a, *b, keys, range, step, total_units, on_progress, cancel, config, layout,
                                           width, height, workers);
            } else {
                // Compile the pipelines while the decoders open. Only bind shared
                // allocations after both decoders have accepted the input.
                const bool resident = *first == nvidia_decoder && *second == nvidia_decoder;
                auto setup = std::async(std::launch::async, [&] {
                    return std::make_unique<StructuralGpu>(
                        -1, static_cast<unsigned>(width), static_cast<unsigned>(height), config,
                        StructuralUpload::direct, false, StructuralKernel::automatic,
                        StructuralInput{resident, source.pix_fmt == "yuv420p" ? 8u : 10u, source_colour.full_range},
                        StructuralInput{resident, distorted.pix_fmt == "yuv420p" ? 8u : 10u,
                                        distorted_colour.full_range});
                });
                auto a = open(source, source_crop, *first);
                auto b = open(distorted, distorted_crop, *second);
                by_pair = score_planes(*a, *b, setup, keys, range, step, total_units, on_progress, cancel);
            }
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception& error) {
            if (cancel.cancelled() || ends_the_run(error))
                throw;
            logger.warning(std::string("Structural native planes unavailable, retrying with FFmpeg: ") + error.what());
        }
    }
    const bool hdr = source_colour.hdr() || distorted_colour.hdr();
    const bool native = !by_pair.empty();
    if (native && config.three)
        logger.info(config.luma_only() ? "3-SSIM: luma-only decoder output" : "3-SSIM: shared native luma");
    if (by_pair.empty()) {
        // An RGB-only pass would discard the original luma through channel
        // clipping. Split only when native shared scoring was unavailable.
        if (config.three && keys.size() > 1) {
            auto other = keys;
            std::erase(other, "3ssim");
            PartsInSequence passes(on_progress, 2);
            auto result = score_cpu_task(request, other, crops, gpu_feed, passes.next(), on_status, cancel);
            auto luma = score_cpu_task(request, {"3ssim"}, crops, gpu_feed, passes.next(), on_status, cancel);
            result.metrics.add_all(luma.metrics);
            result.failures.insert(result.failures.end(), luma.failures.begin(), luma.failures.end());
            return result;
        }
        config.gray16 = config.three;
        if (use_vulkan) {
            // The estimate includes a spare RGB pair for overlapping uploads.
            // Leave room for the decoder and OS before enabling a second slot.
            const bool tight = free_memory && *free_memory < 2ull * rgb48_bytes(width, height) + (256ull << 20);
            gpu = std::async(std::launch::async, [width, height, config, tight, metrics = join(keys, ", ")] {
                      auto scorer = std::make_unique<StructuralGpu>(
                          -1, static_cast<unsigned>(width), static_cast<unsigned>(height), config,
                          tight ? StructuralUpload::direct : StructuralUpload::automatic);
                      logger.info("Structural Vulkan scoring on " + scorer->name() + " for " + metrics);
                      return scorer;
                  }).share();
        }
        const InAppSchedule schedule =
            use_vulkan ? InAppSchedule{1, 1}
                       : in_app_schedule(width, height, keys, platform::logical_cores(), free_memory,
                                         static_cast<std::size_t>(std::max<long long>(1, total_units / step)));
        if (!use_vulkan)
            logger.info(join(keys, " and ") + ": " + std::to_string(schedule.workers) + " frame pair" +
                        (schedule.workers == 1 ? "" : "s") + " at a time, on " + std::to_string(schedule.threads) +
                        " threads each");
        const InAppScoring scoring{keys,
                                   source_colour,
                                   distorted_colour,
                                   width,
                                   height,
                                   schedule,
                                   use_vulkan ? &gpu : nullptr,
                                   borrow ? std::optional(config) : std::nullopt,
                                   config.gray16};

        const auto new_book = [&] { return std::make_unique<ScoreBook>(step, total_units, on_progress); };

        // Retry once if vvdec-vulkan or a GPU decoder feed fails (falling back to software decode).
        for (bool again = true; again;) {
            again = false;
            try {
                // Declared before FFmpeg runs so feed processes outlive FFmpeg.
                PairFeeds feeds(&source, &distorted, request.environment.ffmpeg, request.environment.ffprobe, cancel,
                                vvdec_wanted(options.gpu_decode, options.vvc_on_gpu), on_status, gpu_feed);
                const auto fed_input = [](const PictureFeed* feed) {
                    return feed != nullptr ? std::optional(feed->input_arguments()) : std::nullopt;
                };
                try {
                    // Per-task scratch directory for FFmpeg, cleaned up on scope exit.
                    const TempFolder folder = TempFolder::make<PerceptualRunError>(
                        "videometricslab-perceptual-", "A folder for the frame pictures could not be made.");
                    by_pair = score_in_app(
                        scoring,
                        [&](const std::string& test_pipe, const std::string& source_pipe) {
                            return rgb_stream_commands(request.environment.ffmpeg, source, distorted, options,
                                                       source_crop, distorted_crop, step, test_pipe, source_pipe,
                                                       fed_input(feeds.distorted()), fed_input(feeds.source()),
                                                       config.gray16);
                        },
                        {distorted.path, source.path}, new_book, folder.path(), on_status, cancel);
                } catch (const Cancelled&) {
                    throw;
                } catch (...) {
                    feeds.finish();  // surface feed failure as the root cause if one occurred
                    throw;
                }
                feeds.finish();  // fail if a fed stream ended prematurely
            } catch (const VvdecFeedFailed& error) {
                report_vvdec_feed_failed(error, on_status);
                again = true;
            } catch (const GpuFeedFailed& error) {
                report_gpu_feed_failed(error, source, distorted, gpu_feed, on_status);
                gpu_feed = {};
                again = true;
                if (on_status) {
                    on_status(decoding_status(progress_text, gpu_feed, Restart::other_decoder, "\xE2\x80\xA6"));
                }
            }
        }
    }
    const auto total = static_cast<long long>(by_pair.size());
    if (const std::optional<std::string> short_reason = short_of_its_videos(
            expected, total * step, range.decode_start, source.fps, step, range,
            compares_to_the_end(options, source, distorted), source, &distorted, request.environment.ffprobe, cancel)) {
        if (options.range_seeks.source || options.range_seeks.distorted) {
            // Retry from frame 0 without seeking to confirm whether the video is truly truncated.
            turn_off_range_seek(*short_reason);
            if (on_status) {
                on_status(decoding_again_status(*short_reason));
            }
            return score_cpu_task(request, keys, crops, gpu_feed, on_progress, on_status, cancel);
        }
        throw ComparisonCutShortError(*short_reason);
    }
    if (on_progress) {
        on_progress(total * step, total * step);
    }
    MetricResultSet results =
        cpu_results(keys, by_pair, step, source.fps, hdr, range, distorted.resample_via, use_vulkan, native);
    const long long compared = static_cast<long long>(results.frame(keys.front())->frame.size()) * step;
    return PerceptualTaskOutput{std::move(results), source_crop, distorted_crop, compared, {}};
}

// Selects which videos in a CPU perceptual pass should be decoded via GPU feeds (grain_feed.h).
// Re-evaluated per pass so a GPU decoder distrusted by an earlier pass is not reused.
HardwareDecoding gpu_feeds(const PerceptualRequest& request, const StatusCallback& on_status) {
    const VideoInfo& source = request.source;
    const VideoInfo& distorted = request.distorted;
    // Let FFmpeg decode resolution tests and mid-stream resolution changes directly.
    if (!request.options.gpu_decode || request.options.resample_test || gpu_decoding_distrusted() ||
        source.scaled_to || distorted.scaled_to || app_decoding_refused(source.path, distorted.path)) {
        return {};
    }
    HardwareDecoding feeds = plan_hardware_decoding(request.environment.decoding, request.options.gpu_vendor, source,
                                                    distorted);
    for (const auto& [info, accel] : {std::pair{&source, &feeds.source}, std::pair{&distorted, &feeds.distorted}}) {
        if (!gpu_feed_decoder(*info, *accel)) {
            accel->reset();
        }
    }
    // Fall back to FFmpeg when packets repeat timestamps (matching score_plan_as_planned).
    if ((feeds.source || feeds.distorted) &&
        packets_repeat_timestamps(request.environment.ffprobe, source, distorted)) {
        logger.info("perceptual metrics: the videos are decoded by FFmpeg (a video's packets "
                    "repeat timestamps)");
        refuse_app_decoding(source.path, distorted.path, on_status);
        return {};
    }
    return feeds;
}

// Serializes a "cpu-perceptual" isolated child request (gpu_feed already decided by gpu_feeds()).
nlohmann::json cpu_task_request(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                const CropPair& crops, const HardwareDecoding& gpu_feed) {
    nlohmann::json text = pair_json(request.environment, request.source, request.distorted, request.options, crops);
    text["backends"] = request.backends;
    text["keys"] = keys;
    text["gpu_feed"] = decoding_json(gpu_feed);
    return text;
}

// Runs score_cpu_task() in an isolated child process so engine crashes only fail this task,
// and pause/cancel cleanly control the child and its FFmpeg processes together.
PerceptualTaskOutput score_cpu_task_apart(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                          const CropPair& crops, const HardwareDecoding& gpu_feed,
                                          const ProgressCallback& on_progress,
                                          const StatusCallback& on_status, const CancelToken& cancel) {
    PerceptualTaskOutput output;
    // Child handles vvdec-vulkan feed failures internally (VvdecFeedFailed).
    bool vvdec_used = false;
    try {
        run_isolated(
            "cpu-perceptual", "perceptual metrics", cpu_task_request(request, keys, crops, gpu_feed),
            [&](const nlohmann::json& message) { take_child_report(message, on_progress, on_status, vvdec_used); },
            cancel,
            [&](const nlohmann::json& result, const std::filesystem::path& folder) {
                output = perceptual_output_from(result, folder);
            },
            // Request cooperative stop on cancel when the child holds a GPU decoder.
            decodes_on_gpu(gpu_feed, request.source, request.distorted,
                           vvdec_wanted(request.options.gpu_decode, request.options.vvc_on_gpu))
                ? ChildGpu::decoder
                : ChildGpu::none);
    } catch (const IsolatedCrashError& error) {
        logger.error(join(keys, " and ") + " on the CPU failed: " + error.what());
        throw PerceptualRunError(error.what());
    } catch (const PerceptualRunError&) {
        throw;  // preserve child's PerceptualRunError / ComparisonCutShortError with FFmpeg stderr
    } catch (const std::runtime_error& error) {
        if (ends_the_run(error)) {
            throw;  // preserve run-ending exceptions reconstructed by run_isolated()
        }
        throw PerceptualRunError(error.what());  // wrap other child runtime errors
    }
    return output;
}

// After an allocation failure in a shared task, retry each metric on its own.
PerceptualTaskOutput score_cpu_task_fitting(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                            const CropPair& crops, const ProgressCallback& on_progress,
                                            const StatusCallback& on_status, const CancelToken& cancel) {
    const auto score = [&](const std::vector<std::string>& some, const ProgressCallback& progress) {
        // Re-check per pass so a decoder distrusted by the first pass is not reused.
        const HardwareDecoding gpu_feed = gpu_feeds(request, on_status);
        return isolation_program()
                   ? score_cpu_task_apart(request, some, crops, gpu_feed, progress, on_status, cancel)
                   : score_cpu_task(request, some, crops, gpu_feed, progress, on_status, cancel);
    };
    try {
        return score(keys, on_progress);
    } catch (const std::exception& error) {
        if (keys.size() < 2 || ends_the_run(error) || memory_refused(error) != std::optional(false)) {
            throw;
        }
        logger.warning(join(keys, " and ") + " on the CPU ran out of memory (" + error.what() +
                       "); scoring them in separate passes");
        if (on_status) {
            on_status(low_memory_status(error.what()));
        }
    }
    PartsInSequence passes(on_progress, static_cast<int>(keys.size()));
    PerceptualTaskOutput output;
    for (const auto& key : keys) {
        const auto part = score({key}, passes.next());
        output.metrics.add_all(part.metrics);
        output.failures.insert(output.failures.end(), part.failures.begin(), part.failures.end());
    }
    return output;
}

}  // namespace

PerceptualTaskOutput run_cpu_perceptual_task(const PerceptualRequest& request, const std::vector<std::string>& keys,
                                             const std::optional<CropPair>& crops, const ProgressCallback& on_progress,
                                             const StatusCallback& on_status, const CancelToken& cancel) {
    if (keys.empty() || std::any_of(keys.begin(), keys.end(), [](const std::string& key) {
            return key != "ssimulacra2" && key != "butteraugli" && scorer_of(key) != MetricScorer::structural_cpu;
        })) {
        throw std::invalid_argument("unknown CPU perceptual metric");
    }
    validate_pair(request.source, request.distorted, request.options);
    common_step(request, keys);  // validate shared subsampling before black-bar detection
    // Validate color tags early before black-bar detection or spawning processes.
    const auto [source, test] = scored_colours(request.source, request.distorted);
    if (std::ranges::any_of(keys, [](const auto& key) { return key.starts_with("hdr_"); })) {
        if (source.transfer != 16 || test.transfer != 16 || source.primaries != test.primaries ||
            (source.primaries != 9 && source.primaries != 12 && source.primaries != 1)) {
            throw PerceptualRunError("PU21 requires two PQ videos with matching BT.2020, P3-D65 or BT.709 primaries.");
        }
    }
    if (!request.options.structural_on_gpu &&
        std::ranges::any_of(keys, [](const auto& key) { return scorer_of(key) == MetricScorer::structural_cpu; })) {
        logger.info(std::string("Structural CPU SIMD: ") + structural_target());
    }
    const CropPair found = crops ? *crops : perceptual_crops(request, on_status, cancel);
    refuse_too_small(request, keys, found);
    if (request.options.structural_on_gpu) {
        std::vector<std::string> gpu, cpu;
        for (const auto& key : keys)
            (scorer_of(key) == MetricScorer::structural_cpu ? gpu : cpu).push_back(key);
        if (!gpu.empty()) {
            PartsInSequence passes(on_progress, cpu.empty() ? 1 : 2);
            PerceptualTaskOutput result;
            try {
                result = score_cpu_task_fitting(request, gpu, found, passes.next(), on_status, cancel);
            } catch (const std::exception& e) {
                if (cancel.cancelled() || ends_the_run(e))
                    throw;
                logger.warning(std::string("Structural Vulkan failed, retrying on CPU: ") + e.what());
                auto fallback = request;
                fallback.options.structural_on_gpu = false;
                return score_cpu_task_fitting(fallback, keys, found, on_progress, on_status, cancel);
            }
            if (!cpu.empty()) {
                auto other = score_cpu_task_fitting(request, cpu, found, passes.next(), on_status, cancel);
                result.metrics.add_all(other.metrics);
                result.failures.insert(result.failures.end(), other.failures.begin(), other.failures.end());
            }
            return result;
        }
    }
    return score_cpu_task_fitting(request, keys, found, on_progress, on_status, cancel);
}

nlohmann::json cpu_perceptual_task(const nlohmann::json& request, const std::filesystem::path& folder) {
    const PassPair pair = pair_from(request);
    const PerceptualRequest perceptual{.environment = pair.environment,
                                       .source = pair.source,
                                       .distorted = pair.distorted,
                                       .options = pair.options,
                                       .backends = request.at("backends").get<PerceptualBackends>(),
                                       .cvvdp = {}};
    const PerceptualTaskOutput output = score_cpu_task(
        perceptual, request.at("keys").get<std::vector<std::string>>(), pair.crops,
        decoding_from(request.at("gpu_feed")), send_child_progress, send_child_status,
        isolated_stop_token());  // cooperative stop token when GPU decoding, else parent terminates child
    return perceptual_output_json(output, folder);
}

}  // namespace vml
