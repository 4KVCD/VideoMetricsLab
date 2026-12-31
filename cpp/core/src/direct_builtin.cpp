#include "submission_fence.h"
#include "vml/direct_builtin.h"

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
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

#include "direct_builtin_parts.h"
#include "structural_native.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/colour.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/decode_fallback.h"
#include "vml/decoder_choice.h"
#include "vml/ffmpeg_tools.h"
#include "vml/geometry.h"
#include "vml/gpu_decoders.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/isolated.h"
#include "vml/memory_fit.h"
#include "vml/metrics.h"
#include "vml/platform/process.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/run_json.h"
#include "vml/run_status.h"
#include "vml/size_changes.h"
#include "vml/structural.h"
#include "vml/structural_gpu.h"
#include "vml/temp_files.h"
#include "vml/threads.h"

namespace vml {

namespace {

using direct_builtin_parts::keep_structural;
using direct_builtin_parts::logger;
using direct_builtin_parts::score_cpu_planes;
using direct_builtin_parts::score_planes;
using direct_builtin_parts::ScoreBook;

// Frames held by one GPU feed process: 4 decoder pool slots plus 1 download buffer.
constexpr unsigned long long gpu_feed_pictures = 5;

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

// The CPU threads to score with: those the user set, else all `cores`.
unsigned cpu_threads(const VmafOptions& options, unsigned cores) {
    return options.n_threads > 0 ? std::min(static_cast<unsigned>(options.n_threads), cores) : cores;
}

// Returns the shared subsampling step for `keys`, or throws if they differ.
int common_step(const DirectMetricRequest& request, const std::vector<std::string>& keys) {
    std::set<int> steps;
    for (const std::string& key : keys) {
        steps.insert(request.step_of(key));
    }
    if (steps.size() != 1) {
        throw DirectRunError("Perceptual metrics in one task must use the same frame coverage.");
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
// Throws DirectRunError if either video has unsupported color tags, matching Vship.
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
    throw DirectRunError("SSIMULACRA2 and Butteraugli do not support the colors of " + refused + ".");
}

// ------------------------------------------------- In-process CPU scoring

// Pairs read from the pipes beyond those being scored; FFmpeg waits when they are there.
constexpr std::size_t read_ahead_pairs = 2;

// Byte size of one rgb48le frame (6 bytes per pixel).
std::size_t rgb48_bytes(int width, int height) {
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 6;
}

using StructuralSetup = std::shared_future<std::unique_ptr<StructuralGpu>>;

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
                keep_structural(book_, completed++, *result);
        }
        if (gpu) {
            if (auto last = gpu->drain())
                keep_structural(book_, completed++, *last);
        }
        if (completed != handed_)
            throw DirectRunError("Incomplete structural GPU scores");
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
                    keep_structural(book_, number, result);
                } else {
                    const auto scores = scorer->score(samples_of(*source_frame), samples_of(*test_frame));
                    give_back();
                    book_.keep(number, scores);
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
// Throws Cancelled, VideoSizeChanged, or DirectRunError.
DirectScores score_in_app(
    const InAppScoring& scoring,
    const std::function<std::vector<std::vector<std::string>>(const std::string&, const std::string&)>& make_commands,
    const std::vector<std::filesystem::path>& videos, int step, long long total_units,
    const ProgressCallback& on_progress,
    const std::filesystem::path& folder, const StatusCallback& on_status, const CancelToken& cancel) {
    for (bool retried = false;; retried = true) {
        ScoreBook book(scoring.keys, step, total_units, on_progress);  // fresh progress book on retry
        InAppPairs pairs(scoring, book);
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
            throw DirectRunError(std::string("FFmpeg could not be started: ") + error.what());
        }
        const bool succeeded = outcome.exit_code == 0;
        const std::exception_ptr stream_error = pairs.finish(succeeded);
        const auto ffmpeg_errors = [&outcome] {
            return last_characters(python_strip(as_text(error_lines_of(outcome.errors))), 2000);
        };
        // A worker failure closed the pipes and killed FFmpeg, so report it first.
        if (const std::exception_ptr failure = book.failure()) {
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
            throw DirectRunError("FFmpeg could not prepare lossless perceptual-metric frames.", ffmpeg_errors());
        }
        if (stream_error) {
            throw DirectRunError("FFmpeg's frames could not be read: " + message_of(stream_error),
                                     ffmpeg_errors());
        }
        if (pairs.pairs() == 0) {
            throw DirectRunError("FFmpeg produced no frame pairs for perceptual metrics.", ffmpeg_errors());
        }
        return book.take();
    }
}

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

// Runs a CPU perceptual task in-process using pre-resolved `crops` and optional `gpu_feed`.
DirectTaskOutput score_cpu_task(const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                    const CropPair& crops, HardwareDecoding gpu_feed,
                                    const ProgressCallback& on_progress, const StatusCallback& on_status,
                                    const CancelToken& cancel) {
    const VideoInfo& source = request.source;
    VmafOptions options = request.options;
    const int step = common_step(request, keys);
    const auto& [source_crop, distorted_crop] = crops;
    std::optional<VideoInfo> adjusted;
    if (options.resample_test) {
        adjusted.emplace(request.distorted).resample_via =
            resample_via_size(source, source_crop, options.resample_test->width);
    }
    const VideoInfo& distorted = adjusted ? *adjusted : request.distorted;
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
        std::ranges::all_of(keys, [](const auto& k) { return scorer_of(k) == MetricScorer::structural; });
    const bool use_vulkan = structural_only && std::ranges::all_of(keys, [&options](const std::string& key) {
                                return options.devices.on_gpu(key);
                            });
    const unsigned threads = cpu_threads(options, platform::logical_cores());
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
    StructuralOptions config = structural_options(keys, source_colour, distorted_colour);
    DirectScores scores;
    // Consume native decoder planes only when no resampling or geometry change is required.
    // Keep FFmpeg's existing path for other chroma locations and color matrices.
    const bool software = borrow && !options.gpu_decode && !options.range_seeks.source &&
                          !options.range_seeks.distorted && !source.scaled_to && !distorted.scaled_to &&
                          !fed_to_ffmpeg(source) && !fed_to_ffmpeg(distorted);
    const Size size{width, height};
    if (structural_only && ((gpu_feed.source && gpu_feed.distorted) || software) && native_structural_size(size) &&
        native_structural_video(source, source_colour, source_crop, size) &&
        native_structural_video(distorted, distorted_colour, distorted_crop, size) &&
        (!software || (app_decoders(source, distorted, gpu_feed) &&
                       !packets_repeat_timestamps(request.environment.ffprobe, source, distorted)))) {
        try {
            const auto first =
                software ? std::optional(std::string(software_decoder)) : gpu_feed_decoder(source, gpu_feed.source);
            const auto second = software ? std::optional(std::string(software_decoder))
                                         : gpu_feed_decoder(distorted, gpu_feed.distorted);
            if (!first || !second)
                throw DirectRunError("No matching in-app decoder");
            const auto workers =
                use_vulkan ? std::size_t{1}
                           : std::min<std::size_t>(
                                 static_cast<std::size_t>(total_units / step),
                                 in_app_schedule(width, height, keys, threads, free_memory).workers);
            const bool resident = *first == nvidia_decoder && *second == nvidia_decoder;
            const bool two_slots = use_vulkan && step == 1 && resident && range.leads.shift() % 2 == 0;
            const auto open = [&](const VideoInfo& info, const std::optional<CropBox>& crop,
                                  const std::string& backend) {
                auto plan = plan_decode(info, crop, 6, config.luma_only(), std::nullopt, std::string(default_scaler),
                                        !config.luma_only());
                const PackedFrame packed(width, height, info.pix_fmt == "yuv420p" ? 8 : 10);
                const auto bytes = packed.bytes(config.luma_only());
                if (plan.crop_w != width || plan.crop_h != height || plan.frame_bytes() != bytes || plan.software_only)
                    throw DirectRunError("Unexpected native plane layout");
                return std::make_unique<GpuFrameStream>(
                    info, plan, 0,
                    two_slots  ? 2
                    : software ? static_cast<int>(workers + 1)
                               : 6,
                    backend, request.environment.ffmpeg, request.environment.ffprobe,
                    borrow && backend == nvidia_decoder, std::nullopt, two_slots);
            };
            // Overlap Vulkan setup with opening the streams. Bind only after both decoders accept the input.
            std::future<std::unique_ptr<StructuralGpu>> setup;
            if (use_vulkan) {
                setup = std::async(std::launch::async, [&, resident] {
                    return std::make_unique<StructuralGpu>(
                        -1, static_cast<unsigned>(width), static_cast<unsigned>(height), config,
                        StructuralUpload::direct, false, StructuralKernel::automatic,
                        StructuralInput{resident, source.pix_fmt == "yuv420p" ? 8u : 10u, source_colour.full_range},
                        StructuralInput{resident, distorted.pix_fmt == "yuv420p" ? 8u : 10u,
                                        distorted_colour.full_range});
                });
            }
            auto a = open(source, source_crop, *first);
            auto b = open(distorted, distorted_crop, *second);
            if (borrow) {
                const std::array layout{structural_picture(source_colour, source.pix_fmt == "yuv420p10le"),
                                        structural_picture(distorted_colour, distorted.pix_fmt == "yuv420p10le")};
                scores = score_cpu_planes(*a, *b, keys, range, step, total_units, on_progress, cancel, config, layout,
                                           width, height, workers);
            } else {
                scores = score_planes(*a, *b, setup, keys, range, step, total_units, on_progress, cancel);
            }
        } catch (const Cancelled&) {
            throw;
        } catch (const std::exception& error) {
            if (cancel.cancelled() || stops_run(error))
                throw;
            logger.warning(std::string("Structural native planes unavailable, retrying with FFmpeg: ") + error.what());
        }
    }
    const bool hdr = source_colour.hdr() || distorted_colour.hdr();
    const bool native = scores.size() != 0;
    if (native && config.three)
        logger.info(config.luma_only() ? "3-SSIM: luma-only decoder output" : "3-SSIM: shared native luma");
    if (!native) {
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
                       : in_app_schedule(width, height, keys, threads, free_memory,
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
                    const TempFolder folder = TempFolder::make<DirectRunError>(
                        "videometricslab-perceptual-", "A folder for the frame pictures could not be made.");
                    scores = score_in_app(
                        scoring,
                        [&](const std::string& test_pipe, const std::string& source_pipe) {
                            return rgb_stream_commands(request.environment.ffmpeg, source, distorted, options,
                                                       source_crop, distorted_crop, step, test_pipe, source_pipe,
                                                       fed_input(feeds.distorted()), fed_input(feeds.source()),
                                                       config.gray16);
                        },
                        {distorted.path, source.path}, step, total_units, on_progress,
                        folder.path(), on_status, cancel);
                } catch (const Cancelled&) {
                    throw;
                } catch (...) {
                    feeds.finish();  // surface feed failure as the root cause if one occurred
                    throw;
                }
                feeds.finish();  // fail if a fed stream ended prematurely
            } catch (const VvdecFeedFailed& error) {
                report_vvdec_feed_failed(error, on_status);
                if (on_status) {
                    on_status(decoding_status(progress_text, gpu_feed));
                }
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
    if (!native && use_vulkan && scores.size()) scores.adapter = gpu.get()->adapter();
    const auto total = static_cast<long long>(scores.size());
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
        std::move(scores).take_results(step, source.fps, hdr, range, distorted.resample_via, use_vulkan, native);
    const auto& indices = results.frame(keys.front())->frame;
    const long long compared = indices.empty() ? 0 : range.covered_until(static_cast<long long>(indices.back()) + step);
    return DirectTaskOutput{std::move(results), source_crop, distorted_crop, compared, {}};
}

// Selects which videos in a CPU perceptual pass should be decoded via GPU feeds (grain_feed.h).
// Re-evaluated per pass so a GPU decoder distrusted by an earlier pass is not reused.
HardwareDecoding gpu_feeds(const DirectMetricRequest& request, const StatusCallback& on_status) {
    const VideoInfo& source = request.source;
    const VideoInfo& distorted = request.distorted;
    // Let FFmpeg decode resolution tests and mid-stream resolution changes directly.
    if (!request.options.gpu_decode || request.options.resample_test || gpu_decoding_distrusted() ||
        source.scaled_to || distorted.scaled_to || app_decoding_refused(source.path, distorted.path)) {
        return {};
    }
    HardwareDecoding feeds = plan_hardware_decoding(request.environment.decoding.get(), request.options.gpu_vendor, source,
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
nlohmann::json cpu_task_request(const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                const CropPair& crops, const HardwareDecoding& gpu_feed) {
    nlohmann::json text = pair_json(request.environment, request.source, request.distorted, request.options, crops);
    text["backends"] = request.backends;
    text["keys"] = keys;
    text["gpu_feed"] = decoding_json(gpu_feed);
    return text;
}

// Runs score_cpu_task() in an isolated child process so engine crashes only fail this task,
// and pause/cancel cleanly control the child and its FFmpeg processes together.
DirectTaskOutput score_cpu_task_apart(const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                          const CropPair& crops, const HardwareDecoding& gpu_feed,
                                          const ProgressCallback& on_progress,
                                          const StatusCallback& on_status, const CancelToken& cancel) {
    DirectTaskOutput output;
    // Child handles vvdec-vulkan feed failures internally (VvdecFeedFailed).
    bool vvdec_used = false;
    try {
        run_isolated(
            "cpu-perceptual", "perceptual metrics", cpu_task_request(request, keys, crops, gpu_feed),
            [&](const nlohmann::json& message) { take_child_report(message, on_progress, on_status, vvdec_used); },
            cancel,
            [&](const nlohmann::json& result, const std::filesystem::path& folder) {
                output = direct_output_from(result, folder);
            },
            // Request cooperative stop on cancel when the child holds a GPU decoder.
            decodes_on_gpu(gpu_feed, request.source, request.distorted,
                           vvdec_wanted(request.options.gpu_decode, request.options.vvc_on_gpu))
                ? ChildGpu::decoder
                : ChildGpu::none);
    } catch (const IsolatedCrashError& error) {
        logger.error(join(keys, " and ") + " on the CPU failed: " + error.what());
        throw DirectRunError(error.what());
    } catch (const DirectRunError&) {
        throw;  // preserve child's DirectRunError / ComparisonCutShortError with FFmpeg stderr
    } catch (const std::runtime_error& error) {
        if (stops_run(error)) {
            throw;  // preserve run-ending exceptions reconstructed by run_isolated()
        }
        throw DirectRunError(error.what());  // wrap other child runtime errors
    }
    return output;
}

// After an allocation failure in a shared task, retry each metric on its own.
DirectTaskOutput score_cpu_task_fitting(const DirectMetricRequest& request, const std::vector<std::string>& keys,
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
        if (keys.size() < 2 || stops_run(error) || memory_refused(error) != std::optional(false)) {
            throw;
        }
        logger.warning(join(keys, " and ") + " on the CPU ran out of memory (" + error.what() +
                       "); scoring them in separate passes");
        if (on_status) {
            on_status(low_memory_status(error.what()));
        }
    }
    PartsInSequence passes(on_progress, static_cast<int>(keys.size()));
    DirectTaskOutput output;
    for (const auto& key : keys) {
        const auto part = score({key}, passes.next());
        output.metrics.add_all(part.metrics);
        output.failures.insert(output.failures.end(), part.failures.begin(), part.failures.end());
    }
    return output;
}

}  // namespace

DirectTaskOutput run_direct_builtin_task(const DirectMetricRequest& request, const std::vector<std::string>& keys,
                                             const std::optional<CropPair>& crops, const ProgressCallback& on_progress,
                                             const StatusCallback& on_status, const CancelToken& cancel) {
    if (keys.empty() || std::any_of(keys.begin(), keys.end(), [](const std::string& key) {
            return key != "ssimulacra2" && key != "butteraugli" && scorer_of(key) != MetricScorer::structural;
        })) {
        throw std::invalid_argument("unknown CPU perceptual metric");
    }
    validate_pair(request.source, request.distorted, request.options);
    common_step(request, keys);  // validate shared subsampling before black-bar detection
    // Validate color tags early before black-bar detection or spawning processes.
    const auto [source, test] = scored_colours(request.source, request.distorted);
    if (!pu21_takes(keys, source, test)) {
        throw DirectRunError(pu21_refusal);
    }
    const auto structural_on_gpu = [&request](const std::string& key) {
        return scorer_of(key) == MetricScorer::structural && request.options.devices.on_gpu(key);
    };
    if (std::ranges::any_of(keys, [&](const std::string& key) {
            return scorer_of(key) == MetricScorer::structural && !structural_on_gpu(key);
        })) {
        logger.info(std::string("Structural CPU SIMD: ") + structural_target());
    }
    const CropPair found = crops ? *crops : direct_metric_crops(request, on_status, cancel);
    refuse_too_small(request, keys, found);
    std::vector<std::string> gpu;
    std::vector<std::string> cpu;
    std::ranges::partition_copy(keys, std::back_inserter(gpu), std::back_inserter(cpu), structural_on_gpu);
    if (gpu.empty()) {
        return score_cpu_task_fitting(request, keys, found, on_progress, on_status, cancel);
    }
    // Progress treats unreported offloads as FFmpeg CPU filters. Publish
    // the actual structural assignment before the first progress callback.
    if (on_status) on_status({metrics_on_gpu_text(keys, gpu), StatusKind::metrics_on_gpu});
    PartsInSequence passes(on_progress, cpu.empty() ? 1 : 2);
    DirectTaskOutput result;
    try {
        result = score_cpu_task_fitting(request, gpu, found, passes.next(), on_status, cancel);
    } catch (const std::exception& error) {
        if (cancel.cancelled() || stops_run(error)) {
            throw;
        }
        logger.warning(std::string("Structural Vulkan failed, retrying on CPU: ") + error.what());
        if (on_status) on_status({metrics_on_gpu_text(keys, {}), StatusKind::metrics_on_gpu});
        DirectMetricRequest fallback = request;
        fallback.options.devices.set_all(MetricDevice::cpu);
        return score_cpu_task_fitting(fallback, keys, found, on_progress, on_status, cancel);
    }
    if (!cpu.empty()) {
        const DirectTaskOutput other = score_cpu_task_fitting(request, cpu, found, passes.next(), on_status, cancel);
        result.metrics.add_all(other.metrics);
        append(result.failures, other.failures);
    }
    return result;
}

nlohmann::json direct_builtin_task(const nlohmann::json& request, const std::filesystem::path& folder) {
    const auto [direct_request, crops] = direct_request_from(request);
    const DirectTaskOutput output = score_cpu_task(
        direct_request, request.at("keys").get<std::vector<std::string>>(), crops,
        decoding_from(request.at("gpu_feed")), send_child_progress, send_child_status,
        isolated_stop_token());  // cooperative stop token when GPU decoding, else parent terminates child
    return direct_output_json(output, folder);
}

}  // namespace vml
