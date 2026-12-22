// Executes one Vship pass over a video pair (vship_run.h), decoding both videos once and
// fanning frame pairs out to each metric's worker lanes (in-process or isolated child).

#include "vml/vship_run.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>

#include "vship_frames.h"
#include "vship_pass_parts.h"
#include "vship_run_parts.h"
#include "vship_scorers.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/decode_fallback.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_sync.h"
#include "vml/gpu_frames.h"
#include "vml/gpu_vmaf.h"
#include "vml/grain_feed.h"
#include "vml/hardware_decoding.h"
#include "vml/isolated.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/python_text.h"
#include "vml/run_errors.h"
#include "vml/run_json.h"
#include "vml/run_status.h"
#include "vml/size_changes.h"
#include "vml/threads.h"

namespace vml {

using namespace vship_parts;

namespace {

// ------------------------------------------------------------------- Pass execution

// Runs one Vship pass over a video pair, ref-counting ring slots so each slot returns to
// its decoder stream once pairing and all metric lanes finish with it.
class VshipPass {
public:
    // `native`: allow in-process decoding when a native decoder supports the video.
    VshipPass(const PerceptualRequest& request, const PassPlan& plan, bool native, const ProgressCallback& on_progress,
              const StatusCallback& on_status, const CancelToken& cancel)
        : request_(request),
          plan_(plan),
          native_(native),
          on_progress_(on_progress),
          on_status_(on_status),
          cancel_(cancel),
          library_(vship_library(plan.build)),
          decode_(plan.decoding) {
        if (plan.keys.empty() || !std::all_of(plan.keys.begin(), plan.keys.end(), is_perceptual_metric)) {
            throw std::invalid_argument("A Vship pass scores SSIMULACRA2, Butteraugli and CVVDP only.");
        }
        validate_pair(request.source, request.distorted, request.options);
        cancel.throw_if_cancelled();
        videos_ = plan_videos(request, plan);
        frames_ = plan_frames(request, plan.keys);
        // Number both videos at the test video's frame rate (frame_sync.h) so ranges stay aligned.
        numbering_rate_ = frame_rate(request.distorted);
    }

    // Runs the pass and returns per-metric scores. Partial metric failures are recorded in
    // output.failures; the pass throws only if all metrics fail or input decoding fails.
    PerceptualTaskOutput run() {
        const auto started = std::chrono::steady_clock::now();
        try {
            const PerceptualTaskOutput output = run_pass(started);
            close();
            note_ffmpeg_gpu_decoding(ffmpeg_gpu_, on_status_);
            return output;
        } catch (const Cancelled&) {
            close();
            throw;
        } catch (const ComparisonCutShortError&) {
            // Truncated input is a file issue, not a GPU error; don't fall back to CPU.
            close();
            throw;
        } catch (const GpuDecodeFailedError&) {
            close();  // Retried with FFmpeg decoding (remade_vship_pass).
            throw;
        } catch (const SeekRefused&) {
            close();  // Retried sequentially from frame 0 (remade_vship_pass).
            throw;
        } catch (const VideoSizeChanged&) {
            close();  // Retried with explicit scaling (run_perceptual_task).
            throw;
        } catch (const FilmGrainRefusal&) {
            close();  // Fatal: stock Vship and CPU would hit the same refusal.
            throw;
        } catch (const VshipInputError& error) {
            logger.error("Vship pass (" + metric_labels(plan_.keys, ", ") + ") failed: " + error.what());
            // Retry input errors (remade_vship_pass) unless a metric lane also failed (which
            // suggests a GPU reset that also killed FFmpeg's GPU decode).
            std::vector<std::pair<std::string, std::exception_ptr>> lanes;
            if (scorers_) {
                scorers_->stop();
                lanes = scorers_->errors();
            }
            close();
            if (!lanes.empty()) {
                const std::string first = message_of(lanes.front().second);
                logger.error("Vship pass: " + lanes.front().first + " failed: " + first);
                throw VshipUnavailableError(first + " (and: " + error.what() + ")");
            }
            throw;
        } catch (const VshipUnavailableError& error) {
            logger.error("Vship pass (" + metric_labels(plan_.keys, ", ") + ") failed: " + error.what());
            close();
            throw;
        } catch (const std::exception& error) {
            logger.error("Vship pass (" + metric_labels(plan_.keys, ", ") + ") failed: " + error.what());
            close();
            throw VshipUnavailableError(std::string("Vship GPU calculation failed: ") + error.what());
        }
    }

private:
    PerceptualTaskOutput run_pass(std::chrono::steady_clock::time_point started) {
        // Open streams one at a time so if the second fails, the first is already tracked for cleanup.
        for (const VideoPlan& video : videos_) {
            streams_.push_back(open_stream(video));
        }
        if (on_status_) {
            const std::lock_guard lock(decode_mutex_);
            on_status_(
                decoding_status("Vship GPU (" + plan_.device.name + "): calculating " + metric_labels(plan_.keys, ", "),
                                decode_, Restart::none, "\xE2\x80\xA6"));
        }
        for (const std::unique_ptr<FrameRing>& stream : streams_) {
            stream->start();
        }
        start_scorers();
        PassRate rate(frames_.step);
        const long long frames = feed_pairs(rate);
        if (on_progress_ && frames > 0) {  // Signal final frame fed (lanes may still be draining).
            on_progress_(frames * frames_.step, frames * frames_.step, rate.frames_per_second(frames));
        }
        scorers_->stop();
        return finish(frames, rate, started);
    }

    // Stop scorer lanes before closing streams so no lane reads freed pinned/GPU buffers.
    void close() {
        scorers_.reset();
        for (const std::unique_ptr<FrameRing>& stream : streams_) {
            stream->close();
        }
    }

    // Opens an in-process decoder if `backend` can produce Vship's expected pixel layout;
    // returns nullptr (logging why) to fall back to FFmpeg.
    std::unique_ptr<GpuFrameStream> native_decoder(const VideoPlan& video, const std::string& backend) {
        static const std::map<std::string, int, std::less<>> shifts{
            {"yuv420p", 0}, {"yuv420p16le", 0}, {"yuv420p10le", 6}, {"yuv422p", 0},
            {"yuv422p10le", 6}, {"yuv444p", 0}, {"yuv444p10le", 6}, {"yuv444p12le", 4}};
        std::string reason;  // Logged if falling back to FFmpeg.
        const auto shift = shifts.find(video.image.pixel_format);
        if (shift == shifts.end()) {
            reason = "Vship reads it as " + video.image.pixel_format;
        } else {
            try {
                const DecodePlan decode = plan_decode(video.info, video.crop, shift->second, false, video.size,
                                                      request_.options.scale_algorithm, true);
                if (decode.frame_bytes() != video.layout.frame_bytes) {
                    throw GpuDecodeUnavailableError("its frames would be " + std::to_string(decode.frame_bytes()) +
                                                    " bytes, not " + std::to_string(video.layout.frame_bytes));
                }
                // Try vvdec-vulkan for VVC when enabled and using Vulkan Vship; fall back to CPU VVdeC on failure.
                const VmafOptions& options = request_.options;
                if (backend == software_decoder && native_ &&
                    vship_build_on_vulkan(plan_.build) &&  // vvdec-vulkan copies into Vulkan memory.
                    vvdec_chosen(decode, vvdec_wanted(options.gpu_decode, options.vvc_on_gpu))) {
                    if (on_status_) {
                        on_status_({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});
                    }
                    try {
                        return open_decoder(video, decode, std::string(vvdec_decoder));
                    } catch (const GpuDecodeUnavailableError& error) {
                        logger.info("Vship: the " + video.label + " is not decoded by vvdec-vulkan (" + error.what() +
                                    ")");
                        turn_off_vvdec(error.what(), on_status_);
                    }
                }
                try {
                    return open_decoder(video, decode, backend);
                } catch (const GpuDecodeUnavailableError& error) {
                    if (backend == software_decoder || decode.chroma == ChromaLayout::yuv420) {
                        throw;
                    }
                    // In-process CPU decoder handles all non-4:2:0 formats when GPU decode fails.
                    if (backend == vulkan_decoder) {
                        turn_off_vulkan_prores(error.what(), on_status_);
                    } else {
                        logger.info("Vship: the " + video.label + " is decoded on the CPU instead (" +
                                    error.what() + ")");
                    }
                    return open_decoder(video, decode, std::string(software_decoder));
                }
            } catch (const GpuDecodeUnavailableError& error) {
                reason = error.what();
            }
        }
        logger.info("Vship: the " + video.label + " is not decoded in the scoring process (" + reason + ")");
        return nullptr;
    }

    // Returns this video's shifted frame range and lead offset relative to the reference.
    FrameRange own_range(const VideoPlan& video) const {
        return video.side == VideoSide::source ? source_frames(frames_.range) : test_frames(frames_.range);
    }
    long long own_lead(const VideoPlan& video) const {
        return video.side == VideoSide::source ? 0 : frames_.range.leads.shift();
    }

    // Opens `backend` for `video` with the given DecodePlan, or throws GpuDecodeUnavailableError.
    std::unique_ptr<GpuFrameStream> open_decoder(const VideoPlan& video, const DecodePlan& decode,
                                                 const std::string& backend) {
        // NVIDIA decoder uses CUDA device 0 (matching FFmpeg -hwaccel cuda); Vulkan/HIP/CUDA Vship
        // device indices don't match across APIs.
        const int device = backend == nvidia_decoder || !vship_build_on_vulkan(plan_.build) ? 0 : plan_.device.gpu_id;
        // Check codec/profile support upfront to avoid failing mid-pass (e.g., 10-bit H.264).
        const auto [supported, refusal] = decoder_supports(device, decode, backend);
        if (!supported) {
            throw GpuDecodeUnavailableError(refusal);
        }
        DecodePlan seeking = decode;
        plan_range_seek(seeking, video.info, own_range(video).decode_start, request_.environment.ffmpeg,
                        request_.environment.ffprobe, cancel_);
        read_near_range_ = read_near_range_ || seeking.seek.has_value();
        // Enable GPU handover for AMD (when Vship supports DeviceSlots) and Vulkan decoders.
        const bool handover = ((backend == amd_decoder && library_.device_input_malloc != nullptr) ||
                               backend == vulkan_decoder) &&
                              can_hand_over(seeking, backend);
        // Use a smaller decoder pool when frames go directly into GPU DeviceSlots.
        const bool to_device = !DeviceSlots::refusal_for(library_, video.image) && backend != vulkan_decoder &&
                               (backend == nvidia_decoder || backend == vvdec_decoder || handover);
        auto decoder = std::make_unique<GpuFrameStream>(video.info, seeking, device,
                                                        to_device ? device_decoder_pool : decoder_pool, backend,
                                                        request_.environment.ffmpeg, request_.environment.ffprobe,
                                                        handover);
        logger.info("Vship: the " + video.label + " is decoded by the " + backend + " decoder in the scoring process" +
                    (backend == software_decoder ? " (" + software_reason(video.info) + ")" : std::string()));
        return decoder;
    }

    // Explains why software decoding is used in-process (VVdeC rules for VVC, FFmpeg rules otherwise).
    std::string software_reason(const VideoInfo& info) const {
        if (ascii_lower(info.codec_name) != "vvc") {
            return software_decoding_reason(info, request_.options.gpu_decode);
        }
        if (!request_.options.gpu_decode) {
            return "VVdeC: GPU decoding is off";
        }
        if (!request_.options.vvc_on_gpu) {
            return "VVdeC: the VVC decoder chosen is the CPU's";
        }
        return "VVdeC: vvdec-vulkan does not decode it here";  // Disabled, unbundled, or unsupported stream.
    }

    // Opens a NativeFrameStream when supported (and no mid-stream size change), else an FFmpeg FrameStream.
    std::unique_ptr<FrameRing> open_stream(const VideoPlan& video) {
        bool said = false;  // True if native_decoder() already logged the decoder choice.
        // Keep app-only codecs (VVC, app-synthesized grain) in-process even when `native_` is
        // false (the other side failed), avoiding a redundant PictureFeed pipe to FFmpeg.
        const bool only_here = decoded_by_the_app(video.info);
        if ((native_ || only_here) && !video.info.scaled_to) {
            if (const std::optional<std::string> backend = decoder_here(video.hwaccel)) {
                said = true;
                if (std::unique_ptr<GpuFrameStream> decoder = native_decoder(video, *backend)) {
                    std::unique_ptr<DeviceSlots> device = DeviceSlots::open(
                        library_, *decoder, video.image, video.layout, video.label, plan_.device.gpu_id);
                    return std::make_unique<NativeFrameStream>(library_, video.layout.frame_bytes, std::move(decoder),
                                                               std::move(device), frames_.step, own_range(video),
                                                               own_lead(video), plan_.device.gpu_id);
                }
            }
        }
        // Feed app-decoded videos to FFmpeg via PictureFeed using the file's own metadata (not shared colors).
        const VideoInfo& file = video.side == VideoSide::source ? request_.source : request_.distorted;
        std::unique_ptr<PictureFeed> feed;
        if (fed_to_ffmpeg(file)) {
            feed = std::make_unique<PictureFeed>(file, request_.environment.ffmpeg, request_.environment.ffprobe,
                                                 cancel_);
            logger.info("Vship: the " + video.label + "'s pictures are decoded by the app and fed to FFmpeg");
        } else if (said) {
            logger.info("Vship: the " + video.label + " is decoded by FFmpeg");
        } else {
            const std::optional<std::string> hwaccel = ffmpeg_hwaccel(video.hwaccel, video.info);
            const bool distrusted = hwaccel && gpu_decoding_distrusted();  // Matches ffmpeg_commands().
            const std::string why = distrusted
                                        ? "the GPU's video decoding failed in this run"
                                        : software_decoding_reason(video.info, request_.options.gpu_decode);
            logger.info("Vship: the " + video.label + " is decoded by FFmpeg " +
                        (hwaccel && !distrusted ? "on the GPU (-hwaccel " + *hwaccel + ")"
                                                : "in software (" + why + ")"));
        }
        std::optional<InterleavedChroma> split;
        if (video.passthrough) {
            split = InterleavedChroma{video.layout.plane_bytes[0], video.layout.plane_bytes[1], video.image.wide()};
        }
        const std::string pixel_format = video.passthrough ? video.passthrough->second : video.image.pixel_format;
        std::vector<std::vector<std::string>> commands = ffmpeg_commands(video, pixel_format, feed.get());
        return std::make_unique<FrameStream>(library_, video.layout.frame_bytes, std::move(commands), video.info.path,
                                             video.label, split,
                                             [this, side = video.side] { decoded_in_software(side); },
                                             plan_.device.gpu_id, std::move(feed));
    }

    // Builds FFmpeg command list for one video: GPU decode first (unless distrusted), then
    // software fallback using the same output pixel layout. Fed videos have a single raw-input command.
    std::vector<std::vector<std::string>> ffmpeg_commands(const VideoPlan& video, const std::string& pixel_format,
                                                          const PictureFeed* fed) {
        const std::optional<RangeSeek> seek =
            fed != nullptr ? std::nullopt
                           : ffmpeg_range_seek(video.info, own_range(video).decode_start, request_.environment.ffmpeg,
                                               request_.environment.ffprobe, cancel_);
        read_near_range_ = read_near_range_ || seek.has_value();
        std::vector<std::optional<std::string>> attempts{std::nullopt};
        if (const std::optional<std::string> hwaccel = ffmpeg_hwaccel(video.hwaccel, video.info);
            fed == nullptr && hwaccel) {
            if (gpu_decoding_distrusted()) {
                decoded_in_software(video.side);  // Distrusted GPU decode wouldn't be caught here.
            } else {
                attempts.insert(attempts.begin(), hwaccel);
            }
        }
        (video.side == VideoSide::source ? ffmpeg_gpu_.source : ffmpeg_gpu_.distorted) = attempts.front();
        std::vector<std::vector<std::string>> commands;
        for (const std::optional<std::string>& accel : attempts) {
            std::string chain =
                vship_filter_chain(video.info, video.crop, video.size, pixel_format, frames_.step,
                                   request_.options.scale_algorithm, accel, numbering_rate_,
                                   video.colour.colorFamily == 0 && video.colour.range == 1);
            if (const std::optional<std::string> trim = range_trim_filter(own_range(video), seek)) {
                chain = *trim + "," + chain;  // Trim first so frame indices match decoded order from lead.
            }
            std::vector<std::string> command{request_.environment.ffmpeg, "-hide_banner", "-loglevel",
                                             watched_log_level, "-nostats", "-nostdin"};
            if (fed != nullptr) {
                append(command, fed->input_arguments());
            } else {
                const std::vector<std::string> decode = hwaccel_args(accel);
                append(command, decode);
                const std::vector<std::string> input = with_seek(video.info.decode_options(), seek);
                append(command, input);
                command.insert(command.end(), {as_stored, "-i", input_path(video.info.path)});
            }
            command.insert(command.end(), {"-map", "0:" + std::string(video_stream), "-an", "-sn", "-dn", "-vf", chain});
            command.insert(command.end(), {"-fps_mode", "passthrough"});
            const std::vector<std::string> piped = vship_piped_as(pixel_format);
            append(command, piped);
            commands.push_back(std::move(command));
        }
        return commands;
    }

    // Updates decoding status when a stream falls back to software decode (thread-safe across both videos).
    void decoded_in_software(VideoSide side) {
        const bool source = side == VideoSide::source;
        const std::lock_guard lock(decode_mutex_);
        (source ? decode_.source : decode_.distorted).reset();
        (source ? ffmpeg_gpu_.source : ffmpeg_gpu_.distorted).reset();
        if (on_status_) {
            on_status_(decoding_status("GPU decode failed for the " + std::string(source ? "source" : "test video") +
                                           ", decoding it in software",
                                       decode_, Restart::other_decoder, "\xE2\x80\xA6"));
        }
    }

    // Starts the metrics' scorers on the streams' buffers.
    void start_scorers() {
        std::array<VshipScorers::Slots, 2> slots;
        for (std::size_t side = 0; side < 2; ++side) {
            const VideoPlan& video = videos_[side];
            slots[side] = {streams_.at(side)->planes(video.image, video.layout.plane_bytes),
                           streams_[side]->on_device()};
        }
        scorers_.emplace(library_, request_, plan_, videos_, std::move(slots), frames_.range.decode_start,
                         [this](int source_slot, int distorted_slot) {
                             drop(0, source_slot);
                             drop(1, distorted_slot);
                         });
    }

    // ------------------------------------------------------------ Slot ref-counting

    void hold(std::size_t side, int slot) {
        const std::lock_guard lock(slots_mutex_);
        ++held_[side][slot];
    }

    // Decrements refcount for stream `side`'s `slot` and releases it when the last holder finishes.
    void drop(std::size_t side, int slot) {
        {
            const std::lock_guard lock(slots_mutex_);
            int& holders = held_[side][slot];
            if (--holders > 0) {
                return;
            }
            held_[side].erase(slot);
        }
        streams_[side]->release(slot);
    }

    // Fetches the next decoded slot for `side` (incrementing refcount), or returns end_of_video.
    int next_frame(std::size_t side) {
        const int slot = streams_[side]->next(cancel_);
        if (slot != end_of_video) {
            hold(side, slot);
        }
        return slot;
    }

    // Dispatches pair `frame` to all metric lanes, retaining both slots until lanes finish.
    void give_pair(long long frame, int source_slot, int distorted_slot, PassRate& rate) {
        if (const std::exception_ptr failure = scorers_->failure()) {
            // All metrics failed; abort early instead of decoding the rest of the video.
            std::rethrow_exception(failure);
        }
        hold(0, source_slot);
        hold(1, distorted_slot);
        scorers_->give(frame, source_slot, distorted_slot);
        if (frame == 0) {
            logger.mark("Vship first pair submitted");
        }
        report_progress((frame + 1) * frames_.step, rate.frames_per_second(frame + 1));
    }

    // Pairs frames 1:1 by frame index (frame_sync) until either stream ends; returns pair count.
    long long feed_pairs(PassRate& rate) {
        long long frame = 0;
        while (true) {
            const int distorted_slot = next_frame(1);
            if (distorted_slot == end_of_video) {
                break;
            }
            const int source_slot = next_frame(0);
            if (source_slot == end_of_video) {
                drop(1, distorted_slot);
                break;
            }
            try {
                if (frame == 0) {
                    logger.mark("Vship first decoded pair ready");
                }
                give_pair(frame, source_slot, distorted_slot, rate);
                ++frame;
            } catch (...) {
                drop(1, distorted_slot);
                drop(0, source_slot);
                throw;
            }
            // Release the pairing loop's own reference; metric lanes still hold theirs.
            drop(1, distorted_slot);
            drop(0, source_slot);
        }
        return frame;
    }

    // Throttles progress reports to at most 10 Hz (IPC overhead when running in a child process).
    void report_progress(long long done, double fps) {
        if (!on_progress_) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (last_report_ && now - *last_report_ < std::chrono::milliseconds(100)) {
            return;
        }
        last_report_ = now;
        on_progress_(done, whole_so_far(done, frames_.total_units), fps);
    }

    // ------------------------------------------------------------ results

    PerceptualTaskOutput finish(long long pairs, PassRate& rate, std::chrono::steady_clock::time_point started) {
        if (pairs == 0) {
            throw VshipUnavailableError("FFmpeg produced no frame pairs for Vship.");
        }
        const FrameRange& range = frames_.range;
        const long long scored = pairs * frames_.step;  // frames
        if (const std::optional<std::string> short_run =
                short_of_its_videos(frames_.expected, scored, range.decode_start, request_.source.fps, frames_.step,
                                    range, compares_to_the_end(request_.options, request_.source, request_.distorted),
                                    request_.source, &request_.distorted, request_.environment.ffprobe, cancel_)) {
            // When range-seeking was used, retry from frame 0 to distinguish a bad seek from a short file.
            if (read_near_range_ && range_may_seek(range.decode_start, frame_rate(request_.source))) {
                throw SeekRefused(*short_run);
            }
            throw ComparisonCutShortError(*short_run);
        }
        // Preserve successful metrics if only a subset of handlers failed (e.g., VRAM exhaustion).
        const std::vector<std::pair<std::string, std::exception_ptr>> errors = scorers_->errors();
        if (errors.size() == plan_.keys.size()) {
            std::rethrow_exception(errors.front().second);
        }
        PerceptualFailures failures;
        for (const auto& [key, error] : errors) {
            set_failure(failures, key, message_of(error));
        }
        PerceptualTaskOutput output;
        output.metrics = pass_results(request_, plan_, frames_, scorers_->build_name(),
                                      scorers_->scores(pairs, failures));
        output.source_crop = videos_[0].crop;
        output.distorted_crop = videos_[1].crop;
        const auto [first, last] = pairs_in_range(frames_, pairs);
        output.compared_frame_count = (last - first) * frames_.step;
        output.failures = failures;
        const double elapsed =
            std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), 1e-6);
        logger.info("Vship pass (" + metric_labels(plan_.keys, ", ") + ") on " + plan_.device.name + ": " +
                    std::to_string(pairs) + " frame pairs in " + format_fixed(elapsed, 1) + " s, " +
                    format_fixed(static_cast<double>(pairs) / elapsed, 1) + " pairs/s");
        for (const auto& [key, error] : errors) {
            logger.error("Vship " + std::string(metric_definition(key).label) + " failed in its pass: " +
                         message_of(error));
        }
        if (on_progress_) {
            // Fall back to whole-pass elapsed time if the pass finished within warmup_seconds.
            const double fps = rate.frames_per_second(pairs);
            on_progress_(scored, scored, fps != 0.0 ? fps : static_cast<double>(scored) / elapsed);
        }
        return output;
    }

    const PerceptualRequest& request_;
    const PassPlan& plan_;
    bool native_;
    const ProgressCallback& on_progress_;
    const StatusCallback& on_status_;
    const CancelToken& cancel_;
    const VshipLibrary& library_;
    std::array<VideoPlan, 2> videos_;
    PassFrames frames_;
    Rational numbering_rate_;
    bool read_near_range_ = false;  // True if either stream used range seeking
    std::mutex decode_mutex_;
    HardwareDecoding decode_;                          // Active decode backends reported in status
    HardwareDecoding ffmpeg_gpu_;                      // Videos decoded on GPU via FFmpeg
    std::vector<std::unique_ptr<FrameRing>> streams_;  // [0] source, [1] distorted
    std::mutex slots_mutex_;
    std::array<std::map<int, int>, 2> held_;  // Per-stream slot -> active holder refcount
    std::optional<VshipScorers> scorers_;     // Declared after streams_ so lanes stop before buffers free
    std::optional<std::chrono::steady_clock::time_point> last_report_;
};

// ------------------------------------------------- Isolated child process

nlohmann::json request_json(const PerceptualRequest& request, const PassPlan& plan) {
    nlohmann::json text = pair_json(request.environment, request.source, request.distorted, request.options,
                                    {plan.source_crop, plan.distorted_crop});
    text["backends"] = request.backends;
    text["cvvdp"] = request.cvvdp.parameters();
    text["keys"] = plan.keys;
    text["device"] = vship_device_json(plan.device);
    text["decoding"] = decoding_json(plan.decoding);
    text["vship_build"] = std::string(vship_build_value(plan.build));
    add_pair_facts(text, request.environment.ffprobe, request.source, request.distorted);
    return text;
}

// Runs one Vship pass in-process with native-decode/seek retry handling (remade_vship_pass).
PerceptualTaskOutput score_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                      const ProgressCallback& on_progress, const StatusCallback& on_status,
                                      const CancelToken& cancel) {
    PassPlan planned = plan;
    return remade_vship_pass(
        [&](bool native) { return VshipPass(request, planned, native, on_progress, on_status, cancel).run(); },
        on_status, cancel,
        !app_decoding_refused(request.source.path, request.distorted.path) &&
            !packets_repeat_timestamps(request.environment.ffprobe, request.source, request.distorted),
        [&](bool gpu_wrong) {
            const std::optional<HardwareDecoding> other =
                other_chroma_on_the_cpu(planned.decoding, request.source, request.distorted, gpu_wrong);
            if (other) {
                planned.decoding = *other;
            }
            return other.has_value();
        });
}

// Runs one Vship pass in an isolated child process, setting `vvdec_used` if vvdec-vulkan opened.
PerceptualTaskOutput run_vship_child(const PerceptualRequest& request, const PassPlan& plan,
                                     const ProgressCallback& on_progress, const StatusCallback& on_status,
                                     const CancelToken& cancel, bool& vvdec_used) {
    PerceptualTaskOutput output;
    run_isolated(
        "vship-pass", "Vship", request_json(request, plan),
        [&](const nlohmann::json& message) { take_child_report(message, on_progress, on_status, vvdec_used); },
        cancel,
        [&](const nlohmann::json& result, const std::filesystem::path& folder) {
            output = perceptual_output_from(result, folder);
        },
        ChildGpu::pass);
    return output;
}

}  // namespace

namespace vship_parts {

// Runs one Vship pass, isolating it in a child process when configured so driver/Vship crashes
// fail only the pass rather than terminating the host app.
PerceptualTaskOutput run_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                    const ProgressCallback& on_progress, const StatusCallback& on_status,
                                    const CancelToken& cancel) {
    if (!isolation_program()) {
        if (plan.build != VshipBuild::fast) {
            // Host process can only load one Vship build (Vship-fast).
            throw VshipUnavailableError("Stock Vship runs only in a process of its own");
        }
        return score_vship_pass(request, plan, on_progress, on_status, cancel);
    }
    // Retry once without Vulkan decoders if a Vulkan-decoded pass crashed or failed.
    try {
        return again_without_vulkan_decoders(
            [&](bool& vvdec_used) {
                return run_vship_child(request, plan, on_progress, on_status, cancel, vvdec_used);
            },
            plan.decoding, on_status);
    } catch (const std::runtime_error& error) {
        if (ends_the_run(error)) {
            throw;  // Fatal input error (e.g., truncated video); do not fall back to CPU.
        }
        if (dynamic_cast<const IsolatedCrashError*>(&error) != nullptr) {
            logger.error("Vship pass (" + metric_labels(plan.keys, ", ") + ") failed: " + error.what());
            throw VshipUnavailableError("Vship GPU calculation failed: " + std::string(error.what()));
        }
        throw VshipUnavailableError(error.what());  // Propagate child's error message.
    }
}

}  // namespace vship_parts

nlohmann::json vship_pass_task(const nlohmann::json& request, const std::filesystem::path& folder) {
    const PassPair pair = pair_from(request);
    const PerceptualRequest perceptual{.environment = pair.environment,
                                       .source = pair.source,
                                       .distorted = pair.distorted,
                                       .options = pair.options,
                                       .backends = request.at("backends").get<PerceptualBackends>(),
                                       .cvvdp = CvvdpSettings::from_parameters(request.at("cvvdp"))};
    PassPlan plan;
    request.at("keys").get_to(plan.keys);
    plan.device = vship_device_from(request.at("device")).value();
    std::tie(plan.source_crop, plan.distorted_crop) = pair.crops;
    plan.decoding = decoding_from(request.at("decoding"));
    // Warm up VideoToolbox asynchronously while planning and opening inputs.
    const std::future<void> apple_warmup = warm_apple_decoder(plan.decoding);
    plan.build = vship_build_from(request.value("vship_build", std::string()));
    const PerceptualTaskOutput output =
        score_vship_pass(perceptual, plan, send_child_progress, send_child_status,
                         isolated_stop_token());  // Cancelled by parent via ChildGpu.
    return perceptual_output_json(output, folder);
}

}  // namespace vml
