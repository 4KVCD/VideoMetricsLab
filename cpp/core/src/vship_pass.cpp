// One pass of Vship's metrics over a pair of videos (vship_run.h): both
// videos decoded once, their frames paired and handed to every metric's
// lanes, in this process or in one of its own.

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

// ------------------------------------------------------------------- a pass

// One pass of Vship's metrics over a pair of videos: both videos are decoded once, their frames paired, and each pair
// handed to every metric's lanes and then given back to its decoder. A pair's two slots are counted: a slot goes back
// to its stream once the pairing and every metric are done with it.
class VshipPass {
public:
    // `native` decodes a video in this process where a decoder of the app's
    // takes it.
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
        // Both videos' frames are numbered at the test video's frame rate
        // (frame_sync.h) and both are kept to the same range's, so they keep
        // the same frames.
        numbering_rate_ = frame_rate(request.distorted);
    }

    // Makes the pass and returns its scores. A metric whose lanes fail is in
    // the output's failures while the others keep their scores; the pass
    // fails only when every metric does.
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
            // A video cut short is the file's fault, not the GPU's: the CPU
            // would stop as short.
            close();
            throw;
        } catch (const GpuDecodeFailedError&) {
            close();  // made again with FFmpeg decoding (remade_vship_pass)
            throw;
        } catch (const SeekRefused&) {
            close();  // made again from the videos' start (remade_vship_pass)
            throw;
        } catch (const VideoSizeChanged&) {
            close();  // made again with the video scaled first (run_perceptual_task)
            throw;
        } catch (const FilmGrainRefusal&) {
            close();  // final: stock Vship 5.1.2 and the CPU would meet it alike
            throw;
        } catch (const VshipInputError& error) {
            logger.error("Vship pass (" + metric_labels(plan_.keys, ", ") + ") failed: " + error.what());
            // Made again the same way (remade_vship_pass), but not where a
            // metric's lane failed too: then the GPU may be what failed (a
            // reset ends FFmpeg's GPU decoding as well), and nothing is run
            // on it again.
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
        // One at a time, so that if the test video's buffers cannot be
        // allocated, the source's stream is already kept and freed.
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
        if (on_progress_ && frames > 0) {  // the last frame is in (whole_so_far); its lanes may score it still
            on_progress_(frames * frames_.step, frames * frames_.step, rate.frames_per_second(frames));
        }
        scorers_->stop();
        return finish(frames, rate, started);
    }

    // The lanes first: they read the pinned frames the streams own, so the
    // streams may only free that memory once no lane can touch it.
    void close() {
        scorers_.reset();
        for (const std::unique_ptr<FrameRing>& stream : streams_) {
            stream->close();
        }
    }

    // The decoder of one video, when `backend`'s can give it in the layout
    // Vship is told: 8-bit planes, or P016's 16-bit samples as they are or
    // shifted to 10-bit (as FFmpeg converts full-range 10-bit; and 4:2:2 and
    // 4:4:4), scaled where it is to the size compared at with the
    // comparison's filter. Nothing when FFmpeg decodes the video.
    std::unique_ptr<GpuFrameStream> native_decoder(const VideoPlan& video, const std::string& backend) {
        static const std::map<std::string, int, std::less<>> shifts{
            {"yuv420p", 0}, {"yuv420p16le", 0}, {"yuv420p10le", 6}, {"yuv422p", 0},
            {"yuv422p10le", 6}, {"yuv444p", 0}, {"yuv444p10le", 6}};
        std::string reason;  // why FFmpeg decodes it, for the log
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
                // VVC on the GPU (vvdec-vulkan) where wanted (Settings' VVC decoder), its pictures copied there
                // into Vship's memory; not in a pass made again after a decoder failed (native_ off), and where it
                // cannot start, the app's VVdeC on the CPU, vvdec-vulkan then off for the run
                const VmafOptions& options = request_.options;
                if (backend == software_decoder && native_ &&
                    vship_build_on_vulkan(plan_.build) &&  // it copies into Vulkan's memory (NativeFrameStream)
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
                    // The app's CPU decoder takes every video that is not 4:2:0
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

    // A video's own frames of the range (moved by the leads) and how far they are moved.
    FrameRange own_range(const VideoPlan& video) const {
        return video.side == VideoSide::source ? source_frames(frames_.range) : test_frames(frames_.range);
    }
    long long own_lead(const VideoPlan& video) const {
        return video.side == VideoSide::source ? 0 : frames_.range.leads.shift();
    }

    // `backend`'s decoder for the video, as plan_decode laid its frames out;
    // GpuDecodeUnavailableError where it cannot decode it.
    std::unique_ptr<GpuFrameStream> open_decoder(const VideoPlan& video, const DecodePlan& decode,
                                                 const std::string& backend) {
        // NVIDIA's decoder on CUDA's first GPU, where FFmpeg's -hwaccel cuda
        // decodes too: Vship's number is Vulkan's, a list in another order. On
        // HIP or CUDA it is theirs, which the other decoders do not number by.
        const int device = backend == nvidia_decoder || !vship_build_on_vulkan(plan_.build) ? 0 : plan_.device.gpu_id;
        // Asked first, because a stream the decoder refuses once the pass has
        // started (10-bit H.264, say) means making the whole pass again.
        const auto [supported, refusal] = decoder_supports(device, decode, backend);
        if (!supported) {
            throw GpuDecodeUnavailableError(refusal);
        }
        DecodePlan seeking = decode;
        plan_range_seek(seeking, video.info, own_range(video).decode_start, request_.environment.ffmpeg,
                        request_.environment.ffprobe, cancel_);
        read_near_range_ = read_near_range_ || seeking.seek.has_value();
        // AMD's decoder hands its pictures over on the GPU (can_hand_over: unscaled, not widened) where Vship can
        // take them in its GPU memory (DeviceSlots); NVIDIA's and vvdec-vulkan's always do.
        // FFmpeg's Vulkan decoder hands over for its GPU to copy into Vship's pinned memory (NativeFrameStream).
        const bool handover = ((backend == amd_decoder && library_.device_input_malloc != nullptr) ||
                               backend == vulkan_decoder) &&
                              can_hand_over(seeking, backend);
        // Its ring then holds frames in GPU memory beside the decoder's own
        // pictures, and the decoder keeps fewer (device_decoder_pool).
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

    // Why the software decoder decodes the video in the scoring process: for VVC, the app's VVdeC, as vvdec-vulkan
    // decodes it only where it is wanted and takes it (native_decoder); for any other codec, FFmpeg's GPU rules.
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
        return "VVdeC: vvdec-vulkan does not decode it here";  // turned off, not bundled, or it does not take the video
    }

    // One video's frame stream: decoded in this process where it can be, by
    // the decoder FFmpeg would use, else by FFmpeg, as a video whose size
    // changes always is (its frames are scaled to one size first,
    // size_changes.h).
    std::unique_ptr<FrameRing> open_stream(const VideoPlan& video) {
        bool said = false;  // native_decoder logs which decoder the video has, or why none here
        // A video the app's decoder makes the pictures of (VVC, or grain only
        // it adds) stays with it when the pass is made again without decoding
        // here (the other video's decoder failed): FFmpeg would only be fed
        // the same decoder's pictures, through a pipe.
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
        // A video only the app's decoder makes the pictures of (VML_FEED=all:
        // every one it takes) is fed to FFmpeg by it (grain_feed.h); the
        // feeding is made from the file's own details, not the colours the
        // other video lent it (with_shared_colours).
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
            const bool distrusted = hwaccel && gpu_decoding_distrusted();  // as ffmpeg_commands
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

    // The FFmpeg commands to try for one video, keeping every step-th frame, cut to the range: with hardware decoding
    // first if it has any and the GPU's decoding was not found wrong, then in software. The software retry sends the
    // same layout as the hardware attempt, because Vship's handlers are set up for one layout per video. A `fed` video
    // has one, its input the feed's (raw pictures: nothing to decode on the GPU).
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
                decoded_in_software(video.side);  // its wrong pictures would not be noticed here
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
                chain = *trim + "," + chain;  // first: the frames counted as decoded, from the video's lead on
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

    // Reports a video falling back to software decoding. The two videos'
    // threads can both fall back.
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

    // ------------------------------------------------------------ the slots

    void hold(std::size_t side, int slot) {
        const std::lock_guard lock(slots_mutex_);
        ++held_[side][slot];
    }

    // One holder of stream `side`'s `slot` is done with it; the last gives it
    // back to the stream.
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

    // Stream `side`'s next frame's slot, held for the pairing, or
    // end_of_video.
    int next_frame(std::size_t side) {
        const int slot = streams_[side]->next(cancel_);
        if (slot != end_of_video) {
            hold(side, slot);
        }
        return slot;
    }

    // Hands pair `frame` to the metrics, which hold its slots until they are done with them.
    void give_pair(long long frame, int source_slot, int distorted_slot, PassRate& rate) {
        if (const std::exception_ptr failure = scorers_->failure()) {
            // Nothing left to score: stop now rather than decode the rest of
            // the video.
            std::rethrow_exception(failure);
        }
        hold(0, source_slot);
        hold(1, distorted_slot);
        scorers_->give(frame, source_slot, distorted_slot);
        report_progress((frame + 1) * frames_.step, rate.frames_per_second(frame + 1));
    }

    // Hands every pair to each metric's lanes: each test frame with the
    // source frame of the same number, as every metric pairs them
    // (frame_sync), until either video ends. Returns how many pairs.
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
                give_pair(frame, source_slot, distorted_slot, rate);
                ++frame;
            } catch (...) {
                drop(1, distorted_slot);
                drop(0, source_slot);
                throw;
            }
            // The pairing is done with this pair; its metrics may still hold it.
            drop(1, distorted_slot);
            drop(0, source_slot);
        }
        return frame;
    }

    // Passes the pass's progress on, at most every tenth of a second besides its first figures (its last are run's):
    // the pairs come up to hundreds a second, and each report crosses to the run's process.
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
            // (Not once seeking is off: this pass is then the one from the start.)
            if (read_near_range_ && range_may_seek(range.decode_start, frame_rate(request_.source))) {
                throw SeekRefused(*short_run);  // a video really cut short, or a seek short of its promise: to tell
            }
            throw ComparisonCutShortError(*short_run);
        }
        // A metric whose handler failed (out of GPU memory on a smaller card,
        // say) is reported on its own, and the others keep their scores.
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
            // A pass too short to time from its first frame is timed over its
            // whole length instead.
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
    bool read_near_range_ = false;  // a video of the pass starts near the range, not at its start
    std::mutex decode_mutex_;
    HardwareDecoding decode_;  // where each video is decoded, as statuses report it
    HardwareDecoding ffmpeg_gpu_;                      // the videos FFmpeg decodes on the GPU
    std::vector<std::unique_ptr<FrameRing>> streams_;  // the source's, then the test video's
    std::mutex slots_mutex_;
    std::array<std::map<int, int>, 2> held_;  // each stream's slots -> how many hold them
    std::optional<VshipScorers> scorers_;     // after the streams, whose slots its lanes read
    std::optional<std::chrono::steady_clock::time_point> last_report_;
};

// ------------------------------------------------- a pass in its own process

nlohmann::json request_json(const PerceptualRequest& request, const PassPlan& plan) {
    nlohmann::json text = pair_json(request.environment, request.source, request.distorted, request.options,
                                    {plan.source_crop, plan.distorted_crop});
    text["backends"] = request.backends;
    text["cvvdp"] = request.cvvdp.parameters();
    text["keys"] = plan.keys;
    text["device"] = vship_device_json(plan.device);
    text["decoding"] = decoding_json(plan.decoding);
    text["vship_build"] = std::string(vship_build_value(plan.build));
    add_pair_facts(text, request.environment.ffprobe, request.source.path, request.distorted.path);
    return text;
}

// One pass in this process, with the videos that a decoder of the app's takes decoded here, made again where that can
// give its scores (remade_vship_pass).
PerceptualTaskOutput score_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                      const ProgressCallback& on_progress, const StatusCallback& on_status,
                                      const CancelToken& cancel) {
    PassPlan planned = plan;
    return remade_vship_pass(
        [&](bool native) { return VshipPass(request, planned, native, on_progress, on_status, cancel).run(); },
        on_status, cancel,
        !app_decoding_refused(request.source.path, request.distorted.path) &&
            !packets_repeat_timestamps(request.environment.ffprobe, request.source.path, request.distorted.path),
        [&](bool gpu_wrong) {
            const std::optional<HardwareDecoding> other =
                other_chroma_on_the_cpu(planned.decoding, request.source, request.distorted, gpu_wrong);
            if (other) {
                planned.decoding = *other;
            }
            return other.has_value();
        });
}

// One attempt of run_vship_pass in a process of its own, `vvdec_used` set where it opened vvdec-vulkan.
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

// One pass, in a process of its own where a program to run it is set: Vship and the GPU's driver run in the process
// that loads them, and a crash in either then ends only that process, failing the pass like any other GPU failure.
PerceptualTaskOutput run_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                    const ProgressCallback& on_progress, const StatusCallback& on_status,
                                    const CancelToken& cancel) {
    if (!isolation_program()) {
        if (plan.build != VshipBuild::fast) {
            // This process has Vship-fast's library (vship_library).
            throw VshipUnavailableError("Stock Vship runs only in a process of its own");
        }
        return score_vship_pass(request, plan, on_progress, on_status, cancel);
    }
    // A pass that decoded with a Vulkan decoder and then failed or crashed, where it did not turn that off itself, is
    // made once more with it off (the app's decoders on the CPU)
    try {
        return again_without_vulkan_decoders(
            [&](bool& vvdec_used) {
                return run_vship_child(request, plan, on_progress, on_status, cancel, vvdec_used);
            },
            plan.decoding, on_status);
    } catch (const std::runtime_error& error) {
        if (ends_the_run(error)) {
            throw;  // the child's, kept by run_isolated: a video cut short among them, so that the CPU does not retry it
        }
        if (dynamic_cast<const IsolatedCrashError*>(&error) != nullptr) {
            logger.error("Vship pass (" + metric_labels(plan.keys, ", ") + ") failed: " + error.what());
            throw VshipUnavailableError("Vship GPU calculation failed: " + std::string(error.what()));
        }
        throw VshipUnavailableError(error.what());  // the child's own error, as its message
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
    // VideoToolbox's set-up while the pass plans and opens its videos, where its decoder decodes one.
    const std::future<void> apple_warmup = warm_apple_decoder(plan.decoding);
    plan.build = vship_build_from(request.value("vship_build", std::string()));
    const PerceptualTaskOutput output =
        score_vship_pass(perceptual, plan, send_child_progress, send_child_status,
                         isolated_stop_token());  // the parent's Cancel asks this process to stop (ChildGpu)
    return perceptual_output_json(output, folder);
}

}  // namespace vml
