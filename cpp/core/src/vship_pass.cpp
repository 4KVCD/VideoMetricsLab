// One pass of Vship's metrics over a pair of videos (vship_run.h): both
// videos decoded once, their frames paired and handed to every metric's
// lanes, in this process or in one of its own.

#include "vml/vship_run.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>

#include "vship_frames.h"
#include "vship_lanes.h"
#include "vship_run_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/build_info.h"
#include "vml/colour.h"
#include "vml/ffmpeg_tools.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_sync.h"
#include "vml/geometry.h"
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
#include "vml/size_changes.h"
#include "vml/threads.h"
#include "vml/score_identity.h"

namespace vml {

using namespace vship_parts;

namespace {

// ------------------------------------------------------------------- a pass

// How one video of a pass is decoded and handed to Vship.
struct VideoPlan {
    VideoInfo info;
    std::optional<CropBox> crop;
    std::string side;   // "source" or "distorted"
    std::string label;  // "reference" or "test video", for messages
    std::optional<std::string> hwaccel;  // how FFmpeg decodes it; nothing for software
    std::optional<std::pair<VshipImageFormat, std::string>> passthrough;
    VshipImageFormat image;
    std::pair<int, int> size;  // the size it is compared at
    vship_api::Colorspace colour;
    VshipImageFormat::Layout layout;
};

// One pass of Vship's metrics over a pair of videos (the Python app's
// _VshipPass): both videos are decoded once, their frames paired, and each
// pair handed to every metric's lanes and then given back to its decoder. A
// pair's two slots are counted: a slot goes back to its stream once the
// pairing and every metric are done with it.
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
        plan_videos();
        step_ = request.step_of(plan.keys.front());
        for (const std::string& key : plan.keys) {
            if (request.step_of(key) != step_) {
                throw VshipUnavailableError("Perceptual metrics in one task must use the same frame coverage.");
            }
        }
        for (const std::string& key : plan.keys) {
            if (key == "cvvdp") {
                // The display as a saved score says it was scored on: its
                // identity's rounded values.
                cvvdp_ = CvvdpSettings::from_parameters(nlohmann::json(request.cvvdp.parameters()));
            } else {
                frame_keys_.push_back(key);
            }
        }
        if (cvvdp_ && step_ != 1) {
            throw VshipUnavailableError("CVVDP scores every frame; it cannot be subsampled.");
        }
        // Both videos' frames are numbered at the test video's frame rate
        // (frame_sync.h) and both are kept to the same range's, so they keep
        // the same frames.
        numbering_rate_ = frame_rate(request.distorted);
        const VshipRanges ranges =
            vship_ranges(request.options, request.source, request.distorted, step_, cvvdp_.has_value());
        range_ = ranges.pass;
        cvvdp_range_ = ranges.cvvdp;
        const long long frames = pair_frames(request.options, request.source, request.distorted);
        expected_frames_ = std::max(1LL, std::min(frames, range_.decode_end.value_or(frames)) - range_.decode_start);
        total_units_ = std::max(1LL, (expected_frames_ + step_ - 1) / step_) * step_;
        for (const std::string& key : frame_keys_) {
            scores_.emplace(key, std::make_unique<ScoreArray>());
        }
    }

    // Makes the pass and returns its scores. A metric whose lanes fail is in
    // the output's failures while the others keep their scores; the pass
    // fails only when every metric does.
    PerceptualTaskOutput run() {
        const auto started = std::chrono::steady_clock::now();
        try {
            const PerceptualTaskOutput output = run_pass(started);
            close();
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
            stop_lanes();
            const std::vector<std::pair<std::string, std::exception_ptr>> lanes = lane_errors();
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
    // How each video is decoded, sized and laid out for Vship. Decoding
    // follows the run's GPU decode setting, per video and per codec;
    // hardware decoding is bit-exact, so it changes only the speed. A video
    // without chroma siting is read with the other's (shared_chroma_location),
    // one without colour tags with the other's, and one without a colour
    // matrix with the other's or the reference's guess (with_shared_colours).
    void plan_videos() {
        const auto [source_size, distorted_size] =
            vship_scaled_sizes(request_.source, request_.distorted, request_.options.scale_direction,
                               plan_.source_crop, plan_.distorted_crop);
        const auto [source_siting, distorted_siting] =
            shared_chroma_location(request_.source.chroma_location, request_.distorted.chroma_location);
        if (chroma_location_shared(request_.source.chroma_location, request_.distorted.chroma_location)) {
            logger.info("Vship: one video gives no chroma siting; both are read as " + source_siting);
        }
        const auto [source_read, distorted_read] = with_shared_colours(request_.source, request_.distorted);
        if (matrix_shared(request_.source, request_.distorted)) {
            logger.info("Vship: the videos are read with one colour matrix, " + source_read.color_space);
        }
        for (const bool source : {true, false}) {
            VideoPlan& video = videos_[source ? 0 : 1];
            video.info = source ? source_read : distorted_read;
            video.crop = source ? plan_.source_crop : plan_.distorted_crop;
            video.side = source ? "source" : "distorted";
            video.label = source ? "reference" : "test video";
            video.hwaccel = source ? plan_.decoding.source : plan_.decoding.distorted;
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
    }

    PerceptualTaskOutput run_pass(std::chrono::steady_clock::time_point started) {
        // One at a time, so that if the test video's buffers cannot be
        // allocated, the source's stream is already kept and freed.
        for (const VideoPlan& video : videos_) {
            streams_.push_back(open_stream(video));
        }
        if (on_status_) {
            const std::lock_guard lock(decode_mutex_);
            on_status_(decoding_status("Vship GPU (" + plan_.device.name + "): calculating " +
                                           metric_labels(plan_.keys, ", "),
                                       decode_, StatusKind::step, "\xE2\x80\xA6"));
        }
        for (const std::unique_ptr<FrameRing>& stream : streams_) {
            stream->start();
        }
        start_lanes();
        PassRate rate(step_);
        const long long frames = feed_pairs(rate);
        stop_lanes();
        return finish(frames, rate, started);
    }

    // The lanes first: they read the pinned frames the streams own, so the
    // streams may only free that memory once no lane can touch it.
    void close() {
        abort_ = true;
        stop_lanes();
        lanes_.clear();
        cvvdp_lane_.reset();
        for (const std::unique_ptr<FrameRing>& stream : streams_) {
            stream->close();
        }
    }

    // The decoder of one video, when `backend`'s can give it in the layout
    // Vship is told: 8-bit planes, or P016's 16-bit samples as they are or
    // shifted to 10-bit (as FFmpeg converts full-range 10-bit), scaled where
    // it is to the size compared at with the comparison's filter. Nothing
    // when FFmpeg decodes the video.
    std::unique_ptr<GpuFrameStream> native_decoder(const VideoPlan& video, const std::string& backend) {
        static const std::map<std::string, int, std::less<>> shifts{
            {"yuv420p", 0}, {"yuv420p16le", 0}, {"yuv420p10le", 6}};
        std::string reason;  // why FFmpeg decodes it, for the log
        const auto shift = shifts.find(video.image.pixel_format);
        if (shift == shifts.end()) {
            reason = "Vship reads it as " + video.image.pixel_format;
        } else {
            try {
                const DecodePlan decode = plan_decode(video.info, video.crop, shift->second, false, video.size,
                                                      request_.options.scale_algorithm);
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
                return open_decoder(video, decode, backend);
            } catch (const GpuDecodeUnavailableError& error) {
                reason = error.what();
            }
        }
        logger.info("Vship: the " + video.label + " is not decoded in the scoring process (" + reason + ")");
        return nullptr;
    }

    // A video's own frames of the range (moved by the leads) and how far they are moved.
    FrameRange own_range(const VideoPlan& video) const {
        return video.side == "source" ? source_frames(range_) : test_frames(range_);
    }
    long long own_lead(const VideoPlan& video) const { return video.side == "source" ? 0 : range_.test_shift(); }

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
        const bool handover = backend == amd_decoder && library_.device_input_malloc != nullptr &&
                              can_hand_over(seeking, backend);
        // Its ring then holds frames in GPU memory beside the decoder's own
        // pictures, and the decoder keeps fewer (device_decoder_pool).
        const bool to_device = !DeviceSlots::refusal_for(library_, video.image) &&
                               (backend == nvidia_decoder || backend == vvdec_decoder || handover);
        auto decoder = std::make_unique<GpuFrameStream>(video.info, seeking, device,
                                                        to_device ? device_decoder_pool : decoder_pool, backend,
                                                        request_.environment.ffmpeg, request_.environment.ffprobe,
                                                        handover);
        logger.info("Vship: the " + video.label + " is decoded by the " + backend + " decoder in the scoring process" +
                    (backend == software_decoder ? " (" + software_reason(video.info) + ")" : std::string()));
        return decoder;
    }

    // The video's ring in Vship's GPU memory, which its decoder copies its
    // pictures into on the GPU (DeviceSlots), where both can; else nothing,
    // and pinned memory as before. Logged either way for a decoder that
    // copies on the GPU.
    std::unique_ptr<DeviceSlots> device_slots(const VideoPlan& video, GpuFrameStream& decoder) {
        if (!decoder.copies_planes()) {
            return nullptr;  // the software decoder, Intel's, AMD's not handing over
        }
        std::string refusal;
        std::unique_ptr<DeviceSlots> device =
            DeviceSlots::open(library_, decoder, video.image, video.layout, plan_.device.gpu_id, refusal);
        if (device) {
            const std::string backend =
                decoder.backend() == vvdec_decoder ? std::string("vvdec-vulkan") : decoder.backend();
            logger.info("Vship: the " + video.label + "'s pictures are copied on the GPU by its decoder (" + backend +
                        ") into Vship's GPU memory");
        } else {
            logger.info("Vship: the " + video.label + "'s pictures go through system memory (" + refusal + ")");
        }
        return device;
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
                    std::unique_ptr<DeviceSlots> device = device_slots(video, *decoder);
                    return std::make_unique<NativeFrameStream>(library_, video.layout.frame_bytes, std::move(decoder),
                                                               std::move(device), step_, own_range(video),
                                                               own_lead(video), plan_.device.gpu_id);
                }
            }
        }
        // A video only the app's decoder makes the pictures of (VML_FEED=all:
        // every one it takes) is fed to FFmpeg by it (grain_feed.h); the
        // feeding is made from the file's own details, not the colours the
        // other video lent it (with_shared_colours).
        const VideoInfo& file = video.side == "source" ? request_.source : request_.distorted;
        std::unique_ptr<PictureFeed> feed;
        if (fed_to_ffmpeg(file)) {
            feed = std::make_unique<PictureFeed>(file, request_.environment.ffmpeg, request_.environment.ffprobe,
                                                 cancel_);
            logger.info("Vship: the " + video.label + "'s pictures are decoded by the app and fed to FFmpeg");
        } else if (said) {
            logger.info("Vship: the " + video.label + " is decoded by FFmpeg");
        } else {
            logger.info("Vship: the " + video.label + " is decoded by FFmpeg " +
                        (video.hwaccel ? "on the GPU (-hwaccel " + *video.hwaccel + ")"
                                       : "in software (" +
                                             software_decoding_reason(video.info, request_.options.gpu_decode) +
                                             ")"));
        }
        std::optional<InterleavedChroma> split;
        if (video.passthrough) {
            split = InterleavedChroma{video.layout.plane_bytes[0], video.layout.plane_bytes[1], video.image.wide()};
        }
        const std::string pixel_format = video.passthrough ? video.passthrough->second : video.image.pixel_format;
        const std::string side = video.side;
        std::vector<std::vector<std::string>> commands = ffmpeg_commands(video, pixel_format, feed.get());
        return std::make_unique<FrameStream>(library_, video.layout.frame_bytes, std::move(commands), video.info.path,
                                             video.label, split,
                                             [this, side] { decoded_in_software(side); }, plan_.device.gpu_id,
                                             std::move(feed));
    }


    // The FFmpeg commands to try for one video, keeping every step-th frame,
    // cut to the range: with hardware decoding first if it has any,
    // then in software. The software retry sends the same layout as the
    // hardware attempt, because Vship's handlers are set up for one layout
    // per video. A `fed` video has one, its input the feed's (raw pictures:
    // nothing to decode on the GPU).
    std::vector<std::vector<std::string>> ffmpeg_commands(const VideoPlan& video, const std::string& pixel_format,
                                                          const PictureFeed* fed) {
        const std::optional<RangeSeek> seek =
            fed != nullptr ? std::nullopt
                           : ffmpeg_range_seek(video.info, own_range(video).decode_start, request_.environment.ffmpeg,
                                               request_.environment.ffprobe, cancel_);
        read_near_range_ = read_near_range_ || seek.has_value();
        std::vector<std::optional<std::string>> attempts{fed != nullptr ? std::nullopt : video.hwaccel};
        if (attempts.front()) {
            attempts.emplace_back(std::nullopt);
        }
        std::vector<std::vector<std::string>> commands;
        for (const std::optional<std::string>& accel : attempts) {
            std::string chain =
                vship_filter_chain(video.info, video.crop, video.size, pixel_format, step_,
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
    void decoded_in_software(const std::string& side) {
        const std::lock_guard lock(decode_mutex_);
        (side == "source" ? decode_.source : decode_.distorted).reset();
        if (on_status_) {
            on_status_(decoding_status("GPU decode failed for the " +
                                           std::string(side == "distorted" ? "test video" : side) +
                                           ", decoding it in software",
                                       decode_, StatusKind::step, "\xE2\x80\xA6"));
        }
    }

    // Starts CVVDP's lane, if it is asked for, and each frame metric's lanes,
    // on the planes of the streams' buffers.
    void start_lanes() {
        const VideoPlan& source = videos_[0];
        const VideoPlan& distorted = videos_[1];
        source_planes_ = streams_.at(0)->planes(source.image, source.layout.plane_bytes);
        distorted_planes_ = streams_[1]->planes(distorted.image, distorted.layout.plane_bytes);
        const int on_device = (streams_[0]->on_device() ? 1 : 0) | (streams_[1]->on_device() ? 2 : 0);
        const auto setup = [&] {
            return LaneSetup{library_,
                             plan_.device,
                             source.colour,
                             distorted.colour,
                             source_planes_,
                             distorted_planes_,
                             source.layout.strides,
                             distorted.layout.strides,
                             on_device,
                             [this](long long index) { pair_done(index); },
                             abort_};
        };
        if (cvvdp_) {
            cvvdp_lane_ = std::make_unique<CvvdpLane>(setup(), *cvvdp_, request_.source.fps, range_.decode_start);
        }
        for (const std::string& key : frame_keys_) {
            for (std::size_t lane = 0; lane < lanes_per_metric; ++lane) {
                lanes_.push_back(std::make_unique<MetricLane>(setup(), key, *scores_.at(key)));
            }
        }
        for (Lane* lane : every_lane()) {
            lane->start();
        }
    }

    // CVVDP's lane, if it has one, then the frame metrics'.
    std::vector<Lane*> every_lane() const {
        std::vector<Lane*> found;
        if (cvvdp_lane_) {
            found.push_back(cvvdp_lane_.get());
        }
        for (const std::unique_ptr<MetricLane>& lane : lanes_) {
            found.push_back(lane.get());
        }
        return found;
    }

    void stop_lanes() {
        const std::vector<Lane*> lanes = every_lane();
        for (Lane* lane : lanes) {
            lane->stop();
        }
        for (Lane* lane : lanes) {
            lane->join();
        }
    }

    // Each failed metric's first error: the frame metrics', then CVVDP's.
    // One failed lane fails its metric, because the other lane's frames
    // alone would leave holes.
    std::vector<std::pair<std::string, std::exception_ptr>> lane_errors() const {
        std::vector<std::pair<std::string, std::exception_ptr>> errors;
        for (const std::string& key : frame_keys_) {
            for (const std::unique_ptr<MetricLane>& lane : lanes_) {
                if (lane->key() == key) {
                    if (std::exception_ptr error = lane->error()) {
                        errors.emplace_back(key, error);
                        break;
                    }
                }
            }
        }
        if (cvvdp_lane_) {
            if (std::exception_ptr error = cvvdp_lane_->error()) {
                errors.emplace_back("cvvdp", error);
            }
        }
        return errors;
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

    // One metric is done with pair `index`; the last one drops its slots.
    void pair_done(long long index) {
        std::array<int, 3> entry{};
        {
            const std::lock_guard lock(slots_mutex_);
            std::array<int, 3>& pending = pending_.at(index);
            if (--pending[0] > 0) {
                return;
            }
            entry = pending;
            pending_.erase(index);
        }
        drop(0, entry[1]);
        drop(1, entry[2]);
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

    // Hands pair `frame` to each metric's lanes, which hold its slots until
    // they are done with them.
    void give_pair(long long frame, int source_slot, int distorted_slot, PassRate& rate) {
        const auto metrics = static_cast<int>(plan_.keys.size());
        const std::vector<std::pair<std::string, std::exception_ptr>> errors = lane_errors();
        if (static_cast<int>(errors.size()) == metrics) {
            // Nothing left to score: stop now rather than decode the rest of
            // the video.
            std::rethrow_exception(errors.front().second);
        }
        // No abort here: a failed lane keeps handing its frames back, so the
        // ring never fills with slots nobody gives back.
        {
            const std::lock_guard lock(slots_mutex_);
            pending_[frame] = {metrics, source_slot, distorted_slot};
            ++held_[0][source_slot];
            ++held_[1][distorted_slot];
        }
        for (const std::string& key : frame_keys_) {
            scores_.at(key)->reserve(frame);
        }
        // Each frame metric's lanes are dealt pairs in turn; CVVDP's one
        // takes every pair.
        for (std::size_t metric = 0; metric < frame_keys_.size(); ++metric) {
            lanes_[metric * lanes_per_metric + static_cast<std::size_t>(frame) % lanes_per_metric]->give(
                {frame, source_slot, distorted_slot});
        }
        if (cvvdp_lane_) {
            cvvdp_lane_->give({frame, source_slot, distorted_slot});
        }
        report_progress(std::min((frame + 1) * step_, total_units_), rate.frames_per_second(frame + 1));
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

    // Passes the pass's progress on, at most every tenth of a second besides
    // its first and last figures: the pairs come up to hundreds a second, and
    // each report crosses to the run's process (the Python app's job queue
    // thins them the same way).
    void report_progress(long long done, double fps) {
        if (!on_progress_) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (last_report_ && done < total_units_ && now - *last_report_ < std::chrono::milliseconds(100)) {
            return;
        }
        last_report_ = now;
        on_progress_(done, total_units_, fps);
    }

    // ------------------------------------------------------------ results

    PerceptualTaskOutput finish(long long frames, PassRate& rate, std::chrono::steady_clock::time_point started) {
        if (frames == 0) {
            throw VshipUnavailableError("FFmpeg produced no frame pairs for Vship.");
        }
        if (const std::optional<std::string> short_run =
                short_of_its_videos(expected_frames_, frames * step_, range_.decode_start, request_.source.fps, step_,
                                    range_, compares_to_the_end(request_.options, request_.source, request_.distorted),
                                    request_.source, &request_.distorted, request_.environment.ffprobe, cancel_)) {
            // (Not once seeking is off: this pass is then the one from the start.)
            if (read_near_range_ && range_may_seek(range_.decode_start, frame_rate(request_.source))) {
                throw SeekRefused(*short_run);  // a video really cut short, or a seek short of its promise: to tell
            }
            throw ComparisonCutShortError(*short_run);
        }
        // A metric whose handler failed (out of GPU memory on a smaller card,
        // say) is reported on its own, and the others keep their scores.
        const std::vector<std::pair<std::string, std::exception_ptr>> errors = lane_errors();
        if (errors.size() == plan_.keys.size()) {
            std::rethrow_exception(errors.front().second);
        }
        PerceptualFailures failures;
        for (const auto& [key, error] : errors) {
            set_failure(failures, key, message_of(error));
        }
        PerceptualTaskOutput output;
        output.metrics = results(frames, failures);
        output.source_crop = videos_[0].crop;
        output.distorted_crop = videos_[1].crop;
        const auto [first, last] = pairs_in_range(frames);
        output.compared_frame_count = (last - first) * step_;
        output.failures = failures;
        const double elapsed =
            std::max(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), 1e-6);
        logger.info("Vship pass (" + metric_labels(plan_.keys, ", ") + ") on " + plan_.device.name + ": " +
                    std::to_string(frames) + " frame pairs in " + format_fixed(elapsed, 1) + " s, " +
                    format_fixed(static_cast<double>(frames) / elapsed, 1) + " pairs/s");
        for (const auto& [key, error] : errors) {
            logger.error("Vship " + std::string(metric_definition(key).label) + " failed in its pass: " +
                         message_of(error));
        }
        if (on_progress_) {
            // A pass too short to time from its first frame is timed over its
            // whole length instead.
            const double fps = rate.frames_per_second(frames);
            on_progress_(frames * step_, frames * step_,
                         fps != 0.0 ? fps : static_cast<double>(frames * step_) / elapsed);
        }
        return output;
    }

    // Each metric's scores that did not fail: per frame, and CVVDP's per
    // second of video.
    MetricResultSet results(long long frames, const PerceptualFailures& failures) const {
        const VshipDevice& device = plan_.device;
        const auto [first, last] = pairs_in_range(frames);
        std::vector<int> frame_numbers;
        std::vector<double> times;
        for (long long index = first; index < last; ++index) {
            const auto number = static_cast<int>(range_.decode_start + index * step_);
            frame_numbers.push_back(number);
            times.push_back(static_cast<double>(number) / std::max(request_.source.fps, 1.0));
        }
        // How the frames reached Vship and how the videos' colour tags were
        // read, as the Python app records it (its values as JSON text).
        const std::map<std::string, std::string> parameters{
            {"gpu_backend", nlohmann::json(device.backend).dump()},
            {"gpu_name", nlohmann::json(device.name).dump()},
            {"input", nlohmann::json("ffmpeg frames (hardware-decoded NV12/P010 split into planes); "
                                     "native range/transfer and primaries")
                          .dump()},
            {"coverage_step", std::to_string(step_)},
            {"butteraugli_norm", nlohmann::json("3-norm").dump()},
            {"color_tags", nlohmann::json(score_identity::vship_colour_tags).dump()},
        };
        MetricResultSet found;
        for (const std::string& key : frame_keys_) {
            if (failure_of(failures, key) != nullptr) {
                continue;
            }
            MetricProvenance provenance{"Vship/" + key, build_name(), "gpu", score_id(key), parameters,
                                        build_stamp()};
            mark_range(provenance, range_);
            std::vector<float> values = scores_.at(key)->values(frames);
            values = std::vector<float>(values.begin() + first, values.begin() + last);
            found.add(FrameMetricResult{key, frame_numbers, times, std::move(values), std::move(provenance)});
        }
        if (cvvdp_lane_ && !cvvdp_lane_->error()) {
            found.add(cvvdp_result());
        }
        return found;
    }

    // The build that calculated the scores, as their provenance names it:
    // Vship-fast, or stock Vship with the version it says.
    std::string build_name() const {
        if (plan_.build == VshipBuild::fast) {
            return "Vship-fast " + plan_.device.version;
        }
        const vship_api::Version version = library_.get_version();
        const std::string api = plan_.build == VshipBuild::hip ? " HIP" : plan_.build == VshipBuild::cuda ? " CUDA" : "";
        return "Vship " + std::to_string(version.major) + "." + std::to_string(version.minor) + "." +
               std::to_string(version.minorMinor) + api;
    }

    // The id a score of `key` is saved under (score_identity.h): Vship-fast's,
    // or Vship 5.1's for stock Vship's builds.
    std::string score_id(const std::string& key) const {
        const bool vship51 = plan_.build != VshipBuild::fast;
        if (key == "cvvdp") {
            return std::string(vship51 ? score_identity::vship51_cvvdp : score_identity::cvvdp);
        }
        return vship51 ? score_identity::vship51_gpu(key) : score_identity::vship_gpu(key);
    }

    // The pairs (by their place, `frames` in all) whose frames are in range:
    // [first, last). A ranged run with CVVDP decodes frames before them for
    // its look back, and one after (frame_range's looks_around, for VMAF's
    // look ahead), which no Vship metric needs.
    std::pair<long long, long long> pairs_in_range(long long frames) const {
        const auto place_of = [this](long long frame) {
            return std::max(0LL, (frame - range_.decode_start + step_ - 1) / step_);  // the first pair at or after it
        };
        const long long first = std::min(frames, place_of(range_.start));
        const long long last = range_.end ? std::min(frames, place_of(*range_.end)) : frames;
        return {first, std::max(first, last)};
    }

    // CVVDP's score, with each second's JOD at the second's first frame. A
    // ranged run's seconds before the range (its warm-up) are left out, and
    // its score is pooled from its seconds' JODs as they are saved (float),
    // as a range cut from a saved result is pooled: the same score either
    // way. Its frames are saved with it (range_frames; a whole run's reach
    // in cvvdp_frames_reached).
    SequenceMetricResult cvvdp_result() const {
        const VshipDevice& device = plan_.device;
        std::vector<CvvdpWindow> windows;
        for (const CvvdpWindow& window : cvvdp_lane_->windows()) {
            if (window.first >= cvvdp_range_.start && (!cvvdp_range_.end || window.first < *cvvdp_range_.end)) {
                windows.push_back(window);
            }
        }
        if (!cvvdp_range_.whole()) {
            for (CvvdpWindow& window : windows) {
                window.jod = static_cast<float>(window.jod);
            }
        }
        SequenceMetricResult result;
        result.key = "cvvdp";
        result.score = windows.empty() ? std::nan("") : pool_cvvdp_windows(windows);
        result.provenance = {"Vship/cvvdp",
                             build_name(),
                             "gpu",
                             score_id("cvvdp"),
                             {{"gpu_backend", nlohmann::json(device.backend).dump()},
                              {"gpu_name", nlohmann::json(device.name).dump()},
                              {"display", cvvdp_->display.identity().dump()},
                              {"resize_to_display", nlohmann::json(cvvdp_->resize_to_display).dump()},
                              {"timeline", nlohmann::json("JOD of each second of video").dump()},
                              {"color_tags", nlohmann::json(score_identity::vship_colour_tags).dump()}},
                             build_stamp()};
        if (!windows.empty()) {
            // Where its run reached, which the length of its last second
            // needs: a ranged run's in its range_frames, a whole run's on its
            // own, for a range to be cut from it (metric_cache.cpp).
            const long long reached = windows.back().first + windows.back().frames;
            if (request_.options.compared_range().whole()) {
                result.provenance.parameters["cvvdp_frames_reached"] = nlohmann::json(reached).dump();
            } else {
                // A range's score, marked as one even where its nearest
                // seconds are the whole videos' ("frame 5 to the end" at 24
                // fps): a range's saved scores are only taken marked.
                mark_range(result.provenance, FrameRange{cvvdp_range_.start, reached, 0, std::nullopt}, reached);
            }
        }
        for (const CvvdpWindow& window : windows) {
            result.frame.push_back(static_cast<int>(window.first));
            result.time.push_back(static_cast<double>(static_cast<int>(window.first)) /
                                  std::max(request_.source.fps, 1.0));
            result.values.push_back(static_cast<float>(window.jod));
        }
        return result;
    }

    const PerceptualRequest& request_;
    const PassPlan& plan_;
    bool native_;
    const ProgressCallback& on_progress_;
    const StatusCallback& on_status_;
    const CancelToken& cancel_;
    const VshipLibrary& library_;
    std::array<VideoPlan, 2> videos_;
    int step_ = 1;
    std::vector<std::string> frame_keys_;  // the metrics scored per frame: all but CVVDP
    std::optional<CvvdpSettings> cvvdp_;   // with CVVDP, the display it models
    Rational numbering_rate_;
    // The frames compared and decoded; and CVVDP's, its whole seconds (of a
    // range of frames, the nearest: range_ then decodes both).
    FrameRange range_;
    FrameRange cvvdp_range_;
    long long expected_frames_ = 0;
    bool read_near_range_ = false;  // a video of the pass starts near the range, not at its start
    long long total_units_ = 1;
    std::mutex decode_mutex_;
    HardwareDecoding decode_;  // where each video is decoded, as statuses report it
    std::vector<std::unique_ptr<FrameRing>> streams_;  // the source's, then the test video's
    Planes source_planes_;
    Planes distorted_planes_;
    std::vector<std::unique_ptr<MetricLane>> lanes_;  // each frame metric's, in turn
    std::unique_ptr<CvvdpLane> cvvdp_lane_;
    std::map<std::string, std::unique_ptr<ScoreArray>, std::less<>> scores_;
    std::atomic<bool> abort_{false};
    std::mutex slots_mutex_;
    std::map<long long, std::array<int, 3>> pending_;  // pair -> [metrics left, source slot, test slot]
    std::array<std::map<int, int>, 2> held_;           // each stream's slots -> how many hold them
    std::optional<std::chrono::steady_clock::time_point> last_report_;
};

// ------------------------------------------------- a pass in its own process

nlohmann::json request_json(const PerceptualRequest& request, const PassPlan& plan) {
    return {{"ffmpeg", request.environment.ffmpeg},
            {"ffprobe", request.environment.ffprobe},
            {"source", video_json(request.source)},
            {"distorted", video_json(request.distorted)},
            {"options", options_json(child_options(request.options))},
            {"backends", request.backends},
            {"cvvdp", request.cvvdp.parameters()},
            {"keys", plan.keys},
            {"device", vship_device_json(plan.device)},
            {"source_crop", crop_json(plan.source_crop)},
            {"distorted_crop", crop_json(plan.distorted_crop)},
            {"decoding",
             {{"source", plan.decoding.source ? nlohmann::json(*plan.decoding.source) : nlohmann::json()},
              {"distorted", plan.decoding.distorted ? nlohmann::json(*plan.decoding.distorted) : nlohmann::json()}}},
            {"vship_build", std::string(vship_build_value(plan.build))},
            {"app_decoding_refused", app_decoding_refused(request.source.path, request.distorted.path)},
            {"timestamps_repeat",
             timestamps_repeat_json(request.environment.ffprobe, request.source.path, request.distorted.path)}};
}

// One pass in this process (the Python app's _score_vship_pass), with the
// videos that a decoder of the app's takes decoded here, made again where
// that can give its scores (remade_vship_pass).
PerceptualTaskOutput score_vship_pass(const PerceptualRequest& request, const PassPlan& plan,
                                      const ProgressCallback& on_progress, const StatusCallback& on_status,
                                      const CancelToken& cancel) {
    return remade_vship_pass(
        [&](bool native) { return VshipPass(request, plan, native, on_progress, on_status, cancel).run(); },
        on_status, cancel,
        !app_decoding_refused(request.source.path, request.distorted.path) &&
            !timestamps_repeat_early(request.environment.ffprobe, request.source.path) &&
            !timestamps_repeat_early(request.environment.ffprobe, request.distorted.path));
}

// One attempt of run_vship_pass in a process of its own: the pass's output or the video it cut short,
// `vvdec_used` set where it opened vvdec-vulkan.
void run_vship_child(const PerceptualRequest& request, const PassPlan& plan, const ProgressCallback& on_progress,
                     const StatusCallback& on_status, const CancelToken& cancel, bool& vvdec_used,
                     PerceptualTaskOutput& output, std::optional<std::string>& cut_short) {
    run_isolated(
        "vship-pass", "Vship", request_json(request, plan),
        [&](const nlohmann::json& message) {
            if (message.contains("progress") && on_progress) {
                const nlohmann::json& counts = message["progress"];
                on_progress(counts.at(0).get<long long>(), counts.at(1).get<long long>(), counts.at(2).get<double>());
            } else if (message.contains("status")) {
                take_child_status(status_from_json(message["status"]), on_status, vvdec_used);
            }
        },
        cancel, [&](const nlohmann::json& result, const std::filesystem::path& folder) {
            if (result.contains("cut_short")) {
                cut_short = result.at("cut_short").get<std::string>();
            } else {
                output = perceptual_output_from(result, folder);
            }
        });
}

}  // namespace

namespace vship_parts {

// One pass, in a process of its own where a program to run it is set (the
// Python app's _run_vship_pass): Vship and the GPU's driver run in the
// process that loads them, and a crash in either then ends only that
// process, failing the pass like any other GPU failure.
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
    PerceptualTaskOutput output;
    std::optional<std::string> cut_short;
    // A pass that opened vvdec-vulkan and then failed or crashed, where it did not turn vvdec-vulkan off itself, is
    // made once more with it off (the app's VVdeC on the CPU)
    for (bool retried = false;; retried = true) {
        bool vvdec_used = false;
        try {
            run_vship_child(request, plan, on_progress, on_status, cancel, vvdec_used, output, cut_short);
            break;
        } catch (const std::runtime_error& error) {
            if (ends_the_run(error)) {
                throw;  // the child's, kept by run_isolated
            }
            if (!retried && vvdec_used && !vvdec_turned_off()) {
                turn_off_vvdec(std::string("its pass failed: ") + error.what(), on_status);
                continue;
            }
            if (dynamic_cast<const IsolatedCrashError*>(&error) != nullptr) {
                logger.error("Vship pass (" + metric_labels(plan.keys, ", ") + ") failed: " + error.what());
                throw VshipUnavailableError("Vship GPU calculation failed: " + std::string(error.what()));
            }
            throw VshipUnavailableError(error.what());  // the child's own error, as its message
        }
    }
    if (cut_short) {
        // A video cut short keeps its kind, so that it is not retried on the
        // CPU.
        throw ComparisonCutShortError(*cut_short);
    }
    return output;
}

}  // namespace vship_parts

nlohmann::json vship_pass_task(const nlohmann::json& request, const std::filesystem::path& folder) {
    PerceptualRequest perceptual;
    perceptual.environment.ffmpeg = request.at("ffmpeg").get<std::string>();
    perceptual.environment.ffprobe = request.at("ffprobe").get<std::string>();
    perceptual.source = video_from(request.at("source"));
    perceptual.distorted = video_from(request.at("distorted"));
    perceptual.options = options_from(request.at("options"));
    request.at("backends").get_to(perceptual.backends);
    perceptual.cvvdp = CvvdpSettings::from_parameters(request.at("cvvdp"));
    PassPlan plan;
    request.at("keys").get_to(plan.keys);
    plan.device = vship_device_from(request.at("device")).value();
    plan.source_crop = crop_from(request.at("source_crop"));
    plan.distorted_crop = crop_from(request.at("distorted_crop"));
    const nlohmann::json& decoding = request.at("decoding");
    plan.decoding.source =
        decoding.at("source").is_null() ? std::nullopt : std::optional(decoding.at("source").get<std::string>());
    plan.decoding.distorted = decoding.at("distorted").is_null()
                                  ? std::nullopt
                                  : std::optional(decoding.at("distorted").get<std::string>());
    // VideoToolbox's set-up while the pass plans and opens its videos, where its decoder decodes one.
    const std::future<void> apple_warmup = warm_apple_decoder(plan.decoding);
    plan.build = vship_build_from(request.value("vship_build", std::string()));
    try {
        const PerceptualTaskOutput output = score_vship_pass(
            perceptual, plan,
            [](long long done, long long whole, double fps) {
                send_isolated_message({{"progress", {done, whole, fps}}});
            },
            [](const RunStatus& status) { send_isolated_message({{"status", status_json(status)}}); },
            CancelToken());  // the parent cancels by ending this process
        return perceptual_output_json(output, folder);
    } catch (const ComparisonCutShortError& error) {
        return {{"cut_short", error.what()}};
    }
}

}  // namespace vml
