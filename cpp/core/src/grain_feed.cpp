#include "vml/grain_feed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <numeric>
#include <set>
#include <thread>
#include <utility>

#include "decode_plan_parts.h"
#include "isolated_parts.h"
#include "vml/app_decoders.h"
#include "vml/app_log.h"
#include "vml/film_grain_scoring.h"
#include "vml/frame_sync.h"
#include "vml/gpu_frames.h"
#include "vml/isolated.h"
#include "vml/number_format.h"
#include "vml/platform/pipe.h"
#include "vml/platform/system.h"
#include "vml/python_text.h"
#include "vml/range_seek_proof.h"
#include "vml/run_errors.h"
#include "vml/run_json.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.grain_feed");

// VML_FEED=all: every video the app's software decoder takes is fed.
bool feeding_all() { return platform::environment_variable("VML_FEED").value_or("") == "all"; }

// The pictures fed: the whole picture at its own size, every plane of its own
// chroma layout, 10-bit samples in the low bits of 16 (yuv420p10le's layout); a resolution test's
// scaling is left to FFmpeg's filters, after the feed. Throws
// GpuDecodeUnavailableError where the software decoder takes no such plan.
DecodePlan feed_plan(VideoInfo info) {
    info.resample_via.reset();
    return plan_decode(info, std::nullopt, 6, false, std::nullopt, std::string(default_scaler), true);
}

// SmallLuma as picture_feed_task's request carries it.
nlohmann::json small_luma_json(const SmallLuma& luma) {
    return {{"crop", crop_json(luma.crop)},
            {"width", luma.width},
            {"height", luma.height},
            {"runs", luma.runs},
            {"from_seeks", luma.from_seeks}};
}

SmallLuma small_luma_from(const nlohmann::json& text) {
    return {crop_from(text.at("crop")), text.at("width").get<int>(), text.at("height").get<int>(),
            text.at("runs").get<std::vector<std::pair<long long, long long>>>(), text.at("from_seeks").get<bool>()};
}

// rawvideo's name for the plan's pictures, as the decoder gives them (any
// other format would be converted on the way, which FFmpeg's own decoding of
// the file does not do).
std::optional<std::string> raw_format(const VideoInfo& info) {
    static const std::set<std::string, std::less<>> fed{"yuv420p",     "yuv422p",     "yuv444p",
                                                        "yuv420p10le", "yuv422p10le", "yuv444p10le"};
    const std::string format = ascii_lower(info.pix_fmt);
    return fed.contains(format) ? std::optional(format) : std::nullopt;
}

// A colour tag as a decoder option: ffprobe's name of it, renamed where the
// option's differs, and the names the option takes (libavcodec's
// options_table.h, FFmpeg 9).
struct DecoderTag {
    std::string option;
    std::string VideoInfo::* field;
    std::set<std::string, std::less<>> names;
};

const std::array<DecoderTag, 5>& decoder_tags() {
    static const std::array<DecoderTag, 5> tags{{
        {"-color_range", &VideoInfo::color_range, {"tv", "pc"}},
        {"-color_primaries", &VideoInfo::color_primaries,
         {"bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "film", "bt2020", "smpte428", "smpte431", "smpte432",
          "jedec-p22", "ebu3213"}},
        {"-color_trc", &VideoInfo::color_transfer,
         {"bt709", "bt470m", "bt470bg", "smpte170m", "smpte240m", "linear", "log100", "log316", "iec61966-2-4",
          "bt1361e", "iec61966-2-1", "bt2020-10", "bt2020-12", "smpte2084", "smpte428", "arib-std-b67"}},
        {"-colorspace", &VideoInfo::color_space,
         {"rgb", "bt709", "fcc", "bt470bg", "smpte170m", "smpte240m", "ycgco", "bt2020nc", "bt2020c", "smpte2085",
          "chroma-derived-nc", "chroma-derived-c", "ictcp", "ipt-c2", "ycgco-re", "ycgco-ro"}},
        {"-chroma_sample_location", &VideoInfo::chroma_location,
         {"left", "center", "topleft", "top", "bottomleft", "bottom"}},
    }};
    return tags;
}

// A feeding's failure as the caller is to see it: Cancelled and refusals as
// they are, anything else final (FilmGrainRefusal), since the app's decoder
// is the only one for the video's pictures and no other route would do
// better.
[[noreturn]] void throw_final(const std::exception_ptr& failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const Cancelled&) {
        throw;
    } catch (const FilmGrainRefusal&) {
        throw;
    } catch (const std::exception& error) {
        // Not a failure of the decoding itself (that is a FilmGrainRefusal with decode_failed() from the
        // feeding: picture_feed_task): its process crashed or did not start, say.
        throw FilmGrainRefusal(std::string("VideoMetricsLab could not decode its pictures: ") + error.what());
    }
}

// The frame rate FFmpeg gives the file's stream, which xpsnr's temporal mode
// goes by (libavformat's av_guess_frame_rate): its nominal rate
// (r_frame_rate), but the average where that is below 70 and the nominal
// above 210. (A codec coded in fields may get its own rate there too; VVC is
// not one.) A raw stream's is the one it is read at.
double fed_rate(const VideoInfo& info) {
    if (info.timed_raw || info.nominal_fps <= 0) {
        return info.fps;
    }
    if (info.average_fps > 0 && info.average_fps < 70 && info.nominal_fps > 210) {
        return info.average_fps;
    }
    return info.nominal_fps;
}

}  // namespace

DecodePlan small_luma_plan(VideoInfo info, const SmallLuma& luma) {
    info.with_film_grain = false;
    info.resample_via.reset();
    return plan_decode(info, luma.crop, 6, true, std::pair(luma.width, luma.height), small_luma_scaler);
}

std::optional<RangeSeek> small_luma_seek(const VideoInfo& info, const SmallLuma& luma, long long first,
                                         const std::string& ffmpeg, const std::string& ffprobe,
                                         const CancelToken& cancel) {
    DecodePlan plan = small_luma_plan(info, luma);
    plan_range_seek(plan, info, first, ffmpeg, ffprobe, cancel, GridReach::whole_file);
    return plan.seek;
}

bool fed_to_ffmpeg(const VideoInfo& info) {
    if (only_the_app_decodes(info)) {
        return true;  // refused where it cannot be fed: FFmpeg would score it wrongly, or not at all
    }
    return (decoded_by_the_app(info) || feeding_all()) && !feed_refusal(info);
}

std::optional<std::string> feed_refusal(const VideoInfo& info) {
    if (!info.scaled_to && !software_decoder_bundled()) {  // a change partway is the reason to give first
        return "VideoMetricsLab's own decoder is not here (or VML_SOFTWARE_DECODE=ffmpeg turned it off)";
    }
    return feed_format_refusal(info);
}

std::optional<std::string> feed_format_refusal(const VideoInfo& info) {
    if (info.scaled_to) {
        return info.keeps_its_size
                   ? "its format, such as its bit depth or color tags, changes during the video, which pictures fed to "
                     "FFmpeg in one format cannot follow"
                   : "its size changes during the video, which pictures fed to FFmpeg at one size cannot follow";
    }
    try {
        feed_plan(info);
    } catch (const GpuDecodeUnavailableError& error) {
        return std::string("VideoMetricsLab's decoder does not decode it: ") + error.what();
    }
    if (!feed_input_options(info)) {
        return "its pixel format or a color tag has no rawvideo equivalent for FFmpeg";
    }
    return std::nullopt;
}

std::optional<std::string> gpu_feed_decoder(const VideoInfo& info, const std::optional<std::string>& hwaccel) {
    if (!hwaccel || fed_to_ffmpeg(info) || feed_format_refusal(info)) {
        return std::nullopt;
    }
    const std::optional<std::string> decoder = decoder_here(hwaccel);
    return decoder != software_decoder ? decoder : std::nullopt;
}

bool windows_from_the_app(const VideoInfo& info) {
    const AppDecodedCodec* codec = app_decoded_codec(ascii_lower(info.codec_name));
    return codec != nullptr && (!info.is_raw_stream() || !codec->ffmpeg_decodes);
}

std::optional<std::string> unfed_failure(const VideoInfo& info, const FilmGrainRefusal& refusal) {
    const AppDecodedCodec* codec = app_decoded_codec(ascii_lower(info.codec_name));
    if (codec == nullptr || codec->ffmpeg_decodes) {
        return std::nullopt;
    }
    return std::string(codec->decoder) + " could not decode it here, and FFmpeg does not (" + refusal.what() + ")";
}

namespace {

// `seconds` (0 or more) as FFmpeg reads the text seek_timing.cpp's trim_filter
// gives it: microseconds.
long long trim_microseconds(double seconds) { return microseconds_of(format_fixed(seconds, 9)).value(); }

// `microseconds` in ticks of `time_base`, to the nearest, halves away from 0,
// as av_rescale_q gives trim's start.
long long ticks_of(long long microseconds, Rational time_base) {
    const long long scaled = microseconds * time_base.denominator;
    const long long per_tick = 1'000'000LL * time_base.numerator;
    return (scaled + per_tick / 2) / per_tick;
}

}  // namespace

WindowCut::WindowCut(Rational time_base, double length, double skip)
    : time_base_(time_base),
      length_ms_(std::llround(length * 1000)),
      skip_pts_(skip > 0 ? ticks_of(trim_microseconds(skip), time_base) : 0) {}

WindowCut::Take WindowCut::take(long long pts) const {
    if (pts < 0 || pts < skip_pts_) {
        return Take::skip;
    }
    // pts * numerator / denominator seconds against length_ms_ / 1000, in
    // whole numbers.
    const bool past_the_end = pts * time_base_.numerator * 1000 >= length_ms_ * time_base_.denominator;
    return past_the_end ? Take::feed_and_end : Take::feed;
}

std::optional<long long> ticks_between_starts(Rational time_base, double from, double to) {
    // (to - from) microseconds * denominator / (numerator * 10^6) ticks: a
    // gap of 3 hours in a 1/1200000 time base is under 2^54.
    const long long scaled = (trim_microseconds(to) - trim_microseconds(from)) * time_base.denominator;
    const long long per_tick = 1'000'000LL * time_base.numerator;
    if (per_tick <= 0 || scaled % per_tick != 0) {
        return std::nullopt;
    }
    return scaled / per_tick;
}

std::optional<std::vector<std::string>> feed_input_options(const VideoInfo& info) {
    const std::optional<std::string> format = raw_format(info);
    if (!format) {
        return std::nullopt;
    }
    std::vector<std::string> options{"-f",           "rawvideo",
                                     "-video_size",  std::to_string(info.width) + "x" + std::to_string(info.height),
                                     "-pixel_format", *format,
                                     "-framerate",   python_repr(fed_rate(info))};
    for (const DecoderTag& tag : decoder_tags()) {
        std::string name = ascii_lower(info.*tag.field);
        if (name.empty() || name == "unknown" || name == "unspecified") {
            continue;  // untagged, as the file's frames are
        }
        if (name == "gbr") {
            name = "rgb";  // ffprobe's name of RGB's matrix, not the option's
        }
        if (!tag.names.contains(name)) {
            return std::nullopt;
        }
        options.insert(options.end(), {tag.option, name});
    }
    return options;
}

namespace {

// The feeding process's message that its decoding failed over repeated timestamps (DecodeFailure), sent before
// its refusal, which says it in words only.
constexpr const char* timestamps_repeat_message = "timestamps_repeat";
// The same of a seek refused (SeekRefused): why.
constexpr const char* seek_refused_message = "seek_refused";

}  // namespace

struct PictureFeed::State {
    std::string file_name;          // for the log
    bool for_lining_up = false;     // SmallLuma's, read by this process; else fed to a run's FFmpeg
    std::string pipe_path = platform::OutboundPipe::unique_path("feed");
    std::vector<std::string> arguments;
    std::thread feeding;
    std::mutex mutex;
    std::condition_variable changed;
    bool ready = false;  // the pipe is there to open
    bool ended = false;  // the feeding is over
    nlohmann::json result;
    std::exception_ptr failure;
    StatusCallback on_status;
    bool vvdec_used = false;  // the feeding process opened vvdec-vulkan (its vvdec_used status)
    std::string gpu_decoder;  // the GPU's decoder the video is decoded by, or nothing for the app's own
    bool gpu_wrong = false;   // that decoder failed (its gpu_decoder_failed status): the GPU is not to be trusted
    DecodeFailure failure_kind = DecodeFailure::other;  // what the feeding process said of its decoding's failure
    std::optional<std::string> seek_refused;            // and of its seek, where that was refused

    // A message of the feeding process's: its pipe is there, why its decoding failed, or a status.
    void take(const nlohmann::json& message) {
        if (message.value("ready", false)) {
            const std::lock_guard lock(mutex);
            ready = true;
            changed.notify_all();
        } else if (message.value(timestamps_repeat_message, false)) {
            const std::lock_guard lock(mutex);
            failure_kind = DecodeFailure::timestamps_repeat;
        } else if (const auto refused = message.find(seek_refused_message); refused != message.end()) {
            const std::lock_guard lock(mutex);
            seek_refused = refused->get<std::string>();
        } else if (const auto status = message.find("status"); status != message.end()) {
            const RunStatus taken = status_from_json(*status);
            if (taken.kind == StatusKind::gpu_decoder_failed) {
                const std::lock_guard lock(mutex);
                gpu_wrong = true;
                if (for_lining_up) {
                    return;  // its reader's to judge (VideoReads): a run's trust is its own (distrust_gpu_decoding)
                }
            }
            take_child_status(taken, on_status, vvdec_used);
        }
    }

    // The feeding's failure as the caller is to see it: GpuFeedFailed where a GPU's decoder decoded the video,
    // VvdecFeedFailed where vvdec-vulkan did and is still on (it is turned off here), otherwise as throw_final has
    // it.
    [[noreturn]] void throw_failure() {
        if (seek_refused) {
            throw SeekRefused(*seek_refused);
        }
        if (!gpu_decoder.empty()) {
            try {
                std::rethrow_exception(failure);
            } catch (const Cancelled&) {
                throw;
            } catch (const IsolatedCrashError& error) {
                // Taken as the decoder's failure, so that no later pass tries it again
                throw GpuFeedFailed(std::string("the feeding process crashed: ") + error.what(), gpu_decoder, true);
            } catch (const FilmGrainRefusal& error) {
                // The feeding's own failure (picture_feed_task's), final only for the app's own decoder: refused,
                // or failed decoding, the GPU wrong where it said so (gpu_wrong and failure_kind, read after the
                // feeding has ended)
                throw GpuFeedFailed(error.what(), gpu_decoder, gpu_wrong, failure_kind);
            } catch (const std::exception& error) {
                if (ends_the_run(error)) {
                    throw;  // no other decoding would go on
                }
                // It failed to start, say
                throw GpuFeedFailed(error.what(), gpu_decoder, gpu_wrong, failure_kind);
            }
        }
        if (vvdec_used && !vvdec_turned_off()) {
            try {
                std::rethrow_exception(failure);
            } catch (const Cancelled&) {
                throw;
            } catch (const std::exception& error) {
                const std::string reason = std::string("feeding FFmpeg failed: ") + error.what();
                turn_off_vvdec(reason, on_status);
                throw VvdecFeedFailed(reason);
            }
        }
        throw_final(failure);
    }
};

PictureFeed::PictureFeed(const VideoInfo& info, const std::string& ffmpeg, const std::string& ffprobe,
                         const CancelToken& cancel, const std::vector<FeedWindow>& windows, bool vvdec,
                         const StatusCallback& on_status, const std::string& decoder)
    : state_(std::make_unique<State>()) {
    const bool on_gpu = decoder != software_decoder;
    if (const std::optional<std::string> refusal = on_gpu ? feed_format_refusal(info) : feed_refusal(info)) {
        if (on_gpu) {
            throw GpuFeedFailed(*refusal, decoder, false);
        }
        throw FilmGrainRefusal(*refusal);
    }
    State& state = *state_;
    state.arguments = *feed_input_options(info);
    state.arguments.insert(state.arguments.end(), {"-i", state.pipe_path});
    state.on_status = on_status;
    nlohmann::json request = {
        {"video", video_json(info)}, {"ffmpeg", ffmpeg}, {"ffprobe", ffprobe}, {"vvdec", vvdec}};
    if (!windows.empty()) {
        nlohmann::json listed = nlohmann::json::array();
        for (const FeedWindow& window : windows) {
            listed.push_back({{"start", window.start}, {"length", window.length}, {"skip", window.skip}});
        }
        request["windows"] = std::move(listed);
    }
    // On a GPU's decoder, its process is asked to stop by a Cancel (ChildGpu).
    start(std::move(request), decoder,
          on_gpu || (vvdec && info.codec_name == "vvc") ? ChildGpu::decoder : ChildGpu::none, cancel);
}

PictureFeed::PictureFeed(const VideoInfo& info, const SmallLuma& luma, const std::string& decoder,
                         const std::string& ffmpeg, const std::string& ffprobe, const CancelToken& cancel)
    : state_(std::make_unique<State>()) {
    state_->for_lining_up = true;
    const DecodePlan plan = small_luma_plan(info, luma);
    if (const std::optional<std::string> refusal = scaling_refusal(plan, ffmpeg, cancel)) {
        throw GpuDecodeUnavailableError(*refusal, decoder);
    }
    nlohmann::json request = {
        {"video", video_json(info)}, {"ffmpeg", ffmpeg}, {"ffprobe", ffprobe}, {"small_luma", small_luma_json(luma)}};
    // What this process has found out of the file and of FFmpeg, not to be found again by each feeding
    request["range_proofs"] = isolated_parts::range_proofs_json(range_proofs_of({info.path}));
    if (plan.scaled()) {
        request["column_rounding"] = frames_parts::ffmpeg_column_rounding(ffmpeg, plan.scaler).value();
    }
    start(std::move(request), decoder, decoder == software_decoder ? ChildGpu::none : ChildGpu::decoder, cancel);
}

void PictureFeed::start(nlohmann::json request, const std::string& decoder, ChildGpu gpu, const CancelToken& cancel) {
    State& state = *state_;
    if (decoder != software_decoder) {
        state.gpu_decoder = decoder;
    }
    state.file_name = platform::path_text(video_from(request.at("video")).path.filename());
    request["pipe"] = state.pipe_path;
    request["decoder"] = decoder;
    state.feeding = std::thread([&state, request = std::move(request), &cancel, gpu] {
        nlohmann::json result;
        std::exception_ptr failure;
        const auto take = [&state](const nlohmann::json& message) { state.take(message); };
        try {
            if (isolation_program()) {
                result = run_isolated("grain-feed", "The app's decoder", request, take, cancel, {}, gpu);
            } else {
                result = picture_feed_task(request, take);  // the tests: no program to run it in
            }
        } catch (...) {
            failure = std::current_exception();
        }
        const std::lock_guard lock(state.mutex);
        state.result = std::move(result);
        state.failure = failure;
        state.ended = true;
        state.changed.notify_all();
    });
    std::unique_lock lock(state.mutex);
    state.changed.wait(lock, [&state] { return state.ready || state.ended; });
    if (!state.ready) {
        lock.unlock();
        state.feeding.join();
        if (!state.failure) {
            state.failure = std::make_exception_ptr(std::runtime_error("it ended before its pipe was made"));
        }
        state.throw_failure();
    }
}

PictureFeed::~PictureFeed() {
    if (state_->feeding.joinable()) {
        // A feeding still waiting for FFmpeg to open its pipe goes on, finds
        // no reader and ends.
        platform::OutboundPipe::touch(state_->pipe_path);
        state_->feeding.join();
    }
}

const std::vector<std::string>& PictureFeed::input_arguments() const { return state_->arguments; }

const std::string& PictureFeed::pipe_path() const { return state_->pipe_path; }

void PictureFeed::finish() {
    State& state = *state_;
    platform::OutboundPipe::touch(state.pipe_path);  // FFmpeg may have ended before opening it
    state.feeding.join();
    if (!state.failure) {
        // Fed to the video's end, or FFmpeg stopped reading first: where its
        // run was to end (a range's end), or failing, which its caller
        // reports.
        logger.info(state.file_name + ": " + std::to_string(state.result.value("frames", 0LL)) +
                    " pictures decoded by the app for " + (state.for_lining_up ? "lining up" : "FFmpeg") +
                    (state.gpu_decoder.empty() ? std::string() : " (by the GPU's decoder, " + state.gpu_decoder + ")") +
                    (state.result.value("reader_gone", false) ? ", until it stopped reading" : ""));
        return;
    }
    state.throw_failure();
}

std::vector<long long> PictureFeed::fed_per_window() const {
    return state_->result.value("fed", std::vector<long long>());
}

void report_vvdec_feed_failed(const VvdecFeedFailed& error, const StatusCallback& on_status) {
    logger.warning(std::string("FFmpeg's pictures from vvdec-vulkan failed; again with VVdeC: ") + error.what());
    if (on_status) {
        on_status(other_decoder_status(error, "with VVdeC on the CPU"));
    }
}

PairFeeds::PairFeeds(const VideoInfo* source, const VideoInfo* distorted, const std::string& ffmpeg,
                     const std::string& ffprobe, const CancelToken& cancel, bool vvdec,
                     const StatusCallback& on_status, const HardwareDecoding& gpu) {
    // Both refusals before either feeding starts; a video the app decodes that
    // cannot be fed is decoded by FFmpeg where FFmpeg can (app_decoders.h),
    // and the log says why.
    for (const VideoInfo* info : {distorted, source}) {
        if (info == nullptr || !(decoded_by_the_app(*info) || fed_to_ffmpeg(*info))) {
            continue;
        }
        const std::optional<std::string> refusal = feed_refusal(*info);
        if (fed_to_ffmpeg(*info) && refusal) {
            throw FilmGrainRefusal(*refusal);
        }
        if (refusal && decoded_by_the_app(*info)) {
            logger.info(platform::path_text(info->path.filename()) + ": decoded by FFmpeg, not the app's decoder: " +
                        *refusal);
        }
    }
    // The app's own feeding where fed_to_ffmpeg says, else the GPU's decoder where `gpu` names one.
    const auto feed = [&](const VideoInfo* info, const std::optional<std::string>& hwaccel,
                          std::optional<PictureFeed>& into) {
        if (info == nullptr) {
            return;
        }
        if (fed_to_ffmpeg(*info)) {
            into.emplace(*info, ffmpeg, ffprobe, cancel, std::vector<FeedWindow>(), vvdec, on_status);
        } else if (const std::optional<std::string> decoder = gpu_feed_decoder(*info, hwaccel)) {
            into.emplace(*info, ffmpeg, ffprobe, cancel, std::vector<FeedWindow>(), false, on_status, *decoder);
        }
    };
    feed(distorted, gpu.distorted, distorted_);
    feed(source, gpu.source, source_);
}

HardwareDecoding PairFeeds::decoding(HardwareDecoding decoding) const {
    if (source_) {
        decoding.source.reset();
    }
    if (distorted_) {
        decoding.distorted.reset();
    }
    return decoding;
}

void PairFeeds::finish() {
    if (distorted_) {
        distorted_->finish();
    }
    if (source_) {
        source_->finish();
    }
}

namespace {

// Where one decoding may go on from a window to the next
// (FeedingStream::decode_on_to): a file in a container with an index of its
// keyframes' times (Matroska, MP4), on which a seek lands as -ss does. Not a
// raw stream (its timestamps made up as it is read), MPEG-TS (FFmpeg corrects
// its timestamp jumps by what it read since the seek), a video read with
// -copyts (DecodePlan::seek), or AV2 (read by the app itself).
bool decodes_on_from_a_seek(const VideoInfo& info, const DecodePlan& plan) {
    const std::string format = ascii_lower(info.format_name);
    return !plan.untimed && !plan.seek && plan.codec != "av2" &&
           (format.find("matroska") != std::string::npos || format.starts_with("mov,"));
}

// A gap between windows decoded on rather than sought, at most: a seek
// starts a new reader and decoder, and decodes from the keyframe before its
// start all the same (the longest such pre-roll seen counts too).
constexpr double decode_on_seconds = 2;

// The decoding picture_feed_task feeds from: the app's decoder reading the
// video from a seek (or its start), and opened again at a later window's
// start where decoding on to it would not give the pictures that seek gives,
// or would take longer.
class FeedingStream {
public:
    FeedingStream(const VideoInfo& info, const DecodePlan& plan, const nlohmann::json& request,
                  const std::function<void(const nlohmann::json&)>& send)
        : info_(info),
          plan_(plan),
          ffmpeg_(request.at("ffmpeg").get<std::string>()),
          ffprobe_(request.at("ffprobe").get<std::string>()),
          decoder_(request.value("decoder", std::string(software_decoder))),
          vvdec_(vvdec_chosen(plan, request.value("vvdec", false))),
          decodes_on_(decodes_on_from_a_seek(info, plan)),
          send_(send) {}

    // Opens the decoding at `start` (-ss), or the video's start, by the
    // request's decoder (the app's software one, or a GPU's). VVC on the
    // GPU where asked for, on the GPU vvdec-vulkan picks; where it cannot
    // start, VVdeC on the CPU, the same pictures, and vvdec-vulkan off for
    // the run (the parent takes the vvdec_off status in).
    void open(std::optional<double> start) {
        stream_.reset();
        opened_at_ = start;
        last_pts_.reset();
        ended_ = false;
        if (vvdec_) {
            if (!said_vvdec_) {  // before it opens: a crash counts
                say({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});
                said_vvdec_ = true;
            }
            try {
                stream_.emplace(info_, plan_, -1, 4, vvdec_decoder, ffmpeg_, ffprobe_, false, start);
                picture_ = stream_->importable_buffer();
            } catch (const GpuDecodeUnavailableError& error) {
                stream_.reset();
                vvdec_ = false;
                logger.info(platform::path_text(info_.path.filename()) + ": not decoded by vvdec-vulkan (" +
                            error.what() + ")");
                say({error.what(), StatusKind::vvdec_off});
            }
        }
        if (!stream_) {
            stream_.emplace(info_, plan_, 0, 4, decoder_, ffmpeg_, ffprobe_, false, start);
            own_picture_.resize(plan_.frame_bytes());
            picture_ = own_picture_.data();
        }
        stream_->start();
    }

    // For the next window, from `start`: how many ticks below the open
    // decoding's stamps its pictures are stamped (ticks_between_starts)
    // where the decoding goes on to it: none of the window's pictures taken
    // yet, and the gap short. Otherwise 0, the decoding opened at `start`.
    long long decode_on_to(double start) {
        if (decodes_on_ && opened_at_) {
            const Rational base = time_base();
            const std::optional<long long> ticks = ticks_between_starts(base, *opened_at_, start);
            if (ticks && (!last_pts_ || *ticks > *last_pts_)) {
                const double gap = last_pts_ ? seconds(*ticks - *last_pts_, base) : 0;
                if (gap <= std::max(decode_on_seconds, longest_preroll_)) {
                    return *ticks;
                }
            }
        }
        open(start);
        return 0;
    }

    Rational time_base() { return stream_->time_base(stop_); }

    // The next picture, in order, or nothing at the video's end.
    std::optional<GpuFrameStream::Picture> next() {
        std::optional<GpuFrameStream::Picture> picture;
        if (!ended_) {
            picture = stream_->next(stop_);
        }
        ended_ = !picture;
        if (picture) {
            if (!last_pts_ && opened_at_) {  // the first since a seek: stamped below 0 by its pre-roll
                longest_preroll_ = std::max(longest_preroll_, seconds(-picture->pts, time_base()));
            }
            last_pts_ = picture->pts;
        }
        return picture;
    }

    void release(const GpuFrameStream::Picture& picture) { stream_->release(picture.slot); }

    // Writes `picture` to `pipe` (and releases it); false where the reader
    // has gone.
    bool write(const GpuFrameStream::Picture& picture, platform::OutboundPipe& pipe) {
        stream_->download(picture.slot, {picture_, plan_.frame_bytes()});
        stream_->release(picture.slot);
        return pipe.write(picture_, plan_.frame_bytes());
    }

private:
    static double seconds(long long ticks, Rational base) {
        return static_cast<double>(ticks) * base.numerator / base.denominator;
    }
    void say(const RunStatus& status) { send_({{"status", status_json(status)}}); }

    const VideoInfo& info_;
    const DecodePlan& plan_;
    const std::string ffmpeg_;
    const std::string ffprobe_;
    const std::string decoder_;
    bool vvdec_;
    const bool decodes_on_;
    const std::function<void(const nlohmann::json&)>& send_;
    // The parent's Cancel: asked where it decodes on a GPU, else this process is ended (ChildGpu).
    const CancelToken& stop_ = isolated_stop_token();
    std::optional<GpuFrameStream> stream_;
    std::uint8_t* picture_ = nullptr;  // where each picture is downloaded
    std::vector<std::uint8_t> own_picture_;
    std::optional<double> opened_at_;   // the open decoding's seek
    std::optional<long long> last_pts_;  // the last picture taken from it
    bool ended_ = false;
    double longest_preroll_ = 0;  // seconds, of any seek's decoding
    bool said_vvdec_ = false;
};

// picture_feed_task for lining up: SmallLuma's frames, run after run.
nlohmann::json feed_small_luma(const VideoInfo& info, const SmallLuma& luma, DecodePlan plan,
                               const std::string& decoder, const nlohmann::json& request,
                               const std::function<void(const nlohmann::json&)>& send) {
    const std::string ffmpeg = request.at("ffmpeg").get<std::string>();
    const std::string ffprobe = request.at("ffprobe").get<std::string>();
    if (const auto rounding = request.find("column_rounding"); rounding != request.end()) {
        frames_parts::note_column_rounding(ffmpeg, plan.scaler, rounding->get<Rounding>());
    }
    const CancelToken& stop = isolated_stop_token();
    std::optional<GpuFrameStream> stream;
    const auto open_for = [&](long long first) {
        stream.reset();
        if (luma.from_seeks) {
            plan.seek = small_luma_seek(info, luma, first, ffmpeg, ffprobe, stop);
        }
        stream.emplace(info, plan, 0, 4, decoder, ffmpeg, ffprobe);
        stream->start();
    };
    // Before the pipe is said to be there: a decoder that does not open has not failed in its decoding. The pipe,
    // made after the decoder, goes before it: after a Cancel its reader does not wait for a decoder's slow close.
    open_for(luma.runs.front().first);
    platform::OutboundPipe pipe(request.at("pipe").get<std::string>(), platform::frame_pipe_bytes);
    send({{"ready", true}});
    pipe.connect();
    std::vector<std::uint8_t> picture(plan.frame_bytes());
    std::vector<long long> fed;
    bool reader_gone = false;
    long long at = 0;  // the frames gone, from the video's start
    const auto skip_to = [&](long long first) {
        try {
            return first == at || stream->skip(first - at, stop);
        } catch (const SeekRefused& refused) {
            std::rethrow_if_nested(refused);  // the decoder's failure, on the way there
            throw;
        }
    };
    // Whether another run may follow: not past the video's end, nor with no one reading.
    const auto feed_run = [&](long long first, long long end) {
        if (!skip_to(first)) {
            return false;
        }
        fed.push_back(0);
        for (at = first; at < end; ++at) {
            const std::optional<GpuFrameStream::Picture> next = stream->next(stop);
            if (!next) {
                return false;
            }
            stream->download(next->slot, picture);
            stream->release(next->slot);
            if (!pipe.write(picture.data(), picture.size())) {
                reader_gone = true;
                return false;
            }
            ++fed.back();
        }
        return true;
    };
    for (std::size_t run = 0; run < luma.runs.size(); ++run) {
        if (luma.from_seeks && run > 0) {
            open_for(luma.runs[run].first);
            at = 0;
        }
        if (!feed_run(luma.runs[run].first, luma.runs[run].second)) {
            break;
        }
    }
    return {{"frames", std::accumulate(fed.begin(), fed.end(), 0LL)},
            {"reader_gone", !pipe.finish() || reader_gone},
            {"fed", fed}};
}

}  // namespace

nlohmann::json picture_feed_task(const nlohmann::json& request,
                                 const std::function<void(const nlohmann::json&)>& send) {
    const VideoInfo info = video_from(request.at("video"));
    const auto small = request.find("small_luma");
    const std::optional<SmallLuma> luma =
        small != request.end() ? std::optional(small_luma_from(*small)) : std::nullopt;
    const DecodePlan plan = luma ? small_luma_plan(info, *luma) : feed_plan(info);
    const std::string decoder = request.value("decoder", std::string(software_decoder));
    // VideoToolbox's set-up while the decoder is asked and opened, where it is the apple one.
    const std::future<void> apple_warmup = warm_apple_decoder(decoder);
    if (const auto [supported, refusal] = decoder_supports(0, plan, decoder); !supported) {
        throw FilmGrainRefusal("VideoMetricsLab's decoder does not decode it: " + refusal);
    }
    std::vector<FeedWindow> windows;
    for (const nlohmann::json& window : request.value("windows", nlohmann::json::array())) {
        windows.push_back(
            {window.at("start").get<double>(), window.at("length").get<double>(), window.value("skip", 0.0)});
    }
    try {
        if (luma) {
            return feed_small_luma(info, *luma, plan, decoder, request, send);
        }
        platform::OutboundPipe pipe(request.at("pipe").get<std::string>(), platform::frame_pipe_bytes);
        send({{"ready", true}});
        FeedingStream stream(info, plan, request, send);
        // Decoding starts while FFmpeg starts and opens its inputs; a window's
        // packets are read from its start, as FFmpeg's -ss reads them.
        stream.open(windows.empty() ? std::nullopt : std::optional(windows.front().start));
        pipe.connect();
        long long frames = 0;
        std::vector<long long> fed;
        const auto result = [&](bool reader_gone) {
            return nlohmann::json{{"frames", frames}, {"reader_gone", reader_gone}, {"fed", fed}};
        };
        if (windows.empty()) {
            while (const std::optional<GpuFrameStream::Picture> next = stream.next()) {
                if (!stream.write(*next, pipe)) {
                    return result(true);
                }
                ++frames;
            }
        }
        for (std::size_t at = 0; at < windows.size(); ++at) {
            const FeedWindow& window = windows[at];
            const long long shift = at == 0 ? 0 : stream.decode_on_to(window.start);  // reopened there where not
            const WindowCut cut(stream.time_base(), window.length, window.skip);
            long long fed_here = 0;
            while (const std::optional<GpuFrameStream::Picture> next = stream.next()) {
                const WindowCut::Take take = cut.take(next->pts - shift);
                if (take == WindowCut::Take::skip) {
                    stream.release(*next);
                    continue;
                }
                if (!stream.write(*next, pipe)) {
                    fed.push_back(fed_here);
                    return result(true);
                }
                ++frames;
                ++fed_here;
                if (take == WindowCut::Take::feed_and_end) {
                    break;
                }
            }
            fed.push_back(fed_here);
        }
        return result(!pipe.finish());
    } catch (const SeekRefused& error) {
        send({{seek_refused_message, error.what()}});
        throw;
    } catch (const GpuDecodeFailedError& error) {
        if (error.kind() == DecodeFailure::timestamps_repeat) {
            send({{timestamps_repeat_message, true}});
        }
        if (decoder != software_decoder && error.gpu_decoder()) {
            // The GPU's decoder fed (not vvdec-vulkan, which has its own fallback) was found wrong, not the file's
            // reading: the parent distrusts it (take_child_status)
            send({{"status", status_json({error.what(), StatusKind::gpu_decoder_failed})}});
        }
        // Its decoding began and failed: final, as throw_final has it, and a decode failure
        // (FailureCause::decode_failed) across the process.
        throw FilmGrainRefusal(std::string("VideoMetricsLab could not decode its pictures: ") + error.what(), true);
    }
}

}  // namespace vml
