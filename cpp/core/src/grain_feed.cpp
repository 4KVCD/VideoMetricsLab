#include "vml/grain_feed.h"

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <set>
#include <thread>
#include <utility>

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
#include "vml/run_json.h"

namespace vml {

namespace {

const app_log::Logger logger("vml.grain_feed");

// VML_FEED=all: every video the app's software decoder takes is fed.
bool feeding_all() { return platform::environment_variable("VML_FEED").value_or("") == "all"; }

// The pictures fed: the whole picture at its own size, every plane, 10-bit
// samples in the low bits of 16 (yuv420p10le's layout); a resolution test's
// scaling is left to FFmpeg's filters, after the feed. Throws
// GpuDecodeUnavailableError where the software decoder takes no such plan.
DecodePlan feed_plan(VideoInfo info) {
    info.resample_via.reset();
    return plan_decode(info, std::nullopt, 6);
}

// rawvideo's name for the plan's pictures: 4:2:0 alone, as the decoder
// gives them (any other format would be converted on the way, which FFmpeg's
// own decoding of the file does not do).
std::optional<std::string> raw_format(const VideoInfo& info) {
    const std::string format = ascii_lower(info.pix_fmt);
    if (format == "yuv420p" || format == "yuv420p10le") {
        return format;
    }
    return std::nullopt;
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

bool fed_to_ffmpeg(const VideoInfo& info) {
    if (only_the_app_decodes(info)) {
        return true;  // refused where it cannot be fed: FFmpeg would score it wrongly, or not at all
    }
    return (decoded_by_the_app(info) || feeding_all()) && !feed_refusal(info);
}

std::optional<std::string> feed_refusal(const VideoInfo& info) {
    if (info.scaled_to) {
        return "its size changes during the video, which pictures fed to FFmpeg at one size cannot follow";
    }
    if (!software_decoder_bundled()) {
        return "VideoMetricsLab's own decoder is not here (or VML_SOFTWARE_DECODE=ffmpeg turned it off)";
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

// `seconds` as FFmpeg reads the text frame_extract.cpp's trim_filter gives it
// (9 decimals; av_parse_time keeps 6 of them, cutting the rest): microseconds.
long long trim_microseconds(double seconds) {
    const std::string text = format_fixed(seconds, 9);
    const std::size_t point = text.find('.');
    const long long whole = std::stoll(text.substr(0, point));
    const std::string fraction = point == std::string::npos ? "" : (text.substr(point + 1) + "000000").substr(0, 6);
    return whole * 1'000'000 + (fraction.empty() ? 0 : std::stoll(fraction));
}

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

struct PictureFeed::State {
    std::string file_name;  // for the log
    std::string pipe_path;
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

    // A message of the feeding process's: its pipe is there, or a status.
    void take(const nlohmann::json& message) {
        if (message.value("ready", false)) {
            const std::lock_guard lock(mutex);
            ready = true;
            changed.notify_all();
        } else if (const auto status = message.find("status"); status != message.end()) {
            take_child_status(status_from_json(*status), on_status, vvdec_used);
        }
    }

    // The feeding's failure as the caller is to see it: VvdecFeedFailed where vvdec-vulkan decoded the video and is
    // still on (it is turned off here), otherwise as throw_final has it.
    [[noreturn]] void throw_failure() {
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
                         const CancelToken& cancel, const std::optional<FeedWindow>& window, bool vvdec,
                         const StatusCallback& on_status)
    : state_(std::make_unique<State>()) {
    if (const std::optional<std::string> refusal = feed_refusal(info)) {
        throw FilmGrainRefusal(*refusal);
    }
    State& state = *state_;
    state.file_name = platform::path_text(info.path.filename());
    state.pipe_path = platform::OutboundPipe::unique_path("feed");
    state.arguments = *feed_input_options(info);
    state.arguments.insert(state.arguments.end(), {"-i", state.pipe_path});
    state.on_status = on_status;
    nlohmann::json request = {{"video", video_json(info)}, {"pipe", state.pipe_path}, {"ffmpeg", ffmpeg},
                              {"ffprobe", ffprobe},        {"vvdec", vvdec}};
    if (window) {
        request["window"] = {{"start", window->start}, {"length", window->length}, {"skip", window->skip}};
    }
    state.feeding = std::thread([&state, request, &cancel] {
        nlohmann::json result;
        std::exception_ptr failure;
        const auto take = [&state](const nlohmann::json& message) { state.take(message); };
        try {
            if (isolation_program()) {
                result = run_isolated("grain-feed", "The app's decoder", request, take, cancel);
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

void PictureFeed::finish() {
    State& state = *state_;
    platform::OutboundPipe::touch(state.pipe_path);  // FFmpeg may have ended before opening it
    state.feeding.join();
    if (!state.failure) {
        // Fed to the video's end, or FFmpeg stopped reading first: where its
        // run was to end (a range's end), or failing, which its caller
        // reports.
        logger.info(state.file_name + ": " + std::to_string(state.result.value("frames", 0LL)) +
                    " pictures decoded by the app for FFmpeg" +
                    (state.result.value("reader_gone", false) ? ", until FFmpeg stopped reading" : ""));
        return;
    }
    state.throw_failure();
}

void report_vvdec_feed_failed(const VvdecFeedFailed& error, const StatusCallback& on_status) {
    logger.warning(std::string("FFmpeg's pictures from vvdec-vulkan failed; again with VVdeC: ") + error.what());
    if (on_status) {
        on_status({decoding_failed_status(error, "with VVdeC on the CPU")});
    }
}

PairFeeds::PairFeeds(const VideoInfo* source, const VideoInfo* distorted, const std::string& ffmpeg,
                     const std::string& ffprobe, const CancelToken& cancel, bool vvdec,
                     const StatusCallback& on_status) {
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
    if (distorted != nullptr && fed_to_ffmpeg(*distorted)) {
        distorted_.emplace(*distorted, ffmpeg, ffprobe, cancel, std::nullopt, vvdec, on_status);
    }
    if (source != nullptr && fed_to_ffmpeg(*source)) {
        source_.emplace(*source, ffmpeg, ffprobe, cancel, std::nullopt, vvdec, on_status);
    }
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

nlohmann::json picture_feed_task(const nlohmann::json& request,
                                 const std::function<void(const nlohmann::json&)>& send) {
    const VideoInfo info = video_from(request.at("video"));
    const DecodePlan plan = feed_plan(info);
    if (const auto [supported, refusal] = decoder_supports(0, plan, software_decoder); !supported) {
        throw FilmGrainRefusal("VideoMetricsLab's decoder does not decode it: " + refusal);
    }
    std::optional<FeedWindow> window;
    if (const auto found = request.find("window"); found != request.end()) {
        window = FeedWindow{found->at("start").get<double>(), found->at("length").get<double>(),
                            found->value("skip", 0.0)};
    }
    platform::OutboundPipe pipe(request.at("pipe").get<std::string>(), platform::frame_pipe_bytes);
    send({{"ready", true}});
    // Decoding starts while FFmpeg starts and opens its inputs; a window's
    // packets are read from its start, as FFmpeg's -ss reads them.
    const std::string ffmpeg = request.at("ffmpeg").get<std::string>();
    const std::string ffprobe = request.at("ffprobe").get<std::string>();
    const std::optional<double> start = window ? std::optional(window->start) : std::nullopt;
    const auto say = [&send](const RunStatus& status) { send({{"status", status_json(status)}}); };
    // VVC on the GPU where asked for, on the GPU vvdec-vulkan picks; where it cannot start, VVdeC on the CPU, the
    // same pictures, and vvdec-vulkan off for the run (the parent takes the vvdec_off status in)
    std::optional<GpuFrameStream> stream;
    std::uint8_t* picture = nullptr;  // where each picture is downloaded
    if (vvdec_chosen(plan, request.value("vvdec", false))) {
        say({"VVC decoded on the GPU by vvdec-vulkan", StatusKind::vvdec_used});  // before it opens: a crash counts
        try {
            stream.emplace(info, plan, -1, 4, vvdec_decoder, ffmpeg, ffprobe, false, start);
            picture = stream->importable_buffer();
        } catch (const GpuDecodeUnavailableError& error) {
            stream.reset();
            logger.info(platform::path_text(info.path.filename()) + ": not decoded by vvdec-vulkan (" + error.what() +
                        ")");
            say({error.what(), StatusKind::vvdec_off});
        }
    }
    std::vector<std::uint8_t> own_picture;
    if (!stream) {
        stream.emplace(info, plan, 0, 4, software_decoder, ffmpeg, ffprobe, false, start);
        own_picture.resize(plan.frame_bytes());
        picture = own_picture.data();
    }
    stream->start();
    pipe.connect();
    const CancelToken never;  // the parent ends this process to stop it
    std::optional<WindowCut> cut;
    if (window) {
        cut.emplace(stream->time_base(never), window->length, window->skip);
    }
    long long frames = 0;
    while (const std::optional<GpuFrameStream::Picture> next = stream->next(never)) {
        const WindowCut::Take take = cut ? cut->take(next->pts) : WindowCut::Take::feed;
        if (take == WindowCut::Take::skip) {
            stream->release(next->slot);
            continue;
        }
        stream->download(next->slot, picture);
        stream->release(next->slot);
        if (!pipe.write(picture, plan.frame_bytes())) {
            return {{"frames", frames}, {"reader_gone", true}};
        }
        ++frames;
        if (take == WindowCut::Take::feed_and_end) {
            break;
        }
    }
    const bool read = pipe.finish();
    return {{"frames", frames}, {"reader_gone", !read}};
}

}  // namespace vml
