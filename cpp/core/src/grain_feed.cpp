#include "vml/grain_feed.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <future>
#include <limits>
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

// VML_FEED=all forces every video supported by the software decoder through the feed path.
bool feeding_all() { return platform::environment_variable("VML_FEED").value_or("") == "all"; }

// Builds a native-resolution, native-chroma DecodePlan for piping rawvideo to FFmpeg.
// Throws GpuDecodeUnavailableError if the software decoder cannot decode the stream.
DecodePlan feed_plan(VideoInfo info) {
    info.resample_via.reset();
    return plan_decode(info, std::nullopt, 6, false, std::nullopt, std::string(default_scaler), true);
}

// Serializes SmallLuma for picture_feed_task requests.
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

// Returns the rawvideo pixel format name matching the decoder's output, or nullopt if unsupported.
std::optional<std::string> raw_format(const VideoInfo& info) {
    static const std::set<std::string, std::less<>> fed{"yuv420p",     "yuv422p",     "yuv444p",
                                                        "yuv420p10le", "yuv422p10le", "yuv444p10le"};
    const std::string format = ascii_lower(info.pix_fmt);
    return fed.contains(format) ? std::optional(format) : std::nullopt;
}

// Maps a VideoInfo color tag to its FFmpeg rawvideo input option and valid values (FFmpeg 9).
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

// Rethrows Cancelled and FilmGrainRefusal as-is; wraps other feed errors as final FilmGrainRefusal.
[[noreturn]] void throw_final(const std::exception_ptr& failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const Cancelled&) {
        throw;
    } catch (const FilmGrainRefusal&) {
        throw;
    } catch (const std::exception& error) {
        // Process crash or startup error rather than an in-stream decode failure.
        throw FilmGrainRefusal(std::string("VideoMetricsLab could not decode its pictures: ") + error.what());
    }
}

// Approximates FFmpeg's av_guess_frame_rate() so rawvideo input matches what FFmpeg's xpsnr filter expects.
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
    if (!plan.seek) {
        // A film cut without re-encoding has usually lost pictures at its end: those before `first` still number it.
        plan_range_seek(plan, info, first, ffmpeg, ffprobe, cancel, GridReach::to_the_range);
    }
    return plan.seek;
}

bool fed_to_ffmpeg(const VideoInfo& info) {
    if (only_the_app_decodes(info)) {
        return true;  // Always feed (or refuse); FFmpeg cannot decode this stream accurately.
    }
    return (decoded_by_the_app(info) || feeding_all()) && !feed_refusal(info);
}

std::optional<std::string> feed_refusal(const VideoInfo& info) {
    if (!info.scaled_to && !software_decoder_bundled()) {  // Report mid-stream format changes first.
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
    if (info.lcevc) return true;
    const AppDecodedCodec* codec = app_decoded_codec(ascii_lower(info.codec_name));
    return codec != nullptr && (!info.is_raw_stream() || !codec->ffmpeg_decodes);
}

std::optional<std::string> unfed_failure(const VideoInfo& info, const FilmGrainRefusal& refusal) {
    if (info.lcevc) return std::string("Cannot decode LCEVC enhancement: ") + refusal.what();
    const AppDecodedCodec* codec = app_decoded_codec(ascii_lower(info.codec_name));
    if (codec == nullptr || codec->ffmpeg_decodes) {
        return std::nullopt;
    }
    return std::string(codec->decoder) + " could not decode it here, and FFmpeg does not (" + refusal.what() + ")";
}

namespace {

// Parses `seconds` to microseconds the same way FFmpeg parses seek_timing.cpp's trim filter.
long long trim_microseconds(double seconds) { return microseconds_of(format_fixed(seconds, 9)).value(); }

enum class TickRounding { exact, nearest, up };
using Ticks = unsigned long long;
constexpr Ticks unreachable = 1ULL << 63;

// Convert once per cut. Even a three-hour offset overflows a signed product
// on a nanosecond clock. FFmpeg time bases have positive 32-bit components.
Ticks ticks_of(Ticks units, Rational base, Ticks units_per_second, TickRounding rounding) {
    if (base.numerator <= 0 || base.denominator <= 0 ||
        base.numerator > std::numeric_limits<int>::max() || base.denominator > std::numeric_limits<int>::max()) {
        return unreachable;
    }
    const Ticks divisor = units_per_second * static_cast<Ticks>(base.numerator);
    const Ticks factor = static_cast<Ticks>(base.denominator);
    if (units / divisor > (unreachable - 1) / factor) {
        return unreachable;
    }
    Ticks result = units / divisor * factor;
    // Multiply the fractional remainder by the clock rate a bit at a time.
    // Each intermediate is below 3 * divisor, even with INT_MAX as the time base numerator.
    const Ticks fraction = units % divisor;
    Ticks remainder = 0;
    Ticks extra = 0;
    for (Ticks bit = 1ULL << 30; bit; bit >>= 1) {
        remainder = 2 * remainder + ((factor & bit) ? fraction : 0);
        extra = 2 * extra + remainder / divisor;
        remainder %= divisor;
    }
    result += extra;
    if (rounding == TickRounding::exact && remainder) return unreachable;
    if (rounding == TickRounding::nearest) return result + (2 * remainder >= divisor);
    return result + (remainder != 0);
}

}  // namespace

WindowCut::WindowCut(Rational time_base, double length, double skip)
    : end_pts_(length > 0 ? ticks_of(static_cast<Ticks>(std::llround(length * 1000)), time_base, 1000, TickRounding::up) : 0),
      skip_pts_(skip > 0 ? ticks_of(static_cast<Ticks>(trim_microseconds(skip)), time_base, 1'000'000, TickRounding::nearest) : 0) {}

WindowCut::Take WindowCut::take(long long pts) const {
    if (pts < 0 || static_cast<Ticks>(pts) < skip_pts_) {
        return Take::skip;
    }
    return static_cast<Ticks>(pts) >= end_pts_ ? Take::feed_and_end : Take::feed;
}

std::optional<long long> ticks_between_starts(Rational time_base, double from, double to) {
    const auto delta = trim_microseconds(to) - trim_microseconds(from);
    const auto ticks = ticks_of(static_cast<Ticks>(std::abs(delta)), time_base, 1'000'000, TickRounding::exact);
    if (ticks >= unreachable) return std::nullopt;
    const auto magnitude = static_cast<long long>(ticks);
    return delta < 0 ? -magnitude : magnitude;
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
            continue;  // Leave untagged, matching the source file.
        }
        if (name == "gbr") {
            name = "rgb";  // ffprobe calls the RGB matrix "gbr", while FFmpeg's option expects "rgb".
        }
        if (!tag.names.contains(name)) {
            return std::nullopt;
        }
        options.insert(options.end(), {tag.option, name});
    }
    return options;
}

namespace {

// Child-to-parent JSON keys for structured decode/seek failure reporting.
constexpr const char* timestamps_repeat_message = "timestamps_repeat";
constexpr const char* seek_refused_message = "seek_refused";

}  // namespace

struct PictureFeed::State {
    std::string file_name;          // Basename for log messages.
    bool for_lining_up = false;     // True for SmallLuma alignment feeds; false for FFmpeg rawvideo feeds.
    std::string pipe_path = platform::OutboundPipe::unique_path("feed");
    std::vector<std::string> arguments;
    std::thread feeding;
    std::mutex mutex;
    std::condition_variable changed;
    bool ready = false;  // Pipe is created and ready to open.
    bool ended = false;  // Feeding thread has finished.
    nlohmann::json result;
    std::exception_ptr failure;
    StatusCallback on_status;
    bool vvdec_used = false;  // Child attempted vvdec-vulkan.
    std::string gpu_decoder;  // GPU decoder name, or empty for the software decoder.
    bool gpu_wrong = false;   // Child reported gpu_decoder_failed.
    DecodeFailure failure_kind = DecodeFailure::other;
    std::optional<std::string> seek_refused;

    // Handles a status or control message sent from the feeding child process.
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
                    return;  // Alignment feeds let VideoReads decide GPU trust locally.
                }
            }
            take_child_status(taken, on_status, vvdec_used);
        }
    }

    // Translates `failure` into SeekRefused, GpuFeedFailed, VvdecFeedFailed, or final FilmGrainRefusal.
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
                // Treat child crash as a GPU decoder failure so later passes do not retry it.
                throw GpuFeedFailed(std::string("the feeding process crashed: ") + error.what(), gpu_decoder, true);
            } catch (const FilmGrainRefusal& error) {
                // Convert child decode/refusal error into GpuFeedFailed with its recorded trust and failure kind.
                throw GpuFeedFailed(error.what(), gpu_decoder, gpu_wrong, failure_kind);
            } catch (const std::exception& error) {
                if (stops_run(error)) {
                    throw;  // Fatal run error; do not fall back.
                }
                // Startup or transport failure.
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
    // Mark GPU-decoding children as ChildGpu::decoder so cancellation stops them gracefully.
    start(std::move(request), decoder,
          on_gpu || (vvdec && info.codec_name == "vvc") ? ChildGpu::decoder : ChildGpu::none, cancel);
}

PictureFeed::PictureFeed(const VideoInfo& info, const SmallLuma& luma, const std::string& decoder,
                         const std::string& ffmpeg, const std::string& ffprobe, const CancelToken& cancel)
    : state_(std::make_unique<State>()) {
    state_->for_lining_up = true;
    const DecodePlan plan = small_luma_plan(info, luma);
    const auto [refusal, rounding] = frames_parts::check_scaling(plan, ffmpeg, cancel);
    if (refusal) throw GpuDecodeUnavailableError(refusal, decoder);
    nlohmann::json request = {
        {"video", video_json(info)}, {"ffmpeg", ffmpeg}, {"ffprobe", ffprobe}, {"small_luma", small_luma_json(luma)}};
    // Forward cached range proofs and FFmpeg scaler rounding so the child does not re-probe.
    request["range_proofs"] = isolated_parts::range_proofs_json(range_proofs_of({info.path}));
    if (plan.scaled()) {
        request["column_rounding"] = rounding;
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
    state.feeding = std::thread([&state, request = std::move(request), &cancel, gpu]() mutable {
        nlohmann::json result;
        std::exception_ptr failure;
        const auto take = [&state](const nlohmann::json& message) { state.take(message); };
        try {
            if (isolation_program()) {
                result = run_isolated("grain-feed", "The app's decoder", std::move(request), take, cancel, {}, gpu);
            } else {
                result = picture_feed_task(request, take);  // In-process fallback for unit tests.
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
        // Unblock a feeding child still waiting for a reader to connect to the pipe.
        platform::OutboundPipe::touch(state_->pipe_path);
        state_->feeding.join();
    }
}

const std::vector<std::string>& PictureFeed::input_arguments() const { return state_->arguments; }

const std::string& PictureFeed::pipe_path() const { return state_->pipe_path; }

void PictureFeed::finish() {
    State& state = *state_;
    platform::OutboundPipe::touch(state.pipe_path);  // Unblock if FFmpeg exited before opening the pipe.
    state.feeding.join();
    if (!state.failure) {
        // Completed normally (either EOF or reader closed early at range end / error).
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
    // Validate both streams before starting either feed; fall back to FFmpeg when allowed.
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
    // Start an app feed when required, or a GPU feed when `gpu` specifies one.
    const auto feed = [&](const VideoInfo* info, const std::optional<std::string>& hwaccel,
                          std::optional<PictureFeed>& into, bool reference) {
        if (info == nullptr) {
            return;
        }
        if (fed_to_ffmpeg(*info)) {
            // Each worker knows its decoder, but only the parent knows which side it feeds.
            StatusCallback report = on_status;
            if (vvdec && on_status) {
                report = [on_status, reference](const RunStatus& status) {
                    if (status.kind != StatusKind::vvdec_feed_opened) {
                        on_status(status);
                        return;
                    }
                    RunStatus opened = status;
                    auto& pair = opened.decoding.emplace();
                    (reference ? pair.source : pair.distorted) = std::string(vvdec_decoder);
                    on_status(opened);
                };
            }
            into.emplace(*info, ffmpeg, ffprobe, cancel, std::vector<FeedWindow>(), vvdec, report);
        } else if (const std::optional<std::string> decoder = gpu_feed_decoder(*info, hwaccel)) {
            into.emplace(*info, ffmpeg, ffprobe, cancel, std::vector<FeedWindow>(), false, on_status, *decoder);
        }
    };
    feed(distorted, gpu.distorted, distorted_, false);
    feed(source, gpu.source, source_, true);
}

HardwareDecoding PairFeeds::decoding(HardwareDecoding decoding, const VideoInfo* source, const VideoInfo* distorted) {
    if (decoding.source && source && fed_to_ffmpeg(*source)) {
        decoding.source.reset();
    }
    if (decoding.distorted && distorted && fed_to_ffmpeg(*distorted)) {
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

// True if we can decode continuously across nearby windows instead of reopening at each -ss seek
// (indexed Matroska/MP4 containers only; excludes raw, MPEG-TS, -copyts seeks, and AV2).
bool decodes_on_from_a_seek(const VideoInfo& info, const DecodePlan& plan) {
    const std::string format = ascii_lower(info.format_name);
    return !plan.untimed && !plan.seek && plan.codec != "av2" &&
           (format.find("matroska") != std::string::npos || format.starts_with("mov,"));
}

// Maximum gap (seconds) between windows to decode through rather than reopening and seeking.
constexpr double decode_on_seconds = 2;

// Manages a GpuFrameStream for picture_feed_task, reusing the open stream across close windows when safe.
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

    // Opens the decoder at `start` (or frame 0), trying vvdec-vulkan first when requested and falling back to CPU.
    void open(std::optional<double> start) {
        stream_.reset();
        opened_at_ = start;
        last_pts_.reset();
        ended_ = false;
        if (vvdec_) {
            if (!said_vvdec_) {  // Report before opening so an open-time crash is attributed to vvdec-vulkan.
                say(vvdec_opening_status());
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
        if (vvdec_) {
            say({"VVC feed opened on vvdec-vulkan", StatusKind::vvdec_feed_opened});
        }
    }

    // Advances to the next window at `start`: returns the PTS tick offset if continuing the current stream,
    // or reopens at `start` and returns 0.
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

    // Returns the next decoded picture, or nullopt at EOF.
    std::optional<GpuFrameStream::Picture> next() {
        std::optional<GpuFrameStream::Picture> picture;
        if (!ended_) {
            picture = stream_->next(stop_);
        }
        ended_ = !picture;
        if (picture) {
            if (!last_pts_ && opened_at_) {  // First frame after seek: negative PTS reflects pre-roll duration.
                longest_preroll_ = std::max(longest_preroll_, seconds(-picture->pts, time_base()));
            }
            last_pts_ = picture->pts;
        }
        return picture;
    }

    void release(const GpuFrameStream::Picture& picture) { stream_->release(picture.slot); }

    // Downloads `picture`, releases its slot, and writes it to `pipe`; returns false if the reader closed.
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
    // Parent's cancel token (polled for GPU decoders; non-GPU children are terminated directly).
    const CancelToken& stop_ = isolated_stop_token();
    std::optional<GpuFrameStream> stream_;
    std::uint8_t* picture_ = nullptr;  // Download target buffer.
    std::vector<std::uint8_t> own_picture_;
    std::optional<double> opened_at_;   // Seek timestamp of the current stream.
    std::optional<long long> last_pts_; // PTS of the last returned picture.
    bool ended_ = false;
    double longest_preroll_ = 0;  // Longest observed seek pre-roll in seconds.
    bool said_vvdec_ = false;
};

// Streams SmallLuma alignment runs over the pipe for picture_feed_task.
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
    const auto open_for = [&](long long first, long long at) {
        if (luma.from_seeks) {
            const auto target = small_luma_seek(info, luma, first, ffmpeg, ffprobe, stop);
            // A proved seek at or behind the current picture would read
            // at least as much as continuing. Keep the same verified grid.
            if (stream && target && plan.seek && first >= at && target->landed <= at &&
                target->first_pts == plan.seek->first_pts && target->time_base == plan.seek->time_base &&
                target->frame_rate == plan.seek->frame_rate) {
                return;
            }
            plan.seek = target;
        }
        stream.reset();
        stream.emplace(info, plan, 0, 4, decoder, ffmpeg, ffprobe);
        stream->start();
    };
    // Open the decoder before signaling "ready" so open errors are distinct from decode errors.
    // Declare `pipe` after `stream` so it closes first on cancel and unblocks the reader immediately.
    open_for(luma.runs.front().first, 0);
    platform::OutboundPipe pipe(request.at("pipe").get<std::string>(), platform::frame_pipe_bytes);
    send({{"ready", true}});
    pipe.connect();
    std::vector<std::uint8_t> picture(plan.frame_bytes());
    std::vector<long long> fed;
    bool reader_gone = false;
    long long at = 0;  // Current frame index from start of video.
    const auto skip_to = [&](long long first) {
        try {
            return first == at || stream->skip(first - at, stop);
        } catch (const SeekRefused& refused) {
            std::rethrow_if_nested(refused);  // Propagate underlying decoder failure if present.
            throw;
        }
    };
    // Feeds [first, end); returns false on EOF or closed reader.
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
            open_for(luma.runs[run].first, at);
            // skip_after_seek validates absolute picture numbers even
            // when the previous window's decoder remains open.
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
    // Warm up VideoToolbox concurrently while probing and opening the Apple decoder.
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
        // Start decoding while FFmpeg initializes; windowed feeds start at the first window's -ss.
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
            const long long shift = at == 0 ? 0 : stream.decode_on_to(window.start);  // 0 if reopened at window.start.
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
            // Notify parent to distrust this GPU decoder (vvdec-vulkan has its own fallback).
            send({{"status", status_json({error.what(), StatusKind::gpu_decoder_failed})}});
        }
        // Propagate as a final decode failure across the child process boundary.
        throw FilmGrainRefusal(std::string("VideoMetricsLab could not decode its pictures: ") + error.what(), true);
    }
}

}  // namespace vml
