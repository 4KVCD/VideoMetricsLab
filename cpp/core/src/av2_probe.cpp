#include "vml/av2_probe.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "splot_api.h"
#include "vml/av2_stream.h"
#include "vml/colour.h"
#include "vml/ffprobe.h"
#include "vml/film_grain_detect.h"
#include "vml/gpu_frames.h"
#include "vml/isolated.h"
#include "vml/platform/system.h"
#include "vml/splot_library.h"

namespace vml {

namespace {

// ffprobe names for H.273 colour primaries and transfer characteristics
// (matrix names live in colour.h's ffmpeg_matrix_name()).
const std::map<int, std::string_view> primaries_names{
    {1, "bt709"},  {4, "bt470m"},    {5, "bt470bg"},  {6, "smpte170m"}, {7, "smpte240m"}, {8, "film"},
    {9, "bt2020"}, {10, "smpte428"}, {11, "smpte431"}, {12, "smpte432"}, {22, "jedec-p22"}};
const std::map<int, std::string_view> transfer_names{
    {1, "bt709"},          {4, "gamma22"},       {5, "gamma28"},   {6, "smpte170m"},    {7, "smpte240m"},
    {8, "linear"},         {9, "log100"},        {10, "log316"},   {11, "iec61966-2-4"}, {12, "bt1361e"},
    {13, "iec61966-2-1"},  {14, "bt2020-10"},    {15, "bt2020-12"}, {16, "smpte2084"},  {17, "smpte428"},
    {18, "arib-std-b67"}};

std::string name_of(const std::map<int, std::string_view>& names, int code) {
    const auto found = names.find(code);
    return found == names.end() ? std::string() : std::string(found->second);
}

// Decodes the first picture via splot to inspect dimensions, bit depth, chroma
// layout, colour tags, and film-grain presence.
nlohmann::json first_picture(const std::filesystem::path& path, const av2::Colour& track_colour) {
    // Check bundle presence before loading so missing builds produce a clean error.
    if (std::error_code ignored; !std::filesystem::is_regular_file(splot_library_path(), ignored)) {
        throw std::runtime_error("splot is not bundled");
    }
    const SplotLibrary& splot = splot_library();
    if (!splot.library) {
        throw std::runtime_error(splot.problem);
    }
    const SplotCalls& api = splot.calls;
    // Single thread / single frame in flight since we only decode frame 0.
    SplotSettings settings = splot_settings(api, true);
    settings.n_threads = 1;
    settings.max_frames_in_flight = 1;
    av2::Reader reader(path);  // validate file before opening splot
    void* context = nullptr;
    if (api.open(&context, &settings) != kSplotOk) {
        throw std::runtime_error("splot could not start");
    }
    SplotPicture picture{};
    int result = kSplotAgain;
    // Cap probe at 64 temporal units to avoid scanning corrupt streams endlessly.
    for (int units = 0; units < 64 && result == kSplotAgain; units++) {
        const std::optional<av2::TemporalUnit> unit = reader.next();
        if (!unit) {
            // EOF: flush buffered pictures.
            api.drain(context);
            result = api.get_picture(context, &picture);
            break;
        }
        const SplotDataProps props{unit->number, 0, 0};
        int sent = api.send_data(context, unit->data.data(), unit->data.size(), &props);
        if (sent == kSplotAgain) {
            // Input queue full: pull a decoded picture, then retry send.
            result = api.get_picture(context, &picture);
            if (result != kSplotAgain) {
                break;
            }
            sent = api.send_data(context, unit->data.data(), unit->data.size(), &props);
        }
        if (sent != kSplotOk) {
            result = sent;
            break;
        }
        result = api.get_picture(context, &picture);  // returns kSplotAgain while buffering
    }
    nlohmann::json json;
    const bool got = result == kSplotOk;
    if (got) {
        json = {{"width", picture.width},
                {"height", picture.height},
                {"bit_depth", picture.bit_depth},
                {"layout", picture.layout},
                {"film_grain", picture.film_grain_state != kSplotFilmGrainNone}};
        const av2::Colour colour = av2_colour(
            {picture.color.primaries, picture.color.transfer, picture.color.matrix, picture.color.full_range != 0},
            track_colour);
        if (colour != av2::Colour{}) {
            json["colour"] = {colour.primaries, colour.transfer, colour.matrix, colour.full_range};
        }
        api.picture_unref(&picture);
    }
    api.close(&context);
    if (!got) {
        throw std::runtime_error("splot decoded no picture of it");
    }
    return json;
}

// Whether every packet time falls on one of evenly spaced pictures, the last packet's being number `pictures`: within
// one tick (container times are rounded to ticks) and less than a quarter of a picture (a tick can be a whole one).
bool evenly_spaced(std::span<const long long> packet_times, long long pictures) {
    const double first = static_cast<double>(packet_times.front());
    const double span = static_cast<double>(packet_times.back()) - first;
    const double count = static_cast<double>(pictures);
    return std::ranges::all_of(packet_times, [&](long long time) {
        // Scaled by `count`, so that a picture lasts `span`, a tick `count`, and all are whole numbers.
        const double off = std::abs(std::remainder((static_cast<double>(time) - first) * count, span));
        return off <= count && 4 * off < span;
    });
}

// The rate whose frames last `duration_ns`, which is a whole number of ns: the exact whole or NTSC (n * 1000/1001)
// rate that rounds to it, where there is one.
double rate_of_duration(long long duration_ns) {
    const double rate = 1e9 / static_cast<double>(duration_ns);
    for (const double exact : {std::round(rate), std::round(rate * 1.001) * 1000 / 1001}) {
        if (exact > 0 && std::abs(1e9 / exact - static_cast<double>(duration_ns)) < 1) {
            return exact;
        }
    }
    return rate;
}

}  // namespace

double av2_frame_rate(long long pictures, long long ticks, Rational time_base, long long stated_ns) {
    constexpr long long shortest_ns = 1'000'000, longest_ns = 10'000'000'000;  // 1000 fps to one picture in 10 s
    const double numerator = static_cast<double>(time_base.numerator);
    const double denominator = static_cast<double>(time_base.denominator);
    if (stated_ns >= shortest_ns && stated_ns <= longest_ns) {
        const double tick_ns = 1e9 * numerator / denominator;
        const double off = static_cast<double>(pictures) * static_cast<double>(stated_ns) - static_cast<double>(ticks) * tick_ns;
        // The last time is rounded to a tick, and the stated duration to 1 ns for every picture.
        if (std::abs(off) <= tick_ns + static_cast<double>(pictures)) {
            return rate_of_duration(stated_ns);
        }
    }
    // One division of whole numbers, so that a whole rate comes out exact. A single picture counts as one tick long.
    return static_cast<double>(std::max(pictures, 1LL)) * denominator / (static_cast<double>(std::max(ticks, 1LL)) * numerator);
}

av2::Colour av2_colour(const av2::Colour& stream, const av2::Colour& track) {
    const auto stated = [](int code, int otherwise) { return code != av2::Colour::unspecified ? code : otherwise; };
    return {stated(stream.primaries, track.primaries), stated(stream.transfer, track.transfer),
            stated(stream.matrix, track.matrix), stream == av2::Colour{} ? track.full_range : stream.full_range};
}

bool is_av2_file(const std::filesystem::path& path) { return av2::container_of(path).has_value(); }

long long pictures_before_last_packet(std::span<const long long> packet_times, long long decoded) {
    constexpr long long most_waiting = 16;  // AV2 keeps at most 16 reference pictures
    if (packet_times.empty() || packet_times.back() <= packet_times.front()) {
        return decoded;
    }
    for (long long pictures = decoded; pictures >= std::max(1LL, decoded - most_waiting); pictures--) {
        if (evenly_spaced(packet_times, pictures)) {
            return pictures;
        }
    }
    return decoded;
}

nlohmann::json av2_probe_task(const nlohmann::json& request) {
    const std::filesystem::path path = platform::path_from_text(request.at("path").get<std::string>());
    av2::Reader reader(path, av2::Payloads::skipped);
    nlohmann::json result = first_picture(path, reader.colour());
    // Derive frame rate from container PTS span between frame 0 and the last
    // closed-loop keyframe (where reorder buffers are flushed), else the last packet.
    long long units = 0, last_start = 0, key_start = 0, key_pts = 0;
    std::vector<long long> packet_times;
    while (std::optional<av2::TemporalUnit> unit = reader.next()) {
        if (unit->index == 0) {
            last_start = unit->number;
            packet_times.push_back(unit->container_pts);
            if (unit->kind.closed_key && unit->number > 0) {
                key_start = unit->number;
                key_pts = unit->container_pts;
            }
        }
        units++;
    }
    const Rational base = reader.time_base();
    result["container"] = reader.container() == av2::Container::ivf        ? "ivf"
                          : reader.container() == av2::Container::matroska ? "matroska"
                                                                           : "obu";
    result["frames"] = units;
    result["time_base"] = {base.numerator, base.denominator};
    result["frame_duration_ns"] = reader.frame_duration_ns();
    const long long first_pts = units > 0 ? packet_times.front() : 0;
    const long long last_pts = units > 0 ? packet_times.back() : 0;
    result["rate_pictures"] = key_start > 0 ? key_start : pictures_before_last_packet(packet_times, last_start);
    result["rate_ticks"] = (key_start > 0 ? key_pts : last_pts) - first_pts;
    return result;
}

VideoInfo av2_info_from(const std::filesystem::path& path, const nlohmann::json& result) {
    VideoInfo info;
    info.path = path;
    info.codec_name = "av2";
    info.format_name = result.at("container").get<std::string>();
    info.width = result.at("width").get<int>();
    info.height = result.at("height").get<int>();
    const int depth = result.at("bit_depth").get<int>();
    const int layout = result.at("layout").get<int>();
    const std::string format = layout == kSplotI400 ? "gray" : layout == kSplotI422 ? "yuv422p"
                                                       : layout == kSplotI444 ? "yuv444p"
                                                                              : "yuv420p";
    info.pix_fmt = depth > 8 ? format + std::to_string(depth) + "le" : format;
    info.nb_frames = result.at("frames").get<long long>();
    info.film_grain = result.at("film_grain").get<bool>() ? film_grain_av2 : 0u;
    if (const auto colour = result.find("colour"); colour != result.end()) {
        info.color_primaries = name_of(primaries_names, colour->at(0).get<int>());
        info.color_transfer = name_of(transfer_names, colour->at(1).get<int>());
        info.color_space = std::string(ffmpeg_matrix_name(colour->at(2).get<int>()).value_or(""));
        info.color_range = colour->at(3).get<bool>() ? "pc" : "tv";
    }
    // Compute FPS and duration for timed containers (IVF/Matroska).
    if (info.format_name != "obu") {
        const Rational base{result.at("time_base").at(0).get<long long>(),
                            result.at("time_base").at(1).get<long long>()};
        info.fps = av2_frame_rate(result.at("rate_pictures").get<long long>(), result.at("rate_ticks").get<long long>(),
                                  base, result.at("frame_duration_ns").get<long long>());
        info.nominal_fps = info.average_fps = info.fps;
        info.duration = static_cast<double>(info.nb_frames) / info.fps;
    }
    std::error_code error;
    const auto bytes = std::filesystem::file_size(path, error);
    if (!error && info.duration > 0) {
        info.bit_rate = static_cast<long long>(std::llround(static_cast<double>(bytes) * 8.0 / info.duration));
        info.bit_rate_whole_file = true;
    }
    return info;
}

VideoInfo probe_av2(const std::filesystem::path& path, const CancelToken& cancel) {
    nlohmann::json request{{"path", platform::path_text(path)}};
    nlohmann::json result;
    try {
        result = isolation_program() ? run_isolated("av2-probe", "splot", std::move(request), {}, cancel)
                                     : av2_probe_task(request);  // unit tests without isolation helper
    } catch (const Cancelled&) {
        throw;
    } catch (const std::exception& error) {
        throw ProbeError("Could not read the AV2 video " + platform::path_text(path.filename()) + ": " + error.what());
    }
    return av2_info_from(path, result);
}

}  // namespace vml
