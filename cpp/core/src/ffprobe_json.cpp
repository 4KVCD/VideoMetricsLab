// Parses VideoInfo metadata from ffprobe's format/streams JSON (ffprobe.h).

#include "vml/ffprobe.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "ffprobe_parts.h"
#include "vml/python_text.h"

namespace vml {

using namespace ffprobe_parts;

namespace {

// Python's truthiness of a value read from JSON: missing, null, false, 0
// and "" are false.
bool truthy(const Json* value) {
    if (value == nullptr || value->is_null()) {
        return false;
    }
    if (value->is_string()) {
        return !value->get_ref<const std::string&>().empty();
    }
    if (value->is_boolean()) {
        return value->get<bool>();
    }
    if (value->is_number()) {
        return value->get<double>() != 0.0;
    }
    return !value->empty();
}

// The first of these members that is truthy, as Python's "a or b or c".
std::string first_truthy(const Json& object, std::initializer_list<const char*> keys, const std::string& fallback) {
    for (const char* key : keys) {
        const Json* value = member(object, key);
        if (truthy(value) && value->is_string()) {
            return value->get<std::string>();
        }
    }
    return fallback;
}

// Python's float(value) of a value read from JSON, or nothing where it
// would raise.
std::optional<double> float_of(const Json* value) {
    if (value == nullptr) {
        return std::nullopt;
    }
    if (value->is_string()) {
        return python_float(value->get_ref<const std::string&>());
    }
    if (value->is_boolean()) {
        return value->get<bool>() ? 1.0 : 0.0;
    }
    if (value->is_number()) {
        return value->get<double>();
    }
    return std::nullopt;
}

long long bounded_whole(double number) {
    // The upper limit is exclusive: LLONG_MAX rounds to 2^63 in double.
    return number >= -0x1p63 && number < 0x1p63 ? static_cast<long long>(number) : 0;
}

long long whole(const Json* value) {
    if (value && value->is_number_unsigned()) {
        const auto number = value->get<unsigned long long>();
        return number <= static_cast<unsigned long long>(std::numeric_limits<long long>::max())
                   ? static_cast<long long>(number) : 0;
    }
    if (value && value->is_number_integer()) return value->get<long long>();
    return bounded_whole(float_of(value).value_or(0.0));
}

// Whether a stream is cover art or a thumbnail: a picture or a few, which
// FFmpeg lists as a video stream (in Matroska, an attachment), not a stream
// with a rate.
bool is_picture(const Json& stream) {
    const Json* disposition = member(stream, "disposition");
    return disposition != nullptr &&
           (truthy(member(*disposition, "attached_pic")) || truthy(member(*disposition, "timed_thumbnails")));
}

// Case-insensitive stream tag lookup, falling back to language-suffixed Matroska
// statistics tags (e.g. BPS-eng, DURATION-eng from pre-v40 mkvmerge).
const Json* tag(const Json& stream, std::string_view name) {
    const Json* tags = member(stream, "tags");
    if (tags == nullptr || !tags->is_object()) {
        return nullptr;
    }
    const Json* with_language = nullptr;
    for (auto item = tags->begin(); item != tags->end(); ++item) {
        const std::string key = ascii_upper(item.key());
        if (key == name) {
            return &item.value();
        }
        // NAME-xx or NAME-xxx (ISO 639), or NAME-xx-YY (a BCP 47 tag)
        if (with_language == nullptr && key.size() > name.size() + 1 && key.starts_with(name) &&
            key[name.size()] == '-') {
            const std::string_view language = std::string_view(key).substr(name.size() + 1);
            if (language.size() <= 8 && std::all_of(language.begin(), language.end(), [](char c) {
                    return (c >= 'A' && c <= 'Z') || c == '-';
                })) {
                with_language = &item.value();
            }
        }
    }
    return with_language;
}

// A tag's text, by its name in any case; empty where it is none or not text.
std::string tag_text(const Json& tagged, std::string_view name) {
    const Json* value = tag(tagged, name);
    return value != nullptr && value->is_string() ? value->get<std::string>() : std::string();
}

// "01:45:36.289000000" in seconds, or nothing.
std::optional<double> clock_seconds(const Json* value) {
    if (value == nullptr || !value->is_string()) {
        return std::nullopt;
    }
    const std::string& text = value->get_ref<const std::string&>();
    const std::size_t first = text.find(':');
    const std::size_t second = first == std::string::npos ? first : text.find(':', first + 1);
    if (second == std::string::npos || text.find(':', second + 1) != std::string::npos) {
        return std::nullopt;
    }
    const std::optional<long long> hours = python_int(std::string_view(text).substr(0, first));
    const std::optional<long long> minutes = python_int(std::string_view(text).substr(first + 1, second - first - 1));
    const std::optional<double> seconds = python_float(std::string_view(text).substr(second + 1));
    if (!hours || !minutes || !seconds) {
        return std::nullopt;
    }
    return static_cast<double>(*hours) * 3600 + static_cast<double>(*minutes) * 60 + *seconds;
}

// Returns stream duration, falling back to Matroska DURATION tag (ignored if
// longer than the container, which indicates a stale tag after a cut) or container duration.
double stream_duration(const Json& stream, double container) {
    const Json* duration = member(stream, "duration");
    if (truthy(duration)) {
        if (const std::optional<double> seconds = float_of(duration)) {
            return *seconds;
        }
    }
    const std::optional<double> tagged = clock_seconds(tag(stream, "DURATION"));
    if (tagged && *tagged > 0 && (container <= 0 || *tagged <= container + 0.5)) {
        return *tagged;
    }
    return container;
}

// One stream's own bitrate, from what the container records: its bit_rate,
// or Matroska's statistics tags (BPS, or NUMBER_OF_BYTES over its length).
// 0 when there is none. The statistics are used only if they are the file's
// (see statistics_are_true) and fit in it.
long long stream_bit_rate(const Json& stream, double duration, long long file_size, bool statistics_are_true) {
    const long long rate = whole(member(stream, "bit_rate"));
    if (rate > 0) {
        return rate;
    }
    if (!statistics_are_true) {
        return 0;
    }
    const long long size = whole(tag(stream, "NUMBER_OF_BYTES"));
    long long tagged = whole(tag(stream, "BPS"));
    if (tagged == 0) {
        tagged = size > 0 && duration > 0
                     ? bounded_whole(std::nearbyint(static_cast<double>(size) * 8 / duration))
                     : 0;
    }
    if (tagged <= 0 || file_size <= 0 || size > file_size ||
        static_cast<double>(tagged) * duration / 8 > static_cast<double>(file_size) * 1.02) {
        return 0;
    }
    return tagged;
}

// Returns whether Matroska statistics tags can be trusted. FFmpeg (Lavf) copies
// stale input tags across re-encodes, so for Lavf-written files we require all
// non-attachment/non-picture streams to have NUMBER_OF_BYTES, non-subtitle bytes
// to sum to 99.5%-100% of file size, and video to be >= 50% of file size.
// Subtitles are excluded because compressed PGS tracks report uncompressed bytes.
bool statistics_are_true(const Json& streams, const Json& format, const Json& video,
                         const std::optional<std::string>& writing_app) {
    const Json* encoder = tag(format, "ENCODER");
    const std::string writer = writing_app                                   ? *writing_app
                               : encoder != nullptr && encoder->is_string() ? encoder->get<std::string>()
                                                                             : std::string();
    if (!writer.starts_with("Lavf")) {
        return true;
    }
    const long long file_size = whole(member(format, "size"));
    if (file_size <= 0 || !streams.is_array()) {
        return false;
    }
    long long stored_as_is = 0;  // all but the subtitles, which may be stored compressed
    long long video_bytes = 0;
    for (const Json& stream : streams) {
        const std::string type = string_member(stream, "codec_type");
        if (type == "attachment" || is_picture(stream)) {
            continue;  // fonts and covers, as attachments or as pictures: Matroska keeps no statistics of them
        }
        const Json* bytes = tag(stream, "NUMBER_OF_BYTES");
        if (bytes == nullptr) {
            return false;
        }
        const long long size = std::max(0LL, whole(bytes));
        if (type != "subtitle") {
            if (size > file_size - stored_as_is) return false;
            stored_as_is += size;
        }
        if (&stream == &video) {
            video_bytes = size;
        }
    }
    return stored_as_is >= file_size - file_size / 200 && video_bytes >= file_size - file_size / 2;
}

// What the video's display matrix says a player turns it by: 0, 90, 180 or 270
// degrees (ffprobe gives it as, say, -180).
int display_rotation(const Json& video) {
    const Json* side_data = member(video, "side_data_list");
    if (side_data == nullptr || !side_data->is_array()) {
        return 0;
    }
    for (const Json& item : *side_data) {
        if (const Json* rotation = member(item, "rotation"); rotation != nullptr && rotation->is_number()) {
            const int whole_turns_off = static_cast<int>(rotation->get<double>()) % 360;
            return whole_turns_off < 0 ? whole_turns_off + 360 : whole_turns_off;
        }
    }
    return 0;
}

// The video stream's bitrate, and where it comes from.
struct VideoRate {
    long long bits_per_second = 0;
    bool whole_file = false;  // the file's, every other stream included
    bool estimated = false;   // the file's less what is not the video's
};

// Estimates video bitrate by subtracting attachments, sampled container overhead,
// and all other streams' bitrates (stated or sampled) from total file bitrate.
std::optional<long long> rate_less_the_rest(const Json& video, const Json& streams, long long total,
                                            double container, long long file_size, bool statistics,
                                            const PacketSample& sample) {
    if (container <= 0 || !streams.is_array()) {
        return std::nullopt;
    }
    const double sample_length = std::min(sample.seconds, container);
    if (sample_length <= 0) {
        return std::nullopt;
    }
    long long attachment_bytes = 0;
    long long other_rates = 0;
    for (const Json& stream : streams) {
        if (&stream == &video) {
            continue;
        }
        if (string_member(stream, "codec_type") == "attachment") {
            const auto bytes = std::max(0LL, whole(member(stream, "extradata_size")));
            if (bytes > std::numeric_limits<long long>::max() - attachment_bytes) return std::nullopt;
            attachment_bytes += bytes;
            continue;
        }
        if (is_picture(stream)) {
            continue;
        }
        long long rate = stream_bit_rate(stream, stream_duration(stream, container), file_size, statistics);
        if (const auto sampled = sample.bytes.find(static_cast<int>(whole(member(stream, "index"))));
            rate == 0 && sampled != sample.bytes.end()) {
            rate = bounded_whole(std::round(static_cast<double>(sampled->second) * 8 / sample_length));
        }
        if (rate < 0 || rate >= total - other_rates) return std::nullopt;
        other_rates += rate;
    }
    const double packets_rate =
        (static_cast<double>(total) - static_cast<double>(attachment_bytes) * 8 / container) * (1 - sample.overhead);
    const long long rate = bounded_whole(std::round(packets_rate));
    return rate > other_rates ? std::optional(rate - other_rates) : std::nullopt;
}

// Resolves video stream bitrate: stated stream rate -> raw stream total ->
// sample-based estimate -> total minus stated audio rates -> whole-file fallback.
VideoRate video_bit_rate(const Json& video, const Json& streams, const Json& format, double duration,
                         bool raw_stream, const std::optional<PacketSample>& sample, bool statistics) {
    const long long file_size = whole(member(format, "size"));
    if (const long long own = stream_bit_rate(video, duration, file_size, statistics); own != 0) {
        return {own};
    }
    const long long total = whole(member(format, "bit_rate"));
    if (total <= 0) {
        return {};
    }
    if (raw_stream) {
        return {total};
    }
    double container = duration;
    const Json* format_duration = member(format, "duration");
    if (truthy(format_duration)) {
        container = float_of(format_duration).value_or(duration);
    }
    if (sample) {
        if (const std::optional<long long> rate =
                rate_less_the_rest(video, streams, total, container, file_size, statistics, *sample)) {
            return {*rate, false, true};
        }
        return {total, true, false};
    }
    long long audio_rates = 0;
    bool every_rate_known = true;
    if (streams.is_array()) {
        for (const Json& stream : streams) {
            if (string_member(stream, "codec_type") != "audio") {
                continue;
            }
            const long long rate = stream_bit_rate(stream, stream_duration(stream, container), file_size, statistics);
            every_rate_known = every_rate_known && rate != 0;
            if (rate >= total - audio_rates) return {total, true, false};
            audio_rates += rate;
        }
    }
    if (every_rate_known && total > audio_rates) {
        return {total - audio_rates, false, true};
    }
    return {total, true, false};
}

// How long after the file's start the video's first frame comes; 0 where
// either is not known.
double start_offset(const Json& stream, const Json& format) {
    const std::optional<double> stream_start = float_of(member(stream, "start_time"));
    const std::optional<double> file_start = float_of(member(format, "start_time"));
    if (!stream_start || !file_start) {
        return 0.0;
    }
    return std::max(0.0, *stream_start - *file_start);
}

// Returns leading offset before frame 0 in Matroska files whose segment/DURATION
// runs from 0 to the end of the last frame rather than from start_time.
double matroska_lead_in(const Json& stream, const Json& format, double length, double container) {
    const bool matroska = string_member(format, "format_name").find("matroska") != std::string::npos;
    if (!matroska || truthy(member(stream, "duration"))) {
        return 0.0;
    }
    constexpr double same_length = 0.01;
    const std::optional<double> first_frame = float_of(member(stream, "start_time"));
    if (!first_frame || *first_frame <= 0.0 || *first_frame >= length || std::abs(length - container) > same_length) {
        return 0.0;
    }
    return *first_frame;
}

}  // namespace

namespace ffprobe_parts {

const Json* member(const Json& object, const char* key) {
    if (!object.is_object()) {
        return nullptr;
    }
    const auto found = object.find(key);
    return found == object.end() ? nullptr : &*found;
}

// A string member, or `fallback` when it is missing.
std::string string_member(const Json& object, const char* key, const std::string& fallback) {
    const Json* value = member(object, key);
    return value != nullptr && value->is_string() ? value->get<std::string>() : fallback;
}

// A rate as ffprobe prints it ("24000/1001", "25"); 0 for one it could not
// tell ("N/A", "0/0").
double parse_frame_rate(const std::string& rate) {
    const std::size_t slash = rate.find('/');
    if (slash != std::string::npos) {
        const std::optional<double> numerator = python_float(std::string_view(rate).substr(0, slash));
        const std::optional<double> denominator = python_float(std::string_view(rate).substr(slash + 1));
        if (!numerator || !denominator) {
            return 0.0;
        }
        return *denominator != 0.0 ? *numerator / *denominator : 0.0;
    }
    return python_float(rate).value_or(0.0);
}

// The first video stream that is a video, not cover art or a thumbnail
// (the same stream FFmpeg's commands read: "V:0").
const Json* video_of(const Json& streams) {
    if (!streams.is_array()) {
        return nullptr;
    }
    for (const Json& stream : streams) {
        if (string_member(stream, "codec_type") == "video" && !is_picture(stream)) {
            return &stream;
        }
    }
    return nullptr;
}

int integer_member(const Json& object, const char* key) {
    const Json* value = member(object, key);
    if (value == nullptr) {
        return 0;
    }
    const auto number = value->is_string() ? python_int(value->get_ref<const std::string&>()).value_or(0)
                                           : value->is_number() ? whole(value) : 0;
    return std::in_range<int>(number) ? static_cast<int>(number) : 0;
}

}  // namespace ffprobe_parts

VideoInfo video_info_from_probe(const std::filesystem::path& path, std::string_view probe_json,
                                const std::optional<PacketSample>& sample,
                                const std::optional<std::string>& writing_app) {
    Json data;
    try {
        data = Json::parse(replace_invalid_utf8(probe_json));
    } catch (const Json::parse_error&) {
        throw ProbeError("Could not parse ffprobe output for " + text(path));
    }
    const Json empty = Json::object();
    const Json* found_streams = member(data, "streams");
    const Json& streams = found_streams != nullptr ? *found_streams : empty;
    const Json* video = video_of(streams);
    if (video == nullptr) {
        throw ProbeError("No video stream found in " + text(path));
    }
    const Json* found_format = member(data, "format");
    const Json& format = found_format != nullptr && found_format->is_object() ? *found_format : empty;

    VideoInfo info;
    info.path = path;
    info.fps = parse_frame_rate(first_truthy(*video, {"avg_frame_rate", "r_frame_rate"}, "0/1"));
    if (info.fps <= 0) {
        info.fps = parse_frame_rate(first_truthy(*video, {"r_frame_rate"}, "0/1"));
    }
    info.nominal_fps = parse_frame_rate(first_truthy(*video, {"r_frame_rate"}, "0/1"));
    info.average_fps = parse_frame_rate(first_truthy(*video, {"avg_frame_rate"}, "0/1"));

    double container = 0.0;
    if (const Json* duration = member(format, "duration"); truthy(duration)) {
        container = float_of(duration).value_or(0.0);
    }
    info.duration = stream_duration(*video, container);
    info.lead_in = matroska_lead_in(*video, format, info.duration, container);

    if (const Json* frames = member(*video, "nb_frames"); truthy(frames)) {
        info.nb_frames = frames->is_string() ? python_int(frames->get_ref<const std::string&>()).value_or(0)
                                             : whole(frames);
    }
    info.format_name = string_member(format, "format_name");
    const bool statistics = statistics_are_true(streams, format, *video, writing_app);
    const VideoRate rate =
        video_bit_rate(*video, streams, format, info.duration, info.is_raw_stream(), sample, statistics);
    info.bit_rate = rate.bits_per_second;
    info.bit_rate_whole_file = rate.whole_file;
    info.bit_rate_estimated = rate.estimated;

    info.has_audio = std::any_of(streams.begin(), streams.end(),
                                 [](const Json& stream) { return string_member(stream, "codec_type") == "audio"; });
    info.rotation = display_rotation(*video);
    info.width = integer_member(*video, "width");
    info.height = integer_member(*video, "height");
    info.codec_name = string_member(*video, "codec_name", "unknown");
    info.profile = string_member(*video, "profile");
    info.level = integer_member(*video, "level");
    info.field_order = string_member(*video, "field_order");
    if (statistics) {
        const auto bytes = whole(tag(*video, "NUMBER_OF_BYTES"));
        const auto size = whole(member(format, "size"));
        if (bytes > 0 && (size <= 0 || bytes <= size)) info.stream_bytes = bytes;
    }
    info.writing_library = tag_text(format, "ENCODER");
    info.encoder = tag_text(*video, "ENCODER");
    for (const Json* tagged : {&*video, &format}) {
        for (const char* name : {"ENCODER_SETTINGS", "ENCODING_SETTINGS"}) {
            if (info.encoder_settings.empty()) {
                info.encoder_settings = tag_text(*tagged, name);
            }
        }
    }
    info.sar = first_truthy(*video, {"sample_aspect_ratio"}, "1:1");
    info.pix_fmt = string_member(*video, "pix_fmt");
    info.color_range = string_member(*video, "color_range");
    info.color_space = string_member(*video, "color_space");
    info.color_transfer = string_member(*video, "color_transfer");
    info.color_primaries = string_member(*video, "color_primaries");
    // Only use stream metadata already returned by the import probe. Never
    // decode an extra picture or infer static tags from a later scene.
    if (const Json* items = member(*video, "side_data_list"); items && items->is_array()) {
        for (const auto& item : *items) {
            if (!item.is_object()) {
                continue;
            }
            const auto type = string_member(item, "side_data_type");
            if (type == "Mastering display metadata") {
                for (const auto* key : {"red_x", "red_y", "green_x", "green_y", "blue_x", "blue_y",
                                        "white_point_x", "white_point_y", "min_luminance", "max_luminance"}) {
                    if (const auto* value = member(item, key); value && value->is_string()) {
                        info.mastering_display[key] = value->get<std::string>();
                    }
                }
            } else if (type == "Content light level metadata") {
                for (const auto* key : {"max_content", "max_average"}) {
                    if (const auto* value = member(item, key); value && value->is_number_unsigned() && *value <= 65535) {
                        info.content_light[key] = value->get<unsigned>();
                    }
                }
            }
        }
    }
    info.chroma_location = string_member(*video, "chroma_location");
    info.start_offset = start_offset(*video, format);
    info.file_start_seconds = float_of(member(format, "start_time"));
    return info;
}

}  // namespace vml
