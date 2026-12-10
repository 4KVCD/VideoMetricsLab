#include "saved_identity.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "saved_context.h"
#include "vml/file_fingerprint.h"
#include "vml/platform/paths.h"
#include "vml/python_text.h"
#include "vml/result_json.h"

namespace vml::cache_parts {

// A test video's frame rate as identity.json records it, to the hundredth:
// a remux to MP4 can state 24.003 for 24 (an average over its rounded
// duration). Empty for none.
std::string rate_text(double fps) {
    if (!(fps > 0.0)) {
        return {};
    }
    char text[32];
    std::snprintf(text, sizeof text, "%.2f", fps);
    return text;
}

namespace {

// `field` of `side` ("source", "distorted") in identity.json `data`; null
// where it has none, or where `data` or its side is not an object (a file
// damaged, or edited by hand: "source": null), which reads as not recorded.
// nlohmann's value() throws on a non-object: that threw out of the save
// into the folder (record_identity), its listing and its lookups.
nlohmann::json identity_field(const nlohmann::json& data, const char* side, const char* field) {
    return field_of(field_of(data, side), field);
}

}  // namespace

// The text `field` of `side` in identity.json `data`: empty where it is not
// a text.
std::string text_at(const nlohmann::json& data, const char* side, const char* field) {
    const nlohmann::json value = identity_field(data, side, field);
    return value.is_string() ? value.get<std::string>() : std::string();
}

// The texts of a list `field` of `side` in identity.json `data`: none where
// it is not a list of texts.
std::vector<std::string> texts_at(const nlohmann::json& data, const char* side, const char* field) {
    std::vector<std::string> texts;
    const nlohmann::json value = identity_field(data, side, field);
    if (value.is_array()) {
        for (const nlohmann::json& text : value) {
            if (text.is_string()) {
                texts.push_back(text.get<std::string>());
            }
        }
    }
    return texts;
}

// Whether identity.json `data` recorded the stream of its test video (or
// its reference: `side` "source") in the form stream_fingerprint makes now:
// one recorded in another (or before forms were recorded: 1) is as if none
// were, read again and never matched.
bool stream_of_this_format(const nlohmann::json& data, const char* side) {
    const nlohmann::json format = identity_field(data, side, "stream_format");
    return format.is_number_integer() && format.get<int>() == stream_fingerprint_format;
}

// Whether the file of identity `identity` is the one a comparison recorded
// as `path`, or confirmed since by its stream (`confirmed`).
bool known_as(const std::string& identity, const std::string& path, const std::vector<std::string>& confirmed) {
    return identity == path || std::find(confirmed.begin(), confirmed.end(), identity) != confirmed.end();
}

namespace {

// Says in a side of identity.json that its stream is the video's, whatever
// the file lists before it (set_stream).
constexpr const char* stream_past_cover = "stream_past_cover";

// Whether `stream`, recorded with no stream_past_cover for the video of
// context.json's `info`, may be its cover's. H.264, HEVC and VVC: never, as
// FFmpeg refused to read a picture as one. AV1: where it was made of
// nothing, all that was left of a picture. Any other codec's: not known.
bool may_be_a_covers(const nlohmann::json& info, const std::string& stream) {
    const nlohmann::json& name = field_of(info, "codec_name");
    const std::string codec = name.is_string() ? ascii_lower(name.get<std::string>()) : std::string();
    if (codec == "h264" || codec == "hevc" || codec == "vvc") {
        return false;
    }
    try {
        return codec != "av1" ||
               stream == stream_fingerprint_of(std::string(digest_of_nothing), video_info_from_dict(info), 0);
    } catch (const std::exception&) {
        return true;  // its details are not all there to tell
    }
}

}  // namespace

// Whether `side` of identity.json `identity` recorded a stream that was the
// cover's if its file lists one first: its codec, in context.json, says
// whether it can be (may_be_a_covers).
bool stream_in_doubt(const nlohmann::json& identity, const char* side) {
    constexpr std::string_view cover_first[] = {".mp4", ".m4v", ".mov", ".wmv", ".asf"};
    if (text_at(identity, side, "stream").empty() || identity_field(identity, side, stream_past_cover) == true) {
        return false;
    }
    const std::optional<IdentityParts> parts = identity_parts(text_at(identity, side, "path"));
    const std::string type = parts ? ascii_lower(platform::path_text(parts->file.extension())) : std::string();
    return std::find(std::begin(cover_first), std::end(cover_first), type) != std::end(cover_first);
}

namespace {

// Takes out of `identity`, the identity.json of the comparison in `folder`,
// each stream that may be a cover's, and the files confirmed by it. Up to
// 3.1.1 a file's first video stream was read, which is the cover in an MP4 or
// a WMV that lists it before the video: every encode of a reference with that
// cover had the same stream, so one was shown another's scores. As if none
// were recorded, it is read again (record_streams) and matches nothing
// meanwhile. One that cannot be a cover's says so from then on. `unread`:
// context.json, which tells them apart, could not be read for the moment.
void forget_cover_streams(const std::filesystem::path& folder, nlohmann::json& identity, bool& unread) {
    std::optional<nlohmann::json> context;  // read only for a stream in doubt
    for (const auto& [side, info] : {std::pair("source", "source_info"), std::pair("distorted", "distorted_info")}) {
        if (!stream_in_doubt(identity, side)) {
            continue;
        }
        if (!context) {
            context = read_json(folder / "context.json", unread).value_or(nlohmann::json());
        }
        if (may_be_a_covers(field_of(*context, info), text_at(identity, side, "stream"))) {
            for (const char* field : {"stream", "stream_head", "stream_format", "confirmed"}) {
                identity[side].erase(field);
            }
        } else {
            identity[side][stream_past_cover] = true;
        }
    }
}

}  // namespace

std::optional<nlohmann::json> read_identity(const std::filesystem::path& folder) {
    bool unread = false;
    return read_identity(folder, unread);
}

std::optional<nlohmann::json> read_identity(const std::filesystem::path& folder, bool& unread) {
    std::optional<nlohmann::json> identity = read_json(folder / "identity.json", unread);
    if (identity) {
        forget_cover_streams(folder, *identity, unread);
    }
    return identity;
}

// Records `stream` as the stream of identity.json's `side`, in the form
// stream_fingerprint makes now, and a test video's first packets (`head`)
// where given.
void set_stream(nlohmann::json& side, const std::string& stream, const std::string* head) {
    if (head) {
        side["stream_head"] = *head;
    }
    side["stream"] = stream;
    side["stream_format"] = stream_fingerprint_format;
    side[stream_past_cover] = true;
}

// Whether identity.json `before` recorded the stream of its `side` for this
// same file (`identity`), in the form stream_fingerprint makes now.
bool stream_recorded_for(const std::optional<nlohmann::json>& before, const char* side, const std::string& identity) {
    return before && text_at(*before, side, "path") == identity && !text_at(*before, side, "stream").empty() &&
           stream_of_this_format(*before, side);
}

namespace {

// How many files confirmed by their streams a comparison's side keeps (the
// latest): a file kept in a few places, or moved a few times.
constexpr std::size_t confirmed_kept = 8;

}  // namespace

// A side's "confirmed" list: `recorded` and `noted` (the later last), its own
// `path` and the files that could not be read left out, the latest kept.
// Whether it holds any.
bool set_confirmed(nlohmann::json& side, std::vector<std::string> recorded, const std::vector<std::string>& noted) {
    // Not side.value("path", std::string()): that throws where the file has another kind of value there.
    const nlohmann::json& saved_path = field_of(side, "path");
    const std::string path = saved_path.is_string() ? saved_path.get<std::string>() : std::string();
    for (const std::string& identity : noted) {
        std::erase(recorded, identity);
        recorded.push_back(identity);
    }
    std::erase_if(recorded, [&path](const std::string& identity) { return identity == path || !identity_parts(identity); });
    if (recorded.size() > confirmed_kept) {
        recorded.erase(recorded.begin(), recorded.end() - static_cast<std::ptrdiff_t>(confirmed_kept));
    }
    if (recorded.empty()) {
        side.erase("confirmed");
        return false;
    }
    side["confirmed"] = recorded;
    return true;
}

}  // namespace vml::cache_parts
