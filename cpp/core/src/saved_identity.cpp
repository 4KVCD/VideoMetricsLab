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
#include "vml/python_json.h"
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

const char* name_of(VideoSide side) { return side == VideoSide::reference ? "source" : "distorted"; }

// `field` of a side of identity.json `data`; null where it has none, or where
// the side is not an object (a file damaged, or edited by hand: "source":
// null), which reads as not recorded. nlohmann's value() throws on a
// non-object: that threw out of the save into the folder (record_identity), its
// listing and its lookups.
const nlohmann::json& field_at(const nlohmann::json& data, VideoSide side, const char* field) {
    return field_of(field_of(data, name_of(side)), field);
}

std::string text_of(const nlohmann::json& value) { return value.is_string() ? value.get<std::string>() : std::string(); }

std::vector<std::string> texts_of(const nlohmann::json& value) {
    std::vector<std::string> texts;
    if (value.is_array()) {
        for (const nlohmann::json& text : value) {
            if (text.is_string()) {
                texts.push_back(text.get<std::string>());
            }
        }
    }
    return texts;
}

// Whether `data` recorded a side's stream in the form stream_fingerprint makes
// now: one recorded in another (or before forms were recorded: 1) is as if none
// were, read again and never matched.
bool stream_of_this_format(const nlohmann::json& data, VideoSide side) {
    const nlohmann::json& format = field_at(data, side, "stream_format");
    return format.is_number_integer() && format.get<int>() == stream_fingerprint_format;
}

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

// Whether a side of `data` recorded a stream that was the cover's if its file
// lists one first: its codec, in context.json, says whether it can be
// (may_be_a_covers).
bool side_in_doubt(const nlohmann::json& data, VideoSide side) {
    constexpr std::string_view cover_first[] = {".mp4", ".m4v", ".mov", ".wmv", ".asf"};
    if (text_of(field_at(data, side, "stream")).empty() || field_at(data, side, stream_past_cover) == true) {
        return false;
    }
    const std::optional<IdentityParts> parts = identity_parts(text_of(field_at(data, side, "path")));
    const std::string type = parts ? ascii_lower(platform::path_text(parts->file.extension())) : std::string();
    return std::find(std::begin(cover_first), std::end(cover_first), type) != std::end(cover_first);
}

// How many files confirmed by their streams a comparison's side keeps (the
// latest): a file kept in a few places, or moved a few times.
constexpr std::size_t confirmed_kept = 8;

void set_stream(nlohmann::json& saved, const std::string& stream, const std::string* head) {
    if (head) {
        saved["stream_head"] = *head;
    }
    saved["stream"] = stream;
    saved["stream_format"] = stream_fingerprint_format;
    saved[stream_past_cover] = true;
}

}  // namespace

bool SavedVideo::is_file(const std::string& identity) const {
    return identity == path || std::find(confirmed.begin(), confirmed.end(), identity) != confirmed.end();
}

SavedIdentity::SavedIdentity() : data_({{"format", 1}}) {}

std::optional<SavedIdentity> SavedIdentity::read_file(const std::filesystem::path& folder, bool& unread) {
    std::optional<nlohmann::json> data = read_json(folder / "identity.json", unread);
    return data && data->is_object() ? std::optional(SavedIdentity(std::move(*data))) : std::nullopt;
}

std::optional<SavedIdentity> SavedIdentity::read_file(const std::filesystem::path& folder) {
    bool unread = false;
    return read_file(folder, unread);
}

std::optional<SavedIdentity> SavedIdentity::read_without_covers(const std::filesystem::path& folder, bool& unread) {
    std::optional<SavedIdentity> identity = read_file(folder, unread);
    if (identity) {
        identity->forget_cover_streams(folder, unread);
    }
    return identity;
}

std::optional<SavedIdentity> SavedIdentity::read_without_covers(const std::filesystem::path& folder) {
    bool unread = false;
    return read_without_covers(folder, unread);
}

std::optional<SavedIdentity> SavedIdentity::from_text(const std::string& text) {
    nlohmann::json data = nlohmann::json::parse(text, nullptr, false);
    return data.is_object() ? std::optional(SavedIdentity(std::move(data))) : std::nullopt;
}

SavedVideo SavedIdentity::video(VideoSide side) const {
    SavedVideo video;
    video.path = text_of(field_at(data_, side, "path"));
    video.sampled = text_of(field_at(data_, side, "sampled"));
    video.video = text_of(field_at(data_, side, "video"));
    video.rate = text_of(field_at(data_, side, "rate"));
    if (stream_of_this_format(data_, side)) {
        video.stream_head = side == VideoSide::test ? text_of(field_at(data_, side, "stream_head")) : std::string();
        video.stream = text_of(field_at(data_, side, "stream"));
    }
    video.confirmed = texts_of(field_at(data_, side, "confirmed"));
    return video;
}

bool SavedIdentity::stream_in_doubt() const {
    return side_in_doubt(data_, VideoSide::reference) || side_in_doubt(data_, VideoSide::test);
}

// Takes out each stream that may be a cover's, and the files confirmed by it. Up
// to 3.1.1 a file's first video stream was read, which is the cover in an MP4 or
// a WMV that lists it before the video: every encode of a reference with that
// cover had the same stream, so one was shown another's scores. As if none
// were recorded, it is read again (record_streams) and matches nothing
// meanwhile. One that cannot be a cover's says so from then on.
void SavedIdentity::forget_cover_streams(const std::filesystem::path& folder, bool& unread) {
    std::optional<nlohmann::json> context;  // read only for a stream in doubt
    for (const auto& [side, info] :
         {std::pair(VideoSide::reference, "source_info"), std::pair(VideoSide::test, "distorted_info")}) {
        if (!side_in_doubt(data_, side)) {
            continue;
        }
        if (!context) {
            context = read_json(folder / "context.json", unread).value_or(nlohmann::json());
        }
        nlohmann::json& saved = data_[name_of(side)];
        if (may_be_a_covers(field_of(*context, info), text_of(field_of(saved, "stream")))) {
            for (const char* field : {"stream", "stream_head", "stream_format", "confirmed"}) {
                saved.erase(field);
            }
        } else {
            saved[stream_past_cover] = true;
        }
    }
}

void SavedIdentity::set_video(VideoSide side, const SavedVideo& video) {
    nlohmann::json saved = {{"path", video.path}, {"sampled", video.sampled}};
    if (!video.video.empty()) {
        saved["video"] = video.video;
    }
    if (!video.rate.empty()) {
        saved["rate"] = video.rate;
    }
    if (video.stream) {
        set_stream(saved, *video.stream, side == VideoSide::test ? &video.stream_head : nullptr);
    }
    data_[name_of(side)] = std::move(saved);
}

void SavedIdentity::set_path(VideoSide side, const std::string& identity) {
    nlohmann::json& saved = data_[name_of(side)];
    if (!saved.is_object()) {
        saved = nlohmann::json::object();
    }
    saved["path"] = identity;
}

void SavedIdentity::replace_stream(VideoSide side, const std::string& stream, const std::string* head) {
    nlohmann::json& saved = data_[name_of(side)];
    set_stream(saved, stream, head);
    saved.erase("confirmed");
}

void SavedIdentity::confirm(VideoSide side, std::vector<std::string> recorded, const std::vector<std::string>& noted) {
    nlohmann::json& saved = data_[name_of(side)];
    if (!saved.is_object()) {
        return;  // nothing recorded of it: no file can be confirmed to be it
    }
    const std::string path = text_of(field_of(saved, "path"));
    for (const std::string& identity : noted) {
        std::erase(recorded, identity);
        recorded.push_back(identity);
    }
    // Its own path, and a file that could not be read (no size or time), are left out.
    std::erase_if(recorded, [&path](const std::string& identity) { return identity == path || !identity_parts(identity); });
    if (recorded.size() > confirmed_kept) {
        recorded.erase(recorded.begin(), recorded.end() - static_cast<std::ptrdiff_t>(confirmed_kept));
    }
    if (recorded.empty()) {
        saved.erase("confirmed");
    } else {
        saved["confirmed"] = std::move(recorded);
    }
}

std::string SavedIdentity::file_text() const { return python_json_compact(data_); }

std::string SavedIdentity::index_text() const { return data_.dump(); }

}  // namespace vml::cache_parts
