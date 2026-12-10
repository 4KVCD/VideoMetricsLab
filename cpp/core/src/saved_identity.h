// A saved comparison's identity.json: what its reference and its test video are
// known by when their paths change, its fields read and written. Private to
// vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace vml::cache_parts {

// A test video's frame rate as identity.json records it.
std::string rate_text(double fps);
// identity.json's fields: a text or a list of texts of a side ("source",
// "distorted"), and whether its stream is in the form made now.
std::string text_at(const nlohmann::json& data, const char* side, const char* field);
std::vector<std::string> texts_at(const nlohmann::json& data, const char* side, const char* field);
bool stream_of_this_format(const nlohmann::json& data, const char* side = "distorted");
// Whether a side's stream may be its file's cover's.
bool stream_in_doubt(const nlohmann::json& identity, const char* side);
bool known_as(const std::string& identity, const std::string& path, const std::vector<std::string>& confirmed);

// The identity.json of the comparison in `folder`, without the streams that may
// be a cover's (forget_cover_streams); nothing where it cannot be read.
std::optional<nlohmann::json> read_identity(const std::filesystem::path& folder);
// The same, and `unread` set where one of its files could not be read for
// the moment (read_json): it may then lack a stream that is the video's, and
// must not be written back.
std::optional<nlohmann::json> read_identity(const std::filesystem::path& folder, bool& unread);

// A side's stream and its confirmed files set, and whether `before` recorded its
// stream for the file of `identity`.
void set_stream(nlohmann::json& side, const std::string& stream, const std::string* head = nullptr);
bool stream_recorded_for(const std::optional<nlohmann::json>& before, const char* side, const std::string& identity);
bool set_confirmed(nlohmann::json& side, std::vector<std::string> recorded, const std::vector<std::string>& noted);

}  // namespace vml::cache_parts
