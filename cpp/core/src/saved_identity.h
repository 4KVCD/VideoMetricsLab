// Saved comparison identity.json wrapper: tracks reference and test video
// fingerprints so cached scores remain matchable after renames, moves, or remuxes.
// Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vml::cache_parts {

// Identifies one side of a comparison ("source" vs "distorted" in JSON).
enum class VideoSide { reference, test };

// Formats a test video's frame rate to 2 decimal places for identity.json.
std::string rate_text(double fps);

// Per-video identity fields from identity.json (missing or malformed fields read empty).
struct SavedVideo {
    std::string path;         // path identity (file_identity)
    std::string sampled;      // sampled content hash (sampled_file_hash)
    std::string video;        // reference visual fingerprint (video_fingerprint)
    std::string rate;         // test frame rate (rate_text)
    std::string stream_head;  // stream fingerprint of initial test packets
    // Full elementary stream fingerprint: nullopt if not recorded in the current format,
    // or empty string for raw-picture inputs with no coded stream.
    std::optional<std::string> stream;
    // Alternate path identities confirmed by matching stream fingerprints.
    std::vector<std::string> confirmed;

    // Returns true if `identity` matches `path` or any confirmed alternate identity.
    bool is_file(const std::string& identity) const;
    // Returns the full stream fingerprint, or empty string if absent.
    std::string stream_text() const { return stream.value_or(std::string()); }
};

// In-memory representation of identity.json; preserves unknown JSON fields on write-back.
class SavedIdentity {
public:
    // Creates an empty format-1 identity object.
    SavedIdentity();
    // Reads identity.json from `folder`; returns nullopt if missing or not a JSON object.
    // Sets `unread` if the file could not be opened transiently (e.g. locked).
    static std::optional<SavedIdentity> read_file(const std::filesystem::path& folder, bool& unread);
    static std::optional<SavedIdentity> read_file(const std::filesystem::path& folder);
    // Reads identity.json and strips any legacy cover-art stream fingerprints (forget_cover_streams).
    // Also sets `unread` if context.json could not be read, preventing unsafe write-back.
    static std::optional<SavedIdentity> read_without_covers(const std::filesystem::path& folder, bool& unread);
    static std::optional<SavedIdentity> read_without_covers(const std::filesystem::path& folder);
    // Parses identity JSON stored in saved_index (index_text); returns nullopt if invalid.
    static std::optional<SavedIdentity> from_text(const std::string& text);

    SavedVideo video(VideoSide side) const;
    // Returns true if either side's legacy stream fingerprint might have hashed cover art.
    bool stream_in_doubt() const;

    // Replaces all fields for `side` except `confirmed` (updated via confirm()).
    void set_video(VideoSide side, const SavedVideo& video);
    void set_path(VideoSide side, const std::string& identity);
    // Stores a new stream fingerprint (and optional test `head`) and clears stale `confirmed` entries.
    void replace_stream(VideoSide side, const std::string& stream, const std::string* head = nullptr);
    // Appends `noted` onto `recorded`, deduplicates, and keeps the most recent entries.
    void confirm(VideoSide side, std::vector<std::string> recorded, const std::vector<std::string>& noted);

    std::string file_text() const;   // compact JSON written to identity.json
    std::string index_text() const;  // JSON stored in saved_index

private:
    explicit SavedIdentity(nlohmann::json data) : data_(std::move(data)) {}
    void forget_cover_streams(const std::filesystem::path& folder, bool& unread);

    nlohmann::json data_;  // guaranteed to be a JSON object
};

}  // namespace vml::cache_parts
