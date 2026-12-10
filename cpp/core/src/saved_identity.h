// A saved comparison's identity.json: what its reference and its test video are
// known by when their paths change. Private to vml_core.
#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vml::cache_parts {

// One of a comparison's two videos ("source" and "distorted" in its files).
enum class VideoSide { reference, test };

// The side a public function's `reference` says.
inline VideoSide side_of(bool reference) { return reference ? VideoSide::reference : VideoSide::test; }

// A test video's frame rate as identity.json records it.
std::string rate_text(double fps);

// What identity.json records of a video. A field it has not, or of another kind
// (a file damaged, or edited by hand), is empty.
struct SavedVideo {
    std::string path;         // its path identity (file_identity)
    std::string sampled;      // its sampled_file_hash
    std::string video;        // a reference's video_fingerprint
    std::string rate;         // a test video's frame rate (rate_text)
    std::string stream_head;  // the stream_fingerprint of a test video's first packets
    // Of its whole stream: none where none was recorded in the form made now,
    // empty for a video with none to read (raw pictures).
    std::optional<std::string> stream;
    // The files confirmed since by their streams to be this one at other paths
    // or times, by path identity: found by their paths as the recorded one is.
    std::vector<std::string> confirmed;

    // Whether it is the file of `identity`, or one confirmed to be it.
    bool is_file(const std::string& identity) const;
    // Its whole stream where there is one to know it by, else empty.
    std::string stream_text() const { return stream.value_or(std::string()); }
};

// An identity.json. It holds the JSON it was read as, so that what is changed in
// it and written back keeps the members it does not know.
class SavedIdentity {
public:
    // A new one, its videos not set yet.
    SavedIdentity();
    // The file of the comparison in `folder` as it stands; nothing where it is
    // missing or not a JSON object. `unread`: set where it could not be read for
    // the moment (read_json).
    static std::optional<SavedIdentity> read_file(const std::filesystem::path& folder, bool& unread);
    // The same without the streams that may be a cover's (forget_cover_streams),
    // as every lookup and every change of it reads it. `unread` set too where
    // context.json, which tells them, could not be read: it may then lack a
    // stream that is the video's, and must not be written back.
    static std::optional<SavedIdentity> read_without_covers(const std::filesystem::path& folder, bool& unread);
    static std::optional<SavedIdentity> read_without_covers(const std::filesystem::path& folder);
    // The index's text of one (index_text); nothing for none.
    static std::optional<SavedIdentity> from_text(const std::string& text);

    SavedVideo video(VideoSide side) const;
    // Whether a stream of it may be its file's cover's.
    bool stream_in_doubt() const;

    // `video` as all it records of that side, but for `confirmed` (confirm).
    void set_video(VideoSide side, const SavedVideo& video);
    void set_path(VideoSide side, const std::string& identity);
    // The whole stream of that side's video, and a test video's first packets
    // (`head`), in the form made now. The files confirmed by the one before go.
    void replace_stream(VideoSide side, const std::string& stream, const std::string* head = nullptr);
    // The files confirmed to be that side's: `recorded` and `noted`, the later
    // last, the latest few kept.
    void confirm(VideoSide side, std::vector<std::string> recorded, const std::vector<std::string>& noted);

    std::string file_text() const;   // as identity.json is written
    std::string index_text() const;  // as the index keeps it

private:
    explicit SavedIdentity(nlohmann::json data) : data_(std::move(data)) {}
    void forget_cover_streams(const std::filesystem::path& folder, bool& unread);

    nlohmann::json data_;  // an object
};

}  // namespace vml::cache_parts
