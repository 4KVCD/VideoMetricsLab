// What this process knows of the files the saved scores are looked up for: their
// sampled hashes, video fingerprints and streams, each read once, and the files
// confirmed by their streams. Private to vml_core.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "recorded_comparisons.h"
#include "saved_identity.h"
#include "vml/metric_cache.h"

namespace vml::cache_parts {

// What the saved scores know of files, kept for the process: their sampled
// hashes, video fingerprints and stream fingerprints by path identity (each
// read once), and each base's comparisons as their identity.json and
// context.json record them (each read again when either file changes:
// another process, the command line or another window, saves comparisons
// too).
struct KnownFiles {
    std::mutex mutex;
    VideoFingerprinter fingerprinter;
    StreamFingerprinter stream_fingerprinter;
    std::map<std::string, std::optional<std::string>> sampled;
    std::map<std::string, std::optional<std::string>> video;
    // The video fingerprints being made (video_of), by file: the answer, or
    // none where the one making it was stopped.
    std::map<std::string, std::shared_future<std::optional<std::optional<std::string>>>> video_pending;
    // Read (or recorded) by file identity and packets; and those whose read
    // failed (not cancelled), not read again in this process, nor taken for
    // another stream.
    std::map<std::pair<std::string, int>, std::string> stream;
    std::set<std::pair<std::string, int>> stream_failed;
    // The files taken for those saved by their samples, size and time
    // (same_by_samples), by identity: said in the log once.
    std::set<std::string> taken_by_samples;
    // The files found by their streams to be a comparison's reference or test
    // video at another path or time, by the comparison's folder, by identity
    // (note_confirmed), until its identity.json records them.
    std::map<std::filesystem::path, std::set<std::pair<VideoSide, std::string>>> confirmed;
    // By base. A Listing's folders and list are changed only by the thread
    // that holds `listing` as well as `mutex`: that thread reads them with
    // `listing` alone.
    std::map<std::filesystem::path, Listing> recorded;
    std::mutex listing;
    // Numbers this process's changes to the comparisons' files
    // (recorded_changed, recorded_forgotten).
    std::uint64_t changes = 0;
};

KnownFiles& known_files();

std::optional<std::string> sampled_of(const std::filesystem::path& file);

// The video fingerprint of the file of `identity` that this process has, or of
// `file`, made where it has none. `known`'s mutex held for the first.
std::optional<std::optional<std::string>> known_video_locked(KnownFiles& known, const std::string& identity);
std::optional<std::string> video_of(const std::filesystem::path& file, const CancelToken& cancel = CancelToken());

// What a test video's stream fingerprint is made of: its first
// `head_packets` packets, a cheap first check, or all of them.
inline constexpr int head_packets = 100;

// The stream fingerprint of `file`'s first `packets` packets (0: all), read once a
// process; not `read`: only one read or recorded before, as known_stream_of.
std::optional<std::string> stream_of(const std::filesystem::path& file, int packets, bool read,
                                     const CancelToken& cancel);
std::optional<std::string> known_stream_of(const std::filesystem::path& file, int packets);
// Whether a read of it failed in this process; and whether streams are read at all.
bool stream_failed(const std::filesystem::path& file, int packets);
bool streams_read();
// The whole stream of `file`, not known yet, read where the lookup may (`reads`).
std::optional<std::string> read_whole_stream(
    const std::filesystem::path& file, StreamReads& reads, const std::string& to_tell,
    const std::function<std::string(const std::optional<std::string>&)>& told);
// Whether `file`'s whole stream is `recorded`; nothing where it is not known.
std::optional<bool> stream_is(const std::filesystem::path& file, const std::string& recorded,
                              const std::string& head, const std::string& what, StreamReads& reads);

// A file found by its stream to be a comparison's reference or test video, kept
// until its identity.json records it; and those kept, taken to be recorded.
void note_confirmed(const std::filesystem::path& folder, VideoSide side, const std::string& identity);
std::vector<std::string> take_confirmed(const std::filesystem::path& folder, VideoSide side);

}  // namespace vml::cache_parts
