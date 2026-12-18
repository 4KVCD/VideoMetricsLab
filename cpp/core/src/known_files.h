// Process-wide cache of file hashes, video/stream fingerprints, and confirmed stream matches (private to vml_core).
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

// Process-wide cache of sampled hashes, video/stream fingerprints, and per-base saved comparison listings.
struct KnownFiles {
    std::mutex mutex;
    VideoFingerprinter fingerprinter;
    StreamFingerprinter stream_fingerprinter;
    std::map<std::string, std::optional<std::string>> sampled;
    std::map<std::string, std::optional<std::string>> video;
    // In-flight video_of() computations keyed by file identity (nullopt if cancelled).
    std::map<std::string, std::shared_future<std::optional<std::optional<std::string>>>> video_pending;
    // Cached stream fingerprints and permanent read failures keyed by {file_identity, packet_count}.
    std::map<std::pair<std::string, int>, std::string> stream;
    std::set<std::pair<std::string, int>> stream_failed;
    // File identities already logged as matched by sampled hash + size + mtime.
    std::set<std::string> taken_by_samples;
    // Stream-matched file identities per comparison folder awaiting persistence to identity.json.
    std::map<std::filesystem::path, std::set<std::pair<VideoSide, std::string>>> confirmed;
    // Per-base comparison listings; mutations require both `listing` and `mutex`, reads by the lister need `listing`.
    std::map<std::filesystem::path, Listing> recorded;
    std::mutex listing;
    // Monotonic counter incremented on local cache mutations (recorded_changed, recorded_forgotten).
    std::uint64_t changes = 0;
};

KnownFiles& known_files();

std::optional<std::string> sampled_of(const std::filesystem::path& file);

// Returns the cached or newly computed video fingerprint for `file`.
std::optional<std::string> video_of(const std::filesystem::path& file, const CancelToken& cancel = CancelToken());

// Number of leading packets hashed for the fast test-video stream prefix check.
inline constexpr int head_packets = 100;

// Returns the stream fingerprint of `file`'s first `packets` packets (0 = all); reads from disk only if `read` is true.
std::optional<std::string> stream_of(const std::filesystem::path& file, int packets, bool read,
                                     const CancelToken& cancel);
std::optional<std::string> known_stream_of(const std::filesystem::path& file, int packets);
// True if reading `file`'s stream failed in this process; true if stream fingerprinting is enabled.
bool stream_failed(const std::filesystem::path& file, int packets);
bool streams_read();
// Reads `file`'s full stream fingerprint if permitted by `reads.whole`.
std::optional<std::string> read_whole_stream(
    const std::filesystem::path& file, StreamReads& reads, const std::string& to_tell,
    const std::function<std::string(const std::optional<std::string>&)>& told);
// Checks whether `file`'s full stream matches `recorded` (using `head` for fast rejection); nullopt if unknown.
std::optional<bool> stream_is(const std::filesystem::path& file, const std::string& recorded,
                              const std::string& head, const std::string& what, StreamReads& reads);

// Records and drains pending stream-confirmed file identities for a comparison folder.
void note_confirmed(const std::filesystem::path& folder, VideoSide side, const std::string& identity);
std::vector<std::string> take_confirmed(const std::filesystem::path& folder, VideoSide side);

}  // namespace vml::cache_parts
