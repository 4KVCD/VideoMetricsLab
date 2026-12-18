#include "known_files.h"

#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "recorded_comparisons.h"
#include "saved_identity.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/file_fingerprint.h"
#include "vml/metric_cache.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"

namespace vml {

namespace cache_parts {

KnownFiles& known_files() {
    static KnownFiles known;
    return known;
}

std::optional<std::string> sampled_of(const std::filesystem::path& file) {
    const std::string identity = file_identity(file);
    KnownFiles& known = known_files();
    {
        const std::lock_guard lock(known.mutex);
        if (const auto found = known.sampled.find(identity); found != known.sampled.end()) {
            return found->second;
        }
    }
    std::optional<std::string> hash = sampled_file_hash(file);
    const std::lock_guard lock(known.mutex);
    known.sampled[identity] = hash;
    return hash;
}

namespace {

// Returns the cached video fingerprint for `identity` (either computed or read from a saved comparison).
// Caller must hold `known.mutex`.
std::optional<std::optional<std::string>> known_video_locked(KnownFiles& known, const std::string& identity) {
    if (const auto found = known.video.find(identity); found != known.video.end()) {
        return found->second;
    }
    for (const auto& [base, listing] : known.recorded) {
        for (const auto& [folder, read] : listing.folders) {
            if (read.recorded && read.recorded->reference.path == identity && !read.recorded->reference.video.empty()) {
                known.video[identity] = read.recorded->reference.video;
                return read.recorded->reference.video;
            }
        }
    }
    return std::nullopt;
}

}  // namespace

// Computes or retrieves the cached video fingerprint for `file`. Concurrent callers share one in-flight
// computation; cancelled computations are not cached so other waiters retry.
std::optional<std::string> video_of(const std::filesystem::path& file, const CancelToken& cancel) {
    const std::string identity = file_identity(file);
    KnownFiles& known = known_files();
    while (true) {
        VideoFingerprinter fingerprinter;
        std::shared_future<std::optional<std::optional<std::string>>> pending;
        std::promise<std::optional<std::optional<std::string>>> answer;
        {
            const std::lock_guard lock(known.mutex);
            if (const std::optional<std::optional<std::string>> video = known_video_locked(known, identity)) {
                return *video;
            }
            if (const auto making = known.video_pending.find(identity); making != known.video_pending.end()) {
                pending = making->second;
            } else {
                fingerprinter = known.fingerprinter;
                if (!fingerprinter) {
                    return std::nullopt;
                }
                known.video_pending.emplace(identity, answer.get_future().share());
            }
        }
        if (pending.valid()) {
            if (const std::optional<std::optional<std::string>> made = pending.get()) {
                return *made;
            }
            if (cancel.cancelled()) {
                return std::nullopt;
            }
            continue;  // In-flight computation was cancelled; compute it here.
        }
        // Always fulfill the promise on scope exit so waiting threads never hang.
        std::optional<std::optional<std::string>> made;
        struct Answers {
            KnownFiles& known;
            const std::string& identity;
            std::promise<std::optional<std::optional<std::string>>>& answer;
            std::optional<std::optional<std::string>>& made;
            ~Answers() {
                {
                    const std::lock_guard lock(known.mutex);
                    known.video_pending.erase(identity);
                    if (made) {
                        known.video[identity] = *made;
                    }
                }
                answer.set_value(made);
            }
        } const answers{known, identity, answer, made};
        std::optional<std::string> fingerprint = fingerprinter(file, cancel);
        if (cancel.cancelled()) {
            return std::nullopt;  // Do not cache cancelled results.
        }
        made = fingerprint;
        return fingerprint;
    }
}

namespace {

// Returns the stream fingerprint recorded in `recorded` for `identity` (`packets` = 0 for full stream,
// or `head_packets` for test video prefix), or nullopt if absent.
std::optional<std::string> recorded_stream(const RecordedComparison& recorded, const std::string& identity,
                                           int packets) {
    if (packets == 0 && recorded.reference.stream && recorded.reference.is_file(identity)) {
        return recorded.reference.stream;
    }
    if (recorded.test.stream && recorded.test.is_file(identity)) {
        if (packets == 0) {
            return recorded.test.stream;
        }
        if (packets == head_packets) {
            return recorded.test.stream_head;
        }
    }
    return std::nullopt;
}

// Looks up a previously recorded stream fingerprint across all loaded comparisons.
std::optional<std::string> recorded_stream(KnownFiles& known, const std::string& identity, int packets) {
    RecordedList recorded;  // Collect candidates under lock, then verify outside `known.mutex`.
    {
        const std::lock_guard lock(known.mutex);
        for (const auto& [base, listing] : known.recorded) {
            for (const auto& [folder, read] : listing.folders) {
                if (read.recorded && recorded_stream(*read.recorded, identity, packets)) {
                    recorded.push_back(read.recorded);
                }
            }
        }
    }
    for (const std::shared_ptr<const RecordedComparison>& one : recorded) {
        if (const std::shared_ptr<const RecordedComparison> checked = checked_for_covers(one)) {
            if (std::optional<std::string> stream = recorded_stream(*checked, identity, packets)) {
                return stream;
            }
        }
    }
    return std::nullopt;
}

}  // namespace

// Returns the stream fingerprint of `file`'s first `packets` packets (0 = whole stream), computing it once
// per process if `read` is true. Returns nullopt if stream fingerprinting is disabled, failed, or cancelled.
std::optional<std::string> stream_of(const std::filesystem::path& file, int packets, bool read,
                                     const CancelToken& cancel) {
    const std::pair<std::string, int> key{file_identity(file), packets};
    KnownFiles& known = known_files();
    StreamFingerprinter fingerprinter;
    {
        const std::lock_guard lock(known.mutex);
        fingerprinter = known.stream_fingerprinter;
        if (!fingerprinter) {
            return std::nullopt;
        }
        if (const auto found = known.stream.find(key); found != known.stream.end()) {
            return found->second;
        }
        if (known.stream_failed.contains(key)) {
            return std::nullopt;
        }
    }
    if (std::optional<std::string> recorded = recorded_stream(known, key.first, packets)) {
        const std::lock_guard lock(known.mutex);
        known.stream.emplace(key, *recorded);
        return recorded;
    }
    if (!read || cancel.cancelled()) {
        return std::nullopt;
    }
    std::optional<std::string> fingerprint = fingerprinter(file, packets, cancel);
    if (cancel.cancelled()) {
        return std::nullopt;
    }
    const std::lock_guard lock(known.mutex);
    if (fingerprint) {
        known.stream[key] = *fingerprint;
    } else {
        known.stream_failed.insert(key);
    }
    return fingerprint;
}

// Returns the cached or recorded stream fingerprint without reading the file.
std::optional<std::string> known_stream_of(const std::filesystem::path& file, int packets) {
    return stream_of(file, packets, false, CancelToken());
}

// True if reading `file`'s stream fingerprint previously failed in this process.
bool stream_failed(const std::filesystem::path& file, int packets) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    return known.stream_failed.contains({file_identity(file), packets});
}

// True when a stream fingerprinter is configured (remux recognition enabled).
bool streams_read() {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    return static_cast<bool>(known.stream_fingerprinter);
}

// Reads and logs `file`'s full stream fingerprint if `reads.whole` permits; otherwise sets `reads.whole_wanted`.
std::optional<std::string> read_whole_stream(
    const std::filesystem::path& file, StreamReads& reads, const std::string& to_tell,
    const std::function<std::string(const std::optional<std::string>&)>& told) {
    if (stream_failed(file, 0)) {
        return std::nullopt;
    }
    if (!reads.whole) {
        reads.whole_wanted = true;
        return std::nullopt;
    }
    if (reads.cancel.cancelled()) {
        return std::nullopt;  // Lookup cancelled; skip reading and logging.
    }
    if (reads.announce) {
        reads.announce(file);
    }
    const auto started = std::chrono::steady_clock::now();
    std::optional<std::string> whole = stream_of(file, 0, true, reads.cancel);
    const std::chrono::duration<double> took = std::chrono::steady_clock::now() - started;
    app_log::write(app_log::Level::info, "vml.metric_cache",
                   "Read " + platform::path_text(file.filename()) + "'s whole stream to tell " + to_tell + ": " +
                       format_fixed(took.count(), 1) + " s, " + told(whole));
    return whole;
}

// Checks whether `file`'s full stream matches `recorded` (fast-rejecting via `head` first when present).
// Returns nullopt if stream matching is disabled or the file could not be read.
std::optional<bool> stream_is(const std::filesystem::path& file, const std::string& recorded,
                              const std::string& head, const std::string& what, StreamReads& reads) {
    if (!streams_read()) {
        return std::nullopt;
    }
    if (recorded.empty()) {
        return false;
    }
    if (!head.empty()) {
        const std::optional<std::string> first = stream_of(file, head_packets, true, reads.cancel);
        if (!first) {
            return stream_failed(file, head_packets) ? std::nullopt : std::optional(false);
        }
        if (*first != head) {
            return false;  // Fast-rejected by head packets.
        }
    }
    std::optional<std::string> whole = known_stream_of(file, 0);
    if (!whole) {
        whole = read_whole_stream(file, reads, "whether it is " + what,
                                  [&recorded](const std::optional<std::string>& stream) {
                                      return !stream                ? "not read"
                                             : *stream == recorded ? "the same stream"
                                                                   : "another stream";
                                  });
        if (!whole) {
            return stream_failed(file, 0) ? std::nullopt : std::optional(false);
        }
    }
    return *whole == recorded;
}

// Records that `identity` matched `side` of `folder` by stream hash, pending persistence to identity.json.
void note_confirmed(const std::filesystem::path& folder, VideoSide side, const std::string& identity) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.confirmed[folder].insert({side, identity});
}

// Drains pending stream-confirmed file identities for `side` of `folder`.
std::vector<std::string> take_confirmed(const std::filesystem::path& folder, VideoSide side) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    std::vector<std::string> taken;
    const auto found = known.confirmed.find(folder);
    if (found == known.confirmed.end()) {
        return taken;
    }
    for (auto it = found->second.begin(); it != found->second.end();) {
        if (it->first == side) {
            taken.push_back(it->second);
            it = found->second.erase(it);
        } else {
            ++it;
        }
    }
    if (found->second.empty()) {
        known.confirmed.erase(found);
    }
    return taken;
}

}  // namespace cache_parts

using namespace cache_parts;

void set_video_fingerprinter(VideoFingerprinter fingerprinter) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.fingerprinter = std::move(fingerprinter);
}

void fingerprint_ahead(const std::filesystem::path& file, const std::filesystem::path& base,
                       const CancelToken& cancel) {
    // Decode video fingerprint concurrently with scanning `base`; cancel decoding if the scan already has it.
    CancelToken decoding = cancel.child();
    const std::future<void> decoded = std::async(std::launch::async, [&] { video_of(file, decoding); });
    recorded_comparisons(base, cancel);
    const std::string identity = file_identity(file);
    const auto is_known = [&identity, &known = known_files()] {
        const std::lock_guard lock(known.mutex);
        return known_video_locked(known, identity).has_value();
    };
    if (is_known()) {
        decoding.cancel();
    }
}  // `decoded` destructor joins the async task before `decoding` is destroyed.

void set_stream_fingerprinter(StreamFingerprinter fingerprinter) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.stream_fingerprinter = std::move(fingerprinter);
}

}  // namespace vml
