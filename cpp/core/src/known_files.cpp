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

// The video fingerprint of the file of identity `identity` that this process
// has: made here, or recorded by a saved comparison it has read (another one
// of the same reference). None for neither. `known`'s mutex held.
std::optional<std::optional<std::string>> known_video_locked(KnownFiles& known, const std::string& identity) {
    if (const auto found = known.video.find(identity); found != known.video.end()) {
        return found->second;
    }
    for (const auto& [base, listing] : known.recorded) {
        for (const auto& [folder, read] : listing.folders) {
            if (read.recorded && read.recorded->source_path == identity && !read.recorded->source_video.empty()) {
                known.video[identity] = read.recorded->source_video;
                return read.recorded->source_video;
            }
        }
    }
    return std::nullopt;
}

// The video fingerprint of `file`, made once per process: a caller asking
// while another makes it waits for that answer (without the mutex). One
// stopped by `cancel` is not kept; a caller that waited for it then makes it
// itself, unless its own `cancel` stopped too.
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
            continue;  // the one making it was stopped: made here
        }
        // Ends the wait of those waiting for it, whatever happens here.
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
            return std::nullopt;  // not kept: the next caller makes it
        }
        made = fingerprint;
        return fingerprint;
    }
}

namespace {

// The stream of the file of identity `identity` (its first `packets`
// packets: all, or head_packets for a test video) that `recorded` recorded
// for it, as its own file or as one confirmed since to have its stream (a
// master moved once: not read again for each of its comparisons); nothing
// for none.
std::optional<std::string> recorded_stream(const RecordedComparison& recorded, const std::string& identity,
                                           int packets) {
    if (packets == 0 && recorded.source_stream_recorded &&
        known_as(identity, recorded.source_path, recorded.source_confirmed)) {
        return recorded.source_stream;
    }
    if (recorded.distorted_stream_recorded &&
        known_as(identity, recorded.distorted_path, recorded.distorted_confirmed)) {
        if (packets == 0) {
            return recorded.distorted_stream;
        }
        if (packets == head_packets) {
            return recorded.distorted_head;
        }
    }
    return std::nullopt;
}

// As a saved comparison this process has read recorded it.
std::optional<std::string> recorded_stream(KnownFiles& known, const std::string& identity, int packets) {
    RecordedList recorded;  // the files of those in doubt are read without `known`'s mutex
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

// The stream fingerprint of `file`'s first `packets` packets (0: all), read
// once a process (a read cancelled is not kept, one failed is not tried
// again: stream_failed), or as a saved comparison recorded it for this same
// file (another comparison of the same reference: not read again). Not
// `read`: only one read or recorded before. Nothing without a stream
// fingerprinter (the setting off), not even one read before, and nothing
// kept for when one is set. Empty for a file with no coded stream to read
// (raw pictures).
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

// stream_of's fingerprint where it was read or recorded before: nothing is read.
std::optional<std::string> known_stream_of(const std::filesystem::path& file, int packets) {
    return stream_of(file, packets, false, CancelToken());
}

// Whether a read of `file`'s stream (its first `packets` packets) failed in
// this process: not known, rather than another stream.
bool stream_failed(const std::filesystem::path& file, int packets) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    return known.stream_failed.contains({file_identity(file), packets});
}

// Whether streams are read (a stream fingerprinter set: Settings' "Recognize
// scored test videos even after they're remuxed" on).
bool streams_read() {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    return static_cast<bool>(known.stream_fingerprinter);
}

// The whole stream of `file`, not known yet, read where the lookup may
// (`reads`), which is told of the file first: a line in the log says how long
// it took, to tell what (`to_tell`), and what it told (`told`, of the stream,
// or of none where it was not read). Nothing where the lookup may not (it
// then says one was wanted) or is over, or where the file cannot be read
// (stream_failed: not tried again in this process).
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
        return std::nullopt;  // the lookup is over: nothing to read, nor to say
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

// Whether `file`'s whole stream is `recorded` (a saved comparison's), `head`
// (where recorded) checked first from its first packets. The whole stream
// is read once a process, and only by a lookup that may (read_whole_stream):
// any other matches nothing. Nothing (not known) where streams are not read,
// or the file's could not be read (a share that dropped: not another stream
// for all that). `what` says in the log what the read was for.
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
            return false;  // another stream: told by its first packets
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

// This process found by its whole stream that the file of identity
// `identity` is the reference (`reference`) or test video of the comparison
// in `folder`, though at another path or time: kept until the comparison's
// identity.json records it (record_confirmed), so that another process
// finds it by its path without reading it again.
void note_confirmed(const std::filesystem::path& folder, bool reference, const std::string& identity) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.confirmed[folder].insert({reference, identity});
}

// The files this process noted for the reference (`reference`) or test
// video of the comparison in `folder` (note_confirmed), taken: recorded now.
std::vector<std::string> take_confirmed(const std::filesystem::path& folder, bool reference) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    std::vector<std::string> taken;
    const auto found = known.confirmed.find(folder);
    if (found == known.confirmed.end()) {
        return taken;
    }
    for (auto it = found->second.begin(); it != found->second.end();) {
        if (it->first == reference) {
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
    // Decoded beside the listing, which reads two files a comparison where there is no index yet: a new reference's
    // pictures do not wait for it. Stopped where it finds the fingerprint.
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
}  // `decoded` waits for the decode to end

void set_stream_fingerprinter(StreamFingerprinter fingerprinter) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.stream_fingerprinter = std::move(fingerprinter);
}

}  // namespace vml
