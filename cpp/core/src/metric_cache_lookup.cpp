// The saved scores' lookups of files (metric_cache.h): what the saved
// comparisons record of their videos (sampled hashes, video and stream
// fingerprints), kept for the process, and the comparison folder of a pair
// of files renamed, moved or remuxed. Part of metric_cache: its shared
// helpers are in metric_cache_parts.h.

#include "vml/metric_cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <utility>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string_view>
#include <system_error>
#include <tuple>

#include "metric_cache_parts.h"
#include "saved_context.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/file_fingerprint.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/saved_index.h"
namespace vml {

using namespace cache_parts;

namespace {

struct CoverCheck;

// What the saved scores know of files, kept for the process: their sampled
// hashes, video fingerprints and stream fingerprints by path identity (each
// read once), and each base's comparisons as their identity.json and
// context.json record them (each read again when either file changes:
// another process, the command line or another window, saves comparisons
// too).
struct RecordedComparison {
    std::filesystem::path folder;
    nlohmann::json recipe;
    std::string source_path, source_sampled, source_video, source_stream;
    // Whether its reference's stream was recorded, in this form: empty for a
    // reference with none to read (raw pictures).
    bool source_stream_recorded = false;
    // Files confirmed since by their streams to be its reference and its test
    // video at other paths or times (identity.json's "confirmed"): found by
    // their paths as the recorded ones are.
    std::vector<std::string> source_confirmed, distorted_confirmed;
    std::string distorted_path, distorted_sampled;
    std::string distorted_rate, distorted_head, distorted_stream;
    // Whether its test video's stream was recorded, in this form: empty for
    // one with none to read (raw pictures).
    bool distorted_stream_recorded = false;
    // One saved before identity.json was recorded (before 2026-11-18): only
    // its recipe and the paths its context.json saved, the other texts
    // empty (folder_named_by_saved_paths).
    bool named_by_paths = false;
    std::string saved_source, saved_distorted;
    // Its folder's time when it was read (as_read).
    std::filesystem::file_time_type folder_time{};
    // Set where a stream it recorded may be a cover's: its streams and its
    // confirmed files are used only as checked_for_covers gives them.
    std::shared_ptr<CoverCheck> cover_check;
};

// The check of a comparison for a cover's streams (checked_for_covers), made
// once for all that hold the comparison: `checked`, none until then.
struct CoverCheck {
    std::mutex mutex;
    std::shared_ptr<const RecordedComparison> checked;
};

// A comparison folder as last read: its time as its folder's listing gave
// it, and what its identity.json and context.json recorded (nothing where
// either was missing or unreadable).
struct ReadComparison {
    std::filesystem::file_time_type folder_time;
    std::shared_ptr<const RecordedComparison> recorded;
};

// The saved comparisons recorded under a base (recorded_comparisons).
using RecordedList = std::vector<std::shared_ptr<const RecordedComparison>>;

std::shared_ptr<const RecordedComparison> checked_for_covers(const std::shared_ptr<const RecordedComparison>& recorded);

// A base's comparison folders as last listed and read, kept for the process
// (recorded_comparisons).
struct Listing {
    // Whether its folder was listed, and the folder's time then (none where
    // there was no folder).
    bool listed = false;
    std::optional<std::filesystem::file_time_type> folder_time;
    // By folder, and those with a record.
    std::map<std::filesystem::path, ReadComparison> folders;
    std::shared_ptr<const RecordedList> list = std::make_shared<const RecordedList>();
    // The folders this process changed since (recorded_changed), each by the
    // number of its latest change; and the number of the latest change to
    // the whole folder (recorded_forgotten), 0 for none since it was listed.
    std::map<std::filesystem::path, std::uint64_t> changed;
    std::uint64_t forgotten = 0;
};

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
    // The files found by their streams to be a comparison's reference (true)
    // or test video at another path or time, by the comparison's folder, by
    // identity (note_confirmed), until its identity.json records them.
    std::map<std::filesystem::path, std::set<std::pair<bool, std::string>>> confirmed;
    // By base. A Listing's folders and list are changed only by the thread
    // that holds `listing` as well as `mutex`: that thread reads them with
    // `listing` alone.
    std::map<std::filesystem::path, Listing> recorded;
    std::mutex listing;
    // Numbers this process's changes to the comparisons' files
    // (recorded_changed, recorded_forgotten).
    std::uint64_t changes = 0;
};

KnownFiles& known_files() {
    static KnownFiles known;
    return known;
}

}  // namespace

namespace cache_parts {

// This process wrote the identity.json or context.json of the comparison in
// `folder`, made it or deleted it: it is read again (or dropped) at the next
// lookup (recorded_comparisons), whatever the file system did to the times.
void recorded_changed(const std::filesystem::path& folder) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    for (auto& [base, listing] : known.recorded) {
        // A listing being made has it read again too, after.
        listing.changed[base / format_folder / folder.filename()] = known.changes;
    }
}

// This process deleted comparisons under `base` (Settings' Clear): its
// folder is listed again at the next lookup.
void recorded_forgotten(const std::filesystem::path& base) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    if (const auto found = known.recorded.find(base); found != known.recorded.end()) {
        found->second.forgotten = known.changes;
    }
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

}  // namespace cache_parts

namespace {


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
std::optional<std::string> video_of(const std::filesystem::path& file, const CancelToken& cancel = CancelToken()) {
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

// What a test video's stream fingerprint is made of: its first
// `head_packets` packets, a cheap first check, or all of them.
constexpr int head_packets = 100;

// How the lookups on this thread read streams (StreamReads): what stops
// them (none: nothing), whether they may read whole streams, and whom to
// tell first; and whether one would have read a whole stream.
struct ThreadStreamReads {
    std::optional<CancelToken> cancel;
    bool whole = false;
    std::function<void(const std::filesystem::path&)> announce;
    bool whole_wanted = false;
};
thread_local ThreadStreamReads lookup_reads;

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

// The stream fingerprint of `file`'s first `packets` packets (0: all), read
// once a process (a read cancelled is not kept, one failed is not tried
// again: stream_failed), or as a saved comparison recorded it for this same
// file (another comparison of the same reference: not read again). Not
// `read`: only one read or recorded before. Nothing without a stream
// fingerprinter (the setting off), not even one read before, and nothing
// kept for when one is set. Empty for a file with no coded stream to read
// (raw pictures).
std::optional<std::string> stream_of(const std::filesystem::path& file, int packets, bool read = true,
                                     const CancelToken& cancel = lookup_reads.cancel.value_or(CancelToken())) {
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

}  // namespace

namespace cache_parts {

// Whether `file`'s whole stream is `recorded` (a saved comparison's), `head`
// (where recorded) checked first from its first packets. The whole stream
// is read once a process, and only where this thread's lookups may
// (StreamReads with `whole`, told first): any other lookup reads none, says
// one was wanted (take_whole_stream_wanted) and matches nothing. Nothing
// (not known) where streams are not read, or the file's could not be read
// (a share that dropped: not another stream for all that). `what` says in
// the log what the read was for.
std::optional<bool> stream_is(const std::filesystem::path& file, const std::string& recorded,
                              const std::string& head, const std::string& what) {
    if (!streams_read()) {
        return std::nullopt;
    }
    if (recorded.empty()) {
        return false;
    }
    if (!head.empty()) {
        const std::optional<std::string> first = stream_of(file, head_packets);
        if (!first) {
            return stream_failed(file, head_packets) ? std::nullopt : std::optional(false);
        }
        if (*first != head) {
            return false;  // another stream: told by its first packets
        }
    }
    std::optional<std::string> whole = stream_of(file, 0, false);
    if (!whole) {
        if (stream_failed(file, 0)) {
            return std::nullopt;
        }
        if (!lookup_reads.whole) {
            lookup_reads.whole_wanted = true;
            return false;
        }
        if (lookup_reads.cancel && lookup_reads.cancel->cancelled()) {
            return false;  // the lookup is over: nothing to read, nor to say
        }
        if (lookup_reads.announce) {
            lookup_reads.announce(file);
        }
        const auto started = std::chrono::steady_clock::now();
        whole = stream_of(file, 0);
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Read " + platform::path_text(file.filename()) + "'s whole stream to tell whether it is " +
                           what + ": " +
                           format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                                            .count(),
                                        1) +
                           " s, " + (!whole ? "not read" : *whole == recorded ? "the same stream" : "another stream"));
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

// Whether the file of identity `identity` is the one a comparison recorded
// as `path`, or confirmed since by its stream (`confirmed`).
bool known_as(const std::string& identity, const std::string& path, const std::vector<std::string>& confirmed) {
    return identity == path || std::find(confirmed.begin(), confirmed.end(), identity) != confirmed.end();
}

}  // namespace cache_parts

namespace {


// Whether `file`, at another path or time than `recorded_path` (the
// file_identity the comparison in `folder` saved for its reference or test
// video, `reference`) but with the sampled hash saved with it, is the file
// saved. The sampled hash reads a few megabytes: a file changed between its
// samples keeps it (a copy damaged in its middle, a frame patched in place),
// and its scores would be the old file's. Where the comparison recorded the
// file's whole stream and streams are read, that stream decides (stream_is:
// read whole once, by a lookup allowed to; `head` first), and a file found
// so is noted for the comparison to record (note_confirmed). Else (none
// recorded, streams not read, or the stream could not be read) only a file
// whose size and time are those saved is taken (same_size_and_time: a move,
// a rename, a copy that keeps the time; a file written since has a new
// time, unless the tool that wrote it set the old one back), and the log
// says so once; one with another time is scored again.
bool same_by_samples(const std::filesystem::path& file, const std::filesystem::path& folder, bool reference,
                     const std::string& recorded_path, const std::string& recorded_stream, const std::string& head) {
    const std::string identity = file_identity(file);
    if (!recorded_stream.empty()) {
        if (const std::optional<bool> same =
                stream_is(file, recorded_stream, head, "a scored video moved, renamed or copied")) {
            if (*same) {
                note_confirmed(folder, reference, identity);
            }
            return *same;
        }
    }
    if (!same_size_and_time(identity, recorded_path)) {
        return false;
    }
    KnownFiles& known = known_files();
    bool first = false;
    {
        const std::lock_guard lock(known.mutex);
        first = known.taken_by_samples.insert(identity).second;
    }
    if (first) {
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Took " + platform::path_text(file.filename()) +
                           " as the file whose scores were saved: the same by its samples, its size and its time "
                           "(no stream recorded, or read, to confirm it)");
    }
    return true;
}

// Whether `candidate` was saved with the reference `source` in another file
// (a remux): its video fingerprint the same (five pictures, a cheap first
// check: a reference re-exported with a few frames changed shares it), and
// then its whole stream the one recorded (noted for the comparison to record:
// note_confirmed). With none recorded, or streams not read, it is not taken
// for it: its scores are calculated.
bool reference_remuxed(const RecordedComparison& candidate, const std::filesystem::path& source) {
    if (candidate.source_video.empty() || candidate.source_stream.empty() || !streams_read()) {
        return false;  // nothing decoded where the stream could not decide
    }
    // Its whole stream known already, and another: no pictures decoded.
    if (const std::optional<std::string> known = stream_of(source, 0, false);
        known && *known != candidate.source_stream) {
        return false;
    }
    const std::string video = video_of(source).value_or("");
    if (video.empty() || video != candidate.source_video ||
        !stream_is(source, candidate.source_stream, {}, "a scored reference remuxed").value_or(false)) {
        return false;
    }
    note_confirmed(candidate.folder, true, file_identity(source));
    return true;
}

}  // namespace

namespace cache_parts {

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

const nlohmann::json& field_of(const nlohmann::json& object, const char* name) {
    static const nlohmann::json none;  // null
    if (!object.is_object()) {
        return none;
    }
    const auto found = object.find(name);
    return found != object.end() ? *found : none;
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
bool stream_of_this_format(const nlohmann::json& data, const char* side = "distorted") {
    const nlohmann::json format = identity_field(data, side, "stream_format");
    return format.is_number_integer() && format.get<int>() == stream_fingerprint_format;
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

}  // namespace cache_parts

namespace {


// What the comparison in `folder` (whose time is `folder_time`) recorded in
// its identity.json and context.json. Saved before identity.json was
// recorded, only its recipe and the paths its context.json saved
// (`saved_source`, `saved_distorted`), to know it by its folder's name
// (folder_named_by_saved_paths). Nothing where context.json has no recipe or
// cannot be read.
ReadComparison recorded_as(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                           std::optional<nlohmann::json> identity, const std::optional<nlohmann::json>& recipe,
                           const std::string& saved_source, const std::string& saved_distorted) {
    ReadComparison read{folder_time, nullptr};
    if (!recipe || recipe->is_null()) {
        return read;
    }
    if (!identity) {
        if (!saved_source.empty() && !saved_distorted.empty()) {
            // Field by field: clang's -Wmissing-field-initializers (an error on the Mac) refuses a brace list that
            // leaves fields out.
            RecordedComparison recorded;
            recorded.folder = folder;
            recorded.recipe = *recipe;
            recorded.named_by_paths = true;
            recorded.saved_source = saved_source;
            recorded.saved_distorted = saved_distorted;
            recorded.folder_time = folder_time;
            read.recorded = std::make_shared<const RecordedComparison>(std::move(recorded));
        }
        return read;
    }
    if (identity->is_object()) {
        RecordedComparison recorded;
        recorded.folder = folder;
        recorded.recipe = *recipe;
        recorded.source_path = text_at(*identity, "source", "path");
        recorded.source_sampled = text_at(*identity, "source", "sampled");
        recorded.source_video = text_at(*identity, "source", "video");
        if (stream_of_this_format(*identity, "source")) {
            recorded.source_stream = text_at(*identity, "source", "stream");
            recorded.source_stream_recorded = true;
        }
        recorded.source_confirmed = texts_at(*identity, "source", "confirmed");
        recorded.distorted_path = text_at(*identity, "distorted", "path");
        recorded.distorted_confirmed = texts_at(*identity, "distorted", "confirmed");
        recorded.distorted_sampled = text_at(*identity, "distorted", "sampled");
        recorded.distorted_rate = text_at(*identity, "distorted", "rate");
        if (stream_of_this_format(*identity)) {
            recorded.distorted_head = text_at(*identity, "distorted", "stream_head");
            recorded.distorted_stream = text_at(*identity, "distorted", "stream");
            recorded.distorted_stream_recorded = true;
        }
        recorded.folder_time = folder_time;
        if (stream_in_doubt(*identity, "source") || stream_in_doubt(*identity, "distorted")) {
            recorded.cover_check = std::make_shared<CoverCheck>();
        }
        read.recorded = std::make_shared<const RecordedComparison>(std::move(recorded));
    }
    return read;
}

// `recorded` without the streams that may be a cover's (forget_cover_streams);
// nothing where its files can no longer be read. They are read once (again
// where one could not be read for the moment), and only for a comparison about
// to be matched or looked into: a listing holds thousands, and reads none of
// their files where the index has them.
std::shared_ptr<const RecordedComparison> checked_for_covers(
    const std::shared_ptr<const RecordedComparison>& recorded) {
    const std::shared_ptr<CoverCheck>& check = recorded->cover_check;
    if (!check) {
        return recorded;
    }
    const std::lock_guard lock(check->mutex);
    if (check->checked) {
        return check->checked;
    }
    bool unread = false;
    std::optional<nlohmann::json> identity = read_identity(recorded->folder, unread);
    std::shared_ptr<const RecordedComparison> checked =
        recorded_as(recorded->folder, recorded->folder_time, std::move(identity), recorded->recipe, {}, {}).recorded;
    if (!unread) {
        check->checked = checked;
    }
    return checked;
}

// Its folder's files read.
ReadComparison read_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time) {
    const std::optional<nlohmann::json> context = read_json(folder / "context.json");
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    // The saved paths as the index takes them (saved_index.cpp), only where
    // they are needed: reading the whole comparison takes longer. Not for an
    // identity.json there and unreadable (held open by another program): a
    // save may be changing it.
    std::string saved_source, saved_distorted;
    std::error_code error;
    if (!identity && context && context->is_object() &&
        !std::filesystem::exists(folder / "identity.json", error) && !error) {
        if (const auto saved = saved_comparison(*context)) {
            saved_source = platform::path_text(saved->first.source);
            saved_distorted = platform::path_text(saved->first.distorted);
        }
    }
    return recorded_as(folder, folder_time, identity,
                       context && context->is_object()
                           ? std::optional(context->value("recipe", nlohmann::json()))
                           : std::nullopt,
                       saved_source, saved_distorted);
}

// As the index (saved_index.h) recorded them: the same, without reading the
// folder's files. Its texts are empty where the folder had no such file.
ReadComparison indexed_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                                  const IndexedRecord& record) {
    const auto parsed = [](const std::string& text) -> std::optional<nlohmann::json> {
        if (text.empty()) {
            return std::nullopt;
        }
        nlohmann::json json = nlohmann::json::parse(text, nullptr, false);
        return json.is_discarded() ? std::nullopt : std::optional(std::move(json));
    };
    return recorded_as(folder, folder_time, parsed(record.identity), parsed(record.recipe), record.source,
                       record.distorted);
}

// Every comparison under `base` with an identity.json, or with a recipe and
// the paths its context.json saved (one saved before identity.json was
// recorded: recorded_as). Issue #136: the
// whole folder was listed at every lookup or save whose own folder is
// missing, which with thousands of comparisons, or a cache on a network
// share, held up every new row and every first save.
//
// What each folder recorded comes from the saved results' index where there
// is one (saved_index::records): reading both files of 20,000 folders, the
// first time in each session, took 3-6 min on a VM runner's disk after its
// file cache was emptied and 6 s warm; the index, 2.7 s and 0.55 s. A
// folder the index cannot vouch for (a change begun and not yet told) is
// read from its files. A change another program makes inside a folder
// without telling the index (an older version, an edit by hand) is seen once
// the index is made again, as the Saved Results tab sees it.
//
// The listing is kept for the process. The folder is listed again (a
// comparison read again only where its folder's time changed) where its own
// time changed since: comparisons saved or deleted by another process (the
// command line, another window), on a file system that changes it (NTFS,
// network shares); and after Settings' Clear. What this process saves or
// deletes is read again on its own (recorded_changed). A comparison another
// process deleted or saved again is read again when a lookup would take it
// (as_read), whatever the file system did to the folder's time; one it
// saved, on a file system that leaves the folder's time (FAT, a RAM drive),
// is found once that time changes, or in the next session.
//
// Stopped by `cancel`, it gives what it has read; the next lookup lists the
// rest.
std::shared_ptr<const RecordedList> recorded_comparisons(const std::filesystem::path& base,
                                                         const CancelToken& cancel = CancelToken()) {
    KnownFiles& known = known_files();
    const std::lock_guard one_listing(known.listing);  // one lists, the others take what it found
    const std::filesystem::path root = base / format_folder;
    std::optional<std::filesystem::file_time_type> folder_time;
    std::error_code error;
    if (const auto time = std::filesystem::last_write_time(root, error); !error) {
        folder_time = time;
    }
    Listing* listing = nullptr;
    std::uint64_t changes = 0;
    bool whole = false;
    std::set<std::filesystem::path> changed;
    {
        const std::lock_guard lock(known.mutex);
        listing = &known.recorded[base];
        changes = known.changes;
        whole = !listing->listed || listing->forgotten != 0 || listing->folder_time != folder_time;
        if (!whole && listing->changed.empty()) {
            return listing->list;
        }
        for (const auto& [folder, number] : listing->changed) {
            changed.insert(folder);
        }
    }
    // Read without `mutex`: only this thread changes the listing's folders.
    std::map<std::filesystem::path, ReadComparison> now;
    bool listed_whole = false;  // the folder listed to its end
    std::vector<std::pair<std::filesystem::path, std::optional<ReadComparison>>> updates;
    if (whole) {
        std::vector<std::pair<std::filesystem::path, std::filesystem::file_time_type>> to_read;
        std::filesystem::directory_iterator folder(root, error);
        for (; !error && !cancel.cancelled() && folder != std::filesystem::directory_iterator();
             folder.increment(error)) {
            std::error_code unread;
            const std::filesystem::file_time_type time = folder->last_write_time(unread);
            if (unread || !folder->is_directory(unread)) {
                continue;
            }
            if (const auto known_read = listing->folders.find(folder->path());
                known_read != listing->folders.end() && known_read->second.folder_time == time &&
                !changed.contains(folder->path())) {
                now.insert(*known_read);
                continue;
            }
            to_read.emplace_back(folder->path(), time);
        }
        // From the index where there is one: one read of it, not two files
        // a folder (each listed again in its folder). Those this process
        // changed are read from their files: the index may not have them yet.
        std::vector<std::string> names;
        for (const auto& [path, time] : to_read) {
            if (!changed.contains(path)) {
                names.push_back(platform::path_text(path.filename()));
            }
        }
        std::map<std::string, IndexedRecord> indexed;
        if (!names.empty()) {
            if (std::optional<std::vector<IndexedRecord>> records = saved_index::records(base, names, cancel)) {
                for (IndexedRecord& record : *records) {
                    std::string name = record.name;
                    indexed.emplace(std::move(name), std::move(record));
                }
            }
        }
        for (const auto& [path, time] : to_read) {
            if (cancel.cancelled()) {
                break;
            }
            const auto found =
                changed.contains(path) ? indexed.end() : indexed.find(platform::path_text(path.filename()));
            now.emplace(path, found != indexed.end() ? indexed_comparison(path, time, found->second)
                                                     : read_comparison(path, time));
        }
        listed_whole = !error && !cancel.cancelled();
    } else {
        for (const std::filesystem::path& folder : changed) {
            std::error_code unread;
            const std::filesystem::file_time_type time = std::filesystem::last_write_time(folder, unread);
            if (unread || !std::filesystem::is_directory(folder, unread)) {
                updates.emplace_back(folder, std::nullopt);  // deleted
            } else {
                updates.emplace_back(folder, read_comparison(folder, time));
            }
        }
    }
    const std::lock_guard lock(known.mutex);
    if (whole) {
        listing->folders = std::move(now);
        // A listing that could not be made, or stopped part-way (a share
        // gone, access refused), serves this lookup only: kept, it would
        // stand for the rest of the session while the folder's time stays.
        listing->listed = listed_whole;
        listing->folder_time = folder_time;
        if (listing->forgotten <= changes) {
            listing->forgotten = 0;  // else cleared meanwhile: listed again next time
        }
    } else {
        for (auto& [folder, read] : updates) {
            if (read) {
                listing->folders[folder] = std::move(*read);
            } else {
                listing->folders.erase(folder);
            }
        }
    }
    // A folder changed again while it was being read is read again next time.
    std::erase_if(listing->changed, [changes](const auto& folder) { return folder.second <= changes; });
    auto list = std::make_shared<RecordedList>();
    list->reserve(listing->folders.size());
    for (const auto& [path, read] : listing->folders) {
        if (read.recorded) {
            list->push_back(read.recorded);
        }
    }
    listing->list = std::move(list);
    return listing->list;
}

// Whether the comparison `recorded`, of a kept listing, is still as it was
// read: its identity.json there (one named by its paths: its context.json
// there, still without identity.json), its folder's time the same. Where it
// is not (deleted or saved again by another process), it is read again at
// the next lookup (recorded_comparisons).
bool as_read(const RecordedComparison& recorded) {
    std::error_code error;
    const std::filesystem::file_time_type time = std::filesystem::last_write_time(recorded.folder, error);
    const bool files_as_read =
        recorded.named_by_paths
            ? std::filesystem::is_regular_file(recorded.folder / "context.json", error) &&
                  !std::filesystem::exists(recorded.folder / "identity.json", error) && !error
            : std::filesystem::is_regular_file(recorded.folder / "identity.json", error);
    if (!error && time == recorded.folder_time && files_as_read) {
        return true;
    }
    recorded_changed(recorded.folder);
    return false;
}

// The one of `candidates` (each saved for the test video `distorted` at
// its path or by its sampled hash) saved for these same files: the
// reference known, cheapest first, by its path; by its sampled hash
// (same_by_samples); by its stream (reference_remuxed: decoded only where a
// candidate recorded its pictures and its stream). In each, the test video
// at its path first, then one known by its sampled hash once it is known to
// be the file saved (same_by_samples); a way that finds no such pair leaves
// the next tried.
std::optional<RecordedComparison> same_files(const std::vector<RecordedComparison>& candidates,
                                             const std::filesystem::path& source,
                                             const std::filesystem::path& distorted) {
    const std::string source_path = file_identity(source);
    const std::string distorted_path = file_identity(distorted);
    const auto test_at_path = [&](const RecordedComparison& candidate) {
        return known_as(distorted_path, candidate.distorted_path, candidate.distorted_confirmed);
    };
    // The recorded time of a comparison's file (`reference`, or its test
    // video), -1 for none.
    const auto time_of = [](const RecordedComparison& candidate, bool reference) {
        const std::optional<IdentityParts> parts =
            identity_parts(reference ? candidate.source_path : candidate.distorted_path);
        return parts ? parts->modified_ns : -1LL;
    };
    // Of `passed`, those saved for files of one time, or else the one whose
    // time is the file's own (`now`): a file near the times of comparisons
    // saved for files of other times (2 s on a coarse grain: a copy on a FAT
    // disk of the file scored, and of a copy of it saved a second later) is
    // not known to be either. None: scored again.
    const auto one_of = [&](const std::vector<const RecordedComparison*>& passed, bool reference,
                            long long now) -> std::optional<RecordedComparison> {
        if (passed.empty()) {
            return std::nullopt;
        }
        const long long first_time = time_of(*passed.front(), reference);
        if (std::all_of(passed.begin(), passed.end(), [&](const RecordedComparison* candidate) {
                return time_of(*candidate, reference) == first_time;
            })) {
            return *passed.front();
        }
        const auto exact = std::find_if(passed.begin(), passed.end(), [&](const RecordedComparison* candidate) {
            return time_of(*candidate, reference) == now;
        });
        return exact == passed.end() ? std::nullopt : std::optional(**exact);
    };
    const auto time_now = [](const std::string& identity) {
        const std::optional<IdentityParts> parts = identity_parts(identity);
        return parts ? parts->modified_ns : -2LL;
    };
    // `by_samples`: the reference known by its samples (so by its size and
    // time, where no stream told): the same rule for it.
    const auto first = [&](const auto& same_reference, bool by_samples) -> std::optional<RecordedComparison> {
        std::vector<const RecordedComparison*> at_path;
        for (const RecordedComparison& candidate : candidates) {
            if (test_at_path(candidate) && same_reference(candidate)) {
                if (!by_samples) {
                    return candidate;
                }
                at_path.push_back(&candidate);
            }
        }
        if (std::optional<RecordedComparison> found = one_of(at_path, true, time_now(source_path))) {
            return found;
        }
        if (!at_path.empty()) {
            return std::nullopt;
        }
        std::vector<const RecordedComparison*> passed;
        for (const RecordedComparison& candidate : candidates) {
            if (!test_at_path(candidate) && same_reference(candidate) &&
                same_by_samples(distorted, candidate.folder, false, candidate.distorted_path,
                                candidate.distorted_stream, candidate.distorted_head)) {
                passed.push_back(&candidate);
            }
        }
        if (by_samples) {
            // Both sides by their samples: the reference's times must tell too.
            std::vector<const RecordedComparison*> one_reference;
            if (const std::optional<RecordedComparison> chosen = one_of(passed, true, time_now(source_path))) {
                for (const RecordedComparison* candidate : passed) {
                    if (time_of(*candidate, true) == time_of(*chosen, true)) {
                        one_reference.push_back(candidate);
                    }
                }
            }
            return one_of(one_reference, false, time_now(distorted_path));
        }
        return one_of(passed, false, time_now(distorted_path));
    };
    if (auto found = first(
            [&](const RecordedComparison& candidate) {
                return known_as(source_path, candidate.source_path, candidate.source_confirmed);
            },
            false)) {
        return found;
    }
    const std::string source_sampled = sampled_of(source).value_or("");
    if (!source_sampled.empty()) {
        if (auto found = first(
                [&](const RecordedComparison& candidate) {
                    return candidate.source_sampled == source_sampled &&
                           same_by_samples(source, candidate.folder, true, candidate.source_path,
                                           candidate.source_stream, {});
                },
                true)) {
            return found;
        }
    }
    return first([&](const RecordedComparison& candidate) { return reference_remuxed(candidate, source); }, false);
}

// A folder saved for the same test stream in another file: a remux of it
// (raw, MKV or MP4), with the same reference and recipe, read at the same
// frame rate (recipe_directory), of those `recorded` (recorded_comparisons).
// Nothing is read unless a comparison of the same recipe and rate recorded a
// stream; the whole test stream only where its first packets and the
// reference matched one.
std::optional<RecordedComparison> folder_of_same_stream(const RecordedList& recorded_list,
                                                          const std::filesystem::path& source,
                                                          const std::filesystem::path& distorted,
                                                          const ComparisonRecipe& recipe) {
    // A raw stream's recipe has its rate and a remux's has none: the rates
    // are compared as identity.json records them instead.
    const auto without_rate = [](nlohmann::json identity) {
        if (identity.is_object()) {
            identity.erase("test_rate");
        }
        return identity;
    };
    const nlohmann::json identity = without_rate(recipe.identity());
    const std::string rate = rate_text(recipe.test_rate);
    RecordedList same_recipe;
    for (const std::shared_ptr<const RecordedComparison>& recorded : recorded_list) {
        if (!rate.empty() && recorded->distorted_rate == rate && !recorded->distorted_head.empty() &&
            !recorded->distorted_stream.empty() && without_rate(recorded->recipe) == identity) {
            same_recipe.push_back(recorded);
        }
    }
    if (same_recipe.empty()) {
        return std::nullopt;
    }
    const std::string head = stream_of(distorted, head_packets).value_or("");
    std::vector<RecordedComparison> candidates;
    for (const std::shared_ptr<const RecordedComparison>& recorded : same_recipe) {
        if (head.empty() || recorded->distorted_head != head) {
            continue;
        }
        if (const auto checked = checked_for_covers(recorded); checked && !checked->distorted_stream.empty()) {
            candidates.push_back(*checked);
        }
    }
    if (candidates.empty()) {
        return std::nullopt;  // another stream: told by its first packets
    }
    // Any of them saved with this reference, known by its path, its sampled
    // hash or its stream (each read once, and only where needed).
    const std::string source_path = file_identity(source);
    std::erase_if(candidates, [&](const RecordedComparison& candidate) {
        if (known_as(source_path, candidate.source_path, candidate.source_confirmed)) {
            return false;
        }
        const std::string sampled = sampled_of(source).value_or("");
        if (!sampled.empty() && candidate.source_sampled == sampled &&
            same_by_samples(source, candidate.folder, true, candidate.source_path, candidate.source_stream, {})) {
            return false;
        }
        return !reference_remuxed(candidate, source);
    });
    if (candidates.empty()) {
        return std::nullopt;
    }
    // The whole stream: as recorded already, or read where this thread's
    // lookups may (StreamReads), told first.
    std::optional<std::string> whole = stream_of(distorted, 0, false);
    if (!whole) {
        if (stream_failed(distorted, 0)) {
            return std::nullopt;  // not read in this process: not tried again
        }
        if (!lookup_reads.whole) {
            lookup_reads.whole_wanted = true;
            return std::nullopt;
        }
        if (lookup_reads.cancel && lookup_reads.cancel->cancelled()) {
            return std::nullopt;  // the lookup is over: nothing to read, nor to say
        }
        if (lookup_reads.announce) {
            lookup_reads.announce(distorted);
        }
        const auto started = std::chrono::steady_clock::now();
        whole = stream_of(distorted, 0);
        const std::string stream = whole.value_or("");
        const auto same = std::find_if(candidates.begin(), candidates.end(), [&stream](const RecordedComparison& c) {
            return !stream.empty() && c.distorted_stream == stream;
        });
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Read " + platform::path_text(distorted.filename()) +
                           "'s whole stream to tell a remux of a scored test video: " +
                           format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                                            .count(),
                                        1) +
                           " s, " + (stream.empty() ? "not read" : same != candidates.end() ? "a remux" : "another encode"));
        if (same == candidates.end()) {
            return std::nullopt;
        }
        note_confirmed(same->folder, false, file_identity(distorted));
        return *same;
    }
    const std::string stream = whole.value_or("");
    for (const RecordedComparison& candidate : candidates) {
        if (!stream.empty() && candidate.distorted_stream == stream) {
            note_confirmed(candidate.folder, false, file_identity(distorted));
            return candidate;
        }
    }
    return std::nullopt;
}

// The comparison of `recorded_list` saved before identity.json was recorded
// for the files `source` and `distorted` moved or renamed since. Its folder's
// name is made of its files' paths, sizes and times (recipe_directory), and a
// moved file keeps its size and time: the folder whose name, made again with
// the paths its context.json saved and the sizes and times of the files now,
// is its own name. A file that cannot be read (no size or time) matches none.
// The name was made from each path as file_identity resolves it, which
// context.json did not always save (a path through a link, as macOS's
// /var and /tmp are): both texts are tried.
std::optional<RecordedComparison> folder_named_by_saved_paths(const RecordedList& recorded_list,
                                                              const std::filesystem::path& source,
                                                              const std::filesystem::path& distorted,
                                                              const nlohmann::json& identity) {
    // A saved path's folder resolved as file_identity resolves it (identity_path), once a lookup for each folder:
    // the saved paths of many comparisons share a few folders, and the file itself has moved.
    std::map<std::string, std::filesystem::path> resolved_folders;
    const auto resolved_text = [&resolved_folders](const std::string& saved) {
        const std::filesystem::path path = platform::path_from_text(saved);
        const std::string folder = platform::path_text(path.parent_path());
        auto found = resolved_folders.find(folder);
        if (found == resolved_folders.end()) {
            found = resolved_folders.emplace(folder, identity_path(path.parent_path())).first;
        }
        return platform::path_text(found->second / path.filename());
    };
    // file_identity's ":<size>:<time>" after the path, once a lookup.
    const auto size_and_time = [](const std::filesystem::path& file) -> std::optional<std::string> {
        const std::optional<IdentityParts> parts = identity_parts(file_identity(file));
        return parts ? std::optional(":" + std::to_string(parts->size) + ":" + std::to_string(parts->modified_ns))
                     : std::nullopt;
    };
    std::optional<std::optional<std::string>> source_tail, distorted_tail;
    for (const std::shared_ptr<const RecordedComparison>& recorded : recorded_list) {
        if (!recorded->named_by_paths || recorded->recipe != identity) {
            continue;
        }
        if (!source_tail) {
            source_tail = size_and_time(source);
            distorted_tail = size_and_time(distorted);
        }
        if (!*source_tail || !*distorted_tail) {
            return std::nullopt;
        }
        const std::string folder_name = platform::path_text(recorded->folder.filename());
        const auto named_by = [&](const std::string& source_path, const std::string& distorted_path) {
            return hash_of(source_path + **source_tail, distorted_path + **distorted_tail, identity) == folder_name;
        };
        if (named_by(recorded->saved_source, recorded->saved_distorted)) {
            return *recorded;
        }
        const std::string source_resolved = resolved_text(recorded->saved_source);
        const std::string distorted_resolved = resolved_text(recorded->saved_distorted);
        if ((source_resolved != recorded->saved_source || distorted_resolved != recorded->saved_distorted) &&
            named_by(source_resolved, distorted_resolved)) {
            return *recorded;
        }
    }
    return std::nullopt;
}

// The comparison of `recorded_list` saved for the same files under other
// paths.
std::optional<RecordedComparison> folder_of_same_files_in(const RecordedList& recorded_list,
                                                            const std::filesystem::path& source,
                                                            const std::filesystem::path& distorted,
                                                            const ComparisonRecipe& recipe) {
    const nlohmann::json identity = recipe.identity();
    const std::string distorted_path = file_identity(distorted);
    std::optional<std::string> distorted_sampled;
    std::vector<RecordedComparison> candidates;
    const auto same_file = [&](const RecordedComparison& recorded) {
        if (known_as(distorted_path, recorded.distorted_path, recorded.distorted_confirmed)) {
            return true;
        }
        if (recorded.distorted_sampled.empty()) {
            return false;
        }
        if (!distorted_sampled) {
            distorted_sampled = sampled_of(distorted).value_or("");
        }
        return !distorted_sampled->empty() && *distorted_sampled == recorded.distorted_sampled;
    };
    // The file first, the recipe only where it is the same: comparing the
    // recipes (JSON) of thousands of comparisons takes longer.
    for (const std::shared_ptr<const RecordedComparison>& recorded : recorded_list) {
        if (!same_file(*recorded) || recorded->recipe != identity) {
            continue;
        }
        // Again without a cover's stream: it may have been confirmed by one.
        if (const auto checked = checked_for_covers(recorded); checked && same_file(*checked)) {
            candidates.push_back(*checked);
        }
    }
    if (!candidates.empty()) {
        if (std::optional<RecordedComparison> same = same_files(candidates, source, distorted)) {
            return same;
        }
    }
    if (std::optional<RecordedComparison> named = folder_named_by_saved_paths(recorded_list, source, distorted,
                                                                               identity)) {
        return named;
    }
    // Not this file: perhaps its stream in another (a remux).
    return folder_of_same_stream(recorded_list, source, distorted, recipe);
}

// A folder saved for the same files under other paths (recipe_directory),
// as it was read.
std::optional<std::filesystem::path> folder_of_same_files(const std::filesystem::path& base,
                                                         const std::filesystem::path& source,
                                                         const std::filesystem::path& distorted,
                                                         const ComparisonRecipe& recipe) {
    // One found changed since it was read is read again and all looked at
    // again: a few times at most, should another process change them as fast.
    for (int tries = 0; tries < 4; ++tries) {
        const std::optional<RecordedComparison> found =
            folder_of_same_files_in(*recorded_comparisons(base), source, distorted, recipe);
        if (!found) {
            return std::nullopt;
        }
        if (as_read(*found)) {
            return found->folder;
        }
    }
    return std::nullopt;
}

}  // namespace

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

StreamReads::StreamReads(const CancelToken& cancel, bool whole,
                         std::function<void(const std::filesystem::path&)> announce) {
    lookup_reads.cancel = cancel;
    lookup_reads.whole = whole;
    lookup_reads.announce = std::move(announce);
}

StreamReads::~StreamReads() {
    lookup_reads.cancel.reset();
    lookup_reads.whole = false;
    lookup_reads.announce = nullptr;
}

bool take_whole_stream_wanted() {
    return std::exchange(lookup_reads.whole_wanted, false);
}

namespace {

// A comparison saved for a test video, and which of its videos' streams it
// has not recorded (record_streams): its test video's, and its reference's
// where that file is still as saved (its path, size and time; a reference
// moved since is not known for sure to be the one scored). Neither where a
// read of it failed in this process (not tried again until the next).
struct StreamsWanted {
    std::filesystem::path folder;
    bool test = false;
    std::filesystem::path reference;  // none: its stream recorded, or the file not there as saved
};

// The comparisons saved for the test video `distorted` (of identity `path`)
// that have not recorded a stream of their videos.
std::vector<StreamsWanted> streams_wanted_for(const std::filesystem::path& base, const std::filesystem::path& distorted,
                                              const std::string& path) {
    const bool test_failed = stream_failed(distorted, head_packets) || stream_failed(distorted, 0);
    // Those saved for it, as they are now (as_read): a few times at most,
    // should another process change them as fast.
    for (int tries = 0; tries < 4; ++tries) {
        std::vector<StreamsWanted> wanted;
        bool changed = false;
        // Held while it is looked through: in a range-for, the temporary
        // shared_ptr would be gone before the loop's body (C++20), and
        // another thread's listing would free the list under it.
        const std::shared_ptr<const RecordedList> listed = recorded_comparisons(base);
        // Each reference's file looked at once.
        std::map<std::string, std::filesystem::path> references;
        for (const std::shared_ptr<const RecordedComparison>& one : *listed) {
            if (one->distorted_path != path) {
                continue;
            }
            changed = !as_read(*one) || changed;
            const std::shared_ptr<const RecordedComparison> recorded = checked_for_covers(one);
            if (!recorded) {
                continue;
            }
            StreamsWanted folder;
            folder.folder = recorded->folder;
            folder.test = !recorded->distorted_stream_recorded && !test_failed;
            if (!recorded->source_stream_recorded && !recorded->source_path.empty()) {
                auto reference = references.find(recorded->source_path);
                if (reference == references.end()) {
                    const std::optional<IdentityParts> parts = identity_parts(recorded->source_path);
                    const std::filesystem::path file = parts ? parts->file : std::filesystem::path();
                    const bool there = !file.empty() && file_identity(file) == recorded->source_path &&
                                       !stream_failed(file, 0);
                    reference = references.emplace(recorded->source_path, there ? file : std::filesystem::path())
                                    .first;
                }
                folder.reference = reference->second;
            }
            if (folder.test || !folder.reference.empty()) {
                wanted.push_back(std::move(folder));
            }
        }
        if (!changed) {
            return wanted;
        }
    }
    return {};
}

// Records `stream` as the stream of identity.json's `side`, in the form
// stream_fingerprint makes now, and a test video's first packets (`head`)
// where given.
void set_stream(nlohmann::json& side, const std::string& stream, const std::string* head = nullptr) {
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

// Writes `identity` as the identity.json of the comparison in `folder`, to
// be read again by the next lookup (recorded_changed). Throws as
// write_atomically does.
void write_identity(const std::filesystem::path& folder, const nlohmann::json& identity) {
    write_atomically(folder / "identity.json", python_json_compact(identity));
    recorded_changed(folder);
}

// The streams record_streams read for the comparisons that want them.
struct VideoStreams {
    std::optional<std::string> head, stream;  // the test video's first packets and whole stream
    std::map<std::filesystem::path, std::optional<std::string>> references;  // each reference's, read once
    std::vector<std::string> read_names, failed_names;                       // the files read and not, for the log
};

// Reads the streams the comparisons `wanted` lack: the test video's
// `distorted` where one wants it, and each reference once. Each file's
// stream as read (or recorded with another comparison of the same file: not
// read again); `reading` told of each whole stream read.
VideoStreams read_streams(const std::filesystem::path& distorted, const std::vector<StreamsWanted>& wanted,
                          const CancelToken& cancel, const std::function<void(const std::filesystem::path&)>& reading) {
    VideoStreams streams;
    const auto stream_of_file = [&](const std::filesystem::path& file, int packets, const std::string& name) {
        std::optional<std::string> stream = stream_of(file, packets, false);
        if (!stream && !cancel.cancelled() && !stream_failed(file, packets)) {
            if (reading && packets == 0) {
                reading(file);
            }
            stream = stream_of(file, packets, true, cancel);
            if (packets == 0) {
                (stream || cancel.cancelled() ? streams.read_names : streams.failed_names).push_back(name);
            }
        }
        return stream;
    };
    if (std::any_of(wanted.begin(), wanted.end(), [](const StreamsWanted& folder) { return folder.test; })) {
        const std::string name = platform::path_text(distorted.filename());
        streams.head = stream_of_file(distorted, head_packets, name);
        streams.stream = streams.head ? stream_of_file(distorted, 0, name) : std::nullopt;
        if (!streams.head && !cancel.cancelled()) {
            streams.failed_names.push_back(name);
        }
    }
    for (const StreamsWanted& folder : wanted) {
        if (!folder.reference.empty() && !streams.references.contains(folder.reference) && !cancel.cancelled()) {
            streams.references.emplace(
                folder.reference, stream_of_file(folder.reference, 0,
                                                 "the reference " + platform::path_text(folder.reference.filename())));
        }
    }
    return streams;
}

// Logs what read_streams read for the test video `distorted` (begun at
// `started`), if it read anything or was stopped.
void log_stream_reads(const std::filesystem::path& distorted, const VideoStreams& streams,
                      std::chrono::steady_clock::time_point started, const CancelToken& cancel) {
    if (streams.read_names.empty() && streams.failed_names.empty() && !cancel.cancelled()) {
        return;
    }
    const auto joined = [](const std::vector<std::string>& names) {
        std::string text;
        for (const std::string& name : names) {
            text += (text.empty() ? "" : ", ") + name;
        }
        return text;
    };
    app_log::write(
        app_log::Level::info, "vml.metric_cache",
        "Read the streams of the videos of comparisons saved for " + platform::path_text(distorted.filename()) +
            ", for a remux to keep their scores: " +
            format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), 1) + " s" +
            (streams.read_names.empty() ? "" : ", read " + joined(streams.read_names)) +
            (streams.failed_names.empty() ? "" : ", not read " + joined(streams.failed_names)) +
            (cancel.cancelled() ? ", stopped" : ""));
}

// The identity.json of the comparison `folder` with the streams it wants
// recorded; nothing where it gets none, or was saved again for another
// test video than the one of identity `path` meanwhile. `reference_identities`:
// each reference read, as it was before its read.
std::optional<nlohmann::json> identity_with_streams(
    const StreamsWanted& folder, const std::string& path, const VideoStreams& streams,
    const std::map<std::filesystem::path, std::string>& reference_identities) {
    bool unread = false;
    std::optional<nlohmann::json> identity = read_identity(folder.folder, unread);
    if (unread || !identity || !identity->is_object() || text_at(*identity, "distorted", "path") != path) {
        return std::nullopt;  // held by another program, or saved again for another file meanwhile
    }
    bool changed = false;
    if (folder.test && streams.head && streams.stream) {
        set_stream((*identity)["distorted"], *streams.stream, &*streams.head);
        // Confirmed against no stream: not vouched for by this one.
        (*identity)["distorted"].erase("confirmed");
        changed = true;
    }
    // A reference with no coded stream to read (raw pictures) is recorded
    // with an empty one: no other process wants it again.
    const auto read = streams.references.find(folder.reference);
    if (!folder.reference.empty() && read != streams.references.end() && read->second &&
        reference_identities.at(folder.reference) == text_at(*identity, "source", "path")) {
        set_stream((*identity)["source"], *read->second);
        (*identity)["source"].erase("confirmed");  // confirmed against no stream
        changed = true;
    }
    return changed ? identity : std::nullopt;
}

// Records `streams` in the identity.json of each comparison `wanted` of the
// test video of identity `path`: whether one was written.
bool write_streams(const std::vector<StreamsWanted>& wanted, const std::string& path, const VideoStreams& streams) {
    // Each reference as it was before its read: one changed meanwhile is not recorded.
    std::map<std::filesystem::path, std::string> reference_identities;
    for (const auto& [reference, reference_stream] : streams.references) {
        if (reference_stream) {
            reference_identities.emplace(reference, file_identity(reference));
        }
    }
    std::vector<std::filesystem::path> folders;
    std::vector<nlohmann::json> identities;
    for (const StreamsWanted& folder : wanted) {
        if (std::optional<nlohmann::json> identity =
                identity_with_streams(folder, path, streams, reference_identities)) {
            folders.push_back(folder.folder);
            identities.push_back(std::move(*identity));
        }
    }
    if (folders.empty()) {
        return false;
    }
    // Marked and told to the index for all of them at once (they share one
    // base): each folder alone opened the index and committed twice.
    const saved_index::Change change(folders);
    bool recorded_any = false;
    for (std::size_t i = 0; i < folders.size(); ++i) {
        try {
            write_identity(folders[i], identities[i]);
            recorded_any = true;
        } catch (const std::exception&) {
            // a record only: the scores stay found by the files' paths and sampled hashes
        }
    }
    return recorded_any;
}

}  // namespace

void saved_comparison_deleted(const std::filesystem::path& folder) {
    recorded_changed(folder);
}

bool streams_wanted(const std::filesystem::path& base, const std::filesystem::path& distorted) {
    return !streams_wanted_for(base, distorted, file_identity(distorted)).empty();
}

bool record_streams(const std::filesystem::path& base, const std::filesystem::path& distorted,
                    const CancelToken& cancel, const std::function<void(const std::filesystem::path&)>& reading) {
    const std::string path = file_identity(distorted);
    const std::vector<StreamsWanted> wanted = streams_wanted_for(base, distorted, path);
    if (wanted.empty()) {
        return false;  // nothing saved for it, or its streams recorded already: nothing read
    }
    const auto started = std::chrono::steady_clock::now();
    const VideoStreams streams = read_streams(distorted, wanted, cancel, reading);
    log_stream_reads(distorted, streams, started, cancel);
    if (cancel.cancelled() || file_identity(distorted) != path) {
        return false;  // stopped, or the file changed meanwhile
    }
    return write_streams(wanted, path, streams);
}

namespace {

// How many files confirmed by their streams a comparison's side keeps (the
// latest): a file kept in a few places, or moved a few times.
constexpr std::size_t confirmed_kept = 8;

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

}  // namespace

bool cache_parts::record_confirmed(const std::filesystem::path& directory) {
    std::vector<std::string> noted[2] = {take_confirmed(directory, true), take_confirmed(directory, false)};
    if (noted[0].empty() && noted[1].empty()) {
        return false;
    }
    bool unread = false;
    std::optional<nlohmann::json> identity = read_identity(directory, unread);
    if (unread || !identity || !identity->is_object()) {
        return false;
    }
    for (const auto& [index, side] : {std::pair(0, "source"), std::pair(1, "distorted")}) {
        if (!noted[index].empty() && (*identity)[side].is_object()) {
            set_confirmed((*identity)[side], texts_at(*identity, side, "confirmed"), noted[index]);
        }
    }
    const saved_index::Change change(directory);
    try {
        write_identity(directory, *identity);
        return true;
    } catch (const std::exception&) {
        return false;  // a record only: the file is read again by the next process
    }
}

void cache_parts::record_identity(const std::filesystem::path& directory, const std::filesystem::path& source,
                                  const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                  bool only_if_missing) {
    std::error_code error;
    if (only_if_missing && std::filesystem::exists(directory / "identity.json", error)) {
        return;
    }
    // What this folder recorded before (a metric added since): the
    // reference's picture fingerprint is taken from it where it is of this
    // same file, rather than decoded again by each process's first save. Where
    // it cannot be read for the moment it stays as it is: written anew, it
    // would lose a stream no file may be left to read again.
    bool unread = false;
    const std::optional<nlohmann::json> before = read_identity(directory, unread);
    if (unread) {
        return;
    }
    const std::string source_identity = file_identity(source);
    nlohmann::json source_side = {{"path", source_identity}, {"sampled", sampled_of(source).value_or("")}};
    const bool recorded_video = before && before->is_object() && text_at(*before, "source", "path") == source_identity &&
                                !text_at(*before, "source", "video").empty();
    if (recorded_video) {
        source_side["video"] = text_at(*before, "source", "video");
    } else if (const std::optional<std::string> video = video_of(source)) {
        source_side["video"] = *video;
    }
    // Its stream, for a remux of it to be known by (reference_remuxed),
    // where it has been read, else as recorded before for this same file:
    // record_streams reads it apart from the saving.
    std::optional<std::string> source_stream = stream_of(source, 0, false);
    if (!source_stream && stream_recorded_for(before, "source", source_identity)) {
        source_stream = text_at(*before, "source", "stream");
    }
    if (source_stream) {
        set_stream(source_side, *source_stream);
    }
    const std::string distorted_identity = file_identity(distorted);
    nlohmann::json distorted_side = {{"path", distorted_identity}, {"sampled", sampled_of(distorted).value_or("")}};
    if (const std::string rate = rate_text(recipe.test_rate); !rate.empty()) {
        distorted_side["rate"] = rate;
    }
    // The test stream, for a remux of it to be known by, where it has been
    // read (a lookup that matched it): reading it takes as long as reading
    // the file, which record_streams does apart from the saving.
    std::optional<std::string> head = stream_of(distorted, head_packets, false);
    std::optional<std::string> stream = stream_of(distorted, 0, false);
    if (!head || !stream) {
        // Or as recorded before for this same file (a metric added since).
        if (stream_recorded_for(before, "distorted", distorted_identity)) {
            head = text_at(*before, "distorted", "stream_head");
            stream = text_at(*before, "distorted", "stream");
        }
    }
    if (head && stream) {
        set_stream(distorted_side, *stream, &*head);
    }
    // The files confirmed by their streams to be these (note_confirmed), as
    // recorded before and noted since: confirmed against the stream recorded
    // before, so dropped where the side now records another (or one where
    // there was none), else a stale confirmation would give old files the
    // new stream.
    const bool before_read = before && before->is_object();
    for (const auto& [side, name, reference] :
         {std::tuple(&source_side, "source", true), std::tuple(&distorted_side, "distorted", false)}) {
        std::vector<std::string> noted = take_confirmed(directory, reference);
        std::vector<std::string> recorded =
            before_read ? texts_at(*before, name, "confirmed") : std::vector<std::string>();
        const std::optional<std::string> was =
            before_read && stream_of_this_format(*before, name) ? std::optional(text_at(*before, name, "stream"))
                                                                : std::nullopt;
        const std::optional<std::string> now =
            side->contains("stream") ? std::optional(side->value("stream", std::string())) : std::nullopt;
        if (now && now != was) {
            noted.clear();
            recorded.clear();
        }
        set_confirmed(*side, std::move(recorded), noted);
    }
    const nlohmann::json identity = {
        {"format", 1}, {"source", std::move(source_side)}, {"distorted", std::move(distorted_side)}};
    try {
        write_identity(directory, identity);
    } catch (const std::exception&) {
        return;  // a record only: the scores are saved without it
    }
}

std::filesystem::path recipe_directory(const std::filesystem::path& base, const std::filesystem::path& source,
                                       const std::filesystem::path& distorted, const ComparisonRecipe& recipe) {
    const std::filesystem::path root = base / format_folder;
    const std::string source_identity = file_identity(source);
    const std::string distorted_identity = file_identity(distorted);
    const nlohmann::json identity = recipe.identity();
    const std::filesystem::path directory = root / hash_of(source_identity, distorted_identity, identity);
    std::error_code error;
    if (std::filesystem::exists(directory, error) || !std::filesystem::is_directory(root, error)) {
        return directory;
    }
    // Only this recipe's own algorithm's: the older name of one that is not
    // the default is its name today, which a comparison scaled with it has.
    const std::filesystem::path older =
        root / hash_of(source_identity, distorted_identity, older_identity(recipe));
    if (!std::filesystem::is_directory(older, error)) {
        // The same files saved under other paths: renamed, moved, copied, or
        // a remuxed reference.
        return folder_of_same_files(base, source, distorted, recipe).value_or(directory);
    }
    const saved_index::Change change(std::vector{older, directory});
    std::filesystem::rename(older, directory, error);
    if (error) {
        return older;  // not moved: told as it is
    }
    recorded_changed(older);
    recorded_changed(directory);
    return directory;
}

}  // namespace vml
