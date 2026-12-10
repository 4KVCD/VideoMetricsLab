// What a saved comparison's identity.json records of its videos, written: as its
// scores are saved (record_identity), and their streams and the files confirmed
// by them after it (record_streams, record_confirmed).

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "known_files.h"
#include "metric_cache_parts.h"
#include "recorded_comparisons.h"
#include "saved_context.h"
#include "saved_identity.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/metric_cache.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"
#include "vml/python_json.h"
#include "vml/saved_index.h"

namespace vml {

using namespace cache_parts;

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
        std::optional<std::string> stream = known_stream_of(file, packets);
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
    std::optional<std::string> source_stream = known_stream_of(source, 0);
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
    std::optional<std::string> head = known_stream_of(distorted, head_packets);
    std::optional<std::string> stream = known_stream_of(distorted, 0);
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

}  // namespace vml
