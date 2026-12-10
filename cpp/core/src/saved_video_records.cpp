// What a saved comparison's identity.json records of its videos, written: as its
// scores are saved (record_identity), and their streams and the files confirmed
// by them after it (record_streams, record_confirmed).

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

#include "folder_edit.h"
#include "known_files.h"
#include "metric_cache_parts.h"
#include "recorded_comparisons.h"
#include "saved_identity.h"
#include "vml/app_log.h"
#include "vml/cancel.h"
#include "vml/metric_cache.h"
#include "vml/number_format.h"
#include "vml/platform/paths.h"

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
            if (one->test.path != path) {
                continue;
            }
            changed = !as_read(*one) || changed;
            const std::shared_ptr<const RecordedComparison> recorded = checked_for_covers(one);
            if (!recorded) {
                continue;
            }
            StreamsWanted folder;
            folder.folder = recorded->folder;
            folder.test = !recorded->test.stream && !test_failed;
            if (const std::string& saved = recorded->reference.path; !recorded->reference.stream && !saved.empty()) {
                auto reference = references.find(saved);
                if (reference == references.end()) {
                    const std::optional<IdentityParts> parts = identity_parts(saved);
                    const std::filesystem::path file = parts ? parts->file : std::filesystem::path();
                    const bool there = !file.empty() && file_identity(file) == saved &&
                                       !stream_failed(file, 0);
                    reference = references.emplace(saved, there ? file : std::filesystem::path()).first;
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
std::optional<SavedIdentity> identity_with_streams(
    const StreamsWanted& folder, const std::string& path, const VideoStreams& streams,
    const std::map<std::filesystem::path, std::string>& reference_identities) {
    bool unread = false;
    std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(folder.folder, unread);
    if (unread || !identity || identity->video(VideoSide::test).path != path) {
        return std::nullopt;  // held by another program, or saved again for another file meanwhile
    }
    bool changed = false;
    if (folder.test && streams.head && streams.stream) {
        // Files confirmed against no stream: not vouched for by this one.
        identity->replace_stream(VideoSide::test, *streams.stream, &*streams.head);
        changed = true;
    }
    // A reference with no coded stream to read (raw pictures) is recorded
    // with an empty one: no other process wants it again.
    const auto read = streams.references.find(folder.reference);
    if (!folder.reference.empty() && read != streams.references.end() && read->second &&
        reference_identities.at(folder.reference) == identity->video(VideoSide::reference).path) {
        identity->replace_stream(VideoSide::reference, *read->second);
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
    std::vector<SavedIdentity> identities;
    for (const StreamsWanted& folder : wanted) {
        if (std::optional<SavedIdentity> identity =
                identity_with_streams(folder, path, streams, reference_identities)) {
            folders.push_back(folder.folder);
            identities.push_back(std::move(*identity));
        }
    }
    if (folders.empty()) {
        return false;
    }
    FolderEdit edit(folders);
    bool recorded_any = false;
    for (std::size_t i = 0; i < folders.size(); ++i) {
        try {
            edit.write_identity(folders[i], identities[i]);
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
    const std::pair<VideoSide, std::vector<std::string>> confirmed[] = {
        {VideoSide::reference, take_confirmed(directory, VideoSide::reference)},
        {VideoSide::test, take_confirmed(directory, VideoSide::test)}};
    if (confirmed[0].second.empty() && confirmed[1].second.empty()) {
        return false;
    }
    bool unread = false;
    std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(directory, unread);
    if (unread || !identity) {
        return false;
    }
    for (const auto& [side, noted] : confirmed) {
        if (!noted.empty()) {
            identity->confirm(side, identity->video(side).confirmed, noted);
        }
    }
    FolderEdit edit(directory);
    try {
        edit.write_identity(directory, *identity);
        return true;
    } catch (const std::exception&) {
        return false;  // a record only: the file is read again by the next process
    }
}

void cache_parts::record_identity(FolderEdit& edit, const std::filesystem::path& directory,
                                  const std::filesystem::path& source, const std::filesystem::path& distorted,
                                  const ComparisonRecipe& recipe, bool only_if_missing) {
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
    const std::optional<SavedIdentity> saved = SavedIdentity::read_without_covers(directory, unread);
    if (unread) {
        return;
    }
    const SavedVideo reference_before = saved ? saved->video(VideoSide::reference) : SavedVideo();
    const SavedVideo test_before = saved ? saved->video(VideoSide::test) : SavedVideo();
    // Whether `before` has the stream of this same file.
    const auto has_stream_of = [](const SavedVideo& before, const SavedVideo& now) {
        return before.path == now.path && !before.stream_text().empty();
    };
    SavedVideo reference;
    reference.path = file_identity(source);
    reference.sampled = sampled_of(source).value_or("");
    if (reference_before.path == reference.path && !reference_before.video.empty()) {
        reference.video = reference_before.video;
    } else {
        reference.video = video_of(source).value_or("");
    }
    // Its stream, for a remux of it to be known by (reference_remuxed),
    // where it has been read, else as recorded before for this same file:
    // record_streams reads it apart from the saving.
    reference.stream = known_stream_of(source, 0);
    if (!reference.stream && has_stream_of(reference_before, reference)) {
        reference.stream = reference_before.stream;
    }
    SavedVideo test;
    test.path = file_identity(distorted);
    test.sampled = sampled_of(distorted).value_or("");
    test.rate = rate_text(recipe.test_rate);
    // The test stream, for a remux of it to be known by, where it has been
    // read (a lookup that matched it): reading it takes as long as reading
    // the file, which record_streams does apart from the saving.
    const std::optional<std::string> head = known_stream_of(distorted, head_packets);
    const std::optional<std::string> stream = known_stream_of(distorted, 0);
    if (head && stream) {
        test.stream_head = *head;
        test.stream = stream;
    } else if (has_stream_of(test_before, test)) {
        // Or as recorded before for this same file (a metric added since).
        test.stream_head = test_before.stream_head;
        test.stream = test_before.stream;
    }
    SavedIdentity identity;
    for (const auto& [side, now, before] : {std::tuple(VideoSide::reference, &reference, &reference_before),
                                            std::tuple(VideoSide::test, &test, &test_before)}) {
        identity.set_video(side, *now);
        // The files confirmed by their streams to be these (note_confirmed), as
        // recorded before and noted since: confirmed against the stream recorded
        // before, so dropped where the side now records another (or one where
        // there was none), else a stale confirmation would give old files the
        // new stream.
        const std::vector<std::string> noted = take_confirmed(directory, side);
        if (!now->stream || now->stream == before->stream) {
            identity.confirm(side, before->confirmed, noted);
        }
    }
    try {
        edit.write_identity(directory, identity);
    } catch (const std::exception&) {
        return;  // a record only: the scores are saved without it
    }
}

}  // namespace vml
