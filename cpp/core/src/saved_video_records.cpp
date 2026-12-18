// Writing and updating a saved comparison's identity.json: initial record on save
// (record_identity), background stream fingerprinting (record_streams), and persisting
// stream-confirmed alternate paths (record_confirmed).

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
#include "vml/python_text.h"

namespace vml {

using namespace cache_parts;

namespace {

// Comparison folder needing stream fingerprints recorded for its test video and/or
// still-present reference file (skipping files whose stream read already failed this session).
struct StreamsWanted {
    std::filesystem::path folder;
    bool test = false;
    std::filesystem::path reference;  // empty if already recorded or reference no longer matches saved identity
};

// Finds comparisons for `distorted` (`path`) that are missing stream fingerprints.
std::vector<StreamsWanted> streams_wanted_for(const std::filesystem::path& base, const std::filesystem::path& distorted,
                                              const std::string& path) {
    const bool test_failed = stream_failed(distorted, head_packets) || stream_failed(distorted, 0);
    // Retry up to 4 times if another process modifies a folder while we scan.
    for (int tries = 0; tries < 4; ++tries) {
        std::vector<StreamsWanted> wanted;
        bool changed = false;
        // Keep a local shared_ptr alive across the loop so concurrent listing refreshes don't free it.
        const std::shared_ptr<const RecordedList> listed = recorded_comparisons(base);
        // Cache per-reference file existence/identity checks across comparisons.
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

// Stream fingerprints read during one record_streams() call.
struct VideoStreams {
    std::optional<std::string> head, stream;                                 // test video head and full stream
    std::map<std::filesystem::path, std::optional<std::string>> references;  // per-reference full stream (read once)
    std::vector<std::string> read_names, failed_names;                       // filenames for summary logging
};

// Reads any missing stream fingerprints for `distorted` and its references (reusing
// process-cached fingerprints when available); invokes `reading` before each full-stream read.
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

// Logs timing and outcomes of read_streams() if anything was read or cancelled.
void log_stream_reads(const std::filesystem::path& distorted, const VideoStreams& streams,
                      std::chrono::steady_clock::time_point started, const CancelToken& cancel) {
    if (streams.read_names.empty() && streams.failed_names.empty() && !cancel.cancelled()) {
        return;
    }
    app_log::write(
        app_log::Level::info, "vml.metric_cache",
        "Read the streams of the videos of comparisons saved for " + platform::path_text(distorted.filename()) +
            ", for a remux to keep their scores: " +
            format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), 1) + " s" +
            (streams.read_names.empty() ? "" : ", read " + join(streams.read_names, ", ")) +
            (streams.failed_names.empty() ? "" : ", not read " + join(streams.failed_names, ", ")) +
            (cancel.cancelled() ? ", stopped" : ""));
}

// Prepares an updated SavedIdentity for `folder` with newly read stream fingerprints,
// or nullopt if locked, modified for a different file, or unchanged.
std::optional<SavedIdentity> identity_with_streams(
    const StreamsWanted& folder, const std::string& path, const VideoStreams& streams,
    const std::map<std::filesystem::path, std::string>& reference_identities) {
    bool unread = false;
    std::optional<SavedIdentity> identity = SavedIdentity::read_without_covers(folder.folder, unread);
    if (unread || !identity || identity->video(VideoSide::test).path != path) {
        return std::nullopt;  // locked by another process, or overwritten for a different test video
    }
    bool changed = false;
    if (folder.test && streams.head && streams.stream) {
        // Clear any previously confirmed paths since they weren't verified against this stream.
        identity->replace_stream(VideoSide::test, *streams.stream, &*streams.head);
        changed = true;
    }
    // Raw-picture references record an empty stream string so future passes don't retry them.
    const auto read = streams.references.find(folder.reference);
    if (!folder.reference.empty() && read != streams.references.end() && read->second &&
        reference_identities.at(folder.reference) == identity->video(VideoSide::reference).path) {
        identity->replace_stream(VideoSide::reference, *read->second);
        changed = true;
    }
    return changed ? identity : std::nullopt;
}

// Persists newly read stream fingerprints into each matching comparison's identity.json.
bool write_streams(const std::vector<StreamsWanted>& wanted, const std::string& path, const VideoStreams& streams) {
    // Snapshot current reference identities to reject any file modified during reading.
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
            // Non-fatal: scores remain findable via path and sampled hash.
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
        return false;  // nothing saved for this file, or streams already recorded
    }
    const auto started = std::chrono::steady_clock::now();
    const VideoStreams streams = read_streams(distorted, wanted, cancel, reading);
    log_stream_reads(distorted, streams, started, cancel);
    if (cancel.cancelled() || file_identity(distorted) != path) {
        return false;  // cancelled, or distorted file changed during reading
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
        return false;  // non-fatal: next session can re-verify via stream fingerprint
    }
}

void cache_parts::record_identity(FolderEdit& edit, const std::filesystem::path& directory,
                                  const std::filesystem::path& source, const std::filesystem::path& distorted,
                                  const ComparisonRecipe& recipe, bool only_if_missing) {
    std::error_code error;
    if (only_if_missing && std::filesystem::exists(directory / "identity.json", error)) {
        return;
    }
    // Load existing identity.json so we can preserve its visual/stream fingerprints for
    // unchanged files. Bail out if locked so we don't overwrite a stream we can't re-read.
    bool unread = false;
    const std::optional<SavedIdentity> saved = SavedIdentity::read_without_covers(directory, unread);
    if (unread) {
        return;
    }
    const SavedVideo reference_before = saved ? saved->video(VideoSide::reference) : SavedVideo();
    const SavedVideo test_before = saved ? saved->video(VideoSide::test) : SavedVideo();
    // True if `before` already holds a stream fingerprint for the exact same file.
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
    // Attach reference stream fingerprint if already cached or previously recorded
    // (record_streams() computes it asynchronously outside the save path).
    reference.stream = known_stream_of(source, 0);
    if (!reference.stream && has_stream_of(reference_before, reference)) {
        reference.stream = reference_before.stream;
    }
    SavedVideo test;
    test.path = file_identity(distorted);
    test.sampled = sampled_of(distorted).value_or("");
    test.rate = rate_text(recipe.test_rate);
    // Attach test stream fingerprints if already cached or previously recorded.
    const std::optional<std::string> head = known_stream_of(distorted, head_packets);
    const std::optional<std::string> stream = known_stream_of(distorted, 0);
    if (head && stream) {
        test.stream_head = *head;
        test.stream = stream;
    } else if (has_stream_of(test_before, test)) {
        // Reuse previously recorded test stream fingerprints for the same file.
        test.stream_head = test_before.stream_head;
        test.stream = test_before.stream;
    }
    SavedIdentity identity;
    for (const auto& [side, now, before] : {std::tuple(VideoSide::reference, &reference, &reference_before),
                                            std::tuple(VideoSide::test, &test, &test_before)}) {
        identity.set_video(side, *now);
        // Carry over confirmed alternate paths only if the stream fingerprint didn't change.
        const std::vector<std::string> noted = take_confirmed(directory, side);
        if (!now->stream || now->stream == before->stream) {
            identity.confirm(side, before->confirmed, noted);
        }
    }
    try {
        edit.write_identity(directory, identity);
    } catch (const std::exception&) {
        return;  // non-fatal: scores are already saved without identity.json
    }
}

}  // namespace vml
