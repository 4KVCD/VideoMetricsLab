// Cache lookup for renamed, moved, copied, or remuxed video files across recorded comparisons.

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "known_files.h"
#include "folder_edit.h"
#include "metric_cache_parts.h"
#include "recorded_comparisons.h"
#include "saved_identity.h"
#include "vml/app_log.h"
#include "vml/metric_cache.h"
#include "vml/platform/paths.h"

namespace vml {

using namespace cache_parts;

namespace {

// Verifies whether a moved/renamed/copied `file` with a matching sampled hash is the same video as `recorded`.
// Uses full-stream verification when available (recording confirmed paths via note_confirmed); otherwise requires
// matching size and modification time.
bool same_by_samples(const std::filesystem::path& file, const std::filesystem::path& folder, VideoSide side,
                     const SavedVideo& recorded, StreamReads& reads) {
    const std::string identity = file_identity(file);
    if (!recorded.stream_text().empty()) {
        if (const std::optional<bool> same =
                stream_is(file, *recorded.stream, recorded.stream_head, "a scored video moved, renamed or copied",
                          reads)) {
            if (*same) {
                note_confirmed(folder, side, identity);
            }
            return *same;
        }
    }
    if (!same_size_and_time(identity, recorded.path)) {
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

// True if `candidate` was saved for a remux of `source`: matches video fingerprint first, then verifies full stream.
bool reference_remuxed(const RecordedComparison& candidate, const std::filesystem::path& source,
                       StreamReads& reads) {
    const SavedVideo& reference = candidate.reference;
    if (reference.video.empty() || reference.stream_text().empty() || !streams_read()) {
        return false;  // Skip decoding when stream verification cannot run.
    }
    // Skip decoding if the cached full-stream hash already disagrees.
    if (const std::optional<std::string> known = known_stream_of(source, 0);
        known && *known != *reference.stream) {
        return false;
    }
    const std::string video = video_of(source).value_or("");
    if (video.empty() || video != reference.video ||
        !stream_is(source, *reference.stream, {}, "a scored reference remuxed", reads).value_or(false)) {
        return false;
    }
    note_confirmed(candidate.folder, VideoSide::reference, file_identity(source));
    return true;
}

// Selects the matching comparison from `candidates` (pre-filtered by test path/sampled hash), trying cheapest
// reference checks first: exact path, sampled hash + stream/mtime, then remux stream match.
std::optional<RecordedComparison> same_files(const RecordedList& candidates, const std::filesystem::path& source,
                                             const std::filesystem::path& distorted, StreamReads& reads,
                                             const auto& reference_sample) {
    const std::string source_path = file_identity(source);
    const std::string distorted_path = file_identity(distorted);
    const auto test_at_path = [&](const RecordedComparison& candidate) {
        return candidate.test.is_file(distorted_path);
    };
    // Extracts the recorded modification timestamp (ns) for `side`, or -1 if absent.
    const auto time_of = [](const RecordedComparison& candidate, VideoSide side) {
        const std::optional<IdentityParts> parts =
            identity_parts(side == VideoSide::reference ? candidate.reference.path : candidate.test.path);
        return parts ? parts->modified_ns : -1LL;
    };
    // Disambiguates multiple sample-matched candidates: accepts if all share one timestamp or one matches `now` exactly.
    const auto one_of = [&](const std::vector<const RecordedComparison*>& passed, VideoSide side,
                            long long now) -> std::optional<RecordedComparison> {
        if (passed.empty()) {
            return std::nullopt;
        }
        const long long first_time = time_of(*passed.front(), side);
        if (std::all_of(passed.begin(), passed.end(), [&](const RecordedComparison* candidate) {
                return time_of(*candidate, side) == first_time;
            })) {
            return *passed.front();
        }
        const auto exact = std::find_if(passed.begin(), passed.end(), [&](const RecordedComparison* candidate) {
            return time_of(*candidate, side) == now;
        });
        return exact == passed.end() ? std::nullopt : std::optional(**exact);
    };
    const auto time_now = [](const std::string& identity) {
        const std::optional<IdentityParts> parts = identity_parts(identity);
        return parts ? parts->modified_ns : -2LL;
    };
    // Searches path-matched test candidates first, then sample-matched ones; `by_samples` applies timestamp tie-breaking to reference.
    const auto first = [&](const auto& same_reference, bool by_samples) -> std::optional<RecordedComparison> {
        std::vector<const RecordedComparison*> at_path;
        for (const auto& entry : candidates) {
            const RecordedComparison& candidate = *entry;
            if (test_at_path(candidate) && same_reference(candidate)) {
                if (!by_samples) {
                    return candidate;
                }
                at_path.push_back(&candidate);
            }
        }
        if (std::optional<RecordedComparison> found = one_of(at_path, VideoSide::reference, time_now(source_path))) {
            return found;
        }
        if (!at_path.empty()) {
            return std::nullopt;
        }
        std::vector<const RecordedComparison*> passed;
        for (const auto& entry : candidates) {
            const RecordedComparison& candidate = *entry;
            if (!test_at_path(candidate) && same_reference(candidate) &&
                same_by_samples(distorted, candidate.folder, VideoSide::test, candidate.test, reads)) {
                passed.push_back(&candidate);
            }
        }
        if (by_samples) {
            // Disambiguate both reference and test timestamps when both sides matched by samples.
            std::vector<const RecordedComparison*> one_reference;
            if (const std::optional<RecordedComparison> chosen =
                    one_of(passed, VideoSide::reference, time_now(source_path))) {
                for (const RecordedComparison* candidate : passed) {
                    if (time_of(*candidate, VideoSide::reference) == time_of(*chosen, VideoSide::reference)) {
                        one_reference.push_back(candidate);
                    }
                }
            }
            return one_of(one_reference, VideoSide::test, time_now(distorted_path));
        }
        return one_of(passed, VideoSide::test, time_now(distorted_path));
    };
    const auto of_source = [&](const RecordedComparison& candidate) { return candidate.reference.is_file(source_path); };
    if (auto found = first(of_source, false)) {
        return found;
    }
    const std::string& source_sampled = reference_sample();
    if (!source_sampled.empty()) {
        if (auto found = first(
                [&](const RecordedComparison& candidate) {
                    return candidate.reference.sampled == source_sampled &&
                           same_by_samples(source, candidate.folder, VideoSide::reference, candidate.reference, reads);
                },
                true)) {
            return found;
        }
    }
    return first([&](const RecordedComparison& candidate) { return reference_remuxed(candidate, source, reads); },
                 false);
}

// Finds a cached comparison saved for a remux of `distorted` with the same reference, recipe, and frame rate.
// Checks cheap head-packet hash and reference identity before reading the full test stream.
std::optional<RecordedComparison> folder_of_same_stream(const RecordedList& recorded_list,
                                                        const std::filesystem::path& source,
                                                        const std::filesystem::path& distorted,
                                                        nlohmann::json identity, double test_rate, StreamReads& reads,
                                                        const auto& reference_sample) {
    // Raw streams carry `test_rate` in recipe while container remuxes do not; compare rates via identity.json instead.
    identity.erase("test_rate");
    const auto matches = [&](const nlohmann::json& saved) {
        if (!saved.contains("test_rate")) return saved == identity;
        auto raw = saved;
        raw.erase("test_rate");
        return raw == identity;
    };
    const std::string rate = rate_text(test_rate);
    if (rate.empty()) return std::nullopt;
    // Read the head only when a recipe could match. Reject it before opening any full stream.
    std::string head;
    RecordedList candidates;
    for (const auto& recorded : recorded_list) {
        const SavedVideo& test = recorded->test;
        if (test.rate != rate || test.stream_head.empty() || !test.stream || test.stream->empty() ||
            !matches(recorded->recipe)) continue;
        if (head.empty()) {
            head = stream_of(distorted, head_packets, true, reads.cancel).value_or("");
            if (head.empty()) return std::nullopt;
        }
        if (test.stream_head != head) continue;
        if (auto checked = checked_for_covers(recorded); checked && checked->test.stream && !checked->test.stream->empty()) {
            candidates.push_back(std::move(checked));
        }
    }
    if (candidates.empty()) {
        return std::nullopt;  // Fast-rejected by head packets.
    }
    // Filter to candidates whose reference matches `source` (by path, samples, or remux).
    const std::string source_path = file_identity(source);
    std::erase_if(candidates, [&](const auto& entry) {
        const RecordedComparison& candidate = *entry;
        if (candidate.reference.is_file(source_path)) {
            return false;
        }
        const std::string& sampled = reference_sample();
        if (!sampled.empty() && candidate.reference.sampled == sampled &&
            same_by_samples(source, candidate.folder, VideoSide::reference, candidate.reference, reads)) {
            return false;
        }
        return !reference_remuxed(candidate, source, reads);
    });
    if (candidates.empty()) {
        return std::nullopt;
    }
    // Verify the full test stream against remaining candidates.
    const auto of_stream = [&candidates](const std::optional<std::string>& stream) -> const RecordedComparison* {
        for (const auto& candidate : candidates) {
            if (candidate->test.stream == stream) return candidate.get();
        }
        return nullptr;
    };
    std::optional<std::string> whole = known_stream_of(distorted, 0);
    if (!whole) {
        whole = read_whole_stream(distorted, reads, "a remux of a scored test video",
                                  [&of_stream](const std::optional<std::string>& stream) {
                                      return !stream || stream->empty() ? "not read"
                                             : of_stream(stream)         ? "a remux"
                                                                         : "another encode";
                                  });
    }
    const RecordedComparison* same = of_stream(whole);
    if (!same) {
        return std::nullopt;
    }
    note_confirmed(same->folder, VideoSide::test, file_identity(distorted));
    return *same;
}

// Matches legacy pre-identity.json comparisons for moved/renamed files by recomputing the folder hash
// from context.json's saved paths combined with the files' current size and mtime (trying both raw and resolved paths).
std::optional<RecordedComparison> folder_named_by_saved_paths(const RecordedList& recorded_list,
                                                              const std::filesystem::path& source,
                                                              const std::filesystem::path& distorted,
                                                              const nlohmann::json& identity) {
    // Memoize parent-folder symlink resolution across comparisons sharing the same directory.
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
    // Formats ":<size>:<modified_ns>" from file_identity() once per lookup.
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

// Searches `recorded_list` for a comparison matching `source` and `distorted` under different paths or containers.
std::optional<RecordedComparison> folder_of_same_files_in(const RecordedList& recorded_list,
                                                            const std::filesystem::path& source,
                                                            const std::filesystem::path& distorted,
                                                            const ComparisonRecipe& recipe, StreamReads& reads) {
    auto identity = recipe.identity();
    std::optional<std::string> source_sampled;
    const auto reference_sample = [&]() -> const std::string& {
        if (!source_sampled) source_sampled = sampled_of(source).value_or("");
        return *source_sampled;
    };
    const std::string distorted_path = file_identity(distorted);
    std::optional<std::string> distorted_sampled;
    RecordedList candidates;
    const auto same_file = [&](const RecordedComparison& recorded) {
        if (recorded.test.is_file(distorted_path)) {
            return true;
        }
        if (recorded.test.sampled.empty()) {
            return false;
        }
        if (!distorted_sampled) {
            distorted_sampled = sampled_of(distorted).value_or("");
        }
        return !distorted_sampled->empty() && *distorted_sampled == recorded.test.sampled;
    };
    // Filter by test file before comparing JSON recipes (cheaper over thousands of cached comparisons).
    for (const std::shared_ptr<const RecordedComparison>& recorded : recorded_list) {
        if (!same_file(*recorded) || recorded->recipe != identity) {
            continue;
        }
        // Re-check after stripping cover-art streams in case a confirmed entry depended on one.
        if (auto checked = checked_for_covers(recorded); checked && same_file(*checked)) {
            candidates.push_back(std::move(checked));
        }
    }
    if (!candidates.empty()) {
        if (auto same = same_files(candidates, source, distorted, reads, reference_sample)) {
            return same;
        }
    }
    if (std::optional<RecordedComparison> named = folder_named_by_saved_paths(recorded_list, source, distorted,
                                                                               identity)) {
        return named;
    }
    // Fall back to stream-based remux matching.
    return folder_of_same_stream(recorded_list, source, distorted, std::move(identity), recipe.test_rate, reads,
                                 reference_sample);
}

// Resolves a moved/renamed/remuxed comparison folder, retrying briefly if another process modifies it concurrently.
std::optional<std::filesystem::path> folder_of_same_files(const std::filesystem::path& base,
                                                         const std::filesystem::path& source,
                                                         const std::filesystem::path& distorted,
                                                         const ComparisonRecipe& recipe, StreamReads& reads) {
    for (int tries = 0; tries < 4; ++tries) {
        const std::optional<RecordedComparison> found =
            folder_of_same_files_in(*recorded_comparisons(base), source, distorted, recipe, reads);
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

std::filesystem::path recipe_directory(const std::filesystem::path& base, const std::filesystem::path& source,
                                       const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                       StreamReads* reads) {
    const std::filesystem::path root = base / format_folder;
    const std::string source_identity = file_identity(source);
    const std::string distorted_identity = file_identity(distorted);
    const nlohmann::json identity = recipe.identity();
    const std::filesystem::path directory = root / hash_of(source_identity, distorted_identity, identity);
    std::error_code error;
    if (std::filesystem::exists(directory, error) || !std::filesystem::is_directory(root, error)) {
        return directory;
    }
    // Check legacy pre-2026-10-03 hash folder and migrate it in place; otherwise search moved/remuxed comparisons.
    const std::filesystem::path older =
        root / hash_of(source_identity, distorted_identity, older_identity(recipe));
    if (!std::filesystem::is_directory(older, error)) {
        StreamReads none;
        return folder_of_same_files(base, source, distorted, recipe, reads ? *reads : none).value_or(directory);
    }
    FolderEdit edit(std::vector{older, directory});
    std::filesystem::rename(older, directory, error);
    if (error) {
        return older;  // Rename failed (e.g. locked); use the legacy folder directly.
    }
    edit.changed(older);
    edit.changed(directory);
    return directory;
}

}  // namespace vml
