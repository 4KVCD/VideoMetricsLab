// The saved scores' lookups of files (metric_cache.h): the comparison folder of a
// pair of files renamed, moved or remuxed, among the saved comparisons
// (recorded_comparisons.h), by what is known of the files (known_files.h).

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "known_files.h"
#include "metric_cache_parts.h"
#include "recorded_comparisons.h"
#include "saved_identity.h"
#include "vml/app_log.h"
#include "vml/metric_cache.h"
#include "vml/platform/paths.h"
#include "vml/saved_index.h"

namespace vml {

using namespace cache_parts;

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
                     const std::string& recorded_path, const std::string& recorded_stream, const std::string& head,
                     StreamReads& reads) {
    const std::string identity = file_identity(file);
    if (!recorded_stream.empty()) {
        if (const std::optional<bool> same =
                stream_is(file, recorded_stream, head, "a scored video moved, renamed or copied", reads)) {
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
bool reference_remuxed(const RecordedComparison& candidate, const std::filesystem::path& source,
                       StreamReads& reads) {
    if (candidate.source_video.empty() || candidate.source_stream.empty() || !streams_read()) {
        return false;  // nothing decoded where the stream could not decide
    }
    // Its whole stream known already, and another: no pictures decoded.
    if (const std::optional<std::string> known = known_stream_of(source, 0);
        known && *known != candidate.source_stream) {
        return false;
    }
    const std::string video = video_of(source).value_or("");
    if (video.empty() || video != candidate.source_video ||
        !stream_is(source, candidate.source_stream, {}, "a scored reference remuxed", reads).value_or(false)) {
        return false;
    }
    note_confirmed(candidate.folder, true, file_identity(source));
    return true;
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
                                             const std::filesystem::path& distorted, StreamReads& reads) {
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
                                candidate.distorted_stream, candidate.distorted_head, reads)) {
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
                                           candidate.source_stream, {}, reads);
                },
                true)) {
            return found;
        }
    }
    return first([&](const RecordedComparison& candidate) { return reference_remuxed(candidate, source, reads); },
                 false);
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
                                                          const ComparisonRecipe& recipe, StreamReads& reads) {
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
    const std::string head = stream_of(distorted, head_packets, true, reads.cancel).value_or("");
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
            same_by_samples(source, candidate.folder, true, candidate.source_path, candidate.source_stream, {},
                            reads)) {
            return false;
        }
        return !reference_remuxed(candidate, source, reads);
    });
    if (candidates.empty()) {
        return std::nullopt;
    }
    // The whole stream: as recorded already, or read where this lookup may.
    const auto of_stream = [&candidates](const std::optional<std::string>& stream) -> const RecordedComparison* {
        const auto same = std::find_if(candidates.begin(), candidates.end(), [&stream](const RecordedComparison& c) {
            return c.distorted_stream == stream.value_or("");  // never empty: no such candidate is kept
        });
        return same != candidates.end() ? &*same : nullptr;
    };
    std::optional<std::string> whole = known_stream_of(distorted, 0);
    if (!whole) {
        whole = read_whole_stream(distorted, reads, "a remux of a scored test video",
                                  [&of_stream](const std::optional<std::string>& stream) {
                                      return stream.value_or("").empty() ? "not read"
                                             : of_stream(stream)         ? "a remux"
                                                                         : "another encode";
                                  });
    }
    const RecordedComparison* same = of_stream(whole);
    if (!same) {
        return std::nullopt;
    }
    note_confirmed(same->folder, false, file_identity(distorted));
    return *same;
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
                                                            const ComparisonRecipe& recipe, StreamReads& reads) {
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
        if (std::optional<RecordedComparison> same = same_files(candidates, source, distorted, reads)) {
            return same;
        }
    }
    if (std::optional<RecordedComparison> named = folder_named_by_saved_paths(recorded_list, source, distorted,
                                                                               identity)) {
        return named;
    }
    // Not this file: perhaps its stream in another (a remux).
    return folder_of_same_stream(recorded_list, source, distorted, recipe, reads);
}

// A folder saved for the same files under other paths (recipe_directory),
// as it was read.
std::optional<std::filesystem::path> folder_of_same_files(const std::filesystem::path& base,
                                                         const std::filesystem::path& source,
                                                         const std::filesystem::path& distorted,
                                                         const ComparisonRecipe& recipe, StreamReads& reads) {
    // One found changed since it was read is read again and all looked at
    // again: a few times at most, should another process change them as fast.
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
    // Only this recipe's own algorithm's: the older name of one that is not
    // the default is its name today, which a comparison scaled with it has.
    const std::filesystem::path older =
        root / hash_of(source_identity, distorted_identity, older_identity(recipe));
    if (!std::filesystem::is_directory(older, error)) {
        // The same files saved under other paths: renamed, moved, copied, or
        // a remuxed reference.
        StreamReads none;
        return folder_of_same_files(base, source, distorted, recipe, reads ? *reads : none).value_or(directory);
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
