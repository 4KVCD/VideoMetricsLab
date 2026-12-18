#include "vml/saved_relocation.h"

#include <algorithm>
#include <exception>
#include <map>
#include <system_error>
#include <utility>

#include "folder_edit.h"
#include "metric_cache_parts.h"
#include "vml/analysis_request.h"
#include "vml/ffmpeg_run.h"
#include "vml/file_fingerprint.h"
#include "vml/metric_cache.h"
#include "vml/platform/system.h"
#include "vml/text_case.h"

namespace vml {

namespace {

#ifdef _WIN32
constexpr char separator = '\\';
#else
constexpr char separator = '/';
#endif

// Normalizes separators to platform native and strips trailing separators (keeping roots "C:\", "/").
std::string path_text_of(const std::filesystem::path& path) {
    std::string text = platform::path_text(path);
#ifdef _WIN32
    std::replace(text.begin(), text.end(), '/', '\\');
#endif
    while (text.size() > 1 && text.back() == separator && !(text.size() == 3 && text[1] == ':')) {
        text.pop_back();
    }
    return text;
}

// Normalizes a path string for comparison (case-folded on Windows, exact on POSIX).
std::string compared(std::string_view text) {
#ifdef _WIN32
    return case_folded(text);
#else
    return std::string(text);
#endif
}

}  // namespace

std::optional<std::filesystem::path> relocated_path(const std::filesystem::path& path,
                                                    const std::filesystem::path& from,
                                                    const std::filesystem::path& to) {
    const std::string text = path_text_of(path);
    const std::string folder = path_text_of(from);
    std::string target = path_text_of(to);
    if (folder.empty() || target.empty() || text.size() < folder.size()) {
        return std::nullopt;
    }
    // Require a full path-component boundary after `from`.
    const bool whole = text.size() == folder.size() || text[folder.size()] == separator ||
                       folder.back() == separator;
    if (!whole || compared(text.substr(0, folder.size())) != compared(folder)) {
        return std::nullopt;
    }
    std::string rest = text.substr(folder.size());
    if (!rest.empty() && rest.front() != separator && target.back() != separator) {
        target += separator;
    } else if (!rest.empty() && rest.front() == separator && target.back() == separator) {
        rest.erase(0, 1);
    }
    return platform::path_from_text(target + rest);
}

bool PlannedRelocation::verified() const {
    // A resolution-test side follows its reference and is verified whenever the reference is.
    const auto ok = [](const RelocationSide& side) {
        return !side.moves || side.check == RelocationCheck::same_file ||
               side.check == RelocationCheck::follows_reference;
    };
    return (reference.moves || test.moves) && ok(reference) && ok(test);
}

namespace {

// Maps saved paths from `from_folder` to `to_folder` using absolute paths (and symlink
// resolution fallback on POSIX).
class RelocationPaths {
public:
    RelocationPaths(const std::filesystem::path& from_folder, const std::filesystem::path& to_folder)
        : from_(absolute(from_folder)), to_(absolute(to_folder)) {}

    std::optional<std::filesystem::path> moved_to(const std::filesystem::path& path) {
        std::optional<std::filesystem::path> moved = relocated_path(path, from_, to_);
#ifndef _WIN32
        if (!moved && !resolved_from_.empty() && path.has_parent_path()) {
            const std::string folder = path_text_of(path.parent_path());
            auto found = resolved_folders_.find(folder);
            if (found == resolved_folders_.end()) {
                found = resolved_folders_.emplace(folder, identity_path(path.parent_path())).first;
            }
            moved = relocated_path(found->second / path.filename(), resolved_from_, to_);
        }
#endif
        return moved;
    }

private:
    static std::filesystem::path absolute(const std::filesystem::path& folder) {
        std::error_code ignored;
        return folder.empty() ? folder : std::filesystem::absolute(folder, ignored);
    }

    std::filesystem::path from_;
    std::filesystem::path to_;
#ifndef _WIN32
    // On macOS/Linux, getcwd resolves symlinks (e.g. /var -> /private/var), so if an exact
    // prefix match fails, retry with canonicalized parent folders (cached per folder).
    // Skipped on Windows where absolute() preserves typed paths and resolving offline shares stalls.
    // Declared after from_ because its initializer depends on from_.
    std::filesystem::path resolved_from_ = from_.empty() ? from_ : identity_path(from_);
    std::map<std::string, std::filesystem::path> resolved_folders_;
#endif
};

// Collects comparisons affected by moving `from` -> `to` (unverified); returns empty on cancel.
std::vector<PlannedRelocation> plan_moves(const std::vector<SavedComparison>& saved, RelocationPaths& paths,
                                          const CancelToken& cancel) {
    std::vector<PlannedRelocation> plan;
    for (const SavedComparison& comparison : saved) {
        if (cancel.cancelled()) {
            return {};
        }
        PlannedRelocation planned;
        planned.folder = comparison.folder;
        planned.label = comparison.label;
        for (auto [side, path] : {std::pair(&planned.reference, &comparison.source),
                                  std::pair(&planned.test, &comparison.distorted)}) {
            // Resolution tests have a synthetic distorted path derived from the reference;
            // update it automatically whenever the reference moves.
            if (side == &planned.test && planned.reference.moves) {
                const std::optional<std::pair<ComparisonResult, std::string>> context =
                    saved_comparison(comparison.folder);
                if (context && context->first.resample_target) {
                    side->moves = true;
                    side->from = *path;
                    side->to = synthetic_resample_distorted_path(planned.reference.to, *context->first.resample_target);
                    side->check = RelocationCheck::follows_reference;
                    continue;
                }
            }
            if (std::optional<std::filesystem::path> moved = paths.moved_to(*path);
                moved && path_text_of(*moved) != path_text_of(*path)) {
                side->moves = true;
                side->from = *path;
                side->to = std::move(*moved);
            }
        }
        if (planned.reference.moves || planned.test.moves) {
            plan.push_back(std::move(planned));
        }
    }
    return plan;
}

// True if `side` moves to a real target file that must be verified on disk.
bool checked(const RelocationSide& side) {
    return side.moves && side.check != RelocationCheck::follows_reference;
}

// Sampled hash and file identity captured for a relocation target path.
struct NewFile {
    std::optional<std::string> hash;
    std::string identity;
};

// Deduplicated map of relocation target paths -> NewFile (references are often shared).
using NewFiles = std::map<std::string, NewFile>;

// Tracks progress across hashing unique target files and verifying comparison sides.
struct RelocationProgress {
    const std::function<void(int, int)>& report;
    int total = 0;
    int done = 0;
    void step() {
        if (report) {
            report(++done, total);
        }
    }
};

// Computes sampled hashes for all target files; returns false if cancelled.
bool hash_new_files(NewFiles& files, const CancelToken& cancel, RelocationProgress& progress) {
    for (auto& [text, read] : files) {
        if (cancel.cancelled()) {
            return false;
        }
        std::error_code error;
        const std::filesystem::path file = platform::path_from_text(text);
        if (std::filesystem::is_regular_file(file, error)) {
            // Reject files whose identity changed mid-hash (actively being written).
            const std::string before = file_identity(file);
            read.hash = sampled_file_hash(file);
            read.identity = file_identity(file);
            if (read.identity != before) {
                read.hash.reset();
            }
        }
        progress.step();
    }
    return true;
}

// Verifies each moving side against its target file's sampled hash and stream confirmation.
// Returns false if cancelled.
bool check_sides(std::vector<PlannedRelocation>& plan, const NewFiles& files, const CancelToken& cancel,
                 RelocationProgress& progress) {
    for (PlannedRelocation& planned : plan) {
        for (auto [side, reference] : {std::pair(&planned.reference, true), std::pair(&planned.test, false)}) {
            if (!checked(*side)) {
                continue;
            }
            const NewFile& read = files.at(path_text_of(side->to));
            const std::optional<std::string>& found = read.hash;
            side->identity = read.identity;
            const std::string recorded = saved_content_hash(planned.folder, reference);
            side->check = !found               ? RelocationCheck::not_found
                          : recorded.empty()   ? RelocationCheck::not_recorded
                          : *found != recorded ? RelocationCheck::different_file
                                               : RelocationCheck::same_file;
            // Sampled hash matched; confirm full file/stream identity (sampled hashes alone
            // can miss edits between sample points).
            if (side->check == RelocationCheck::same_file) {
                const std::optional<bool> same = saved_file_confirmed(planned.folder, reference, side->to, cancel);
                if (cancel.cancelled()) {
                    return false;
                }
                side->check = !same   ? RelocationCheck::written_since
                              : *same ? RelocationCheck::same_file
                                      : RelocationCheck::different_file;
            }
            progress.step();
        }
    }
    return true;
}

}  // namespace

std::vector<PlannedRelocation> plan_relocation(const std::vector<SavedComparison>& saved,
                                               const std::filesystem::path& from_folder,
                                               const std::filesystem::path& to_folder,
                                               const std::function<void(int, int)>& progress,
                                               const CancelToken& cancel) {
    RelocationPaths paths(from_folder, to_folder);
    std::vector<PlannedRelocation> plan = plan_moves(saved, paths, cancel);
    NewFiles files;
    int sides = 0;
    for (const PlannedRelocation& planned : plan) {
        for (const RelocationSide* side : {&planned.reference, &planned.test}) {
            if (checked(*side)) {
                files.emplace(path_text_of(side->to), NewFile{});
                ++sides;
            }
        }
    }
    RelocationProgress done{progress, static_cast<int>(files.size()) + sides};
    if (!hash_new_files(files, cancel, done) || !check_sides(plan, files, cancel, done)) {
        return {};
    }
    return plan;
}

std::vector<RelocationResult> relocate_saved(const std::vector<PlannedRelocation>& chosen,
                                             const std::function<void(int, int)>& progress) {
    std::vector<RelocationResult> done(chosen.size(), RelocationResult::not_verified);
    std::vector<std::filesystem::path> folders;
    for (const PlannedRelocation& planned : chosen) {
        if (planned.verified()) {
            folders.push_back(planned.folder);
        }
    }
    if (folders.empty()) {
        return done;
    }
    cache_parts::FolderEdit edit(folders);
    int tried = 0;
    for (std::size_t i = 0; i < chosen.size(); ++i) {
        const PlannedRelocation& planned = chosen[i];
        if (!planned.verified()) {
            continue;
        }
        if (progress) {
            progress(tried++, static_cast<int>(folders.size()));
        }
        // Re-check file identity right before rewriting in case the target changed since planning.
        const auto unchanged = [](const RelocationSide& side) {
            return !side.moves || side.check == RelocationCheck::follows_reference ||
                   file_identity(side.to) == side.identity;
        };
        if (!unchanged(planned.reference) || !unchanged(planned.test)) {
            done[i] = RelocationResult::changed_since;
            continue;
        }
        try {
            cache_parts::rewrite_saved_paths(
                edit, planned.folder, planned.reference.moves ? std::optional(planned.reference.to) : std::nullopt,
                planned.test.moves ? std::optional(planned.test.to) : std::nullopt);
            done[i] = RelocationResult::rewritten;
        } catch (const std::exception&) {
            done[i] = RelocationResult::not_written;
        }
    }
    return done;
}

const char* relocation_check_text(RelocationCheck check) {
    switch (check) {
        case RelocationCheck::same_file:
            return "same file";
        case RelocationCheck::not_found:
            return "not found";
        case RelocationCheck::different_file:
            return "another file";
        case RelocationCheck::not_recorded:
            return "not recorded";
        case RelocationCheck::written_since:
            return "written since";
        case RelocationCheck::follows_reference:
            return "follows the reference";
    }
    return "";
}

}  // namespace vml
