// Saved results whose files moved, or are reached another way (a drive
// letter that became a share, a server's name that became its address):
// their saved paths rewritten from one folder to another, so that Saved
// Results finds them there (its reference "not found" no longer), and the
// Videos tab's lookups take them by their new paths. Planned first, as a
// list to look over: each file at its new path is checked to be the file
// the scores were made from (its sampled hash, as identity.json recorded
// it, and its size and time, or its whole stream: saved_file_confirmed)
// before anything is rewritten. Saved Results' "Relocate files..." and
// `vml-cli saved relocate FROM TO`.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/cancel.h"
#include "vml/saved_results.h"

namespace vml {

// `path` with the folder `from` at its start replaced by `to`, or nothing
// where it does not start with that folder (a whole name of it: Y:\Media
// is not the start of Y:\Media2) or either folder is empty. Separators of
// either kind match, and on Windows case does not matter, as its file names
// are not told apart by case.
std::optional<std::filesystem::path> relocated_path(const std::filesystem::path& path,
                                                    const std::filesystem::path& from,
                                                    const std::filesystem::path& to);

// What a file at its new path was found to be.
enum class RelocationCheck {
    same_file,       // its sampled hash is the one recorded, and its size and time or its stream: rewritten
    not_found,       // no file there
    different_file,  // another file: another hash
    not_recorded,    // saved before its files were recorded (no hash to check against)
    // Its sampled hash the one recorded, but written since (another size or
    // time) and no stream to tell: changed between the hash's samples, for
    // all that is known. Not rewritten.
    written_since,
    // A resolution test's test video, the reference scaled, with no file of
    // its own: its made-up path moves with the reference
    // (synthetic_resample_distorted_path), nothing to check.
    follows_reference,
};

struct RelocationSide {
    bool moves = false;  // its path starts with the folder being moved
    std::filesystem::path from;
    std::filesystem::path to;
    RelocationCheck check = RelocationCheck::same_file;
    // The file at `to` as it was hashed (file_identity: path, size, time):
    // relocate_saved rewrites only where it is still that file. Empty for a
    // side that follows the reference.
    std::string identity;
};

struct PlannedRelocation {
    std::filesystem::path folder;  // the comparison's
    std::string label;
    RelocationSide reference;
    RelocationSide test;
    // Every moving file checked to be the same file (a resolution test's
    // test video following its reference): the only ones rewritten.
    bool verified() const;
};

// Each comparison of `saved` with a file under `from`, its new paths under
// `to` checked (both folders taken as absolute paths: a relative one is of
// the current folder, never written into the saved results as it is) (each file once: comparisons share references), in the
// list's order. A resolution test (as its context.json says, never by its
// test video's name; read for those whose reference moves) has its test
// video moved with its reference, to the path a new test of it there would
// have, nothing to check.
// `progress` is told after each file checked (done, of how many);
// `cancel`, asked before each, ends the plan with nothing, and stops a
// whole stream being read to check one.
std::vector<PlannedRelocation> plan_relocation(const std::vector<SavedComparison>& saved,
                                               const std::filesystem::path& from, const std::filesystem::path& to,
                                               const std::function<void(int, int)>& progress = {},
                                               const CancelToken& cancel = {});

// What relocate_saved did with a comparison.
enum class RelocationResult {
    rewritten,
    not_verified,   // left as it is: not one to rewrite
    changed_since,  // left as it is: a file at its new path changed since it was hashed
    not_written,    // its saved files could not be written
};

// Rewrites the paths of each verified one of `chosen` (rewrite_saved_paths),
// the index told once for them all: what became of each, in the list's order.
// `progress` is told as each verified one is begun (how many are done, of how
// many): each waits for the disk twice, seconds for hundreds on a hard disk.
std::vector<RelocationResult> relocate_saved(const std::vector<PlannedRelocation>& chosen,
                                             const std::function<void(int, int)>& progress = {});

// A check said in a few words, for the command line's lines and JSON:
// "same file", "not found", "another file", "not recorded", "written since",
// "follows the reference".
const char* relocation_check_text(RelocationCheck check);

}  // namespace vml
