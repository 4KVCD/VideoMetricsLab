// Relocating saved-result file paths when videos move to another folder, drive,
// or share (GUI "Relocate files..." and CLI `vml-cli saved relocate FROM TO`).
// Works in two phases: plan_relocation() verifies each target file against its
// recorded hash/identity (saved_file_confirmed), then relocate_saved() rewrites
// only verified entries.
#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "vml/cancel.h"
#include "vml/saved_results.h"

namespace vml {

// Replaces leading folder prefix `from` in `path` with `to`, or returns nullopt
// if `path` is not under `from` (respecting path boundaries, e.g. Y:\Media does
// not match Y:\Media2) or either prefix is empty. Matches both separator styles
// and is case-insensitive on Windows.
std::optional<std::filesystem::path> relocated_path(const std::filesystem::path& path,
                                                    const std::filesystem::path& from,
                                                    const std::filesystem::path& to);

// Verification outcome for a file at its relocated destination path.
enum class RelocationCheck {
    same_file,       // matches recorded sampled hash and size/mtime (or full stream); safe to rewrite
    not_found,       // no file exists at destination
    different_file,  // hash mismatch
    not_recorded,    // saved before file hashes were recorded
    // Sampled hash matches, but size/mtime changed and no full stream hash is available.
    written_since,
    // Synthetic test path for a resolution test; moves automatically with its reference.
    follows_reference,
};

struct RelocationSide {
    bool moves = false;  // true if path starts with `from`
    std::filesystem::path from;
    std::filesystem::path to;
    RelocationCheck check = RelocationCheck::same_file;
    // file_identity (path, size, mtime) captured when hashed; relocate_saved()
    // verifies it has not changed before rewriting. Empty for follows_reference.
    std::string identity;
};

struct PlannedRelocation {
    std::filesystem::path folder;  // comparison folder
    std::string label;
    RelocationSide reference;
    RelocationSide test;
    // True if every moving file passed verification (eligible for relocate_saved()).
    bool verified() const;
};

// Plans relocations for all comparisons in `saved` having a file under `from`,
// verifying each unique destination file once against its recorded identity
// (converting `from` and `to` to absolute paths). Resolution tests have their
// synthetic test path updated alongside their reference without hashing.
// `progress` reports (done, total); `cancel` aborts planning and returns empty.
std::vector<PlannedRelocation> plan_relocation(const std::vector<SavedComparison>& saved,
                                               const std::filesystem::path& from, const std::filesystem::path& to,
                                               const std::function<void(int, int)>& progress = {},
                                               const CancelToken& cancel = {});

// Outcome of relocate_saved() for a single comparison.
enum class RelocationResult {
    rewritten,
    not_verified,   // skipped: did not pass verification
    changed_since,  // skipped: destination file changed after planning
    not_written,    // failed to write updated saved files
};

// Rewrites paths for each verified entry in `chosen` (rewrite_saved_paths())
// and updates the SQLite index in one batch. Returns per-entry results in input
// order. `progress` reports (done, total) as each verified entry starts.
std::vector<RelocationResult> relocate_saved(const std::vector<PlannedRelocation>& chosen,
                                             const std::function<void(int, int)>& progress = {});

// Short English label for `check` (for CLI output and JSON): "same file",
// "not found", "another file", "not recorded", "written since", or
// "follows the reference".
const char* relocation_check_text(RelocationCheck check);

}  // namespace vml
