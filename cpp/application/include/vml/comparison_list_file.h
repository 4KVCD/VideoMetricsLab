// Serialization for portable comparison lists (`.comparison.json`; see
// docs/COMPARISON_LIST.md). Stores what is compared and how it is measured,
// while leaving hardware/runtime choices (threads, GPU, decoders, Vship build)
// to the machine running the list.
#pragma once

#include <filesystem>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "vml/comparison_list.h"

namespace vml {

// Thrown when a comparison list file cannot be read or contains unsupported settings.
struct ComparisonListError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Serializes `list` as format `comparison-list-1` (paths kept as-is; callers
// should call make_paths_absolute first). Throws std::logic_error if a variant
// appears before its primary entry.
nlohmann::ordered_json comparison_list_json(const ComparisonList& list);

// Parses `json` into a ComparisonList, resolving relative paths against
// `folder` and applying local `run_options` as defaults. Throws
// ComparisonListError on invalid or unsupported input.
ComparisonList comparison_list_from(const nlohmann::json& json, const std::filesystem::path& folder,
                                    const VmafOptions& run_options);

// Converts all paths in `list` (reference, entries, media paths, and variant
// links) to absolute paths via platform::absolute_path.
void make_paths_absolute(ComparisonList& list);

struct PreparedList {
    LeftOutOfList omitted;
    std::string text;  // Exact validated document, empty if no entry survived.
};

// Normalizes `list` (via place_variants_after_entries) and verifies each entry
// round-trips through JSON identically, excluding entries that do not (such as
// incompatible imported run rows) along with their variants. Expects absolute
// paths. Throws ComparisonListError if the list cannot be validated.
PreparedList prepare_list_for_saving(ComparisonList& list);

// Writes `list` atomically (write_file_whole) or reads it via
// comparison_list_from. Both throw ComparisonListError on failure.
void write_comparison_list(const std::filesystem::path& file, const std::string& text);
void write_comparison_list(const std::filesystem::path& file, const ComparisonList& list);
ComparisonList read_comparison_list(const std::filesystem::path& file, const VmafOptions& run_options);

}  // namespace vml
