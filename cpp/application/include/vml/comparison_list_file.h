// A comparison list as a file (.comparison.json, docs/COMPARISON_LIST.md):
// what is compared and how it is measured, entry by entry, so that the
// command line's --list compares exactly what was saved. Where and with
// what it runs (threads, GPUs, decoders, Vship's build, CPU or GPU for each
// metric) is not in it: the program that runs the list says that, so a list
// made on one computer runs on another.
#pragma once

#include <filesystem>
#include <nlohmann/json.hpp>
#include <stdexcept>

#include "vml/comparison_list.h"

namespace vml {

// A list file that cannot be read, or says something the app cannot
// compare: what, in a sentence.
struct ComparisonListError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// `list` in its file form (format comparison-list-1, led by document_head's
// keys); its paths as they are (the caller makes them absolute). Throws std::logic_error for a list the planners never make (a
// variant whose entry is not before it in the list).
nlohmann::ordered_json comparison_list_json(const ComparisonList& list);

// The list `json` says, a path not absolute taken from `folder` (the file's).
// Each entry starts from `run_options` and `backends`, where and with what
// the reading program runs, the file's fields laid over them. Throws
// ComparisonListError saying what is wrong.
ComparisonList comparison_list_from(const nlohmann::json& json, const std::filesystem::path& folder,
                                    const VmafOptions& run_options, const PerceptualBackends& backends);

// Every path `list` names (the reference, each entry's path and the file it
// decodes, and the entries its variants are of) made absolute
// (platform::absolute_path), so that the file runs from any folder.
void make_paths_absolute(ComparisonList& list);

// `list`, as the window shows it, made what its file can hold and what
// --list reads back as the same comparison: place_variants_after_entries,
// then each entry read back from the file form as the reader makes it (a
// variant's path again from its link), and one that comes back another
// (made by no builder: an imported run's row) left out with its variants.
// The caller makes its paths absolute first (make_paths_absolute). Throws
// ComparisonListError where the reader refuses the list, saying why.
LeftOutOfList prepare_list_for_saving(ComparisonList& list);

// The list written to `file` whole (write_file_whole), or read from it as
// comparison_list_from does. Both throw ComparisonListError saying why.
void write_comparison_list(const std::filesystem::path& file, const ComparisonList& list);
ComparisonList read_comparison_list(const std::filesystem::path& file, const VmafOptions& run_options,
                                    const PerceptualBackends& backends);

}  // namespace vml
