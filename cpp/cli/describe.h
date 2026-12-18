// The `describe` subcommand: emits machine-readable JSON describing all CLI
// commands, arguments, metrics, error/note codes, and JSON document schemas
// (docs/schemas/describe.schema.json) so tools do not need to parse --help.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"

namespace vml::cli {

// Metadata for one machine-readable code matching docs/RESULTS_JSON.md
// (verified by unit tests). `kind` is empty for `target` sequence why_codes.
struct CodeFact {
    std::string_view code;
    std::string_view kind;
    std::string_view where;
    std::string_view meaning;
    std::string_view in;  // Document formats that emit this code (e.g. "2, bitrate-1").
};

// Returns all codes: docs/RESULTS_JSON.md table rows first (in table order),
// followed by subcommand-specific codes (bitrate, bdrate, target, diff).
std::span<const CodeFact> code_facts();
// Number of leading entries in code_facts() that correspond to the RESULTS_JSON.md table.
std::size_t code_table_rows();

// Metadata for one CLI JSON document format (matching docs/RESULTS_JSON.md).
struct DocumentFact {
    std::string_view format;
    std::string_view written_by;
    std::string_view schema;
};
std::span<const DocumentFact> document_facts();

// Parsed sections of a subcommand's `--help` text (usage, description, and
// per-argument entries; one entry may document several related options together).
struct HelpEntry {
    std::vector<std::string> names;
    std::string value;  // Metavar such as "FILE" or "{on,off}"; empty for flags/positionals.
    std::string text;
};
struct HelpFacts {
    std::string usage;
    std::string description;
    std::vector<HelpEntry> entries;
};
HelpFacts read_help(std::string_view help);

// JSON format version tag for `describe`.
inline constexpr const char* describe_format = "describe-1";

// Builds the `describe` JSON document (document_head + commands, metrics,
// codes, documents). Omits raw full help strings in favor of structured parts.
nlohmann::ordered_json describe_json();

// Runs `describe`: prints or writes describe_json(). Returns 0 on success, 1 on write error.
int describe(const DescribeArguments& arguments);

}  // namespace vml::cli
