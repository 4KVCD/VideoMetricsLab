// The describe command: what the command line takes and gives, as JSON
// (docs/schemas/describe.schema.json), for a program that builds its
// commands or reads its results without parsing help text: each command
// with its arguments as its parser reads them, the metrics, the codes of
// the JSON's errors, failures, notes and reasons, and the formats of the
// JSON documents with their schemas.
#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "arguments.h"

namespace vml::cli {

// A code as docs/RESULTS_JSON.md's codes table lists it, its cells as
// there: its kind ("input", "not applicable, note", ...; empty for a
// target sequence's why_code, which has none), where it is given (the
// JSON keys, in backticks) and its meaning.
struct CodeFact {
    std::string_view code;
    std::string_view kind;
    std::string_view where;
    std::string_view meaning;
    std::string_view in;  // the document formats it is given in: "2, bitrate-1" (2: the results')
};

// Every code, the table's rows first, in its order (a test holds them to
// it), then the other commands' (bitrate, bdrate, target, diff), each with
// the document formats it is given in.
std::span<const CodeFact> code_facts();
// How many of code_facts are the table's rows.
std::size_t code_table_rows();

// A JSON document as docs/RESULTS_JSON.md's table of them lists it, its
// cells as there: its format (`2`, `"bitrate-1"`), what writes it, and its
// schema (or "none").
struct DocumentFact {
    std::string_view format;
    std::string_view written_by;
    std::string_view schema;
};
std::span<const DocumentFact> document_facts();

// A command's help as argparse lays it out, read back: its usage lines,
// its description (the paragraph after the usage), each argument's entry
// under "positional arguments:" and "options:" (its option strings or
// name, the value it takes as shown, and its text: one entry may list
// several options alike, "--cambi-on {gpu,cpu}, --ciede2000-on {gpu,cpu}"),
// and its exit codes' paragraph where it has one ("exit codes: ...").
struct HelpEntry {
    std::vector<std::string> names;
    std::string value;  // "FILE", "{on,off}"; empty for a flag or a positional
    std::string text;
};
struct HelpFacts {
    std::string usage;
    std::string description;
    std::vector<HelpEntry> entries;
    std::string exit_codes;
};
HelpFacts read_help(std::string_view help);

// describe's format.
inline constexpr const char* describe_format = "describe-1";

// The command's document: document_head (describe-1), then "commands",
// "metrics", "codes" and "documents". A command's whole help is not in it
// (`<command> --help` prints it): its parts are.
nlohmann::ordered_json describe_json();

// Runs the describe command: prints describe_json, or with `json_path`
// writes it there. Returns the exit code: 0, or 1 when the file could not
// be written.
int describe(const DescribeArguments& arguments);

}  // namespace vml::cli
