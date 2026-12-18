// Output filename template expansion (issue #33) for `--name` and path options
// (`--json`, `--scores-csv`, `--log-file`).
#pragma once

#include <ctime>
#include <optional>
#include <string>

namespace vml::cli {

// Placeholder values available for filename template expansion.
struct NameFields {
    std::optional<std::string> test;       // Test video filename stem (without extension).
    std::optional<std::string> reference;  // Reference video filename stem.
    std::string version;                   // App version (e.g. "3.2").
    std::string date;                      // Run start date (YYYYMMDD, local time).
    std::string time;                      // Run start time (HHMMSS, local time).
    std::optional<std::string> sequence;   // Batch CSV `sequence` column value.
};

// Populates run-level fields (`version`, `date`, `time`) from local time `started`.
NameFields run_fields(const std::tm& started);

// Validates a `--name` template; returns an error message for unknown fields,
// `{sequence}` without `--batch`, path separators, or unmatched braces (`{{`
// and `}}` escape literal braces), or std::nullopt if valid.
std::optional<std::string> name_template_error(const std::string& name, bool batch);

// Returns the first per-video placeholder (`{test}`, `{reference}`, or
// `{sequence}`) found in `text`, or std::nullopt if none is present.
std::optional<std::string> video_field_in(const std::string& text);

// Expands known placeholders in `text` using `fields` and unescapes `{{`/`}}`.
// Leaves unrecognized brace sequences and unset optional fields intact.
std::string expand_names(const std::string& text, const NameFields& fields);

}  // namespace vml::cli
