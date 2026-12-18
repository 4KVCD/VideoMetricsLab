// CSV batch list parser for `compare --batch` (maps test videos to references
// so one process compares all pairs).
#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace vml::cli {

// One row from a batch CSV: a test video path (or glob) paired with its reference.
struct BatchRow {
    std::size_t line = 0;  // 1-based line number in the CSV file.
    std::filesystem::path reference;
    std::string test;
    std::string sequence;  // Value of the `sequence` column, or empty if absent.
    // Extra CSV columns keyed by lowercased header name (forwarded to --scores-csv).
    std::map<std::string, std::string> text;
};

// All batch rows sharing the same reference video, in file order.
struct BatchGroup {
    std::filesystem::path reference;
    std::vector<BatchRow> rows;
};

// Parses batch CSV `text` (loaded from `name` in `folder`). Requires `reference`
// and `test` columns (case-insensitive); resolves relative paths against `folder`
// and groups rows by canonicalized reference in first-seen order. Throws
// std::runtime_error naming `name` on malformed input.
std::vector<BatchGroup> read_batch_file(std::string_view text, const std::filesystem::path& folder,
                                        const std::string& name);

}  // namespace vml::cli
