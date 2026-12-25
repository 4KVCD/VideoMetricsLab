// Reading the files the app itself wrote and will write again (settings, speeds, black bars, saved scores).
//
// A file that is there but cannot be read right now (locked by a virus scan or a backup, no access) is told apart from
// one that is missing: a caller that took it for empty would write its own few entries over everything the file holds.
// The writing side is temp_files.h.
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <string>

namespace vml {

enum class StoredState {
    missing,
    unreadable,  // there, but not opened or not read to its end: never write over it
    damaged,     // read, but not JSON (read_stored_json() alone)
    read,
};

struct StoredText {
    StoredState state = StoredState::missing;
    std::string text;  // when read
};

// Reads `path` whole, trying again for up to `patience` while it is unreadable. A folder or a device is unreadable.
StoredText read_stored_text(const std::filesystem::path& path,
                            std::chrono::milliseconds patience = std::chrono::milliseconds(0));

struct StoredJson {
    StoredState state = StoredState::missing;
    nlohmann::json content;  // when read; null otherwise
};

// Reads `path` as JSON, in Python's spelling too (python_json_readable). Never throws.
StoredJson read_stored_json(const std::filesystem::path& path);

}  // namespace vml
