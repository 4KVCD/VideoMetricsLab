#pragma once
// Test seams for write_file_whole, write_file_durably, replace_private_file,
// rename_when_closed, and wait_until_closed.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <ostream>
#include <string>
#include <string_view>
#include <system_error>

namespace vml {

// Returns true if write_file_whole should overwrite in place rather than temp-and-rename.
// Only missing files and single-link regular files are atomically replaced; symlinks,
// multi-link files, devices, pipes, and error states (e.g., MSVC on NUL) are written in place.
bool written_in_place(std::filesystem::file_type type, const std::error_code& error, std::uintmax_t links);

// Overload of write_file_whole with an injectable retry-wait callback (`attempt` starts at 0).
void write_file_whole(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write,
                      const std::function<void(int attempt)>& wait);

// Overload of write_file_durably with an injectable disk-flush callback.
using FlushFile = std::function<std::error_code(const std::filesystem::path&)>;
void write_file_durably(const std::filesystem::path& path, std::string_view bytes, const FlushFile& flush);

// Overload of replace_private_file with injectable flush and retry-wait callbacks.
void replace_private_file(const std::filesystem::path& path, const std::function<std::string()>& contents,
                          const FlushFile& flush, const std::function<void(int attempt)>& wait);

// Overload of rename_when_closed with an injectable retry-wait callback.
std::error_code rename_when_closed(const std::filesystem::path& from, const std::filesystem::path& to,
                                   const std::function<void(int attempt)>& wait);

// Overload of wait_until_closed with an injectable retry-wait callback.
bool wait_until_closed(const std::filesystem::path& path, const std::function<void(int attempt)>& wait);

}  // namespace vml
