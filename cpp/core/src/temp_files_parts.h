#pragma once
// The parts of write_file_whole, write_file_durably, rename_when_closed and
// wait_until_closed, for their tests.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <ostream>
#include <string>
#include <string_view>
#include <system_error>

namespace vml {

// Whether write_file_whole writes its file in place rather than through a
// temporary file renamed over it, from what std::filesystem::symlink_status
// said of it (`type`, `error`) and its number of hard links (`links`, for a
// regular file): only a missing file or a plain one of one link is replaced
// by a rename. A rename would make a symbolic link or a hard link a file of
// its own and cannot replace a device or a pipe. Any other answer, an error
// among them (MSVC's for NUL), is written in place too, as before.
bool written_in_place(std::filesystem::file_type type, const std::error_code& error, std::uintmax_t links);

// write_file_whole, with `wait` called before each new try of a rename
// refused while the file is open elsewhere (`attempt` from 0): it sleeps.
void write_file_whole(const std::filesystem::path& path, const std::function<void(std::ostream&)>& write,
                      const std::function<void(int attempt)>& wait);

// write_file_durably, with `flush` in place of platform::flush_to_disk.
using FlushFile = std::function<std::error_code(const std::filesystem::path&)>;
void write_file_durably(const std::filesystem::path& path, std::string_view bytes, const FlushFile& flush);

// replace_private_file, with `flush` in place of platform::flush_to_disk and
// `wait` called before each new try of the rename.
void replace_private_file(const std::filesystem::path& path, const std::function<std::string()>& contents,
                          const FlushFile& flush, const std::function<void(int attempt)>& wait);

// rename_when_closed, with `wait` called before each new try.
std::error_code rename_when_closed(const std::filesystem::path& from, const std::filesystem::path& to,
                                   const std::function<void(int attempt)>& wait);

// wait_until_closed, with `wait` called before each new look.
bool wait_until_closed(const std::filesystem::path& path, const std::function<void(int attempt)>& wait);

}  // namespace vml
