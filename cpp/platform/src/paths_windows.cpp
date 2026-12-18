// Windows path conversion, PATH lookup, file metadata, and disk flush helpers.
#include "vml/platform/paths.h"

#include "text_windows.h"  // Must precede Windows headers.

#include <algorithm>
#include <cwctype>
#include <vector>

#include "vml/platform/this_process.h"

namespace vml::platform {

std::filesystem::path home_directory() {
    if (const std::optional<std::string> profile = environment_variable("USERPROFILE")) {
        return path_from_text(*profile);
    }
    const std::string drive = environment_variable("HOMEDRIVE").value_or("");
    return path_from_text(drive + environment_variable("HOMEPATH").value_or(""));
}

std::string executable_name(std::string_view name) { return std::string(name) + ".exe"; }

std::string shared_library_name(std::string_view name) { return std::string(name) + ".dll"; }

std::optional<std::filesystem::path> find_on_path(std::string_view name) {
    // Build extension list from PATHEXT unless `name` already ends with a PATHEXT extension.
    std::vector<std::wstring> extensions;
    std::wstring wanted = widen(name);
    std::wstring lowered = wanted;
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](wchar_t c) { return std::towlower(c); });
    const std::wstring pathext = widen(environment_variable("PATHEXT").value_or(".COM;.EXE;.BAT;.CMD"));
    bool has_extension = false;
    for (std::size_t start = 0; start <= pathext.size();) {
        const std::size_t end = std::min(pathext.find(L';', start), pathext.size());
        std::wstring extension = pathext.substr(start, end - start);
        std::transform(extension.begin(), extension.end(), extension.begin(),
                       [](wchar_t c) { return std::towlower(c); });
        if (!extension.empty()) {
            extensions.push_back(extension);
            if (lowered.size() > extension.size() && lowered.ends_with(extension)) {
                has_extension = true;
            }
        }
        start = end + 1;
    }
    if (has_extension) {
        extensions.assign(1, L"");
    }
    // Search PATH only (never cwd) so an untrusted ffmpeg.exe in a Downloads folder is not picked up.
    std::vector<std::filesystem::path> folders;
    const std::wstring path = widen(environment_variable("PATH").value_or(""));
    for (std::size_t start = 0; start <= path.size();) {
        const std::size_t end = std::min(path.find(L';', start), path.size());
        if (end > start) {
            folders.emplace_back(path.substr(start, end - start));
        }
        start = end + 1;
    }
    for (const std::filesystem::path& folder : folders) {
        for (const std::wstring& extension : extensions) {
            std::filesystem::path candidate = folder / (wanted + extension);
            std::error_code error;
            if (std::filesystem::is_regular_file(candidate, error)) {
                return candidate;
            }
        }
    }
    return std::nullopt;
}

bool file_pickers_keep_links() { return false; }

std::optional<long long> modified_ns(const std::filesystem::path& file) {
    WIN32_FILE_ATTRIBUTE_DATA attributes{};
    if (!GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &attributes)) {
        return std::nullopt;
    }
    long long since_1601 = (static_cast<long long>(attributes.ftLastWriteTime.dwHighDateTime) << 32) |
                           attributes.ftLastWriteTime.dwLowDateTime;
    // GetFileAttributesExW returns a symlink's own timestamp; follow symlinks to
    // match POSIX stat() behavior.
    std::error_code error;
    if ((attributes.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 && std::filesystem::is_symlink(file, error)) {
        since_1601 = std::filesystem::last_write_time(file, error).time_since_epoch().count();
        if (error) {
            return std::nullopt;
        }
    }
    // Convert 100 ns ticks since 1601-01-01 (FILETIME epoch) to nanoseconds since 1970-01-01.
    return (since_1601 - 116444736000000000LL) * 100;
}

bool on_network_drive(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::path whole = std::filesystem::absolute(path, error);
    const std::wstring text = (error ? path : whole).wstring();
    if (text.starts_with(LR"(\\)") && !text.starts_with(LR"(\\?\)") && !text.starts_with(LR"(\\.\)")) {
        return true;  // \\server\share
    }
    std::wstring volume(MAX_PATH + 1, L'\0');
    if (!GetVolumePathNameW(text.c_str(), volume.data(), static_cast<DWORD>(volume.size()))) {
        return false;
    }
    return GetDriveTypeW(volume.c_str()) == DRIVE_REMOTE;
}

bool open_elsewhere(const std::filesystem::path& path) {
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_READONLY) != 0) {
        return false;
    }
    // Probe DELETE access while allowing all sharing modes: fails with
    // ERROR_SHARING_VIOLATION only if another handle is open without FILE_SHARE_DELETE.
    const HANDLE probe = CreateFileW(path.c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (probe != INVALID_HANDLE_VALUE) {
        CloseHandle(probe);
        return false;
    }
    return GetLastError() == ERROR_SHARING_VIOLATION;
}

std::error_code flush_to_disk(const std::filesystem::path& file) {
    const HANDLE handle =
        CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    DWORD error = ERROR_SUCCESS;
    if (handle == INVALID_HANDLE_VALUE) {
        error = GetLastError();
    } else {
        // Flush all buffered writes for this file across all handles and the drive cache.
        error = FlushFileBuffers(handle) ? ERROR_SUCCESS : GetLastError();
        CloseHandle(handle);
    }
    return {static_cast<int>(error), std::system_category()};
}

bool disk_failed(const std::error_code& error) {
    switch (error.value()) {
        case ERROR_DISK_FULL:
        case ERROR_HANDLE_DISK_FULL:
        case ERROR_DISK_QUOTA_EXCEEDED:
        case ERROR_WRITE_FAULT:
        case ERROR_IO_DEVICE:
        case ERROR_CRC:
        case ERROR_DISK_OPERATION_FAILED:
        case ERROR_LOST_WRITEBEHIND_DATA:
        case ERROR_DEV_NOT_EXIST:
        case ERROR_NO_SUCH_DEVICE:
        case ERROR_DEVICE_NOT_CONNECTED:
        case ERROR_DEVICE_REMOVED:
            return true;
        default:
            return false;
    }
}

std::string path_text(const std::filesystem::path& path) { return narrow(path.native()); }

std::string composed_as_typed(std::string_view name) { return std::string(name); }

std::string name_as_compared(std::string_view name) {
    std::wstring wide = widen(name);
    CharLowerBuffW(wide.data(), static_cast<DWORD>(wide.size()));
    return narrow(wide);
}

std::filesystem::path path_from_text(std::string_view utf8) { return std::filesystem::path(widen(utf8)); }

std::string_view pasted_path(std::string_view text) {
    if (text.size() >= 2 && text.front() == '"' && text.back() == '"') {
        return text.substr(1, text.size() - 2);
    }
    return text;
}

bool is_device_path(std::string_view text) {
    const auto separator = [](char c) { return c == '\\' || c == '/'; };
    return text.size() >= 4 && separator(text[0]) && separator(text[3]) &&
           ((separator(text[1]) && (text[2] == '?' || text[2] == '.')) || (text[1] == '?' && text[2] == '?'));
}

std::FILE* open_for_reading(const std::filesystem::path& path, std::int64_t offset) {
    std::FILE* file = nullptr;
    if (_wfopen_s(&file, path.c_str(), L"rb") != 0) {
        return nullptr;
    }
    if (offset != 0 && _fseeki64(file, offset, SEEK_SET) != 0) {
        std::fclose(file);
        return nullptr;
    }
    return file;
}

std::optional<std::string> fopen_path(const std::filesystem::path& path) {
    // Encodes `name` in the active ANSI code page if lossless.
    const auto in_code_page = [](const std::wstring& name) -> std::optional<std::string> {
        if (name.empty()) {
            return std::string();
        }
        // When Windows' UTF-8 system locale is enabled (CP_UTF8), WideCharToMultiByte
        // rejects WC_NO_BEST_FIT_CHARS and non-null lpUsedDefaultChar.
        const bool utf8 = GetACP() == CP_UTF8;
        const DWORD flags = utf8 ? 0 : WC_NO_BEST_FIT_CHARS;
        BOOL lost = FALSE;
        const int bytes = WideCharToMultiByte(CP_ACP, flags, name.data(), static_cast<int>(name.size()), nullptr, 0,
                                              nullptr, utf8 ? nullptr : &lost);
        if (bytes <= 0 || lost) {
            return std::nullopt;
        }
        std::string text(static_cast<std::size_t>(bytes), '\0');
        WideCharToMultiByte(CP_ACP, flags, name.data(), static_cast<int>(name.size()), text.data(), bytes, nullptr,
                            nullptr);
        return text;
    };
    if (std::optional<std::string> text = in_code_page(path.native())) {
        return text;
    }
    std::wstring short_name(32768, L'\0');
    const DWORD length = GetShortPathNameW(path.c_str(), short_name.data(), static_cast<DWORD>(short_name.size()));
    if (length == 0 || length >= short_name.size()) {
        return std::nullopt;
    }
    short_name.resize(length);
    return in_code_page(short_name);
}

}  // namespace vml::platform
