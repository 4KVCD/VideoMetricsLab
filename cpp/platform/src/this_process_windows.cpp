// Windows implementation of this_process.h (env vars, crash handler, process queries).
#include "vml/platform/this_process.h"

#include "text_windows.h"  // Must precede Windows headers.

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <utility>
#ifdef _MSC_VER
#include <crtdbg.h>
#endif

namespace vml::platform {

std::optional<std::string> environment_variable(std::string_view name) {
    const std::wstring wide_name = widen(name);
    const DWORD length = GetEnvironmentVariableW(wide_name.c_str(), nullptr, 0);
    if (length == 0) {
        return std::nullopt;
    }
    std::wstring value(length, L'\0');
    const DWORD written = GetEnvironmentVariableW(wide_name.c_str(), value.data(), length);
    value.resize(written);
    return narrow(value);
}

void set_environment_variable(std::string_view name, const std::string& value) {
    const std::wstring wide_name = widen(name);
    SetEnvironmentVariableW(wide_name.c_str(), value.empty() ? nullptr : widen(value).c_str());
}

std::vector<std::string> environment_starting_with(std::string_view prefix) {
    std::vector<std::string> found;
    wchar_t* const block = GetEnvironmentStringsW();
    if (block == nullptr) {
        return found;
    }
    // Environment block is NUL-separated "NAME=value" entries ending with double NUL;
    // match `prefix` case-insensitively per Windows convention.
    for (const wchar_t* entry = block; *entry != L'\0'; entry += std::wcslen(entry) + 1) {
        std::string text = narrow(entry);
        const bool matches = text.size() > prefix.size() &&
                             std::equal(prefix.begin(), prefix.end(), text.begin(), [](char wanted, char letter) {
                                 return std::toupper(static_cast<unsigned char>(wanted)) ==
                                        std::toupper(static_cast<unsigned char>(letter));
                             });
        if (matches) {
            found.push_back(std::move(text));
        }
    }
    FreeEnvironmentStringsW(block);
    std::sort(found.begin(), found.end());
    return found;
}

namespace {

// If true (set by crash_quietly()), terminate immediately after logging a crash
// instead of passing to Windows Error Reporting.
bool quiet_crashes = false;

}  // namespace

void crash_quietly() {
    quiet_crashes = true;
    SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#ifdef _MSC_VER
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);  // Suppress CRT abort() dialog.
#ifdef _DEBUG
    // Route CRT debug assertions/warnings to stderr instead of modal dialogs.
    for (const int report : {_CRT_WARN, _CRT_ERROR, _CRT_ASSERT}) {
        _CrtSetReportMode(report, _CRTDBG_MODE_FILE);
        _CrtSetReportFile(report, _CRTDBG_FILE_STDERR);
    }
#endif
#endif
}

namespace {

// Append-only crash log file handle opened by report_crashes_to().
HANDLE crash_file = INVALID_HANDLE_VALUE;

void write_crash_text(const char* text) {
    DWORD written = 0;
    WriteFile(crash_file, text, static_cast<DWORD>(std::strlen(text)), &written, nullptr);
}

// Formats `address` as "<module>+0x<offset>" (e.g. "vmaf_vulkan.dll+0x1a2b3")
// or raw hex pointer if outside any loaded module.
void describe_address(const void* address, char* out, std::size_t size) {
    HMODULE module = nullptr;
    char name[MAX_PATH] = "?";
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           static_cast<LPCSTR>(address), &module) &&
        module != nullptr) {
        GetModuleFileNameA(module, name, sizeof name);
        const char* base = std::strrchr(name, '\\');
        std::snprintf(out, size, "%s+0x%llx", base != nullptr ? base + 1 : name,
                      static_cast<unsigned long long>(static_cast<const char*>(address) -
                                                      reinterpret_cast<const char*>(module)));
    } else {
        std::snprintf(out, size, "0x%p", address);
    }
}

// Appends timestamp, `headline`, thread ID, and stack trace to `crash_file`.
// If `from` is found in the captured stack, trims handler/OS frames above it.
void report_crash(const char* headline, const void* from = nullptr) {
    SYSTEMTIME now{};
    GetLocalTime(&now);
    char line[512];
    std::snprintf(line, sizeof line, "%04u-%02u-%02u %02u:%02u:%02u %s in thread %lu\nStack:\n",
                  static_cast<unsigned>(now.wYear), static_cast<unsigned>(now.wMonth), static_cast<unsigned>(now.wDay),
                  static_cast<unsigned>(now.wHour), static_cast<unsigned>(now.wMinute),
                  static_cast<unsigned>(now.wSecond), headline, GetCurrentThreadId());
    write_crash_text(line);
    void* frames[62];
    const USHORT count = CaptureStackBackTrace(0, 62, frames, nullptr);
    USHORT first = 0;
    while (from != nullptr && first < count && frames[first] != from) {
        ++first;
    }
    if (first == count) {
        first = 0;
    }
    for (USHORT i = first; i < count; ++i) {
        char where[300];
        describe_address(frames[i], where, sizeof where);
        std::snprintf(line, sizeof line, "  %s\n", where);
        write_crash_text(line);
    }
    write_crash_text("\n");
    FlushFileBuffers(crash_file);
}

LONG WINAPI report_exception(EXCEPTION_POINTERS* exception) {
    char where[300];
    describe_address(exception->ExceptionRecord->ExceptionAddress, where, sizeof where);
    char headline[400];
    std::snprintf(headline, sizeof headline, "Fatal exception 0x%08lX at %s",
                  static_cast<unsigned long>(exception->ExceptionRecord->ExceptionCode), where);
    report_crash(headline, exception->ExceptionRecord->ExceptionAddress);
    if (quiet_crashes) {
        // Exit immediately with the exception code without invoking Windows Error Reporting.
        TerminateProcess(GetCurrentProcess(), exception->ExceptionRecord->ExceptionCode);
    }
    return EXCEPTION_CONTINUE_SEARCH;  // Proceed with normal crash termination.
}

void report_abort(int /*signal*/) { report_crash("Aborted"); }

}  // namespace

bool report_crashes_to(const std::filesystem::path& file) {
    crash_file = CreateFileW(file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (crash_file == INVALID_HANDLE_VALUE) {
        return false;
    }
    SetUnhandledExceptionFilter(report_exception);
    std::signal(SIGABRT, report_abort);
    return true;
}

void end_process_now(int exit_code) {
    TerminateProcess(GetCurrentProcess(), static_cast<UINT>(exit_code));
    std::_Exit(exit_code);  // Unreachable; satisfies [[noreturn]].
}

int process_id() { return static_cast<int>(GetCurrentProcessId()); }

bool process_running(int pid) {
    if (pid <= 0) {
        return pid == 0;  // System Idle Process.
    }
    HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    if (process == nullptr) {
        return GetLastError() == ERROR_ACCESS_DENIED;  // Process exists under higher privileges.
    }
    // Exited processes can still be opened while another handle remains open; check wait state.
    const bool running = WaitForSingleObject(process, 0) == WAIT_TIMEOUT;
    CloseHandle(process);
    return running;
}

void close_native_handle(void* handle) {
    if (handle != nullptr) {
        CloseHandle(handle);
    }
}

std::filesystem::path executable_path() {
    std::wstring path(MAX_PATH, L'\0');
    while (true) {
        const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (length < path.size()) {
            path.resize(length);
            return std::filesystem::path(path);
        }
        path.resize(path.size() * 2);  // Buffer too small; double and retry.
    }
}

}  // namespace vml::platform
