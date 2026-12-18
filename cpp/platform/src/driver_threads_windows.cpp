#include "vml/platform/driver_threads.h"

#include "text_windows.h"  // Must precede Windows headers.

#include <processsnapshot.h>
#include <psapi.h>
#include <winternl.h>

#include <algorithm>
#include <cwctype>
#include <string>

namespace vml::platform {

namespace {

// Returns true if thread start address `start` belongs to a DLL loaded from
// Windows' DriverStore. Uses VirtualQuery + GetMappedFileNameW instead of
// GetModuleHandleEx to avoid acquiring the loader lock (which a stalled driver
// thread might already hold).
bool in_a_driver(void* start) {
    MEMORY_BASIC_INFORMATION memory{};
    wchar_t file[1024];
    if (VirtualQuery(start, &memory, sizeof memory) == 0) {
        return false;
    }
    const DWORD length = GetMappedFileNameW(GetCurrentProcess(), memory.AllocationBase, file, static_cast<DWORD>(std::size(file)));
    std::wstring path(file, length);
    std::transform(path.begin(), path.end(), path.begin(), [](wchar_t letter) { return static_cast<wchar_t>(std::towlower(letter)); });
    return path.find(L"\\driverstore\\filerepository\\") != std::wstring::npos;
}

bool raise(DWORD thread_id) {
    const HANDLE thread = OpenThread(THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION, FALSE, thread_id);
    if (thread == nullptr) {
        return false;  // Thread already exited.
    }
    constexpr auto start_address = static_cast<THREADINFOCLASS>(9);  // ThreadQuerySetWin32StartAddress
    void* start = nullptr;
    const bool raised = GetProcessIdOfThread(thread) == GetCurrentProcessId() &&  // Guard against recycled TID.
                        GetThreadPriority(thread) < THREAD_PRIORITY_NORMAL &&
                        NT_SUCCESS(NtQueryInformationThread(thread, start_address, &start, sizeof start, nullptr)) &&
                        in_a_driver(start) && SetThreadPriority(thread, THREAD_PRIORITY_NORMAL) != 0;
    CloseHandle(thread);
    return raised;
}

}  // namespace

int raise_driver_threads() {
    // Snapshot only this process's threads via PssCaptureSnapshot (0.2-7 ms vs
    // 150-470 ms for a system-wide Toolhelp32 snapshot under load).
    HPSS snapshot = nullptr;
    if (PssCaptureSnapshot(GetCurrentProcess(), PSS_CAPTURE_THREADS, 0, &snapshot) != ERROR_SUCCESS) {
        return 0;
    }
    int raised = 0;
    HPSSWALK walk = nullptr;
    if (PssWalkMarkerCreate(nullptr, &walk) == ERROR_SUCCESS) {
        PSS_THREAD_ENTRY thread;
        while (PssWalkSnapshot(snapshot, PSS_WALK_THREADS, walk, &thread, sizeof thread) == ERROR_SUCCESS) {
            raised += raise(thread.ThreadId) ? 1 : 0;
        }
        PssWalkMarkerFree(walk);
    }
    PssFreeSnapshot(GetCurrentProcess(), snapshot);
    return raised;
}

}  // namespace vml::platform
