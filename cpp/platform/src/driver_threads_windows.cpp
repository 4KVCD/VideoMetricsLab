#include "vml/platform/driver_threads.h"

#include "text_windows.h"  // first of the system's: it sets <windows.h> up

#include <processsnapshot.h>
#include <psapi.h>
#include <winternl.h>

#include <algorithm>
#include <cwctype>
#include <string>

namespace vml::platform {

namespace {

// Whether `start`, where a thread began, is in a display driver's file: one
// loaded from Windows' store of drivers. Found without the loader's lock
// (which GetModuleHandleEx takes), as a driver's thread may hold it.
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
        return false;  // it has ended meanwhile
    }
    constexpr auto start_address = static_cast<THREADINFOCLASS>(9);  // ThreadQuerySetWin32StartAddress
    void* start = nullptr;
    const bool raised = GetProcessIdOfThread(thread) == GetCurrentProcessId() &&  // not an ended one's id, used again
                        GetThreadPriority(thread) < THREAD_PRIORITY_NORMAL &&
                        NT_SUCCESS(NtQueryInformationThread(thread, start_address, &start, sizeof start, nullptr)) &&
                        in_a_driver(start) && SetThreadPriority(thread, THREAD_PRIORITY_NORMAL) != 0;
    CloseHandle(thread);
    return raised;
}

}  // namespace

int raise_driver_threads() {
    // A snapshot of this process's threads: the list of the whole system's
    // (Toolhelp32) takes 150 to 470 ms on a busy PC, this 0.2 to 7.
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
