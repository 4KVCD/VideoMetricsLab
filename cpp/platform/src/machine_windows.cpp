// Windows machine/OS/CPU/memory queries and sleep prevention.
#include "vml/platform/machine.h"

#include "text_windows.h"  // Must precede Windows headers.

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

#include "vml/platform/this_process.h"

namespace vml::platform {

unsigned logical_cores() { return std::max(1u, std::thread::hardware_concurrency()); }

unsigned physical_cores() {
    DWORD size = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &size);  // Fails, giving the size.
    std::vector<std::byte> records(size);
    const auto record_at = [&](DWORD at) {
        return reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(records.data() + at);
    };
    if (size == 0 || !GetLogicalProcessorInformationEx(RelationProcessorCore, record_at(0), &size)) {
        return 0;
    }
    unsigned cores = 0;  // One record of its own length for each core.
    for (DWORD at = 0; at < size; at += record_at(at)->Size) {
        ++cores;
    }
    return cores;
}

std::optional<unsigned long long> available_memory() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (!GlobalMemoryStatusEx(&status)) {
        return std::nullopt;
    }
    return status.ullAvailPhys;
}

std::optional<unsigned long long> memory_headroom() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (!GlobalMemoryStatusEx(&status)) {
        return std::nullopt;
    }
    // ullAvailPageFile is remaining system-wide commit headroom (excludes per-job memory limits).
    return std::min(status.ullAvailPhys, status.ullAvailPageFile);
}

std::optional<unsigned long long> total_memory() {
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (!GlobalMemoryStatusEx(&status)) {
        return std::nullopt;
    }
    return status.ullTotalPhys;
}

std::tm local_time(std::time_t time) {
    std::tm local{};
    localtime_s(&local, &time);
    return local;
}

std::string system_description() {
    // Use ntdll's RtlGetVersion to get the true OS version regardless of app manifest
    // (GetVersionEx lies based on compatibility manifests).
    using GetVersion = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    // Cast through void (*)() to silence compiler warnings on FARPROC casts.
    const auto get_version = ntdll == nullptr ? nullptr
                                              : reinterpret_cast<GetVersion>(reinterpret_cast<void (*)()>(
                                                    GetProcAddress(ntdll, "RtlGetVersion")));
    RTL_OSVERSIONINFOEXW version{};
    version.dwOSVersionInfoSize = sizeof version;
    if (get_version == nullptr || get_version(reinterpret_cast<PRTL_OSVERSIONINFOW>(&version)) != 0) {
        return "Windows";
    }
    // Windows 11 reports major version 10 with build numbers >= 22000.
    const std::string release = version.dwMajorVersion == 10 && version.dwBuildNumber >= 22000
                                    ? "11"
                                    : std::to_string(version.dwMajorVersion);
    return "Windows-" + release + "-" + std::to_string(version.dwMajorVersion) + "." +
           std::to_string(version.dwMinorVersion) + "." + std::to_string(version.dwBuildNumber) + "-SP" +
           std::to_string(version.wServicePackMajor);
}

std::string processor_description() { return environment_variable("PROCESSOR_IDENTIFIER").value_or(""); }

std::string cpu_model_name() {
    wchar_t name[256] = {};
    DWORD size = sizeof name;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                     L"ProcessorNameString", RRF_RT_REG_SZ, nullptr, name, &size) != ERROR_SUCCESS) {
        return processor_description();
    }
    std::string text = narrow(name);
    // Trim leading/trailing spaces that some CPU vendors include in ProcessorNameString.
    text.erase(0, text.find_first_not_of(' '));
    text.erase(text.find_last_not_of(' ') + 1);
    return text.empty() ? processor_description() : text;
}

bool keep_system_awake(bool awake) {
    return SetThreadExecutionState(ES_CONTINUOUS | (awake ? ES_SYSTEM_REQUIRED : 0)) != 0;
}

}  // namespace vml::platform
