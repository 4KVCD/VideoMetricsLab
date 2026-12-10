// The PC on Windows.
#include "vml/platform/machine.h"

#include "text_windows.h"  // before the system's headers: it sets <windows.h> up

#include <algorithm>
#include <thread>

#include "vml/platform/this_process.h"

namespace vml::platform {

unsigned logical_cores() { return std::max(1u, std::thread::hardware_concurrency()); }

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
    // ullAvailPageFile: what may still be committed before the system's commit limit (a job object's memory
    // limit does not show here).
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
    // ntdll's RtlGetVersion gives the real version whatever this program's
    // manifest says (GetVersionEx gives the version the manifest names).
    using GetVersion = LONG(WINAPI*)(PRTL_OSVERSIONINFOW);
    const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    // Through void (*)(), which any function type may be cast from and to.
    const auto get_version = ntdll == nullptr ? nullptr
                                              : reinterpret_cast<GetVersion>(reinterpret_cast<void (*)()>(
                                                    GetProcAddress(ntdll, "RtlGetVersion")));
    RTL_OSVERSIONINFOEXW version{};
    version.dwOSVersionInfoSize = sizeof version;
    if (get_version == nullptr || get_version(reinterpret_cast<PRTL_OSVERSIONINFOW>(&version)) != 0) {
        return "Windows";
    }
    // Windows 11 still says 10.0, with builds from 22000.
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
    // Some makers pad the name with spaces
    text.erase(0, text.find_first_not_of(' '));
    text.erase(text.find_last_not_of(' ') + 1);
    return text.empty() ? processor_description() : text;
}

bool keep_system_awake(bool awake) {
    return SetThreadExecutionState(ES_CONTINUOUS | (awake ? ES_SYSTEM_REQUIRED : 0)) != 0;
}

}  // namespace vml::platform
