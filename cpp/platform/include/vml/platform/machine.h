// System hardware, memory, OS/CPU identification, local time, and sleep prevention.
#pragma once

#include <ctime>
#include <optional>
#include <string>

namespace vml::platform {

// Returns the number of logical CPU cores (at least 1).
unsigned logical_cores();

// Returns the number of physical CPU cores (each may run two threads), or 0 if unknown.
unsigned physical_cores();

// Returns true if the CPU and OS support x86-64-v3 (AVX, AVX2, BMI1, BMI2,
// F16C, FMA, LZCNT, MOVBE, with OS AVX state saving; Intel Haswell+ / AMD
// Excavator+). Always false on non-x86_64 architectures.
bool cpu_runs_x86_64_v3();

// Returns immediately available RAM in bytes (matching psutil's
// virtual_memory().available: ullAvailPhys on Windows, MemAvailable on Linux,
// free + inactive pages on macOS), or std::nullopt if unavailable.
std::optional<unsigned long long> available_memory();

// Returns how many more bytes this process can allocate before paging or
// hitting the OS commit limit: min(ullAvailPhys, ullAvailPageFile) on Windows,
// available_memory() elsewhere, or std::nullopt if unavailable.
std::optional<unsigned long long> memory_headroom();

// Returns total physical RAM in bytes, or std::nullopt if unavailable.
std::optional<unsigned long long> total_memory();

// Thread-safe conversion of Unix timestamp `time` to local calendar time for log timestamps.
std::tm local_time(std::time_t time);

// OS description for logs: "Windows-11-10.0.26300-SP0" (matching Python's
// platform.platform()) on Windows, or "<sysname>-<release>-<machine>" on POSIX.
std::string system_description();

// Processor identifier (matching Python's platform.processor()): Windows'
// PROCESSOR_IDENTIFIER env var, or uname().machine on POSIX.
std::string processor_description();

// Human-readable CPU model string (e.g. "Intel(R) Core(TM) Ultra 9 285K") from
// Windows' ProcessorNameString, macOS's machdep.cpu.brand_string, or Linux's
// /proc/cpuinfo; falls back to processor_description() if unavailable.
std::string cpu_model_name();

#ifdef __APPLE__
// Apple Silicon / Mac CPU brand string (e.g. "Apple M1 Pro"), or empty if unavailable.
std::string chip_name();
inline constexpr bool has_video_toolbox = true;
#else
inline constexpr bool has_video_toolbox = false;
#endif

// Acquires (`awake = true`) or releases a system-sleep prevention request so
// long scoring runs do not suspend the PC (the display may still sleep).
// Per-thread on Windows (ES_SYSTEM_REQUIRED); process-wide reference-counted
// IOPMAssertion on macOS (also prevents App Nap). Returns false on Linux or failure.
bool keep_system_awake(bool awake);

}  // namespace vml::platform
