// The PC: its processor, memory, system and clock, and keeping it awake.
#pragma once

#include <ctime>
#include <optional>
#include <string>

namespace vml::platform {

// How many logical cores the CPU has (Python's os.cpu_count()), at least 1.
unsigned logical_cores();

// Whether the CPU and the system run x86-64-v3 code (AVX, AVX2, BMI1, BMI2,
// F16C, FMA, LZCNT and MOVBE, the AVX registers saved by the system): Intel
// since Haswell (2013), AMD since Excavator (2015). False on other CPUs.
bool cpu_runs_x86_64_v3();

// How many bytes of memory programs can be given now without the system
// swapping, as psutil's virtual_memory().available gives it: the available
// physical memory on Windows, MemAvailable on Linux, the free and inactive
// pages on macOS. Nothing when the system does not say.
std::optional<unsigned long long> available_memory();

// How many more bytes this process can be given before the system pages or
// refuses: on Windows the smaller of the available physical memory and what
// may still be committed before the system's commit limit; elsewhere
// available_memory(). Nothing when the system does not say.
std::optional<unsigned long long> memory_headroom();

// How many bytes of physical memory the PC has, or nothing when the system
// does not say.
std::optional<unsigned long long> total_memory();

// The local time of `time` (seconds since 1970), for the log's timestamps.
std::tm local_time(std::time_t time);

// The system, as the Python app's log names it: on Windows Python's
// platform.platform() form, such as "Windows-11-10.0.26300-SP0"; elsewhere
// the kernel's name, release and machine, such as "Linux-6.8.0-x86_64".
std::string system_description();

// The processor, as Python's platform.processor() names it: on Windows the
// PROCESSOR_IDENTIFIER Windows sets, such as "Intel64 Family 6 Model 198
// Stepping 2, GenuineIntel"; elsewhere the machine, such as "x86_64".
std::string processor_description();

// The CPU's model as its maker names it, such as "Intel(R) Core(TM) Ultra 9
// 285K" (Windows' ProcessorNameString, macOS's machdep.cpu.brand_string,
// Linux's "model name"); processor_description where the system does not say.
std::string cpu_model_name();

#ifdef __APPLE__
// The Mac's chip, whose GPU it is, such as "Apple M1 Pro"; empty if macOS
// does not say.
std::string chip_name();
#endif

// Holds (`awake`) or releases Windows' "system required" request, which
// keeps the PC from going to sleep while a run takes hours; the screen may
// still turn off (the Python app's power.keep_system_awake). The request is
// the calling thread's, and ends with it at the latest. On macOS a power
// assertion against idle sleep (the process's), which also keeps App Nap
// off. False where nothing was done: Linux, or the system refused.
bool keep_system_awake(bool awake);

}  // namespace vml::platform
