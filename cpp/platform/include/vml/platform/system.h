// What the app asks of the system it runs on: folders, the PATH, the
// environment, the CPU and the GPUs.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace vml::platform {

// The user's home folder, as Python's Path.home() finds it: USERPROFILE on
// Windows, HOME elsewhere.
std::filesystem::path home_directory();

// `secret` encrypted for the user signed in to this PC (Windows' DPAPI): only
// that user, on this PC, can read it back (reveal_for_user), so a copy of
// what holds it (a backup, a copied profile) does not carry the secret.
// Nothing where the system has no such protection (macOS and Linux, for now)
// or it fails.
std::optional<std::string> protect_for_user(std::string_view secret);

// What protect_for_user encrypted, or nothing where it cannot be read back
// (another user's or another PC's, damaged, or no such protection here).
std::optional<std::string> reveal_for_user(std::string_view protected_bytes);

// This program's own file, to start it again (for work done in a process
// of its own).
std::filesystem::path executable_path();

// Makes a crash end this process at once, without the system's dialog
// waiting on the user's screen (Windows), for a process whose crash its
// parent reports.
void crash_quietly();

// From now on, a crash of this process (an access violation, an abort) is
// written to the end of `file` before the process ends: what happened, where
// (module and offset), the thread, and the calling stack, as modules and
// offsets (the Python app's faulthandler). False when the file cannot be
// opened.
bool report_crashes_to(const std::filesystem::path& file);

// Ends this process at once with `exit_code`, without unloading its
// libraries: for a process one of whose threads may hold a driver's locks
// forever, which a normal exit could wait on.
[[noreturn]] void end_process_now(int exit_code);

// This process's id.
int process_id();

// Whether a process with id `pid` is running, as psutil's pid_exists says:
// one that runs but may not be looked at counts, and so does 0.
bool process_running(int pid);

// Whether the file `path` is open elsewhere in a way that keeps it from
// being replaced (Windows: opened without leave to delete it, as
// std::ifstream opens a file), so that it may be once closed. False for a
// file read-only, one not the user's to change, or none there; and on other
// systems, which replace a file open elsewhere.
bool open_elsewhere(const std::filesystem::path& path);

// Closes a handle a library gave this process to pass on, such as the Vulkan
// engine's GPU memory exported for a decoder to import: a HANDLE on Windows,
// a file descriptor elsewhere.
void close_native_handle(void* handle);

// An environment variable's value, or nothing when it is not set.
std::optional<std::string> environment_variable(std::string_view name);
// Sets an environment variable for this process and the programs it starts
// from now on; an empty value removes it. Only while no other thread runs (as
// the process starts, or in a test): elsewhere than on Windows, a change beside
// another thread's program start or getenv may make them read freed memory.
void set_environment_variable(std::string_view name, const std::string& value);

// The environment's variables whose names start with `prefix` (on Windows in
// any case), as NAME=value, sorted.
std::vector<std::string> environment_starting_with(std::string_view prefix);

// A program's file name on this system: "ffmpeg.exe" on Windows, "ffmpeg"
// elsewhere.
std::string executable_name(std::string_view name);

// A shared library's file name on this system: "libvmaf.dll" on Windows,
// "libvmaf.so" on Linux, "libvmaf.dylib" on macOS, for "libvmaf".
std::string shared_library_name(std::string_view name);

// The program `name` as Python's shutil.which finds it: in the current
// folder and then each folder on the PATH on Windows (with PATHEXT's
// extensions), on the PATH elsewhere. Nothing when it is not found.
std::optional<std::filesystem::path> find_on_path(std::string_view name);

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

// A file's time (last_write_time's) on the system clock, converted exactly:
// the same file time always gives the same system time, as an index that
// compares a file's time with the one it recorded needs.
std::chrono::system_clock::time_point system_time(std::filesystem::file_time_type time);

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

// The HDR state of a monitor, with nothing for what Windows does not say.
struct DisplayHdrInfo {
    std::string device_name;
    std::optional<bool> hdr_supported;
    std::optional<bool> hdr_enabled;
    std::optional<int> bits_per_color_channel;
    // Windows' SDR content brightness: the white SDR is shown at while HDR
    // is on.
    std::optional<double> sdr_white_nits;
    bool operator==(const DisplayHdrInfo&) const = default;
};

// The HDR state of the monitor nearest `window` (a native window handle),
// as Windows' display configuration says it (the Python app's
// display_hdr.py); all unknown elsewhere, or when a driver does not say.
// Only read: nothing about the display is changed.
DisplayHdrInfo query_display_hdr(void* window);

// A macOS display's HDR state from its NSScreen's
// maximumPotentialExtendedDynamicRangeColorComponentValue: the EDR headroom,
// in multiples of SDR white. macOS shows PQ through EDR on any display that
// has headroom (an XDR panel, an external display with HDR on, and SDR panels
// with brightness to spare), mapping it into that headroom as its own players
// do: above 1, HDR is on; 1 or less, off (whether the display could show HDR
// is not known then); anything else, unknown. SDR white is not known: macOS
// keeps SDR at its reference white.
DisplayHdrInfo display_hdr_from_edr(double potential_headroom, std::string device_name);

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

// The PCI vendor IDs of the GPU makers the app knows. AMD's GPUs report
// either of its two.
inline constexpr unsigned nvidia_pci_vendor = 0x10DE;
inline constexpr unsigned intel_pci_vendor = 0x8086;
inline constexpr unsigned amd_pci_vendors[] = {0x1002, 0x1022};

// The PCI vendor IDs of the hardware GPUs DirectX lists (Windows only; empty
// elsewhere). With
// VML_GPU_VENDOR set to nvidia, intel or amd, only that maker's, as on a PC
// with no other: for testing one maker's route on a PC that has several
// (CUDA_VISIBLE_DEVICES and VK_LOADER_DRIVERS_DISABLE hide the others from
// CUDA and Vulkan).
std::vector<unsigned> gpu_vendor_ids();
// Whether this system lists its GPUs in gpu_vendor_ids: Windows does; on
// macOS and Linux the list is empty whatever GPU there is.
bool lists_gpus();
// Whether a file picker is told to keep a path picked through a link as
// picked: macOS's panel (and Qt's own on Linux) otherwise gives the file the
// link points to. Not on Windows, where being told would make a picked .lnk
// shortcut come back as the shortcut itself, and a path through a junction
// is kept as picked anyway.
bool file_pickers_keep_links();
// DirectX's number for the GPU that Video Compare decodes and draws on: 0,
// the first, unless VML_GPU_VENDOR names another maker's; nothing when it
// names a maker with no GPU here (as with no GPU, none to draw on).
std::optional<unsigned> first_gpu_adapter();
// A hardware GPU as DirectX lists it: its adapter number, its maker's PCI
// vendor ID and its name ("AMD Radeon(TM) Graphics").
struct GpuAdapter {
    unsigned index = 0;
    unsigned vendor_id = 0;
    std::string name;
    // Windows' locally unique identifier of the adapter (its LUID's 8 bytes
    // as they are in memory), which CUDA also reports for its GPUs; 0 where
    // it is not known.
    std::uint64_t luid = 0;
};
// The hardware GPUs DirectX lists, in its order, as gpu_vendor_ids lists them
// (only VML_GPU_VENDOR's maker's when it is set), but for Windows' Basic
// Render Driver. None on other systems.
std::vector<GpuAdapter> gpu_adapters();
// The codecs, as FFmpeg names them (h264, hevc, vp9, av1, vc1, mpeg2video),
// for which the GPU that FFmpeg's D3D11VA decoding uses (adapter `adapter`,
// or D3D11's default adapter, which FFmpeg takes when given none) offers one
// of the decoder profiles FFmpeg decodes them with. Nothing where that cannot
// be known: other systems, or no D3D11 video device.
std::optional<std::set<std::string>> d3d11va_codecs(std::optional<unsigned> adapter);

// What tells this PC's GPUs and their drivers apart, read without loading
// Vulkan or CUDA, for the GPU checks whose passes are kept between starts
// (gpu_checks.h): any change to them makes the checks run again.
struct GpuDriverFacts {
    // One line for each hardware GPU, in the system's order: its name, PCI
    // IDs and driver version (macOS: the system's build, whose drivers it is).
    std::vector<std::string> gpus;
    // The JSON manifests the Vulkan loader reads, of its drivers and of the
    // layers it loads unasked; each names a library (gpu_checks.cpp).
    std::vector<std::filesystem::path> vulkan_manifests;
    // Other driver files the checks load, where present: the Vulkan loader,
    // NVIDIA's CUDA driver.
    std::vector<std::filesystem::path> driver_files;
};
// Nothing where they cannot be told (Linux, or no hardware GPU listed, as in
// a remote session): the checks then run at every start.
std::optional<GpuDriverFacts> gpu_driver_facts();

// When a file was last written, in nanoseconds since 1970 (Python's
// st_mtime_ns), or nothing when it cannot be read.
std::optional<long long> modified_ns(const std::filesystem::path& file);

// Whether `path` is on a network drive (a mapped drive or a share's
// \\server\share path on Windows; a volume macOS does not call local):
// SQLite's write-ahead log needs memory shared on one computer, and is not
// used there (saved_index.cpp). False where it cannot be told.
bool on_network_drive(const std::filesystem::path& path);

// The whole of a file, in one read, as Python's read_bytes() reads it, or
// nothing when it cannot be read. Read byte by byte through a stream, a 20 MB
// picture of a 4K frame took 64 ms rather than 15.
std::optional<std::string> read_file(const std::filesystem::path& path);

// A file name in the form the system compares names in: on Windows, whose
// file systems ignore case, in lower case (every language's letters); on
// macOS, whose file systems ignore how an accent is written, composed (NFC).
// Elsewhere, as it is.
std::string name_as_compared(std::string_view name);

// A name in the form a person types it: on macOS, whose file systems keep or
// give names decomposed (NFD: "e" and its accent apart), composed (NFC);
// elsewhere, as it is. Text that is not UTF-8 is kept as it is.
std::string composed_as_typed(std::string_view name);

// A path as UTF-8 text, and back; the app keeps paths as UTF-8.
std::string path_text(const std::filesystem::path& path);
std::filesystem::path path_from_text(std::string_view utf8);

// A path pasted from the file manager, without the quotes Windows Explorer's
// "Copy as path" puts around it (a pair; no Windows name holds a quote).
// Elsewhere a quote is a name's own: `text` as it is.
std::string_view pasted_path(std::string_view text);
// Whether `text` is a Windows device path (\\?\, \\.\ or \??\ at its start,
// with either slash), which Windows takes as it is written. Never elsewhere.
bool is_device_path(std::string_view text);

// `path` made absolute, from the working folder, as the window gives its
// videos: a video's path is recorded and read again from other folders (the
// saved scores' context.json, which the window's Saved Results reads). Links
// are not followed and ".." is kept, as Python's path.absolute() keeps them.
// `path` as it is where it cannot be made absolute.
std::filesystem::path absolute_path(const std::filesystem::path& path);

// An existing file's path as a library that opens files with fopen() needs
// it (libvmaf): on Windows in the ANSI code page, or, for a name with
// letters the code page lacks, as its short 8.3 path, where the drive keeps
// those; nothing when neither names it. Elsewhere, the path itself.
std::optional<std::string> fopen_path(const std::filesystem::path& path);

// Opens a file to read its bytes with the C library (fread), any name it
// has, from byte `offset` on (past 2 GB too); nothing when it cannot be
// opened or has no such byte.
std::FILE* open_for_reading(const std::filesystem::path& path, std::int64_t offset = 0);

}  // namespace vml::platform
