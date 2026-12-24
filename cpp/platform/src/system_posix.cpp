// POSIX (Linux and macOS) implementation of system.h APIs.
#include "vml/platform/system.h"

#include "vml/platform/process.h"

#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/pwr_mgt/IOPMLib.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/mount.h>
#include <sys/param.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <thread>

extern char** environ;  // POSIX environment array (not declared in macOS headers).

namespace vml::platform {

std::optional<std::string> environment_variable(std::string_view name) {
    const char* value = std::getenv(std::string(name).c_str());
    if (value == nullptr) {
        return std::nullopt;
    }
    return std::string(value);
}

void set_environment_variable(std::string_view name, const std::string& value) {
    if (value.empty()) {
        unsetenv(std::string(name).c_str());
    } else {
        setenv(std::string(name).c_str(), value.c_str(), 1);
    }
}

std::vector<std::string> environment_starting_with(std::string_view prefix) {
    std::vector<std::string> found;
    for (char** entry = environ; *entry != nullptr; ++entry) {
        if (std::string_view(*entry).starts_with(prefix)) {
            found.emplace_back(*entry);
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}

std::filesystem::path home_directory() { return environment_variable("HOME").value_or("/"); }

std::optional<std::string> protect_for_user(std::string_view) { return std::nullopt; }

std::optional<std::string> reveal_for_user(std::string_view) { return std::nullopt; }

std::string executable_name(std::string_view name) { return std::string(name); }

std::string shared_library_name(std::string_view name) {
#ifdef __APPLE__
    return std::string(name) + ".dylib";
#else
    return std::string(name) + ".so";
#endif
}

std::optional<std::filesystem::path> find_on_path(std::string_view name) {
    const std::string path = environment_variable("PATH").value_or("");
    for (std::size_t start = 0; start <= path.size();) {
        std::size_t end = path.find(':', start);
        if (end == std::string::npos) {
            end = path.size();
        }
        if (end > start) {
            std::filesystem::path candidate = std::filesystem::path(path.substr(start, end - start)) / name;
            std::error_code error;
            if (std::filesystem::is_regular_file(candidate, error) && access(candidate.c_str(), X_OK) == 0) {
                return candidate;
            }
        }
        start = end + 1;
    }
    return std::nullopt;
}

unsigned logical_cores() {
    const unsigned cores = std::thread::hardware_concurrency();
    return cores == 0 ? 1 : cores;
}

unsigned physical_cores() {
#ifdef __APPLE__
    int cores = 0;
    std::size_t size = sizeof cores;
    return sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0) == 0 && cores > 0 ? static_cast<unsigned>(cores)
                                                                                       : 0;
#else
    // The threads of one core all name the same siblings (e.g. "0,8").
    std::set<std::string> cores;
    const std::filesystem::path cpus = "/sys/devices/system/cpu";
    for (unsigned cpu = 0; cpu < logical_cores(); ++cpu) {
        std::ifstream file(cpus / ("cpu" + std::to_string(cpu)) / "topology/thread_siblings_list");
        std::string siblings;
        if (!std::getline(file, siblings)) {
            return 0;
        }
        cores.insert(siblings);
    }
    return static_cast<unsigned>(cores.size());
#endif
}

std::optional<unsigned long long> available_memory() {
#ifdef __APPLE__
    vm_statistics64_data_t statistics{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    const kern_return_t result =
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&statistics), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (result != KERN_SUCCESS) {
        return std::nullopt;
    }
    const auto page = static_cast<unsigned long long>(sysconf(_SC_PAGESIZE));
    return (static_cast<unsigned long long>(statistics.free_count) + statistics.inactive_count) * page;
#else
    std::ifstream meminfo("/proc/meminfo");
    for (std::string line; std::getline(meminfo, line);) {
        if (line.starts_with("MemAvailable:")) {  // Format: "MemAvailable:   12345678 kB"
            return std::strtoull(line.c_str() + 13, nullptr, 10) * 1024;
        }
    }
    return std::nullopt;
#endif
}

std::optional<unsigned long long> memory_headroom() { return available_memory(); }

std::optional<unsigned long long> total_memory() {
#ifdef __APPLE__
    std::uint64_t bytes = 0;
    std::size_t size = sizeof bytes;
    if (sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) != 0) {
        return std::nullopt;
    }
    return bytes;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page = sysconf(_SC_PAGESIZE);
    if (pages <= 0 || page <= 0) {
        return std::nullopt;
    }
    return static_cast<unsigned long long>(pages) * static_cast<unsigned long long>(page);
#endif
}

std::tm local_time(std::time_t time) {
    std::tm local{};
    localtime_r(&time, &local);
    return local;
}

std::string system_description() {
    utsname name{};
    if (uname(&name) != 0) {
        return "unknown";
    }
    return std::string(name.sysname) + "-" + name.release + "-" + name.machine;
}

std::string processor_description() {
    utsname name{};
    return uname(&name) == 0 ? std::string(name.machine) : std::string();
}

#ifdef __APPLE__
std::string cpu_model_name() {
    const std::string name = chip_name();
    return name.empty() ? processor_description() : name;
}
#else
std::string cpu_model_name() {
    // Parse the first core's "model name : ..." entry.
    std::ifstream file("/proc/cpuinfo");
    std::string line;
    while (std::getline(file, line)) {
        if (line.rfind("model name", 0) == 0) {
            const std::size_t colon = line.find(':');
            const std::size_t start = colon == std::string::npos ? colon : line.find_first_not_of(' ', colon + 1);
            if (start != std::string::npos) {
                return line.substr(start);
            }
        }
    }
    return processor_description();
}
#endif

DisplayHdrInfo query_display_hdr(void* /*window*/) { return {}; }  // Unknown on POSIX; caller defaults to SDR 100 nits.

#ifdef __APPLE__
bool keep_system_awake(bool awake) {
    // Process-wide reference-counted IOPMAssertion preventing idle system sleep
    // (display may still sleep) and disabling App Nap during scoring runs.
    static std::mutex mutex;
    static int holds = 0;
    static IOPMAssertionID assertion = kIOPMNullAssertionID;
    const std::lock_guard lock(mutex);
    if (awake) {
        if (holds == 0 &&
            IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleSystemSleep, kIOPMAssertionLevelOn,
                                        CFSTR("VideoMetricsLab is calculating metrics"), &assertion) != kIOReturnSuccess) {
            assertion = kIOPMNullAssertionID;
            return false;
        }
        ++holds;
        return true;
    }
    if (holds == 0) {
        return false;
    }
    if (--holds == 0 && assertion != kIOPMNullAssertionID) {
        IOPMAssertionRelease(assertion);
        assertion = kIOPMNullAssertionID;
    }
    return true;
}
#else
bool keep_system_awake(bool /*awake*/) { return false; }
#endif

std::vector<unsigned> gpu_vendor_ids() { return {}; }

#ifdef __APPLE__
namespace {

// Reads a string sysctl value, returning "" on failure.
std::string sysctl_text(const char* name) {
    char text[256] = {};
    std::size_t size = sizeof text;
    if (sysctlbyname(name, text, &size, nullptr, 0) != 0) {
        return {};
    }
    return std::string(text, strnlen(text, sizeof text));
}

}  // namespace

std::string chip_name() { return sysctl_text("machdep.cpu.brand_string"); }
#endif

bool lists_gpus() { return false; }

bool file_pickers_keep_links() { return true; }

std::optional<unsigned> first_gpu_adapter() { return 0; }

std::vector<GpuAdapter> gpu_adapters() { return {}; }

std::optional<std::uint64_t> gpu_free_memory(std::uint64_t) { return std::nullopt; }

std::optional<std::set<std::string>> d3d11va_codecs(std::optional<unsigned>) { return std::nullopt; }

#ifdef __APPLE__
std::optional<GpuDriverFacts> gpu_driver_facts() {
    // macOS ships GPU drivers with the OS and bundles MoltenVK with the app,
    // so OS build + Mac model uniquely identify the GPU driver stack.
    const std::string build = sysctl_text("kern.osversion");
    if (build.empty()) {
        return std::nullopt;
    }
    return GpuDriverFacts{{"macOS " + build + " on " + sysctl_text("hw.model")}, {}, {}};
}
#else
std::optional<GpuDriverFacts> gpu_driver_facts() { return std::nullopt; }
#endif

std::optional<long long> modified_ns(const std::filesystem::path& file) {
    struct stat status {};
    if (stat(file.c_str(), &status) != 0) {
        return std::nullopt;
    }
#ifdef __APPLE__
    const timespec& written = status.st_mtimespec;
#else
    const timespec& written = status.st_mtim;
#endif
    return static_cast<long long>(written.tv_sec) * 1'000'000'000LL + written.tv_nsec;
}

bool on_network_drive(const std::filesystem::path& path) {
#ifdef __APPLE__
    // Walk up to the nearest existing ancestor in case `path` has not been created yet.
    std::error_code error;
    std::filesystem::path existing = std::filesystem::absolute(path, error);
    while (!existing.empty() && !std::filesystem::exists(existing, error) && existing != existing.parent_path()) {
        existing = existing.parent_path();
    }
    struct statfs volume {};
    if (existing.empty() || statfs(existing.c_str(), &volume) != 0) {
        return false;
    }
    return (volume.f_flags & MNT_LOCAL) == 0;
#else
    (void)path;
    return false;
#endif
}

void crash_quietly() {}  // POSIX crashes do not display modal dialogs.

namespace {

// File descriptor opened by report_crashes_to() for signal-safe crash logging.
int crash_file = -1;

void write_crash_text(const char* text) {
    [[maybe_unused]] const ssize_t written = write(crash_file, text, std::strlen(text));
}

// Async-signal-safe crash handler: writes signal name and backtrace, then
// re-raises the signal (with default disposition restored by SA_RESETHAND).
void report_signal(int signal_number) {
    write_crash_text(signal_number == SIGSEGV   ? "Fatal signal: segmentation fault\nStack:\n"
                     : signal_number == SIGBUS  ? "Fatal signal: bus error\nStack:\n"
                     : signal_number == SIGILL  ? "Fatal signal: illegal instruction\nStack:\n"
                     : signal_number == SIGFPE  ? "Fatal signal: arithmetic error\nStack:\n"
                                                : "Aborted\nStack:\n");
    void* frames[64];
    const int count = backtrace(frames, 64);
    backtrace_symbols_fd(frames, count, crash_file);
    write_crash_text("\n");
    raise(signal_number);  // Default handler restored via SA_RESETHAND.
}

}  // namespace

bool report_crashes_to(const std::filesystem::path& file) {
    crash_file = open(file.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (crash_file < 0) {
        return false;
    }
    // Warm up backtrace() now so libgcc/unwinder is loaded before a signal fires.
    void* warm[1];
    backtrace(warm, 1);
    struct sigaction action {};
    action.sa_handler = report_signal;
    action.sa_flags = SA_RESETHAND;
    sigemptyset(&action.sa_mask);
    for (const int signal_number : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT}) {
        sigaction(signal_number, &action, nullptr);
    }
    return true;
}

void end_process_now(int exit_code) {
    end_programs_now();  // Kill child process groups before _exit() (matches Windows Job Object close).
    _exit(exit_code);
}

int process_id() { return static_cast<int>(getpid()); }

bool process_running(int pid) {
    if (pid <= 0) {
        return pid == 0;  // Matches psutil.pid_exists(0).
    }
    return kill(pid, 0) == 0 || errno == EPERM;  // EPERM means the process exists under another user.
}

bool open_elsewhere(const std::filesystem::path& /*path*/) { return false; }

std::error_code flush_to_disk(const std::filesystem::path& file) {
    const auto why = [](int returned) {
        return returned == -1 ? std::error_code(errno, std::generic_category()) : std::error_code();
    };
    const int descriptor = open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (descriptor == -1) {
        return why(descriptor);
    }
#ifdef __APPLE__
    // On macOS, fsync() only flushes to the drive's volatile cache; F_FULLFSYNC
    // flushes to physical storage. Fall back to fsync() on volumes that do not
    // support F_FULLFSYNC (but not after a real disk failure, which a second
    // call might mask).
    std::error_code error = why(fcntl(descriptor, F_FULLFSYNC));
    if (error && !disk_failed(error)) {
        error = why(fsync(descriptor));
    }
#else
    const std::error_code error = why(fsync(descriptor));
#endif
    close(descriptor);
    return error;
}

bool disk_failed(const std::error_code& error) {
    switch (error.value()) {
        case ENOSPC:
        case EDQUOT:
        case EIO:
        case ENXIO:  // Device gone (ENODEV on macOS means "operation not supported by device").
            return true;
        default:
            return false;
    }
}

void close_native_handle(void* handle) { close(static_cast<int>(reinterpret_cast<std::intptr_t>(handle))); }

std::filesystem::path executable_path() {
#ifdef __APPLE__
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
        return {};
    }
    path.resize(std::strlen(path.c_str()));
    return std::filesystem::weakly_canonical(path);
#else
    std::error_code error;
    return std::filesystem::read_symlink("/proc/self/exe", error);
#endif
}

std::string path_text(const std::filesystem::path& path) { return path.string(); }

std::string composed_as_typed(std::string_view name) {
#ifdef __APPLE__
    // APFS/HFS+ return NFD-decomposed Unicode filenames; normalize to NFC to match typed text.
    const CFStringRef text = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(name.data()),
                                                     static_cast<CFIndex>(name.size()), kCFStringEncodingUTF8, false);
    if (text == nullptr) {
        return std::string(name);  // Not valid UTF-8; return unchanged.
    }
    const CFMutableStringRef composed = CFStringCreateMutableCopy(nullptr, 0, text);
    CFRelease(text);
    CFStringNormalize(composed, kCFStringNormalizationFormC);
    const CFRange whole = CFRangeMake(0, CFStringGetLength(composed));
    CFIndex bytes = 0;
    CFStringGetBytes(composed, whole, kCFStringEncodingUTF8, 0, false, nullptr, 0, &bytes);
    std::string result(static_cast<std::size_t>(bytes), '\0');
    CFStringGetBytes(composed, whole, kCFStringEncodingUTF8, 0, false, reinterpret_cast<UInt8*>(result.data()), bytes,
                     nullptr);
    CFRelease(composed);
    return result;
#else
    return std::string(name);
#endif
}

// Normalizes filenames for comparison: NFC on macOS, byte-exact on Linux.
std::string name_as_compared(std::string_view name) { return composed_as_typed(name); }

std::filesystem::path path_from_text(std::string_view utf8) { return std::filesystem::path(utf8); }

std::string_view pasted_path(std::string_view text) { return text; }  // Quotes are valid filename chars on POSIX.

bool is_device_path(std::string_view) { return false; }  // Windows-only concept.

std::optional<std::string> fopen_path(const std::filesystem::path& path) { return path.string(); }

std::FILE* open_for_reading(const std::filesystem::path& path, std::int64_t offset) {
    std::FILE* file = std::fopen(path.c_str(), "rb");
    if (file != nullptr && offset != 0 && fseeko(file, static_cast<off_t>(offset), SEEK_SET) != 0) {
        std::fclose(file);
        return nullptr;
    }
    return file;
}

}  // namespace vml::platform
