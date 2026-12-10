// What the systems share of paths.h, machine.h and display.h.
#include "vml/platform/system.h"

#include <cmath>
#include <fstream>
#include <initializer_list>
#include <system_error>
#include <utility>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace vml::platform {

std::filesystem::path absolute_path(const std::filesystem::path& path) {
    if (path.is_absolute()) {
        return path;
    }
    // Under the working folder, as Python's path.absolute() puts it: ".."
    // kept, which std::filesystem::absolute (GetFullPathNameW) drops, though
    // a link before it can make it another folder. A path with a drive or a
    // root but not both ("C:name", "\name") takes the working folder's.
    std::error_code error;
    std::filesystem::path absolute = path.has_root_name() || path.has_root_directory()
                                         ? std::filesystem::absolute(path, error)
                                         : std::filesystem::current_path(error) / path;
    return error ? path : absolute;
}

std::optional<FileStamp> file_stamp(const std::filesystem::path& file) {
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(file, error);
    const std::optional<long long> modified = modified_ns(file);
    return error || !modified ? std::nullopt : std::optional(FileStamp{size, *modified});
}

std::string file_key(const std::filesystem::path& file) {
    const std::optional<FileStamp> stamp = file_stamp(file);
    return path_text(file) + "|" +
           (stamp ? std::to_string(stamp->size) + "|" + std::to_string(stamp->modified_ns) : "not read");
}

bool cpu_runs_x86_64_v3() {
#if defined(_MSC_VER) && defined(_M_X64)
    // CPUID's feature bits (Intel's SDM, volume 2A, CPUID): register indices
    // 1 = EBX, 2 = ECX.
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuid(regs, 1);
    const unsigned leaf1 = static_cast<unsigned>(regs[2]);
    __cpuidex(regs, 7, 0);
    const unsigned leaf7 = static_cast<unsigned>(regs[1]);
    __cpuid(regs, static_cast<int>(0x80000001));
    const unsigned extended = static_cast<unsigned>(regs[2]);
    const auto has = [](unsigned value, std::initializer_list<int> bits) {
        for (const int bit : bits) {
            if ((value >> bit & 1u) == 0) return false;
        }
        return true;
    };
    // FMA, MOVBE, OSXSAVE, AVX, F16C; BMI1, AVX2, BMI2; LZCNT.
    if (!has(leaf1, {12, 22, 27, 28, 29}) || !has(leaf7, {3, 5, 8}) || !has(extended, {5})) return false;
    return (_xgetbv(0) & 6) == 6;  // the system saves the SSE and AVX registers
#elif (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    return __builtin_cpu_supports("x86-64-v3");
#else
    return false;
#endif
}

std::optional<std::string> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(path, error);
    if (!file.is_open() || error) {
        return std::nullopt;
    }
    std::string data(static_cast<std::size_t>(size), '\0');
    file.read(data.data(), static_cast<std::streamsize>(data.size()));
    data.resize(static_cast<std::size_t>(file.gcount()));  // a file cut short since its size was read
    return data;
}

DisplayHdrInfo display_hdr_from_edr(double potential_headroom, std::string device_name) {
    DisplayHdrInfo info;
    info.device_name = std::move(device_name);
    if (!std::isfinite(potential_headroom) || potential_headroom <= 0) {
        return info;
    }
    info.hdr_enabled = potential_headroom > 1.0;
    if (*info.hdr_enabled) {
        info.hdr_supported = true;
    }
    return info;
}

namespace {

// A template, so that the branch a library's clock does not take is never
// compiled: file_clock::to_sys (libstdc++, libc++), else, in Microsoft's
// library, the fixed shift between the two clocks' starts, else the time's
// age carried over from one clock's now to the other's. That last is not
// exact, the two nows being read apart: the same time read twice can come
// back a microsecond off.
template <class Clock, class Duration>
std::chrono::system_clock::time_point on_system_clock(std::chrono::time_point<Clock, Duration> time) {
    using std::chrono::system_clock;
    if constexpr (requires { Clock::to_sys(time); }) {
        return std::chrono::time_point_cast<system_clock::duration>(Clock::to_sys(time));
    } else {
#if defined(_MSVC_STL_VERSION)
        // Microsoft's file_clock counts from 1601 as Windows' file times do,
        // its system_clock from 1970: 11,644,473,600 s later. Not clock_cast,
        // which goes through utc_clock: on first use that loads the whole
        // time-zone database from ICU (and throws where icu.dll is missing)
        // for leap seconds that cancel out here.
        constexpr std::chrono::seconds from_1601_to_1970{11'644'473'600LL};
        return system_clock::time_point(
            std::chrono::duration_cast<system_clock::duration>(time.time_since_epoch() - from_1601_to_1970));
#else
        return system_clock::now() - std::chrono::duration_cast<system_clock::duration>(Clock::now() - time);
#endif
    }
}

}  // namespace

std::chrono::system_clock::time_point system_time(std::filesystem::file_time_type time) {
    return on_system_clock(time);
}

}  // namespace vml::platform
