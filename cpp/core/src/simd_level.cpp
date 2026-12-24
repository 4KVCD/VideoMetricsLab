// Never compiled with options for a newer CPU: this code runs on every CPU, to choose among them.
#include "simd_level.h"

#include "vml/platform/machine.h"

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace vml {

#if defined(_M_X64) || defined(__x86_64__)

namespace {

// Whether the CPU has AVX-512 F, DQ, CD, BW and VL, and the operating system saves its registers.
bool has_avx512() {
#if defined(_MSC_VER)
    int regs[4];  // EAX, EBX, ECX, EDX
    __cpuidex(regs, 7, 0);
    constexpr unsigned needed = 1u << 16 | 1u << 17 | 1u << 28 | 1u << 30 | 1u << 31;  // F, DQ, CD, BW, VL
    if ((static_cast<unsigned>(regs[1]) & needed) != needed)
        return false;
    constexpr unsigned long long saved = 0xE6;  // XMM, YMM and the three parts of the AVX-512 registers
    return (_xgetbv(0) & saved) == saved;
#else
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512cd") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
#endif
}

}  // namespace

bool cpu_runs(SimdLevel level) {
    static const bool avx2 = platform::cpu_runs_x86_64_v3();
    static const bool avx512 = avx2 && has_avx512();
    switch (level) {
    case SimdLevel::sse2:
        return true;
    case SimdLevel::avx2:
        return avx2;
    case SimdLevel::avx512:
        return avx512;
    default:
        return false;
    }
}

SimdLevel best_simd_level() {
    if (cpu_runs(SimdLevel::avx512))
        return SimdLevel::avx512;
    return cpu_runs(SimdLevel::avx2) ? SimdLevel::avx2 : SimdLevel::sse2;
}

#else

bool cpu_runs(SimdLevel level) { return level == SimdLevel::neon; }

SimdLevel best_simd_level() { return SimdLevel::neon; }

#endif

}  // namespace vml
