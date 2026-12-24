// The instruction sets the CPU metrics' vector code is written for, one source file for each (ssimulacra2_avx2.cpp,
// butteraugli_neon.cpp, ...).
#pragma once

namespace vml {

enum class SimdLevel { sse2, avx2, avx512, neon };

// Whether this CPU and operating system run code for `level`. avx2 stands for x86-64-v3 (FMA included); avx512 for that
// and AVX-512 F, VL, DQ, BW and CD.
bool cpu_runs(SimdLevel level);

// The fastest level this CPU runs.
SimdLevel best_simd_level();

// Whether the code for `level` rounds a multiply-add once (all but SSE2's, which has no such instruction).
constexpr bool fuses_multiply_adds(SimdLevel level) { return level != SimdLevel::sse2; }

}  // namespace vml
