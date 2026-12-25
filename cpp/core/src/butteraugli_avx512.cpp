// Butteraugli's kernels for CPUs with AVX-512 F, DQ, BW, CD and VL (butteraugli_kernels.h).
#include "simd_avx512.h"
#include "butteraugli_simd.h"

namespace vml::butteraugli {

constinit const Kernels avx512_kernels = kernels_with(blur_5x5_avx2, sum_of_cubes_avx2);

}  // namespace vml::butteraugli
