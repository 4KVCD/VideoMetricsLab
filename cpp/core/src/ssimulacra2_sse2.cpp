// SSIMULACRA2's kernels for every x86-64 CPU (ssimulacra2_kernels.h).
#include "simd_sse2.h"
#include "ssimulacra2_simd4.h"

namespace vml::ssimulacra2_kernels {
namespace {

// The low 32 bits of the products, for factors >= 0 (SSE2 only multiplies every other lane).
__m128i multiply_int32(__m128i a, __m128i b) {
    const __m128i even = _mm_mul_epu32(a, b);
    const __m128i odd = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    return _mm_unpacklo_epi32(_mm_shuffle_epi32(even, _MM_SHUFFLE(0, 0, 2, 0)),
                              _mm_shuffle_epi32(odd, _MM_SHUFFLE(0, 0, 2, 0)));
}

Floats inverse_cube_root_guess(Floats x) {
    const __m128i bits = _mm_castps_si128(x);
    const __m128i is_zero = _mm_cmpeq_epi32(bits, _mm_setzero_si128());
    const __m128i third = multiply_int32(_mm_srai_epi32(bits, 23), _mm_set1_epi32(kGuessExponentThird));
    return _mm_castsi128_ps(_mm_andnot_si128(is_zero, _mm_sub_epi32(_mm_set1_epi32(kGuessExponentBias), third)));
}

template <int kLane>
__m128 all_lanes(__m128 v) {
    return _mm_shuffle_ps(v, v, _MM_SHUFFLE(kLane, kLane, kLane, kLane));
}

// One of the three recursive filters along a row, four outputs at once.
struct FourOutputs {
    __m128 input[4];
    __m128 by_previous, by_before_previous;
    __m128 previous, before_previous;

    FourOutputs(int k, const RowState& state)
        : input{_mm_load_ps(kInput[k][0]), _mm_load_ps(kInput[k][1]), _mm_load_ps(kInput[k][2]),
                _mm_load_ps(kInput[k][3])},
          by_previous(_mm_load_ps(kPrevious[k])),
          by_before_previous(_mm_load_ps(kBeforePrevious[k])),
          previous(_mm_set1_ps(state.previous[k])),
          before_previous(_mm_set1_ps(state.before_previous[k])) {}

    // `in0` to `in3`: each of the four inputs in all lanes.
    __m128 step(__m128 in0, __m128 in1, __m128 in2, __m128 in3) {
        __m128 out = _mm_mul_ps(in0, input[0]);
        out = multiply_add(input[1], in1, out);
        out = multiply_add(input[2], in2, out);
        out = multiply_add(input[3], in3, out);
        out = multiply_add(by_before_previous, before_previous, out);
        out = multiply_add(by_previous, previous, out);
        before_previous = all_lanes<2>(out);
        previous = all_lanes<3>(out);
        return out;
    }

    void save(int k, RowState& state) const {
        state.previous[k] = _mm_cvtss_f32(previous);
        state.before_previous[k] = _mm_cvtss_f32(before_previous);
    }
};

void blur_row(const float* in, float* out, std::size_t row_width) {
    const auto width = static_cast<std::ptrdiff_t>(row_width);
    const auto scalar_multiply_add = [](float a, float b, float c) { return multiply_add(a, b, c); };
    RowState state;
    std::ptrdiff_t n = start_row(in, out, width, state, scalar_multiply_add);
    if (n < end_of_fours(width)) {
        FourOutputs filter0(0, state), filter1(1, state), filter2(2, state);
        for (; n < end_of_fours(width); n += 4) {
            const __m128 sum = _mm_add_ps(_mm_loadu_ps(in + n - kRadius - 1), _mm_loadu_ps(in + n + kRadius - 1));
            const __m128 in0 = all_lanes<0>(sum);
            const __m128 in1 = all_lanes<1>(sum);
            const __m128 in2 = all_lanes<2>(sum);
            const __m128 in3 = all_lanes<3>(sum);
            const __m128 out0 = filter0.step(in0, in1, in2, in3);
            const __m128 out1 = filter1.step(in0, in1, in2, in3);
            const __m128 out2 = filter2.step(in0, in1, in2, in3);
            _mm_storeu_ps(out + n, _mm_add_ps(out0, _mm_add_ps(out1, out2)));
        }
        filter0.save(0, state);
        filter1.save(1, state);
        filter2.save(2, state);
    }
    blur_pixels(in, out, width, n, width, state, scalar_multiply_add);
}

// Vectors of columns side by side: each step of a filter waits for the one before, and the CPU makes the other vector's
// meanwhile.
constexpr std::size_t kVectors = 2;

// The three recursive filters down kVectors * kLanes columns. An output takes the place of the one before the previous
// one, so a filter's two states change their roles with every step: with `swapped`, `before` holds the later output.
struct ColumnFilters {
    __m128 previous[kFilters][kVectors];
    __m128 before[kFilters][kVectors];

    // `state`: the filters' rows of outputs, `count` floats apart.
    ColumnFilters(const float* state, std::size_t count) {
        for (int k = 0; k < kFilters; ++k) {
            for (std::size_t j = 0; j < kVectors; ++j) {
                previous[k][j] = _mm_load_ps(state + 2 * k * count + j * kLanes);
                before[k][j] = _mm_load_ps(state + (2 * k + 1) * count + j * kLanes);
            }
        }
    }

    // Takes the rows' sums and replaces them by the outputs. Filter by filter, so that the compiler needs a register for
    // one weight at a time and the states can keep theirs.
    template <bool swapped>
    void step(__m128 (&sums)[kVectors]) {
        __m128(&later)[kFilters][kVectors] = swapped ? before : previous;
        __m128(&out)[kFilters][kVectors] = swapped ? previous : before;
        for (int k = 0; k < kFilters; ++k) {
            for (std::size_t j = 0; j < kVectors; ++j)
                out[k][j] = _mm_sub_ps(_mm_mul_ps(_mm_load_ps(blur_weights.column_previous[j][k]), later[k][j]), out[k][j]);
            for (std::size_t j = 0; j < kVectors; ++j)
                out[k][j] = multiply_add(_mm_load_ps(blur_weights.column_input[j][k]), sums[j], out[k][j]);
        }
        for (std::size_t j = 0; j < kVectors; ++j)
            sums[j] = _mm_add_ps(out[0][j], _mm_add_ps(out[1][j], out[2][j]));
    }

    void save(float* state, std::size_t count, bool swapped) const {
        for (int k = 0; k < kFilters; ++k) {
            for (std::size_t j = 0; j < kVectors; ++j) {
                _mm_store_ps(state + 2 * k * count + j * kLanes, swapped ? before[k][j] : previous[k][j]);
                _mm_store_ps(state + (2 * k + 1) * count + j * kLanes, swapped ? previous[k][j] : before[k][j]);
            }
        }
    }
};

void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count) {
    for (std::size_t i = 0; i < count; i += kVectors * kLanes) {
        ColumnFilters filters(state + i, count);
        const auto step = [&]<bool swapped>(std::size_t k) {
            __m128 rows[kVectors];
            for (std::size_t j = 0; j < kVectors; ++j)
                rows[j] = _mm_load_ps(bottoms[k] + i + j * kLanes);
            if (tops[k]) {
                for (std::size_t j = 0; j < kVectors; ++j)
                    rows[j] = _mm_add_ps(_mm_load_ps(tops[k] + i + j * kLanes), rows[j]);
            }
            filters.step<swapped>(rows);
            if (outs[k]) {
                for (std::size_t j = 0; j < kVectors; ++j)
                    _mm_store_ps(outs[k] + i + j * kLanes, rows[j]);
            }
        };
        std::size_t k = 0;
        for (; k + 2 <= steps; k += 2) {
            step.template operator()<false>(k);
            step.template operator()<true>(k + 1);
        }
        if (k < steps)
            step.template operator()<false>(k);
        filters.save(state + i, count, k < steps);
    }
}

}  // namespace

constinit const Kernels sse2_kernels = four_lane_kernels;

}  // namespace vml::ssimulacra2_kernels
