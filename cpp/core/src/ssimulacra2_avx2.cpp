// SSIMULACRA2's kernels for CPUs with AVX2 and FMA (ssimulacra2_kernels.h).
#include <immintrin.h>

#include "ssimulacra2_kernel_parts.h"
#include "ssimulacra2_kernels.h"

namespace vml::ssimulacra2_kernels {
namespace {

float multiply_add(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

// libjxl's CubeRootAndAdd for three vectors x >= 0: three Newton iterations for 1 / cbrt(x) from a guess made of the
// exponent, a last refinement, then x * r^2 + add. Each operation waits for the one before; the CPU makes the other two
// vectors' meanwhile.
void cube_roots_and_add(__m256 (&x)[3], __m256 add) {
    const __m256i exponent_bias = _mm256_set1_epi32(0x54800000);   // the float bits of 1.0, times 4/3
    const __m256i exponent_third = _mm256_set1_epi32(0x002AAAAA);  // 1/3 in the exponent's place
    const __m256 third = _mm256_set1_ps(1.0f / 3);
    const __m256 four_thirds = _mm256_set1_ps(4.0f / 3);
    __m256 x_third[3], r[3], r2[3];
    const auto square = [&] {
        for (int c = 0; c < 3; ++c)
            r2[c] = _mm256_mul_ps(r[c], r[c]);
    };
    for (int c = 0; c < 3; ++c) {
        x_third[c] = _mm256_mul_ps(third, x[c]);
        const __m256i bits = _mm256_castps_si256(x[c]);
        const __m256i is_zero = _mm256_cmpeq_epi32(bits, _mm256_setzero_si256());
        const __m256i guess =
            _mm256_sub_epi32(exponent_bias, _mm256_mullo_epi32(_mm256_srai_epi32(bits, 23), exponent_third));
        r[c] = _mm256_castsi256_ps(_mm256_andnot_si256(is_zero, guess));  // 0 for x = 0, against NaNs
    }
    for (int i = 0; i < 3; ++i) {
        square();
        for (int c = 0; c < 3; ++c)
            r[c] = _mm256_fnmadd_ps(x_third[c], _mm256_mul_ps(r2[c], r2[c]), _mm256_mul_ps(four_thirds, r[c]));
    }
    square();
    for (int c = 0; c < 3; ++c)
        r[c] = _mm256_fmadd_ps(third, _mm256_fnmadd_ps(x[c], _mm256_mul_ps(r2[c], r2[c]), r[c]), r[c]);
    square();
    for (int c = 0; c < 3; ++c)
        x[c] = _mm256_fmadd_ps(r2[c], x[c], add);
}

void positive_xyb_row(const float* red, const float* green, const float* blue, const float* opsin, float* x_out,
                      float* y_out, float* b_out, std::size_t count) {
    const __m256 bias = _mm256_set1_ps(opsin[9]);
    const __m256 neg_cbrt_bias = _mm256_set1_ps(opsin[10]);
    const __m256 half = _mm256_set1_ps(0.5f);
    for (std::size_t i = 0; i < count; i += 8) {
        const __m256 r = _mm256_load_ps(red + i);
        const __m256 g = _mm256_load_ps(green + i);
        const __m256 b = _mm256_load_ps(blue + i);
        // OpsinAbsorbance, then ZeroIfNegative and CubeRootAndAdd.
        const auto mixed = [&](const float* weights) {
            const __m256 with_blue = _mm256_fmadd_ps(_mm256_set1_ps(weights[2]), b, bias);
            const __m256 with_green = _mm256_fmadd_ps(_mm256_set1_ps(weights[1]), g, with_blue);
            const __m256 sum = _mm256_fmadd_ps(_mm256_set1_ps(weights[0]), r, with_green);
            return _mm256_blendv_ps(sum, _mm256_setzero_ps(), sum);  // by the sign bit: -0 -> 0
        };
        __m256 roots[3] = {mixed(opsin), mixed(opsin + 3), mixed(opsin + 6)};
        cube_roots_and_add(roots, neg_cbrt_bias);
        // StoreXYB, then MakePositiveXYB, which libjxl compiles without fused multiply-adds.
        const __m256 x = _mm256_mul_ps(half, _mm256_sub_ps(roots[0], roots[1]));
        const __m256 y = _mm256_mul_ps(half, _mm256_add_ps(roots[0], roots[1]));
        _mm256_store_ps(b_out + i, _mm256_add_ps(_mm256_sub_ps(roots[2], y), _mm256_set1_ps(0.55f)));
        _mm256_store_ps(x_out + i, _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(14.0f)), _mm256_set1_ps(0.42f)));
        _mm256_store_ps(y_out + i, _mm256_add_ps(y, _mm256_set1_ps(0.01f)));
    }
}

void multiply_row(const float* a, const float* b, float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 8) {
        _mm256_store_ps(out + i, _mm256_mul_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i)));
    }
}

// Two floats, each in all lanes of its half: row a's below, row b's above.
__m256 two_rows(float a, float b) { return _mm256_set_m128(_mm_set1_ps(b), _mm_set1_ps(a)); }

// One of the three recursive filters along two rows, four outputs of each at once.
struct FourOutputs {
    __m256 input[4];
    __m256 by_previous, by_before_previous;
    __m256 previous, before_previous;

    FourOutputs(int k, const RowState& a, const RowState& b)
        : input{_mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][0])),
                _mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][1])),
                _mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][2])),
                _mm256_broadcast_ps(reinterpret_cast<const __m128*>(kInput[k][3]))},
          by_previous(_mm256_broadcast_ps(reinterpret_cast<const __m128*>(kPrevious[k]))),
          by_before_previous(_mm256_broadcast_ps(reinterpret_cast<const __m128*>(kBeforePrevious[k]))),
          previous(two_rows(a.previous[k], b.previous[k])),
          before_previous(two_rows(a.before_previous[k], b.before_previous[k])) {}

    // `in0` to `in3`: each of the four inputs in all lanes of its row's half.
    __m256 step(__m256 in0, __m256 in1, __m256 in2, __m256 in3) {
        __m256 out = _mm256_mul_ps(in0, input[0]);
        out = _mm256_fmadd_ps(input[1], in1, out);
        out = _mm256_fmadd_ps(input[2], in2, out);
        out = _mm256_fmadd_ps(input[3], in3, out);
        out = _mm256_fmadd_ps(by_before_previous, before_previous, out);
        out = _mm256_fmadd_ps(by_previous, previous, out);
        before_previous = _mm256_permute_ps(out, 0xAA);
        previous = _mm256_permute_ps(out, 0xFF);
        return out;
    }

    void save(int k, RowState& a, RowState& b) const {
        a.previous[k] = _mm256_cvtss_f32(previous);
        a.before_previous[k] = _mm256_cvtss_f32(before_previous);
        b.previous[k] = _mm_cvtss_f32(_mm256_extractf128_ps(previous, 1));
        b.before_previous[k] = _mm_cvtss_f32(_mm256_extractf128_ps(before_previous, 1));
    }
};

void blur_rows2(const float* in_a, float* out_a, const float* in_b, float* out_b, std::size_t row_width) {
    const auto width = static_cast<std::ptrdiff_t>(row_width);
    RowState a, b;
    start_row(in_a, out_a, width, a, multiply_add);
    std::ptrdiff_t n = start_row(in_b, out_b, width, b, multiply_add);
    if (n < end_of_fours(width)) {
        FourOutputs filter0(0, a, b), filter1(1, a, b), filter2(2, a, b);
        for (; n < end_of_fours(width); n += 4) {
            const auto both = [n](const float* row_a, const float* row_b, std::ptrdiff_t at) {
                return _mm256_loadu2_m128(row_b + n + at, row_a + n + at);
            };
            const __m256 sum = _mm256_add_ps(both(in_a, in_b, -kRadius - 1), both(in_a, in_b, kRadius - 1));
            const __m256 in0 = _mm256_permute_ps(sum, 0x00);
            const __m256 in1 = _mm256_permute_ps(sum, 0x55);
            const __m256 in2 = _mm256_permute_ps(sum, 0xAA);
            const __m256 in3 = _mm256_permute_ps(sum, 0xFF);
            const __m256 out0 = filter0.step(in0, in1, in2, in3);
            const __m256 out1 = filter1.step(in0, in1, in2, in3);
            const __m256 out2 = filter2.step(in0, in1, in2, in3);
            _mm256_storeu2_m128(out_b + n, out_a + n, _mm256_add_ps(out0, _mm256_add_ps(out1, out2)));
        }
        filter0.save(0, a, b);
        filter1.save(1, a, b);
        filter2.save(2, a, b);
    }
    blur_pixels(in_a, out_a, width, n, width, a, multiply_add);
    blur_pixels(in_b, out_b, width, n, width, b, multiply_add);
}


// ---- Eight rows at once ----
// Row i in lane i of every vector. The filters are the ones above; the rows are transposed on the way in and out, 8 x 8
// pixels at a time.

void transpose(__m256 (&rows)[8]) {
    __m256 pairs[8], fours[8];
    for (int i = 0; i < 8; i += 2) {
        pairs[i] = _mm256_unpacklo_ps(rows[i], rows[i + 1]);
        pairs[i + 1] = _mm256_unpackhi_ps(rows[i], rows[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        fours[i] = _mm256_shuffle_ps(pairs[i], pairs[i + 2], 0x44);
        fours[i + 1] = _mm256_shuffle_ps(pairs[i], pairs[i + 2], 0xEE);
        fours[i + 2] = _mm256_shuffle_ps(pairs[i + 1], pairs[i + 3], 0x44);
        fours[i + 3] = _mm256_shuffle_ps(pairs[i + 1], pairs[i + 3], 0xEE);
    }
    for (int i = 0; i < 4; ++i) {
        rows[i] = _mm256_permute2f128_ps(fours[i], fours[i + 4], 0x20);
        rows[i + 4] = _mm256_permute2f128_ps(fours[i], fours[i + 4], 0x31);
    }
}

// The filters' last two outputs, in memory: there are more of them than registers.
struct EightRowsState {
    alignas(32) float previous[kFilters][8] = {};
    alignas(32) float before_previous[kFilters][8] = {};
};

// v + weight * x, without a multiplication for the weights 1 and -1. `lanes`: the weight in every lane.
constexpr int sign_if_one(float weight) { return weight == 1.0f ? 1 : weight == -1.0f ? -1 : 0; }
template <int kSignIfOne>
__m256 add_weighted(__m256 v, __m256 x, const float* lanes) {
    if constexpr (kSignIfOne == 1)
        return _mm256_add_ps(v, x);
    else if constexpr (kSignIfOne == -1)
        return _mm256_sub_ps(v, x);
    else
        return _mm256_fmadd_ps(x, _mm256_load_ps(lanes), v);
}

// Output i of the next four of filter k, from the inputs up to it and the two outputs before the four.
template <int k, int i>
__m256 output_of(const __m256* inputs, __m256 previous, __m256 before_previous) {
    const auto& weights = blur_weights.row_input[k];
    __m256 out = _mm256_mul_ps(inputs[0], _mm256_load_ps(weights[i]));
    if constexpr (i > 0)
        out = _mm256_fmadd_ps(inputs[1], _mm256_load_ps(weights[i - 1]), out);
    if constexpr (i > 1)
        out = _mm256_fmadd_ps(inputs[2], _mm256_load_ps(weights[i - 2]), out);
    if constexpr (i > 2)
        out = _mm256_fmadd_ps(inputs[3], _mm256_load_ps(weights[i - 3]), out);
    out = add_weighted<sign_if_one(kBeforePrevious[k][i])>(out, before_previous, blur_weights.row_before_previous[k][i]);
    return add_weighted<sign_if_one(kPrevious[k][i])>(out, previous, blur_weights.row_previous[k][i]);
}

// Adds filter k's next four outputs to `sums`; the first filter run (kStart) starts the sums.
template <int k, bool kStart>
void add_filter(const __m256* inputs, EightRowsState& state, __m256* sums) {
    const __m256 previous = _mm256_load_ps(state.previous[k]);
    const __m256 before_previous = _mm256_load_ps(state.before_previous[k]);
    const auto add = [sums](int i, __m256 out) { sums[i] = kStart ? out : _mm256_add_ps(out, sums[i]); };
    add(0, output_of<k, 0>(inputs, previous, before_previous));
    add(1, output_of<k, 1>(inputs, previous, before_previous));
    const __m256 out2 = output_of<k, 2>(inputs, previous, before_previous);
    add(2, out2);
    const __m256 out3 = output_of<k, 3>(inputs, previous, before_previous);
    add(3, out3);
    _mm256_store_ps(state.before_previous[k], out2);
    _mm256_store_ps(state.previous[k], out3);
}

// Four blurred pixels of every row. libjxl adds the filters as 0 + (1 + 2).
void blur_four(const __m256* inputs, EightRowsState& state, __m256* blurred) {
    add_filter<2, true>(inputs, state, blurred);
    add_filter<1, false>(inputs, state, blurred);
    add_filter<0, false>(inputs, state, blurred);
}

// Pixel x of every row; 0 outside the rows.
__m256 pixel_of_rows(const float* const* in, std::ptrdiff_t x, std::ptrdiff_t width) {
    if (x < 0 || x >= width)
        return _mm256_setzero_ps();
    return _mm256_setr_ps(in[0][x], in[1][x], in[2][x], in[3][x], in[4][x], in[5][x], in[6][x], in[7][x]);
}

__m256 input_of_rows(const float* const* in, std::ptrdiff_t n, std::ptrdiff_t width) {
    return _mm256_add_ps(pixel_of_rows(in, n - kRadius - 1, width), pixel_of_rows(in, n + kRadius - 1, width));
}

void store_pixel(float* const* out, std::ptrdiff_t n, __m256 pixels) {
    alignas(32) float values[8];
    _mm256_store_ps(values, pixels);
    for (int row = 0; row < 8; ++row)
        out[row][n] = values[row];
}

// Outputs [begin, end) one at a time, for the ends of the rows, as blur_pixel makes them for one row.
void blur_ends(const float* const* in, float* const* out, std::ptrdiff_t width, std::ptrdiff_t begin,
               std::ptrdiff_t end, EightRowsState& state) {
    for (std::ptrdiff_t n = begin; n < end; ++n) {
        const __m256 input = input_of_rows(in, n, width);
        __m256 outputs[kFilters];
        for (int k = 0; k < kFilters; ++k) {
            const __m256 previous = _mm256_load_ps(state.previous[k]);
            const __m256 before_previous = _mm256_load_ps(state.before_previous[k]);
            const __m256 from_input = _mm256_mul_ps(input, _mm256_load_ps(blur_weights.row_input[k][0]));
            const __m256 with_before =
                _mm256_fmadd_ps(_mm256_load_ps(blur_weights.row_before_previous[k][0]), before_previous, from_input);
            outputs[k] = _mm256_fmadd_ps(_mm256_load_ps(blur_weights.row_previous[k][0]), previous, with_before);
            _mm256_store_ps(state.before_previous[k], previous);
            _mm256_store_ps(state.previous[k], outputs[k]);
        }
        if (n >= 0)
            store_pixel(out, n, _mm256_add_ps(outputs[0], _mm256_add_ps(outputs[1], outputs[2])));
    }
}

void blur_rows8(const float* const* in, float* const* out, std::size_t row_width) {
    const auto width = static_cast<std::ptrdiff_t>(row_width);
    EightRowsState state;
    std::ptrdiff_t n = 8 < width ? 8 : width;
    blur_ends(in, out, width, 1 - kRadius, n, state);
    __m256 pixels[8], blurred[8];
    for (; n + 4 < end_of_fours(width); n += 8) {
        for (int row = 0; row < 8; ++row) {
            pixels[row] = _mm256_add_ps(_mm256_loadu_ps(in[row] + n - kRadius - 1),
                                        _mm256_loadu_ps(in[row] + n + kRadius - 1));
        }
        transpose(pixels);
        blur_four(pixels, state, blurred);
        blur_four(pixels + 4, state, blurred + 4);
        transpose(blurred);
        for (int row = 0; row < 8; ++row)
            _mm256_storeu_ps(out[row] + n, blurred[row]);
    }
    if (n < end_of_fours(width)) {  // four more, made together as well: one at a time they would be rounded differently
        for (int i = 0; i < 4; ++i)
            pixels[i] = input_of_rows(in, n + i, width);
        blur_four(pixels, state, blurred);
        for (int i = 0; i < 4; ++i)
            store_pixel(out, n + i, blurred[i]);
        n += 4;
    }
    blur_ends(in, out, width, n, width, state);
}

void blur_rows(const float* const* in, float* const* out, std::size_t rows, std::size_t width) {
    constexpr std::size_t kWorthEight = 6;  // from here on eight at once take less time than pairs
    if (rows >= kWorthEight) {
        const float* in8[8];
        float* out8[8];
        for (std::size_t i = 0; i < 8; ++i) {  // the last row fills up the set
            in8[i] = in[i < rows ? i : rows - 1];
            out8[i] = out[i < rows ? i : rows - 1];
        }
        blur_rows8(in8, out8, width);
        return;
    }
    for (std::size_t i = 0; i < rows; i += 2) {
        const std::size_t second = i + 1 < rows ? i + 1 : i;  // a row alone is blurred as both
        blur_rows2(in[i], out[i], in[second], out[second], width);
    }
}

// ---- Down columns ----

constexpr std::size_t kLanes = 8;
// Vectors of columns side by side: each step of a filter waits for the one before, and the CPU makes the other vector's
// meanwhile.
constexpr std::size_t kVectors = 2;

// The outputs of the three filters down one vector of columns: those of the last step and of the one before.
struct ColumnState {
    __m256 previous[kFilters];
    __m256 before_previous[kFilters];
};

// One step of the filters down vector j. The new outputs take the place of `oldest`, the ones before `previous`.
__m256 column_step(std::size_t j, __m256 input, const __m256 (&previous)[kFilters], __m256 (&oldest)[kFilters]) {
    const auto update = [&](int k) {
        const __m256 from_outputs =
            _mm256_fmsub_ps(previous[k], _mm256_load_ps(blur_weights.column_previous[j][k]), oldest[k]);
        oldest[k] = _mm256_fmadd_ps(input, _mm256_load_ps(blur_weights.column_input[j][k]), from_outputs);
    };
    update(1);
    update(2);
    update(0);
    return _mm256_add_ps(oldest[0], _mm256_add_ps(oldest[1], oldest[2]));
}

void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count) {
    for (std::size_t i = 0; i < count; i += kVectors * kLanes) {
        ColumnState columns[kVectors];
        const auto rows_of = [&](std::size_t j, int k) { return state + 2 * k * count + i + j * kLanes; };
        for (std::size_t j = 0; j < kVectors; ++j) {
            for (int k = 0; k < kFilters; ++k) {
                columns[j].previous[k] = _mm256_load_ps(rows_of(j, k));
                columns[j].before_previous[k] = _mm256_load_ps(rows_of(j, k) + count);
            }
        }
        // The two states change places with every step (kSwapped), so that none has to be moved.
        const auto step = [&]<bool kSwapped>(std::size_t row) {
            for (std::size_t j = 0; j < kVectors; ++j) {
                const std::size_t x = i + j * kLanes;
                __m256 input = _mm256_load_ps(bottoms[row] + x);
                if (tops[row])
                    input = _mm256_add_ps(input, _mm256_load_ps(tops[row] + x));
                ColumnState& column = columns[j];
                const __m256 blurred = kSwapped ? column_step(j, input, column.before_previous, column.previous)
                                                : column_step(j, input, column.previous, column.before_previous);
                if (outs[row])
                    _mm256_store_ps(outs[row] + x, blurred);
            }
        };
        std::size_t row = 0;
        for (; row + 2 <= steps; row += 2) {
            step.template operator()<false>(row);
            step.template operator()<true>(row + 1);
        }
        const bool swapped = row < steps;
        if (swapped)
            step.template operator()<false>(row);
        for (std::size_t j = 0; j < kVectors; ++j) {
            const ColumnState& column = columns[j];
            for (int k = 0; k < kFilters; ++k) {
                _mm256_store_ps(rows_of(j, k), swapped ? column.before_previous[k] : column.previous[k]);
                _mm256_store_ps(rows_of(j, k) + count, swapped ? column.previous[k] : column.before_previous[k]);
            }
        }
    }
}

void halve_rows(const float* upper, const float* lower, std::size_t in_width, float* out) {
    std::size_t x = 0;
    for (; 2 * x + 16 <= in_width; x += 8) {
        // Of a row's 16 pixels, the ones with an even and an odd place: in the order 0 1 4 5 2 3 6 7.
        const auto add_row = [x](__m256 sum, const float* row) {
            const __m256 first = _mm256_loadu_ps(row + 2 * x);
            const __m256 second = _mm256_loadu_ps(row + 2 * x + 8);
            sum = _mm256_add_ps(sum, _mm256_shuffle_ps(first, second, 0x88));
            return _mm256_add_ps(sum, _mm256_shuffle_ps(first, second, 0xDD));
        };
        const __m256 sum = add_row(add_row(_mm256_setzero_ps(), upper), lower);
        const __m256d mean = _mm256_castps_pd(_mm256_mul_ps(sum, _mm256_set1_ps(0.25f)));
        _mm256_storeu_ps(out + x, _mm256_castpd_ps(_mm256_permute4x64_pd(mean, 0xD8)));
    }
    halve_pixels(upper, lower, in_width, out, x);
}

// std::max(v, 0.0), which keeps NaN and -0: of two equal numbers, or with a NaN, the instruction gives the second.
__m256d at_least_zero(__m256d v) { return _mm256_max_pd(_mm256_setzero_pd(), v); }

__m256d fourth_power(__m256d v) {
    const __m256d square = _mm256_mul_pd(v, v);
    return _mm256_mul_pd(square, square);
}

// The sums of the maps are made one pixel after the other, as libjxl's scalar code rounds them: each addition waits for
// the one before. Made right after their terms, they wait while the CPU works on the next pixels' terms.

// The sums of an SsimRow.
struct SsimSums {
    const SsimRow& row;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324)  // The SIMD member needs padding after the row reference.
#endif
    __m128 c2;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif
    __m128d totals;

    SsimSums(const SsimRow& of, float c2_value) : row(of), c2(_mm_set1_ps(c2_value)), totals(_mm_loadu_pd(of.sums)) {}

    // Adds the first `count` of the four pixels from x on.
    void add_pixels(std::size_t x, std::size_t count) {
        const __m256d one = _mm256_set1_pd(1.0);
        const __m128 mu1 = _mm_loadu_ps(row.mean1 + x);
        const __m128 mu2 = _mm_loadu_ps(row.mean2 + x);
        const __m128 mu11 = _mm_mul_ps(mu1, mu1);
        const __m128 mu22 = _mm_mul_ps(mu2, mu2);
        const __m128 mu12 = _mm_mul_ps(mu1, mu2);
        // As libjxl: squared as floats, subtracted from 1.0 as doubles.
        const __m128 diff = _mm_sub_ps(mu1, mu2);
        const __m128 num_m = _mm256_cvtpd_ps(_mm256_sub_pd(one, _mm256_cvtps_pd(_mm_mul_ps(diff, diff))));
        const __m128 covariance = _mm_sub_ps(_mm_loadu_ps(row.product + x), mu12);
        const __m128 num_s = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(2.0f), covariance), c2);
        const __m128 variance1 = _mm_sub_ps(_mm_loadu_ps(row.square1 + x), mu11);
        const __m128 variance2 = _mm_sub_ps(_mm_loadu_ps(row.square2 + x), mu22);
        const __m128 denom_s = _mm_add_ps(_mm_add_ps(variance1, variance2), c2);
        const __m128 similarity = _mm_div_ps(_mm_mul_ps(num_m, num_s), denom_s);
        const __m256d term = at_least_zero(_mm256_sub_pd(one, _mm256_cvtps_pd(similarity)));
        const __m256d power = fourth_power(term);
        // {term, power} of pixels 0 and 2, and of pixels 1 and 3.
        const __m256d even = _mm256_unpacklo_pd(term, power);
        const __m256d odd = _mm256_unpackhi_pd(term, power);
        totals = _mm_add_pd(totals, _mm256_castpd256_pd128(even));
        if (count > 1)
            totals = _mm_add_pd(totals, _mm256_castpd256_pd128(odd));
        if (count > 2)
            totals = _mm_add_pd(totals, _mm256_extractf128_pd(even, 1));
        if (count > 3)
            totals = _mm_add_pd(totals, _mm256_extractf128_pd(odd, 1));
    }

    void save() const { _mm_storeu_pd(row.sums, totals); }
};

// The sums of an EdgeRow.
struct EdgeSums {
    const EdgeRow& row;
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324)  // The SIMD member needs padding after the row reference.
#endif
    __m256d totals;  // artifacts, detail lost, artifacts^4, detail lost^4: the sums with the middle two exchanged
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

    explicit EdgeSums(const EdgeRow& of) : row(of), totals(exchange_middle(_mm256_loadu_pd(of.sums))) {}

    static __m256d exchange_middle(__m256d v) { return _mm256_permute4x64_pd(v, 0xD8); }

    // 1 + |image - mean| of four pixels. As libjxl: the absolute difference as floats, the rest as doubles.
    static __m256d edge(const float* image, const float* mean) {
        const __m128 no_sign = _mm_castsi128_ps(_mm_set1_epi32(0x7FFFFFFF));
        const __m128 difference = _mm_sub_ps(_mm_loadu_ps(image), _mm_loadu_ps(mean));
        return _mm256_add_pd(_mm256_set1_pd(1.0), _mm256_cvtps_pd(_mm_and_ps(difference, no_sign)));
    }

    // Adds the first `count` of the four pixels from x on.
    void add_pixels(std::size_t x, std::size_t count) {
        const __m256d ratio = _mm256_div_pd(edge(row.image2 + x, row.mean2 + x), edge(row.image1 + x, row.mean1 + x));
        const __m256d d1 = _mm256_sub_pd(ratio, _mm256_set1_pd(1.0));
        const __m256d minus_d1 = _mm256_xor_pd(d1, _mm256_set1_pd(-0.0));
        // {artifact, detail lost} of pixels 0 and 2, and of pixels 1 and 3.
        const __m256d even = at_least_zero(_mm256_unpacklo_pd(d1, minus_d1));
        const __m256d odd = at_least_zero(_mm256_unpackhi_pd(d1, minus_d1));
        const __m256d even_power = fourth_power(even);
        const __m256d odd_power = fourth_power(odd);
        // A pixel's terms and their powers, in the order of `totals`.
        totals = _mm256_add_pd(totals, _mm256_insertf128_pd(even, _mm256_castpd256_pd128(even_power), 1));
        if (count > 1)
            totals = _mm256_add_pd(totals, _mm256_insertf128_pd(odd, _mm256_castpd256_pd128(odd_power), 1));
        if (count > 2)
            totals = _mm256_add_pd(totals, _mm256_permute2f128_pd(even, even_power, 0x31));
        if (count > 3)
            totals = _mm256_add_pd(totals, _mm256_permute2f128_pd(odd, odd_power, 0x31));
    }

    void save() const { _mm256_storeu_pd(row.sums, exchange_middle(totals)); }
};

void add_edge_row(const EdgeRow& row, std::size_t width) { add_row(width, EdgeSums(row)); }
void add_ssim_row(const SsimRow& row, std::size_t width, float c2) { add_row(width, SsimSums(row, c2)); }

}  // namespace

const Kernels avx2_kernels = {
    positive_xyb_row, multiply_row, blur_rows, blur_column_steps, halve_rows, add_edge_row, add_ssim_row,
};

}  // namespace vml::ssimulacra2_kernels
