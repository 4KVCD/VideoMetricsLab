// SSIMULACRA2's kernels for 64-bit Arm CPUs, Apple's among them (ssimulacra2_kernels.h).
#include "simd_neon.h"
#include "ssimulacra2_simd4.h"

namespace vml::ssimulacra2_kernels {
namespace {

Floats inverse_cube_root_guess(Floats x) {
    const int32x4_t bits = vreinterpretq_s32_f32(x);
    const int32x4_t guess = vmlsq_n_s32(vdupq_n_s32(kGuessExponentBias), vshrq_n_s32(bits, 23), kGuessExponentThird);
    return vreinterpretq_f32_s32(vbicq_s32(guess, vreinterpretq_s32_u32(vceqzq_s32(bits))));
}

// One of the three recursive filters along a row, four outputs at once.
struct FourOutputs {
    float32x4_t input[4];
    float32x4_t by_previous, by_before_previous;
    float32x4_t last;  // the last four outputs; the next ones are made from lanes 2 and 3

    FourOutputs(int k, const RowState& state)
        : input{vld1q_f32(kInput[k][0]), vld1q_f32(kInput[k][1]), vld1q_f32(kInput[k][2]), vld1q_f32(kInput[k][3])},
          by_previous(vld1q_f32(kPrevious[k])),
          by_before_previous(vld1q_f32(kBeforePrevious[k])),
          last(vsetq_lane_f32(state.before_previous[k], vdupq_n_f32(state.previous[k]), 2)) {}

    float32x4_t step(float32x4_t inputs) {
        float32x4_t out = vmulq_laneq_f32(input[0], inputs, 0);
        out = vfmaq_laneq_f32(out, input[1], inputs, 1);
        out = vfmaq_laneq_f32(out, input[2], inputs, 2);
        out = vfmaq_laneq_f32(out, input[3], inputs, 3);
        out = vfmaq_laneq_f32(out, by_before_previous, last, 2);
        out = vfmaq_laneq_f32(out, by_previous, last, 3);
        last = out;
        return out;
    }

    void save(int k, RowState& state) const {
        state.previous[k] = vgetq_lane_f32(last, 3);
        state.before_previous[k] = vgetq_lane_f32(last, 2);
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
            const float32x4_t inputs = vaddq_f32(vld1q_f32(in + n - kRadius - 1), vld1q_f32(in + n + kRadius - 1));
            const float32x4_t out0 = filter0.step(inputs);
            const float32x4_t out1 = filter1.step(inputs);
            const float32x4_t out2 = filter2.step(inputs);
            vst1q_f32(out + n, vaddq_f32(out0, vaddq_f32(out1, out2)));
        }
        filter0.save(0, state);
        filter1.save(1, state);
        filter2.save(2, state);
    }
    blur_pixels(in, out, width, n, width, state, scalar_multiply_add);
}

// One of the three recursive filters down four columns.
struct ColumnFilter {
    float32x4_t previous, before_previous;

    float32x4_t step(int k, float32x4_t sum) {
        const float32x4_t from_before = vnegq_f32(vfmaq_n_f32(before_previous, previous, kColumnPrevious[k]));
        const float32x4_t out = vfmaq_n_f32(from_before, sum, kColumnInput[k]);
        before_previous = previous;
        previous = out;
        return out;
    }
};

// The three filters down four columns. `state`: their rows of outputs, `count` floats apart.
struct FourColumns {
    ColumnFilter filter0, filter1, filter2;

    FourColumns(const float* state, std::size_t count)
        : filter0{vld1q_f32(state), vld1q_f32(state + count)},
          filter1{vld1q_f32(state + 2 * count), vld1q_f32(state + 3 * count)},
          filter2{vld1q_f32(state + 4 * count), vld1q_f32(state + 5 * count)} {}

    float32x4_t step(float32x4_t sum) {
        const float32x4_t out0 = filter0.step(0, sum);
        const float32x4_t out1 = filter1.step(1, sum);
        const float32x4_t out2 = filter2.step(2, sum);
        return vaddq_f32(out0, vaddq_f32(out1, out2));
    }

    void save(float* state, std::size_t count) const {
        vst1q_f32(state, filter0.previous);
        vst1q_f32(state + count, filter0.before_previous);
        vst1q_f32(state + 2 * count, filter1.previous);
        vst1q_f32(state + 3 * count, filter1.before_previous);
        vst1q_f32(state + 4 * count, filter2.previous);
        vst1q_f32(state + 5 * count, filter2.before_previous);
    }
};

// Sixteen columns side by side: each step of a filter waits for the one before, and the CPU makes the other columns'
// meanwhile.
void blur_column_steps(const float* const* tops, const float* const* bottoms, float* state, float* const* outs,
                       std::size_t steps, std::size_t count) {
    for (std::size_t i = 0; i < count; i += 16) {
        FourColumns columns[4] = {{state + i, count}, {state + i + 4, count}, {state + i + 8, count},
                                  {state + i + 12, count}};
        for (std::size_t k = 0; k < steps; ++k) {
            for (std::size_t j = 0; j < 4; ++j) {
                const std::size_t x = i + 4 * j;
                const float32x4_t below = vld1q_f32(bottoms[k] + x);
                const float32x4_t sum = tops[k] ? vaddq_f32(vld1q_f32(tops[k] + x), below) : below;
                const float32x4_t out = columns[j].step(sum);
                if (outs[k])
                    vst1q_f32(outs[k] + x, out);
            }
        }
        for (std::size_t j = 0; j < 4; ++j)
            columns[j].save(state + i + 4 * j, count);
    }
}

}  // namespace

constinit const Kernels neon_kernels = four_lane_kernels;

}  // namespace vml::ssimulacra2_kernels
