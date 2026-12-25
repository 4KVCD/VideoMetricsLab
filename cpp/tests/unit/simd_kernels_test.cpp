// The vector code of the SSIMULACRA2 and Butteraugli engines, for every instruction set this CPU runs: what each kernel
// makes, to the last bit. The hashes were taken when every kernel had been compared with libjxl 0.12's own code: a
// changed one is a changed score.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "butteraugli_kernels.h"
#include "simd_level.h"
#include "ssimulacra2_kernels.h"

namespace {

constexpr std::size_t kStride = 128;  // of rows up to 64 pixels, with room on both sides
constexpr std::size_t kRows = 40;
constexpr std::array<std::size_t, 5> kWidths{8, 11, 21, 37, 64};

// Rows of pixels, 64-byte aligned.
class Rows {
public:
    float* at(std::size_t y) { return rows_[y].pixels + 32; }

    void fill_with_noise() {
        std::uint32_t state = 1;
        for (Row& row : rows_) {
            for (float& pixel : row.pixels) {
                state = state * 1664525 + 1013904223;
                pixel = static_cast<float>(state >> 8) / 16777216.0f;
            }
        }
    }

private:
    struct alignas(64) Row {
        float pixels[kStride] = {};
    };
    std::vector<Row> rows_ = std::vector<Row>(kRows);
};

// 64-bit FNV-1a of the values' bits.
class Hash {
public:
    template <class T>
    void add(const T* values, std::size_t count) {
        std::vector<unsigned char> bytes(count * sizeof(T));
        std::memcpy(bytes.data(), values, bytes.size());
        for (const unsigned char byte : bytes)
            value_ = (value_ ^ byte) * 1099511628211ull;
    }
    std::uint64_t value() const { return value_; }

private:
    std::uint64_t value_ = 14695981039346656037ull;
};

std::uint64_t hash_of_ssimulacra2(const vml::ssimulacra2_kernels::Kernels& kernels) {
    Hash hash;
    for (const std::size_t width : kWidths) {
        Rows in, out;
        in.fill_with_noise();
        const std::size_t padded = (width + 15) / 16 * 16;
        const auto add_rows = [&](std::size_t first, std::size_t count) {
            for (std::size_t y = first; y < first + count; ++y)
                hash.add(out.at(y), width);
        };
        constexpr float opsin[11] = {0.3f,  0.622f, 0.078f, 0.23f,   0.692f, 0.078f,
                                     0.24f, 0.205f, 0.552f, 0.0038f, -0.156f};
        kernels.positive_xyb_row(in.at(0), in.at(1), in.at(2), opsin, out.at(0), out.at(1), out.at(2), padded);
        kernels.multiply_row(in.at(3), in.at(4), out.at(3), padded);
        const float* const blur_in[3] = {in.at(5), in.at(6), in.at(7)};
        float* const blur_out[3] = {out.at(4), out.at(5), out.at(6)};
        kernels.blur_rows(blur_in, blur_out, 3, width);
        add_rows(0, 7);

        // Twelve steps of the vertical blur, the last two of them with a row above; the first four only warm up.
        constexpr std::size_t steps = 12, first_out = 10;
        const float* tops[steps];
        const float* bottoms[steps];
        float* outs[steps];
        for (std::size_t k = 0; k < steps; ++k) {
            tops[k] = k < 10 ? nullptr : in.at(k - 10);
            bottoms[k] = in.at(k);
            outs[k] = k < 4 ? nullptr : out.at(first_out + k);
        }
        Rows state;
        kernels.blur_column_steps(tops, bottoms, state.at(0), outs, steps, 16);
        for (std::size_t k = 4; k < steps; ++k)
            hash.add(outs[k], 16);

        double sums[4] = {0.5, 0.25, 0.0, 1.0};
        kernels.add_ssim_row({in.at(0), in.at(1), in.at(2), in.at(3), in.at(4), sums}, width, 0.0009f);
        kernels.add_edge_row({in.at(5), in.at(6), in.at(7), in.at(8), sums}, width);
        hash.add(sums, 4);
    }
    return hash.value();
}

// A full set of rows blurred at once is each row blurred alone, whatever the width leaves over at the end.
void expect_sets_blur_like_single_rows(const vml::ssimulacra2_kernels::Kernels& kernels) {
    constexpr std::size_t set = vml::ssimulacra2_kernels::kBlurRows;
    Rows in, together, alone;
    in.fill_with_noise();
    const float* rows[set];
    float* outs[set];
    for (std::size_t i = 0; i < set; ++i) {
        rows[i] = in.at(i);
        outs[i] = together.at(i);
    }
    for (std::size_t width = 1; width <= 64; ++width) {
        kernels.blur_rows(rows, outs, set, width);
        for (std::size_t i = 0; i < set; ++i) {
            float* const out = alone.at(i);
            kernels.blur_rows(&rows[i], &out, 1, width);
            ASSERT_EQ(std::memcmp(together.at(i), out, width * sizeof(float)), 0) << "row " << i << ", width " << width;
        }
    }
}

// The means of 2x2 pixels, the last column of an odd width counted twice, added in libjxl's order.
void expect_halves(const vml::ssimulacra2_kernels::Kernels& kernels) {
    Rows in, out;
    in.fill_with_noise();
    for (std::size_t width = 1; width <= 64; ++width) {
        kernels.halve_rows(in.at(0), in.at(1), width, out.at(0));
        for (std::size_t x = 0; x < (width + 1) / 2; ++x) {
            const std::size_t left = 2 * x, right = std::min(left + 1, width - 1);
            const float sum = in.at(0)[left] + in.at(0)[right] + in.at(1)[left] + in.at(1)[right];
            ASSERT_EQ(out.at(0)[x], sum * 0.25f) << "pixel " << x << ", width " << width;
        }
    }
}

std::uint64_t hash_of_butteraugli(const vml::butteraugli::Kernels& kernels) {
    constexpr float weights[17] = {0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.05f, 0.05f, 0.06f, 0.06f,
                                   0.06f, 0.06f, 0.06f, 0.07f, 0.07f, 0.07f, 0.07f, 0.08f};
    const auto stride = static_cast<std::ptrdiff_t>(kStride);
    Hash hash;
    for (const std::size_t width : kWidths) {
        Rows in, out;
        in.fill_with_noise();
        std::size_t next = 0;  // the next free row of `out`
        const auto rows_out = [&](std::size_t count) {
            next += count;
            return next - count;
        };
        const float* const five[5] = {in.at(0), in.at(1), in.at(2), in.at(3), in.at(4)};
        kernels.blur_5x5(five, weights, width, out.at(rows_out(1)));
        const std::size_t xyb = rows_out(3);
        float* const xyb_rows[3] = {out.at(xyb), out.at(xyb + 1), out.at(xyb + 2)};
        kernels.opsin(five, five + 2, 255.0f, width, xyb_rows);
        for (const auto& blur : {kernels.blur_16, kernels.blur_7, kernels.blur_6, kernels.blur_3}) {
            blur.row(in.at(0), stride, weights, width, out.at(rows_out(1)));
            blur.row(in.at(5) - 16, 1, weights, width, out.at(rows_out(1)));
            const std::size_t two = rows_out(2);
            blur.two_rows(in.at(0), stride, weights, width, out.at(two), out.at(two + 1));
        }
        kernels.weighted_rows(five, weights, 5, 1.7f, width, out.at(rows_out(1)));
        // The bands are made of each other, from `xyb` on.
        const std::size_t mf = rows_out(3);
        float* const mf_rows[3] = {out.at(mf), out.at(mf + 1), out.at(mf + 2)};
        kernels.split_low(five, xyb_rows, mf_rows, width);
        const std::size_t bands = rows_out(6);
        float* const band_rows[6] = {out.at(bands),     out.at(bands + 1), out.at(bands + 2),
                                     out.at(bands + 3), out.at(bands + 4), out.at(bands + 5)};
        kernels.split_medium(xyb_rows, mf_rows, band_rows, band_rows + 2, width);
        kernels.split_high(xyb_rows, mf_rows, band_rows + 2, band_rows + 4, out.at(rows_out(1)), width);
        EXPECT_LE(next, kRows) << "the test's rows";
        for (std::size_t y = 0; y < next; ++y)
            hash.add(out.at(y), width);

        Rows sums;
        kernels.malta_differences(in.at(0), in.at(1), 5.0f, 2.0f, 3.0f, width, sums.at(0));
        kernels.add_malta(in.at(10), stride, width, sums.at(1));
        kernels.add_malta_lf(in.at(10), stride, width, sums.at(2));
        kernels.set_squared_difference(in.at(0), in.at(1), 2.0f, width, sums.at(3));
        kernels.add_squared_difference(in.at(2), in.at(3), 3.0f, width, sums.at(3));
        kernels.add_asymmetric_difference(in.at(4), in.at(5), 2.0f, 3.0f, width, sums.at(4));
        kernels.add_masking_difference(in.at(6), in.at(7), width, sums.at(4));
        kernels.fuzzy_erosion(in.at(0), in.at(3), in.at(6), width, sums.at(5));
        kernels.combine(sums.at(5), five, five + 2, 1.5f, width, sums.at(6));
        for (std::size_t y = 0; y < 7; ++y)
            hash.add(sums.at(y), width);
    }
    return hash.value();
}

struct Expected {
    const char* name;
    vml::SimdLevel level;
    std::uint64_t ssimulacra2, butteraugli;
};
// AVX2 and AVX-512 fuse the same multiply-adds, so they make the same bits.
constexpr Expected kExpected[] = {
    {"SSE2", vml::SimdLevel::sse2, 3691988046259203940ull, 8956329361495669512ull},
    {"AVX2", vml::SimdLevel::avx2, 211151828285448636ull, 12190957872341476415ull},
    {"AVX-512", vml::SimdLevel::avx512, 211151828285448636ull, 12190957872341476415ull},
    {"NEON", vml::SimdLevel::neon, 211151828285448636ull, 2003919052783651149ull},
};

TEST(SimdKernels, MakeLibjxlsBitsWithEveryInstructionSet) {
    for (const Expected& expected : kExpected) {
        if (!vml::cpu_runs(expected.level))
            continue;
        SCOPED_TRACE(expected.name);
        EXPECT_EQ(hash_of_ssimulacra2(vml::ssimulacra2_kernels::kernels_for(expected.level)), expected.ssimulacra2);
        EXPECT_EQ(hash_of_butteraugli(vml::butteraugli::kernels_for(expected.level)), expected.butteraugli);
        expect_sets_blur_like_single_rows(vml::ssimulacra2_kernels::kernels_for(expected.level));
        expect_halves(vml::ssimulacra2_kernels::kernels_for(expected.level));
    }
}

}  // namespace
