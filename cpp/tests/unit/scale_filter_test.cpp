// The decoders' CPU scaler (native/scale/scale_filter.h) against the plain
// form of its arithmetic below, the one it was checked against FFmpeg in: a
// sample at a time, every tap's read clamped to the picture. The scaler
// reads each row once, pads it instead, and sums along rows; its pictures
// must not change.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "scale/scale_bands.h"
#include "scale/scale_filter.h"

namespace {

int16_t reference_row_sum(int64_t sum, bool ten_bit) {
    const int64_t value = sum >> (ten_bit ? 9 : 7);
    return static_cast<int16_t>(value < 32767 ? value : 32767);
}

template <typename Value>
int reference_column_sample(const int16_t* weights, int taps, Value value, bool ten_bit, bool simd, bool unsigned_sum) {
    if (ten_bit) {
        int result;
        if (taps == 1) {
            result = (value(0) + 16) >> 5;
        } else if (unsigned_sum) {
            int64_t sum = 1 << 16;
            for (int k = 0; k < taps; k++) sum += static_cast<int64_t>(static_cast<uint16_t>(value(k))) * weights[k];
            result = static_cast<int>(std::clamp<int64_t>(sum >> 17, 0, 1023));
        } else {
            int sum = 1 << 16;
            for (int k = 0; k < taps; k++) sum += value(k) * weights[k];
            result = sum >> 17;
        }
        return std::clamp(result, 0, 1023);
    }
    int result;
    if (taps == 1) {
        result = (value(0) + 64) >> 7;
    } else if (simd) {
        int16_t sum = static_cast<int16_t>((((taps - 1) << 3) + 64) >> 4);
        for (int k = 0; k < taps; k++) sum = static_cast<int16_t>(sum + ((weights[k] * value(k)) >> 16));
        result = sum >> 3;
    } else {
        int sum = 64 << 12;
        for (int k = 0; k < taps; k++) sum += value(k) * weights[k];
        result = sum >> 19;
    }
    return std::clamp(result, 0, 255);
}

// The two vertical rounding modes use identical horizontal sums.
std::vector<int16_t> reference_rows(const uint8_t* in, size_t pitch, size_t step, bool in_wide, int in_shift,
                                    int widen, int w, int h, const Filter& fh, int ow) {
    const bool ten_bit = in_wide || widen != WIDEN_NONE;
    std::vector<int16_t> rows(static_cast<size_t>(ow) * h);
    for (int y = 0; y < h; y++) {
        const uint8_t* row = in + y * pitch;
        for (int x = 0; x < ow; x++) {
            const int16_t* weight = fh.weights.data() + static_cast<size_t>(x) * fh.taps;
            int64_t sum = 0;
            for (int k = 0; k < fh.taps; k++) {
                const int at = std::min(fh.starts[x] + k, w - 1);
                int sample;
                if (in_wide) {
                    uint16_t wide;
                    std::memcpy(&wide, row + at * step, 2);
                    sample = wide >> in_shift;
                } else {
                    sample = row[at * step];
                    if (widen != WIDEN_NONE) sample = (sample << 2) | (widen == WIDEN_REPEAT ? sample >> 6 : 0);
                }
                sum += static_cast<int64_t>(sample) * weight[k];
            }
            rows[static_cast<size_t>(y) * ow + x] = reference_row_sum(sum, ten_bit);
        }
    }
    return rows;
}

void reference_columns(const std::vector<int16_t>& rows, int h, const Filter& fv, PlaneRounding rounding,
                       bool ten_bit, uint8_t* out, int ow, int oh) {
    for (int y = 0; y < oh; y++) {
        const int16_t* weight = fv.weights.data() + static_cast<size_t>(y) * fv.taps;
        for (int x = 0; x < ow; x++) {
            auto value = [&](int k) {
                return static_cast<int>(rows[static_cast<size_t>(std::min(fv.starts[y] + k, h - 1)) * ow + x]);
            };
            const bool simd = y < rounding.simd_rows, tail = simd && rounding.arm64 && x >= ow - ow % 8;
            const int sample = reference_column_sample(weight, fv.taps, value, ten_bit, simd && !rounding.arm64, tail);
            const size_t i = static_cast<size_t>(y) * ow + x;
            if (ten_bit) {
                const auto wide = static_cast<uint16_t>(sample);
                std::memcpy(out + 2 * i, &wide, 2);
            } else {
                out[i] = static_cast<uint8_t>(sample);
            }
        }
    }
}

// Sizes up and down, by one direction alone, the same size, pictures
// smaller than a filter's taps, and the scale check's sizes.
constexpr int sizes[][4] = {{96, 64, 150, 100}, {96, 64, 52, 34}, {96, 64, 40, 26}, {7, 5, 13, 9},
                            {13, 9, 7, 5},      {3, 3, 9, 7},     {64, 48, 64, 24}, {64, 48, 20, 48},
                            {200, 120, 33, 20}, {41, 37, 150, 130}, {5, 4, 2, 2},   {9, 9, 9, 9}};

}  // namespace

// Every scaler, 8-bit samples as they are, widened both ways, and 16-bit
// ones with and without the shift; planar and interleaved (chroma) rows;
// each FFmpeg build's rounding (8-bit: x86's SIMD rows and none, as its C
// code rounds; 10-bit: the C code's and arm64's, which must differ somewhere).
TEST(ScaleFilter, ScalesAsThePlainArithmetic) {
    std::mt19937 random(7);
    bool roundings_differ = false;
    for (const auto& [w, h, ow, oh] : sizes) {
        for (int scaler = SCALER_BILINEAR; scaler <= SCALER_SPLINE; ++scaler) {
            const Filter fh = plane_filter(w, ow, scaler, false), fv = plane_filter(h, oh, scaler, true);
            ASSERT_GT(fh.taps, 0);
            ASSERT_GT(fv.taps, 0);
            for (int mode = 0; mode < 5; ++mode) {
                const bool wide = mode >= 3;
                const int widen = mode == 1 ? WIDEN_SHIFT : mode == 2 ? WIDEN_REPEAT : WIDEN_NONE;
                const int in_shift = mode == 4 ? 6 : 0;
                const bool ten_bit = wide || widen != WIDEN_NONE;
                for (const bool interleaved : {false, true}) {
                    const size_t step = (wide ? 2 : 1) * (interleaved ? 2 : 1);
                    std::vector<uint8_t> in(static_cast<size_t>(w) * h * step);
                    for (size_t i = 0; i < in.size(); i += 2) {
                        const auto value = static_cast<uint16_t>(wide ? (random() % 1024) << in_shift : random());
                        std::memcpy(&in[i], &value, std::min<size_t>(2, in.size() - i));
                    }
                    const size_t out_bytes = static_cast<size_t>(ow) * oh * (ten_bit ? 2 : 1);
                    // The builds that round otherwise at this depth.
                    const Rounding builds[2] = {ten_bit ? ROUNDING_C : ROUNDING_X86,
                                                ten_bit ? ROUNDING_ARM64 : ROUNDING_C};
                    const auto rows = reference_rows(in.data(), w * step, step, wide, in_shift, widen, w, h, fh, ow);
                    std::vector<uint8_t> first;
                    for (const Rounding build : builds) {
                        const PlaneRounding rounding = plane_rounding(build, oh, false);
                        std::vector<uint8_t> theirs(out_bytes);
                        reference_columns(rows, h, fv, rounding, ten_bit, theirs.data(), ow, oh);
                        // Leave no byte already correct if a scaler omits a write.
                        auto ours = theirs;
                        for (auto& byte : ours) byte ^= 0xff;
                        auto banded = ours;
                        ScaleScratch scratch;
                        scale_plane(in.data(), w * step, step, wide, in_shift, widen, w, h, fh, fv, rounding,
                                    ours.data(), ow, oh, 0, scratch);
                        ASSERT_EQ(ours, theirs) << w << "x" << h << " to " << ow << "x" << oh << ", scaler " << scaler
                                                << ", mode " << mode << ", interleaved " << interleaved << ", build "
                                                << build;
                        // In 3 bands, each with its own scratch, as the decoders' threads scale.
                        for (int band = 0; band < 3; ++band) {
                            ScaleScratch own;
                            scale_rows(in.data(), w * step, step, wide, in_shift, widen, w, h, fh, fv, rounding,
                                       banded.data(), ow, band_start(oh, 3, band), band_start(oh, 3, band + 1), 0,
                                       own);
                        }
                        ASSERT_EQ(banded, theirs) << w << "x" << h << " to " << ow << "x" << oh << " in bands";
                        if (ten_bit && build == ROUNDING_ARM64) roundings_differ |= ours != first;
                        first = std::move(ours);
                    }
                }
            }
        }
    }
    EXPECT_TRUE(roundings_differ) << "no picture had a negative row-pass sample in arm64's tail";
}
