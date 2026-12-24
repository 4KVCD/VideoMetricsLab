// Li & Bovik three-component SSIM and PU21 luminance metrics.
// The two RGB48 inputs are nonlinear, full range. In particular PQ must be
// inverted on each channel BEFORE taking a weighted sum for luminance.
#include "vml/structural.h"
#include "structural_tables.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "structural.cpp"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace vml::HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;
using Size = std::size_t;
using F = hn::CappedTag<float, 8>;
using D = hn::CappedTag<double, 4>;

const char* Target() { return hwy::TargetName(HWY_TARGET); }

using structural::Tables;
using structural::Weights;

template <class Tag>
HWY_INLINE auto luminance(Tag d, const std::uint8_t* rgb, const Tables* lut, float red, float blue) {
    const hn::Rebind<std::uint16_t, Tag> du;
    const hn::RebindToSigned<Tag> di;
    hn::Vec<decltype(du)> r, g, b;
    // A decoder pipe supplies bytes, potentially unaligned. A register-sized
    // copy establishes actual 16-bit samples without a full-frame copy.
    std::uint16_t samples[3 * hn::MaxLanes(du)];
    std::memcpy(samples, rgb, 6 * hn::Lanes(du));
    hn::LoadInterleaved3(du, samples, r, g, b);
    const auto channel = [&](auto value) {
        const auto idx = hn::PromoteTo(di, value);
        return lut ? hn::GatherIndex(d, lut->pq.data(), idx) : hn::ConvertTo(d, idx);
    };
    const auto green = channel(g);
    const auto y = green + (channel(r) - green) * hn::Set(d, red) + (channel(b) - green) * hn::Set(d, blue);
    if (!lut) {
        return y * hn::Set(d, 255.0f / 65535);
    }
    const auto bits = hn::BitCast(di, hn::Max(y, hn::Set(d, 0.005f)));
    const auto index = hn::ShiftRight<13>(bits) - hn::Set(di, Tables::base);
    const auto part = hn::ConvertTo(d, hn::And(bits, hn::Set(di, 8191))) * hn::Set(d, 1.0f / 8192);
    const auto low = hn::GatherIndex(d, lut->pu.data(), index);
    const auto high = hn::GatherIndex(d, lut->pu.data() + 1, index);
    // The first interpolation interval straddles the PU21 floor. Keep
    // sub-threshold black at zero instead of interpolating across the kink.
    return hn::IfThenElseZero(hn::Gt(y, hn::Set(d, .005f)), low + (high - low) * part);
}

template <class Tag>
HWY_INLINE void convert(Tag d, const std::uint8_t* input, float* out, Size count, const Tables* lut, Weights c) {
    Size i = 0;
#if defined(__clang__)
#pragma clang loop unroll_count(3)
#endif
    for (; i + hn::Lanes(d) <= count; i += hn::Lanes(d)) {
        hn::StoreU(luminance(d, input + 6 * i, lut, c.red, c.blue), d, out + i);
    }
    const hn::CappedTag<float, 1> one;
    for (; i < count; ++i)
        out[i] = hn::GetLane(luminance(one, input + 6 * i, lut, c.red, c.blue));
}

// Preserve the original left-to-right sum, including across SIMD widths.
template <class Tag>
HWY_INLINE double add(Tag d, double total, hn::Vec<Tag> v, Size n) {
    double lanes[4];
    hn::StoreU(v, d, lanes);
    for (Size i = 0; i < n; ++i)
        total += lanes[i];
    return total;
}

template <class Tag, class Vec>
HWY_INLINE double squared_error(Tag d, double error, Vec a, Vec b) {
    const auto diff = hn::PromoteTo(d, a) - hn::PromoteTo(d, b);
    return add(d, error, diff * diff, hn::Lanes(d));
}

template <class Floats, class Doubles>
double psnr_only(Floats f, Doubles d, const std::uint8_t* a, const std::uint8_t* b, Size count, const Tables& tables,
                 Weights c) {
    Size i = 0;
    double error = 0;
    if constexpr (hn::MaxLanes(f) > 1) {
        const hn::Half<Floats> half;
        for (; i + hn::Lanes(f) <= count; i += hn::Lanes(f)) {
            const auto l = luminance(f, a + 6 * i, &tables, c.red, c.blue);
            const auto r = luminance(f, b + 6 * i, &tables, c.red, c.blue);
            error = squared_error(d, error, hn::LowerHalf(half, l), hn::LowerHalf(half, r));
            error = squared_error(d, error, hn::UpperHalf(half, l), hn::UpperHalf(half, r));
        }
    }
    const hn::CappedTag<float, 1> one;
    for (; i < count; ++i) {
        const double l = hn::GetLane(luminance(one, a + 6 * i, &tables, c.red, c.blue));
        const double r = hn::GetLane(luminance(one, b + 6 * i, &tables, c.red, c.blue));
        error += (l - r) * (l - r);
    }
    return error;
}

template <class Tag>
HWY_INLINE auto sobel(Tag d, const float* top, const float* center, const float* bottom) {
    const auto load = [&](const float* p) { return hn::LoadU(d, p); };
    const auto diag1 = load(bottom + 1) - load(top - 1);
    const auto diag2 = load(top + 1) - load(bottom - 1);
    const auto gx = diag1 + diag2 + hn::Set(d, 2) * (load(center + 1) - load(center - 1));
    const auto gy = diag1 - diag2 + hn::Set(d, 2) * (load(bottom) - load(top));
    return gx * gx + gy * gy;
}

template <class Tag>
float max_gradient(Tag d, const std::uint8_t* rgb, Weights weights, float* image, Size w, Size h) {
    auto peak = hn::Zero(d);
    for (Size y = 0; y < h; ++y) {
        convert(d, rgb + 6 * y * w, image + (y % 3) * w, w, nullptr, weights);
        if (y < 2)
            continue;
        const auto* top = image + ((y - 2) % 3) * w;
        const auto* middle = image + ((y - 1) % 3) * w;
        const auto* bottom = image + (y % 3) * w;
        for (Size x = 1; x + 1 < w; x += hn::Lanes(d)) {
            const auto valid = hn::FirstN(d, std::min(hn::Lanes(d), w - 1 - x));
            peak = hn::Max(peak, hn::IfThenElseZero(valid, sobel(d, top + x, middle + x, bottom + x)));
        }
    }
    return hn::ReduceMax(d, peak);
}

// Symmetric 11x11 Gaussian (sigma 1.5), valid windows. Each pair of output rows shares twelve
// rows of four moments (a, b, aÃ‚Â² + bÃ‚Â², ab). The first scale supplies both SSIMs.
template <class Tag, class Load>
HWY_INLINE auto gaussian(Tag d, Load load) {
    auto sum = hn::Set(d, .26601172486179436) * load(5);
    constexpr double weight[] = {.00102838008447911, .007598758135239184, .03600077212843083, .10936068950970002,
                                 .2130055377112537};
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (int i = 0; i < 5; ++i)
        sum = sum + hn::Set(d, weight[i]) * (load(i) + load(10 - i));
    return sum;
}

struct Means {
    double ssim, cs;
};
// At the first HDR scale, convert directly into two alternating rows.
// A consumed pair of rows yields one row of the next level.
struct Input {
    const std::uint8_t *a, *b;
    const Tables* tables;
    Weights weights;
    double* error;
    int matrix, test_matrix;
};

void downsample(const float* top, const float* bottom, float* out, Size w) {
    for (Size x = 0; x < w / 2; ++x) {
        out[x] = ((top[2 * x] + top[2 * x + 1]) + (bottom[2 * x] + bottom[2 * x + 1])) * .25f;
    }
}

constexpr Size strip = structural_strip_rows;  // multiple of the 16-row decimation period
Size row_stride(Size width) { return (width + 7) / 8 * 8 + 8; }
struct Scale {
    Size offset = 0, height = strip;
    double sum = 0, cs = 0;
    Means mean{};
};
template <bool three, bool full, bool first, class Tag, class Floats>
Means windows(Tag d, Floats f, StructuralScratch& scratch, Size w, Size h, const Input& input, bool reduce,
              Scale& scale, Size begin) {
    const hn::Rebind<float, Tag> df;
    const Size lanes = hn::Lanes(d);
    // Stagger row starts across cache sets even for power-of-two widths.
    const Size stride = row_stride(w);
    auto* rows = scratch.rows.data() + scale.offset;
    float* a = scratch.a.data();
    float* b = scratch.b.data();
    const Size offset = reduce ? (w / 2) * (strip / 2) : 0;
    // Find the reference peak with three rows. Reconvert during the
    // window scan, keeping eight rows for the delayed Sobel centers.
    const float peak = three ? max_gradient(f, input.a, Weights(input.matrix), a, w, h) : 0;
    const double range = three ? 255 : 256;
    const auto c1 = hn::Set(d, .0001 * range * range);
    const auto c2 = hn::Set(d, .0009 * range * range);
    double sums[3]{scale.sum}, contrast = scale.cs;
    Size counts[3]{};
    const Size end = three ? h : std::min(h, begin + scale.height);
    for (Size y = begin; y < end; ++y) {
        double* row = rows + (y % 12) * 4 * stride;
        const Size atRow = first ? offset + (y % 2) * w : three ? (y % 8) * w : (y - begin) * w;
        float* pa = a + atRow;
        float* pb = b + atRow;
        if constexpr (three) {
            convert(f, input.a + 6 * y * w, pa, w, nullptr, Weights(input.matrix));
            convert(f, input.b + 6 * y * w, pb, w, nullptr, Weights(input.test_matrix));
        } else if constexpr (first) {
            convert(f, input.a + 6 * y * w, pa, w, input.tables, input.weights);
            convert(f, input.b + 6 * y * w, pb, w, input.tables, input.weights);
        }
        const auto moments = [&](bool psnr) {
            double total = psnr ? *input.error : 0;
            for (Size x = 0; x < w; x += lanes) {
                const auto l = hn::PromoteTo(d, hn::LoadU(df, pa + x));
                const auto r = hn::PromoteTo(d, hn::LoadU(df, pb + x));
                hn::StoreU(l, d, row + x);
                hn::StoreU(r, d, row + stride + x);
                hn::StoreU(l * l + r * r, d, row + 2 * stride + x);
                hn::StoreU(l * r, d, row + 3 * stride + x);
                if (psnr)
                    total = add(d, total, (l - r) * (l - r), std::min(lanes, w - x));
            }
            if (psnr)
                *input.error = total;
        };
        if constexpr (first) {
            if (input.error)
                moments(true);
            else
                moments(false);
        } else {
            moments(false);
        }
        // The moment ring now owns the original data. Only three-region
        // classification needs to revisit pixels, and it never reduces.
        if (reduce && y % 2) {
            downsample(pa - w, pa, a + ((y - begin) / 2) * (w / 2), w);
            downsample(pb - w, pb, b + ((y - begin) / 2) * (w / 2), w);
        }
        if (y < 10 || (!three && y % 2 == 0 && y + 1 < h))
            continue;
        // Adjacent vertical filters use ten of the same inputs. Finish
        // both before reusing the ring, then reduce in scanline order.
        const Size first_y = y - (three ? 0 : y % 2);
        double* lines[12];
        for (Size i = 0; i < 12; ++i)
            lines[i] = rows + ((first_y - 10 + i) % 12) * 4 * stride;
        // Each output can replace its oldest input. The second filter
        // starts at line 1, so it never reads the overwritten line 0.
        for (Size i = 0; i < 4 * stride; i += lanes) {
            const auto v = [&](int j) { return hn::LoadU(d, lines[j] + i); };
            hn::StoreU(gaussian(d, v), d, lines[0] + i);
            if (y != first_y)
                hn::StoreU(gaussian(d, [&](int j) { return v(j + 1); }), d, lines[1] + i);
        }
        for (Size out = first_y; out <= y; ++out) {
            const double* temp = lines[out - first_y];
            for (Size x = 0; x < w - 10; x += lanes) {
                const auto moment = [&](Size k) {
                    return gaussian(d, [&](int j) { return hn::LoadU(d, temp + k * stride + x + j); });
                };
                const auto l = moment(0), r = moment(1);
                const auto m = l * l + r * r;
                const auto twice = hn::Set(d, 2) * l * r;
                const auto cs = (hn::Set(d, 2) * moment(3) - twice + c2) / (moment(2) - m + c2);
                const Size n = std::min(lanes, w - 10 - x);
                if constexpr (!three) {
                    if (reduce)
                        contrast = add(d, contrast, cs, n);
                }
                if constexpr (full) {
                    const auto score = (twice + c1) / (m + c1) * cs;
                    if constexpr (three) {
                        const auto grad = [&](const float* base) {
                            const auto* p = base + x + 5;
                            return sobel(df, p + ((out - 6) % 8) * w, p + ((out - 5) % 8) * w, p + ((out - 4) % 8) * w);
                        };
                        const auto left = grad(a), right = grad(b);
                        const auto edges = hn::Gt(hn::Max(left, right), hn::Set(df, peak * .0144f));
                        const auto smooth = hn::Lt(left, hn::Set(df, peak * .0036f));
                        const auto groups =
                            hn::IfThenElseZero(hn::Not(edges), hn::IfThenElse(smooth, hn::Set(df, 1), hn::Set(df, 2)));
                        double values[4];
                        float group[4];
                        hn::StoreU(score, d, values);
                        hn::StoreU(groups, df, group);
                        for (Size i = 0; i < n; ++i) {
                            const auto index = static_cast<unsigned>(group[i]);
                            sums[index] += values[i];
                            ++counts[index];
                        }
                    } else {
                        sums[0] = add(d, sums[0], score, n);
                    }
                }
            }
        }
    }
    if constexpr (!three) {
        const double size = static_cast<double>((w - 10) * (h - 10));
        scale.sum = sums[0];
        scale.cs = contrast;
        return {sums[0] / size, contrast / size};
    }
    double score = 0, weights = 0;
    for (int i = 0; i < 3; ++i) {
        if (!counts[i])
            continue;
        const double weight = i == 0 ? 2 : 1;
        score += weight * (sums[i] / static_cast<double>(counts[i]));
        weights += weight;
    }
    return {score / weights, contrast / static_cast<double>((w - 10) * (h - 10))};
}

template <class Floats, class Doubles>
StructuralScores score(Floats f, Doubles d, const StructuralOptions& o, const std::uint8_t* a, const std::uint8_t* b,
                       Size w, Size h, StructuralScratch& s) {
    StructuralScores result;
    const Size count = w * h;
    const auto* tables = (o.psnr || o.ssim || o.multi) ? &structural::tables() : nullptr;
    double error = 0;
    const Input input{a,
                      b,
                      tables,
                      Weights(o.primaries),
                      o.psnr ? &error : nullptr,
                      o.matrix,
                      o.test_matrix ? o.test_matrix : o.matrix};
    Scale scales[5]{};
    if (o.three || o.ssim || o.multi) {
        Size space = 0;
        for (int i = 0; i < (o.multi ? 5 : 1); ++i) {
            scales[i].offset = space;
            scales[i].height = strip >> i;
            space += 48 * row_stride(w >> i);
        }
        s.rows.resize(space + 8);
        const Size size = std::max<Size>(o.three ? 8 * w : 0, (o.multi ? (w / 2) * (strip / 2) : 0) + 2 * w) + 8;
        s.a.resize(size);
        s.b.resize(size);
    }
    if (o.three) {
        result.three = windows<true, true, false>(d, f, s, w, h, input, false, scales[0], 0).ssim;
    }
    if (o.ssim || o.multi) {
        // Keep vertical history at each level. The current strip is reduced
        // in place, leaving the same row order as a full-frame pyramid.
        for (Size start = 0; start < h; start += strip) {
            scales[0].mean = o.ssim ? windows<false, true, true>(d, f, s, w, h, input, o.multi, scales[0], start)
                                    : windows<false, false, true>(d, f, s, w, h, input, true, scales[0], start);
            if (o.multi)
                for (int i = 1; i <= 4; ++i) {
                    auto& level = scales[i];
                    level.mean =
                        i == 4 ? windows<false, true, false>(d, f, s, w >> i, h >> i, input, false, level, start >> i)
                               : windows<false, false, false>(d, f, s, w >> i, h >> i, input, true, level, start >> i);
                }
        }
        if (o.ssim)
            result.ssim = scales[0].mean.ssim;
        if (o.multi) {
            constexpr double powers[] = {.0448, .2856, .3001, .2363, .1333};
            result.multi = 1;
            for (int i = 0; i < 5; ++i) {
                const double term = i == 4 ? scales[i].mean.ssim : scales[i].mean.cs;
                result.multi *= std::pow(std::max(0., term), powers[i]);
            }
        }
    } else if (o.psnr)
        error = psnr_only(f, d, a, b, count, *tables, input.weights);
    if (o.psnr)
        result.psnr = error == 0 ? 120 : std::min(120., 10 * std::log10(65536. * static_cast<double>(count) / error));
    return result;
}

StructuralScores Run(const StructuralOptions& o, const std::uint8_t* a, const std::uint8_t* b, Size w, Size h,
                     StructuralScratch& s, bool scalar) {
    if (scalar)
        return score(hn::CappedTag<float, 1>(), hn::CappedTag<double, 1>(), o, a, b, w, h, s);
    return score(F(), D(), o, a, b, w, h, s);
}
}  // namespace vml::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace vml {
HWY_EXPORT(Run);
HWY_EXPORT(Target);
const char* structural_target() { return HWY_DYNAMIC_DISPATCH(Target)(); }
float pu21_luminance(float nits) {
    // PU21 banding_glare, Mantiuk & Azimi (2021), gfxdisp/pu21.
    const double y = std::pow(std::clamp<double>(nits, .005, 10000), .9062562627);
    return static_cast<float>(std::max(
        0., 596.3148142 *
                (std::pow((.353487901 + .3734658629 * y) / (1 + 8.277049286e-5 * y), .09150303166) - .9099517204)));
}
StructuralScores structural_scores(const StructuralOptions& o, const std::uint16_t* a, const std::uint16_t* b,
                                   std::size_t w, std::size_t h, StructuralScratch& s, bool scalar) {
    return structural_rgb48(o, reinterpret_cast<const std::uint8_t*>(a), reinterpret_cast<const std::uint8_t*>(b), w, h,
                            s, scalar);
}
StructuralScores structural_rgb48(const StructuralOptions& o, const std::uint8_t* a, const std::uint8_t* b,
                                  std::size_t w, std::size_t h, StructuralScratch& s, bool scalar) {
    const unsigned minimum = o.multi ? 176u : o.three || o.ssim ? 11u : 1u;
    if (w < minimum || h < minimum)
        throw std::invalid_argument("Picture too small for structural metric");
    return HWY_DYNAMIC_DISPATCH(Run)(o, a, b, w, h, s, scalar);
}
}  // namespace vml
#endif
