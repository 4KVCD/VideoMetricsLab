// Li & Bovik three-component SSIM and PU21 luminance metrics.
// The two RGB48 inputs are nonlinear, full range. In particular PQ must be
// inverted on each channel BEFORE taking a weighted sum for luminance.
#include "vml/structural.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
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

// ST 2084 has only 65536 possible inputs here. For PU21, interpolate
// between 1024 knots per stop, indexed by exponent and top mantissa bits.
struct Tables {
    std::array<float, 65536> pq;
    static constexpr int base = 119 * 1024;  // 2^-8, below the 0.005 nit floor
    std::array<float, 22 * 1024 + 1> pu;
    Tables() {
        for (Size i = 0; i < pq.size(); ++i) {
            const double p = std::pow(static_cast<double>(i) / 65535, 32.0 / 2523);
            pq[i] = static_cast<float>(
                10000 * std::pow(std::max(0.0, p - 3424.0 / 4096) / (2413.0 / 128 - 2392.0 / 128 * p), 16384.0 / 2610));
        }
        for (int i = 0; i < static_cast<int>(pu.size()); ++i) {
            pu[i] = pu21_luminance(std::bit_cast<float>(static_cast<unsigned>(base + i) << 13));
        }
    }
};

template <class Tag>
HWY_INLINE auto luminance(Tag d, const std::uint16_t* rgb, const Tables* lut, float red, float blue) {
    const hn::Rebind<std::uint16_t, Tag> du;
    const hn::RebindToSigned<Tag> di;
    hn::Vec<decltype(du)> r, g, b;
    hn::LoadInterleaved3(du, rgb, r, g, b);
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

struct Weights {
    float red, blue;
    explicit Weights(int color)
        : red(color == 9                 ? .2627f
              : color == 12              ? .22897456f
              : color == 6 || color == 5 ? .299f
                                         : .2126f),
          blue(color == 9                 ? .0593f
               : color == 12              ? .07928691f
               : color == 6 || color == 5 ? .114f
                                          : .0722f) {}
};

template <class Tag>
HWY_INLINE void convert(Tag d, const std::uint16_t* input, float* out, Size count, const Tables* lut, Weights c) {
    Size i = 0;
    for (; i + hn::Lanes(d) <= count; i += hn::Lanes(d)) {
        hn::StoreU(luminance(d, input + 3 * i, lut, c.red, c.blue), d, out + i);
    }
    const hn::CappedTag<float, 1> one;
    for (; i < count; ++i)
        out[i] = hn::GetLane(luminance(one, input + 3 * i, lut, c.red, c.blue));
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
double psnr_only(Floats f, Doubles d, const std::uint16_t* a, const std::uint16_t* b, Size count, const Tables& tables,
                 Weights c) {
    Size i = 0;
    double error = 0;
    if constexpr (hn::MaxLanes(f) > 1) {
        const hn::Half<Floats> half;
        for (; i + hn::Lanes(f) <= count; i += hn::Lanes(f)) {
            const auto l = luminance(f, a + 3 * i, &tables, c.red, c.blue);
            const auto r = luminance(f, b + 3 * i, &tables, c.red, c.blue);
            error = squared_error(d, error, hn::LowerHalf(half, l), hn::LowerHalf(half, r));
            error = squared_error(d, error, hn::UpperHalf(half, l), hn::UpperHalf(half, r));
        }
    }
    const hn::CappedTag<float, 1> one;
    for (; i < count; ++i) {
        const double l = hn::GetLane(luminance(one, a + 3 * i, &tables, c.red, c.blue));
        const double r = hn::GetLane(luminance(one, b + 3 * i, &tables, c.red, c.blue));
        error += (l - r) * (l - r);
    }
    return error;
}

template <class Tag>
HWY_INLINE auto sobel(Tag d, const float* center, Size stride) {
    const auto load = [&](const float* p) { return hn::LoadU(d, p); };
    const float* top = center - stride;
    const float* bottom = center + stride;
    const auto diag1 = load(bottom + 1) - load(top - 1);
    const auto diag2 = load(top + 1) - load(bottom - 1);
    const auto gx = diag1 + diag2 + hn::Set(d, 2) * (load(center + 1) - load(center - 1));
    const auto gy = diag1 - diag2 + hn::Set(d, 2) * (load(bottom) - load(top));
    return gx * gx + gy * gy;
}

template <class Tag>
float max_gradient(Tag d, const float* image, Size w, Size h) {
    auto peak = hn::Zero(d);
    for (Size y = 1; y + 1 < h; ++y) {
        for (Size x = 1; x + 1 < w; x += hn::Lanes(d)) {
            const auto valid = hn::FirstN(d, std::min(hn::Lanes(d), w - 1 - x));
            peak = hn::Max(peak, hn::IfThenElseZero(valid, sobel(d, image + y * w + x, w)));
        }
    }
    return hn::ReduceMax(d, peak);
}

// Symmetric 11x11 Gaussian (sigma 1.5), valid windows. Store just eleven
// rows of four moments (a, b, a² + b², ab). The first scale supplies both SSIMs.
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
    const std::uint16_t *a, *b;
    const Tables* tables;
    Weights weights;
    double* error;
};

void downsample(const float* top, const float* bottom, float* out, Size w) {
    for (Size x = 0; x < w / 2; ++x) {
        out[x] = ((top[2 * x] + top[2 * x + 1]) + (bottom[2 * x] + bottom[2 * x + 1])) * .25f;
    }
}

template <bool three, bool full, bool first, class Tag, class Floats>
Means windows(Tag d, Floats f, StructuralScratch& scratch, Size w, Size h, const Input& input, bool reduce) {
    const hn::Rebind<float, Tag> df;
    const Size lanes = hn::Lanes(d);
    // Stagger row starts across cache sets even for power-of-two widths.
    const Size stride = (w + 7) / 8 * 8 + 8;
    scratch.rows.resize(48 * stride + 8);
    float* a = scratch.a.data();
    float* b = scratch.b.data();
    const Size offset = reduce ? (w / 2) * (h / 2) : 0;
    const float peak = three ? max_gradient(f, a, w, h) : 0;
    const double range = three ? 255 : 256;
    const auto c1 = hn::Set(d, .0001 * range * range);
    const auto c2 = hn::Set(d, .0009 * range * range);
    double sums[3]{}, contrast = 0;
    Size counts[3]{};
    for (Size y = 0; y < h; ++y) {
        double* row = scratch.rows.data() + (y % 11) * 4 * stride;
        const Size atRow = first ? offset + (y % 2) * w : y * w;
        float* pa = a + atRow;
        float* pb = b + atRow;
        if constexpr (first) {
            convert(f, input.a + 3 * y * w, pa, w, input.tables, input.weights);
            convert(f, input.b + 3 * y * w, pb, w, input.tables, input.weights);
        }
        for (Size x = 0; x < w; x += lanes) {
            const auto l = hn::PromoteTo(d, hn::LoadU(df, pa + x));
            const auto r = hn::PromoteTo(d, hn::LoadU(df, pb + x));
            hn::StoreU(l, d, row + x);
            hn::StoreU(r, d, row + stride + x);
            hn::StoreU(l * l + r * r, d, row + 2 * stride + x);
            hn::StoreU(l * r, d, row + 3 * stride + x);
        }
        if constexpr (first) {
            if (input.error) {
                double total = *input.error;
                for (Size x = 0; x < w; x += lanes) {
                    const auto diff = hn::PromoteTo(d, hn::LoadU(df, pa + x)) - hn::PromoteTo(d, hn::LoadU(df, pb + x));
                    total = add(d, total, diff * diff, std::min(lanes, w - x));
                }
                *input.error = total;
            }
        }
        // The moment ring now owns the original data. Only three-region
        // classification needs to revisit pixels, and it never reduces.
        if (reduce && y % 2) {
            downsample(pa - w, pa, a + (y / 2) * (w / 2), w);
            downsample(pb - w, pb, b + (y / 2) * (w / 2), w);
        }
        if (y < 10)
            continue;
        double* lines[11];
        for (Size i = 0; i < 11; ++i)
            lines[i] = scratch.rows.data() + ((y - 10 + i) % 11) * 4 * stride;
        double* temp = scratch.rows.data() + 44 * stride;
        for (Size i = 0; i < 4 * stride; i += lanes) {
            hn::StoreU(gaussian(d, [&](int j) { return hn::LoadU(d, lines[j] + i); }), d, temp + i);
        }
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
                    const Size at = (y - 5) * w + x + 5;
                    const auto left = sobel(df, a + at, w), right = sobel(df, b + at, w);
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
    if constexpr (!three) {
        const double size = static_cast<double>((w - 10) * (h - 10));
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
StructuralScores score(Floats f, Doubles d, const StructuralOptions& o, const std::uint16_t* a, const std::uint16_t* b,
                       Size w, Size h, StructuralScratch& s) {
    StructuralScores result;
    const Size count = w * h;
    static const Tables tables;
    double error = 0;
    const Input input{a, b, &tables, Weights(o.primaries), o.psnr ? &error : nullptr};
    if (o.three) {
        s.a.resize(count + 8);
        s.b.resize(count + 8);
        convert(f, a, s.a.data(), count, nullptr, Weights(o.matrix));
        convert(f, b, s.b.data(), count, nullptr, Weights(o.test_matrix ? o.test_matrix : o.matrix));
        result.three = windows<true, true, false>(d, f, s, w, h, input, false).ssim;
    }
    if (o.ssim || o.multi) {
        const Size size = (o.multi ? (w / 2) * (h / 2) : 0) + 2 * w + 8;
        if (s.a.size() < size) {
            s.a.resize(size);
            s.b.resize(size);
        }
        const auto first = o.ssim ? windows<false, true, true>(d, f, s, w, h, input, o.multi)
                                  : windows<false, false, true>(d, f, s, w, h, input, true);
        if (o.ssim)
            result.ssim = first.ssim;
        if (o.multi) {
            constexpr double powers[] = {.0448, .2856, .3001, .2363, .1333};
            result.multi = std::pow(std::max(0., first.cs), powers[0]);
            for (int i = 1; i <= 4; ++i) {
                w /= 2;
                h /= 2;
                const double term = i == 4 ? windows<false, true, false>(d, f, s, w, h, input, false).ssim
                                           : windows<false, false, false>(d, f, s, w, h, input, true).cs;
                result.multi *= std::pow(std::max(0., term), powers[i]);
            }
        }
    } else if (o.psnr)
        error = psnr_only(f, d, a, b, count, tables, input.weights);
    if (o.psnr)
        result.psnr = error == 0 ? 120 : std::min(120., 10 * std::log10(65536. * static_cast<double>(count) / error));
    return result;
}

StructuralScores Run(const StructuralOptions& o, const std::uint16_t* a, const std::uint16_t* b, Size w, Size h,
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
    const unsigned minimum = o.multi ? 176u : o.three || o.ssim ? 11u : 1u;
    if (w < minimum || h < minimum)
        throw std::invalid_argument("Picture too small for structural metric");
    return HWY_DYNAMIC_DISPATCH(Run)(o, a, b, w, h, s, scalar);
}
}  // namespace vml
#endif
