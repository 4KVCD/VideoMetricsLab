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
auto luminance(Tag d, const std::uint16_t* rgb, const Tables* lut, float red, float blue) {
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

template <class Tag>
void convert(Tag d, const std::uint16_t* input, float* out, Size count, const Tables* lut, int color) {
    const float red = color == 9 ? .2627f : color == 12 ? .22897456f : color == 6 || color == 5 ? .299f : .2126f;
    const float blue = color == 9 ? .0593f : color == 12 ? .07928691f : color == 6 || color == 5 ? .114f : .0722f;
    Size i = 0;
    for (; i + hn::Lanes(d) <= count; i += hn::Lanes(d)) {
        hn::StoreU(luminance(d, input + 3 * i, lut, red, blue), d, out + i);
    }
    const hn::CappedTag<float, 1> one;
    for (; i < count; ++i) {
        out[i] = hn::GetLane(luminance(one, input + 3 * i, lut, red, blue));
    }
}

template <class Tag>
auto sobel(Tag d, const float* center, Size stride) {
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
auto gaussian(Tag d, Load load) {
    auto sum = hn::Set(d, .26601172486179436) * load(5);
    constexpr double weight[] = {.00102838008447911, .007598758135239184, .03600077212843083, .10936068950970002,
                                 .2130055377112537};
    for (int i = 0; i < 5; ++i)
        sum = sum + hn::Set(d, weight[i]) * (load(i) + load(10 - i));
    return sum;
}

struct Means {
    double ssim, cs;
};
template <class Tag>
Means windows(Tag d, StructuralScratch& scratch, Size w, Size h, bool three) {
    const hn::Rebind<float, Tag> df;
    const Size lanes = hn::Lanes(d);
    const Size stride = ((w + lanes - 1) / lanes) * lanes;
    scratch.rows.resize(48 * stride + 8);
    const float* a = scratch.a.data();
    const float* b = scratch.b.data();
    const float peak = three ? max_gradient(df, a, w, h) : 0;
    const double range = three ? 255 : 256;
    const auto c1 = hn::Set(d, .0001 * range * range);
    const auto c2 = hn::Set(d, .0009 * range * range);
    double sums[3]{}, contrast = 0;
    Size counts[3]{};
    for (Size y = 0; y < h; ++y) {
        double* row = scratch.rows.data() + (y % 11) * 4 * stride;
        // Compute vertical moments first, then convolve horizontally.
        for (Size x = 0; x < w; x += lanes) {
            const auto l = hn::PromoteTo(d, hn::LoadU(df, a + y * w + x));
            const auto r = hn::PromoteTo(d, hn::LoadU(df, b + y * w + x));
            hn::StoreU(l, d, row + x);
            hn::StoreU(r, d, row + stride + x);
            hn::StoreU(l * l + r * r, d, row + 2 * stride + x);
            hn::StoreU(l * r, d, row + 3 * stride + x);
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
            const auto score = (twice + c1) / (m + c1) * cs;
            double values[4], contrasts[4];
            hn::StoreU(score, d, values);
            hn::StoreU(cs, d, contrasts);
            float left[4]{}, right[4]{};
            if (three) {
                const Size at = (y - 5) * w + x + 5;
                hn::StoreU(sobel(df, a + at, w), df, left);
                hn::StoreU(sobel(df, b + at, w), df, right);
            }
            // Accumulate in raster order on every target, including scalar.
            for (Size i = 0; i < std::min(lanes, w - 10 - x); ++i) {
                int group = 0;
                if (three) {
                    group = std::max(left[i], right[i]) > peak * .0144f ? 0 : left[i] < peak * .0036f ? 1 : 2;
                }
                sums[group] += values[i];
                ++counts[group];
                contrast += contrasts[i];
            }
        }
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

void halve(float* p, Size w, Size h) {
    for (Size y = 0; y < h / 2; ++y) {
        const float* top = p + 2 * y * w;
        for (Size x = 0; x < w / 2; ++x) {
            p[y * (w / 2) + x] = ((top[2 * x] + top[2 * x + 1]) + (top[w + 2 * x] + top[w + 2 * x + 1])) * .25f;
        }
    }
}

template <class Floats, class Doubles>
StructuralScores score(Floats f, Doubles d, const StructuralOptions& o, const std::uint16_t* a, const std::uint16_t* b,
                       Size w, Size h, StructuralScratch& s) {
    StructuralScores result;
    const Size count = w * h;
    // For PSNR alone keep the converted pixels in L1. SSIM needs the
    // complete planes, so reuse those when scoring multiple metrics.
    constexpr Size tile = 2048;
    const bool only_psnr = o.psnr && !o.three && !o.ssim && !o.multi;
    const Size capacity = only_psnr ? std::min(tile, count) : count;
    s.a.resize(capacity + 8);
    s.b.resize(capacity + 8);
    const auto prepare = [&](const Tables* lut, int color) {
        convert(f, a, s.a.data(), count, lut, color);
        convert(f, b, s.b.data(), count, lut, !lut && o.test_matrix ? o.test_matrix : color);
    };
    if (o.three) {
        prepare(nullptr, o.matrix);
        result.three = windows(d, s, w, h, true).ssim;
    }
    if (o.psnr || o.ssim || o.multi) {
        static const Tables tables;
        if (!only_psnr)
            prepare(&tables, o.primaries);
        if (o.psnr) {
            double error = 0;
            const hn::Rebind<float, Doubles> df;
            for (Size start = 0; start < count; start += capacity) {
                const Size size = std::min(capacity, count - start);
                if (only_psnr) {
                    convert(f, a + start * 3, s.a.data(), size, &tables, o.primaries);
                    convert(f, b + start * 3, s.b.data(), size, &tables, o.primaries);
                }
                for (Size i = 0; i < size; i += hn::Lanes(d)) {
                    const auto diff = hn::PromoteTo(d, hn::LoadU(df, s.a.data() + i)) -
                                      hn::PromoteTo(d, hn::LoadU(df, s.b.data() + i));
                    double sq[4];
                    hn::StoreU(diff * diff, d, sq);
                    for (Size j = 0; j < std::min(size - i, hn::Lanes(d)); ++j)
                        error += sq[j];
                }
            }
            result.psnr =
                error == 0 ? 120 : std::min(120., 10 * std::log10(65536.0 * static_cast<double>(count) / error));
        }
        if (o.ssim || o.multi) {
            constexpr double powers[] = {.0448, .2856, .3001, .2363, .1333};
            if (o.multi)
                result.multi = 1;
            for (int level = 0; level < 5; ++level) {
                const auto pair = windows(d, s, w, h, false);
                if (!level && o.ssim)
                    result.ssim = pair.ssim;
                if (!o.multi)
                    break;
                result.multi *= std::pow(std::max(0.0, level == 4 ? pair.ssim : pair.cs), powers[level]);
                if (level == 4)
                    break;
                halve(s.a.data(), w, h);
                halve(s.b.data(), w, h);
                w /= 2;
                h /= 2;
            }
        }
    }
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
