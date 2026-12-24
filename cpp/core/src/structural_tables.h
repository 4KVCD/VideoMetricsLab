#pragma once
#include "vml/structural.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>

namespace vml::structural {
// ST 2084 has only 65536 possible inputs here. For PU21, interpolate
// between 1024 knots per stop, indexed by exponent and top mantissa bits.
struct Tables {
    std::array<float, 65536> pq;
    static constexpr int base = 119 * 1024;  // 2^-8, below the 0.005 nit floor
    std::array<float, 22 * 1024 + 1> pu;
    Tables() {
        for (std::size_t i = 0; i < pq.size(); ++i) {
            const double p = std::pow(static_cast<double>(i) / 65535, 32.0 / 2523);
            pq[i] = static_cast<float>(
                10000 * std::pow(std::max(0.0, p - 3424.0 / 4096) / (2413.0 / 128 - 2392.0 / 128 * p), 16384.0 / 2610));
        }
        for (int i = 0; i < static_cast<int>(pu.size()); ++i) {
            pu[i] = pu21_luminance(std::bit_cast<float>(static_cast<unsigned>(base + i) << 13));
        }
    }
};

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

inline const Tables& tables() {
    static const Tables values;
    return values;
}
}  // namespace vml::structural
