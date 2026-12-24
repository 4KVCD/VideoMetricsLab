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

// Q13 multipliers for BT.601, BT.2020 NCL and BT.709, in Rv/Bu/Gu/Gv order.
inline std::array<int, 4> coefficients(int matrix, bool full) {
    if (matrix == 5 || matrix == 6)
        return full ? std::array{11485, 14516, -2819, -5850} : std::array{13075, 16525, -3209, -6660};
    if (matrix == 9)
        return full ? std::array{12080, 15412, -1348, -4680} : std::array{13752, 17545, -1535, -5328};
    return full ? std::array{12901, 15201, -1534, -3835} : std::array{14686, 17305, -1747, -4366};
}

inline const Tables& tables() {
    static const Tables values;
    return values;
}
}  // namespace vml::structural
