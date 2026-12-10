// The NV12 and P010 chroma splits (core/src/chroma_split.h) held to a plain
// loop over every sample: plane sizes around their SIMD steps (16 and 32
// bytes) and odd ones, as odd frame widths and heights give, and nothing
// written past the planes.
#include "chroma_split.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace vml {
namespace {

constexpr std::uint8_t kUntouched = 0xA5;  // fills the bytes past each plane, which must stay so
constexpr std::size_t kGuard = 64;         // bytes past each plane checked

// Sample counts: none, the tails alone, each step's edges (8 and 16
// samples), and an odd-sized plane (a 129x129 frame's are 65x65).
constexpr std::size_t kSampleCounts[] = {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 65 * 65};

// Splits `samples` random pairs of `bytes`-byte samples and checks U and V
// against the pairs taken one at a time.
void check_split(std::size_t samples, std::size_t bytes) {
    std::mt19937 random(static_cast<unsigned>(samples * 2 + bytes));
    std::vector<std::uint8_t> pairs(2 * samples * bytes);
    for (std::uint8_t& byte : pairs) {
        byte = static_cast<std::uint8_t>(random());
    }
    std::vector<std::uint8_t> u(samples * bytes + kGuard, kUntouched);
    std::vector<std::uint8_t> v(samples * bytes + kGuard, kUntouched);
    if (bytes == 2) {
        split_p010_chroma(pairs.data(), u.data(), v.data(), samples);
    } else {
        split_nv12_chroma(pairs.data(), u.data(), v.data(), samples);
    }
    for (std::size_t sample = 0; sample < samples; ++sample) {
        for (std::size_t byte = 0; byte < bytes; ++byte) {
            const std::size_t at = sample * bytes + byte;
            ASSERT_EQ(u[at], pairs[2 * sample * bytes + byte]) << samples << " samples, U byte " << at;
            ASSERT_EQ(v[at], pairs[(2 * sample + 1) * bytes + byte]) << samples << " samples, V byte " << at;
        }
    }
    for (std::size_t at = samples * bytes; at < u.size(); ++at) {
        ASSERT_EQ(u[at], kUntouched) << samples << " samples: U written past its plane at byte " << at;
        ASSERT_EQ(v[at], kUntouched) << samples << " samples: V written past its plane at byte " << at;
    }
}

TEST(ChromaSplit, Nv12MatchesThePlainLoopAtEverySize) {
    for (const std::size_t samples : kSampleCounts) {
        check_split(samples, 1);
    }
}

TEST(ChromaSplit, P010MatchesThePlainLoopAtEverySize) {
    for (const std::size_t samples : kSampleCounts) {
        check_split(samples, 2);
    }
}

}  // namespace
}  // namespace vml
