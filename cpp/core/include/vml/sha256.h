// SHA-256 hashing (used for saved-result keys in metric_cache.h and Vulkan
// probe verification digests in vmaf_vulkan.cpp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace vml {

class Sha256 {
public:
    // Appends `bytes` from `data` to the hash state.
    void update(const void* data, std::size_t bytes);

    // Finalizes the hash and returns the lowercase hex digest. Do not call update() afterward.
    std::string hexdigest();

private:
    void compress(const std::uint8_t* block);

    // Initial hash values (FIPS 180-4 section 5.3.3).
    std::array<std::uint32_t, 8> state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<std::uint8_t, 64> block_{};
    std::size_t used_ = 0;      // buffered bytes in block_
    std::uint64_t length_ = 0;  // total input bytes hashed
};

}  // namespace vml
