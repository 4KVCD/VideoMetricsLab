// De-interleaves semi-planar chroma (NV12, P010: u0 v0 u1 v1 ...) into separate
// U and V planes for Vship (vship_frames.h). Uses SSE2 on x86-64 and NEON on
// arm64, with a scalar tail for remaining samples and other architectures.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
#define VML_CHROMA_SPLIT_SSE2 1
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define VML_CHROMA_SPLIT_NEON 1
#endif

namespace vml {

// Splits `samples` interleaved 8-bit NV12 UV pairs into separate U and V planes.
inline void split_nv12_chroma(const std::uint8_t* pairs, std::uint8_t* u, std::uint8_t* v, std::size_t samples) {
    std::size_t at = 0;
#if defined(VML_CHROMA_SPLIT_SSE2)
    // Process 16 pairs (32 bytes) per step: mask low byte for U, shift right 8
    // for V, then pack 16-bit lanes to 8-bit without saturation (values <= 255).
    const __m128i low_bytes = _mm_set1_epi16(0x00ff);
    for (; at + 16 <= samples; at += 16, pairs += 32) {
        const __m128i first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pairs));
        const __m128i second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pairs + 16));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(u + at),
                         _mm_packus_epi16(_mm_and_si128(first, low_bytes), _mm_and_si128(second, low_bytes)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(v + at),
                         _mm_packus_epi16(_mm_srli_epi16(first, 8), _mm_srli_epi16(second, 8)));
    }
#elif defined(VML_CHROMA_SPLIT_NEON)
    // Process 16 pairs (32 bytes) per step via de-interleaving load.
    for (; at + 16 <= samples; at += 16, pairs += 32) {
        const uint8x16x2_t split = vld2q_u8(pairs);
        vst1q_u8(u + at, split.val[0]);
        vst1q_u8(v + at, split.val[1]);
    }
#endif
    for (; at < samples; ++at, pairs += 2) {
        u[at] = pairs[0];
        v[at] = pairs[1];
    }
}

// Splits `samples` interleaved 16-bit P010 UV pairs into separate U and V planes,
// preserving byte order.
inline void split_p010_chroma(const std::uint8_t* pairs, std::uint8_t* u, std::uint8_t* v, std::size_t samples) {
    std::size_t at = 0;
#if defined(VML_CHROMA_SPLIT_SSE2)
    // Process 8 pairs (32 bytes) per step. SSE2 lacks unsigned 32->16 pack, so
    // sign-extend each 16-bit sample to 32 bits and use signed saturating pack
    // (values already fit in int16_t, so bits are preserved).
    for (; at + 8 <= samples; at += 8, pairs += 32) {
        const __m128i first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pairs));
        const __m128i second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pairs + 16));
        const __m128i u_first = _mm_srai_epi32(_mm_slli_epi32(first, 16), 16);
        const __m128i u_second = _mm_srai_epi32(_mm_slli_epi32(second, 16), 16);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(u + 2 * at), _mm_packs_epi32(u_first, u_second));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(v + 2 * at),
                         _mm_packs_epi32(_mm_srai_epi32(first, 16), _mm_srai_epi32(second, 16)));
    }
#elif defined(VML_CHROMA_SPLIT_NEON)
    // Process 16 pairs (64 bytes) per step: vld4q_u8 separates U low/high and V
    // low/high bytes; vst2q_u8 re-interleaves each plane's 16-bit samples.
    // Named locals avoid macro argument splitting in clang's arm_neon.h vst2q_u8.
    for (; at + 16 <= samples; at += 16, pairs += 64) {
        const uint8x16x4_t bytes = vld4q_u8(pairs);
        const uint8x16x2_t u_bytes = {{bytes.val[0], bytes.val[1]}};
        const uint8x16x2_t v_bytes = {{bytes.val[2], bytes.val[3]}};
        vst2q_u8(u + 2 * at, u_bytes);
        vst2q_u8(v + 2 * at, v_bytes);
    }
#endif
    for (; at < samples; ++at, pairs += 4) {
        u[2 * at] = pairs[0];
        u[2 * at + 1] = pairs[1];
        v[2 * at] = pairs[2];
        v[2 * at + 1] = pairs[3];
    }
}

}  // namespace vml

#undef VML_CHROMA_SPLIT_SSE2
#undef VML_CHROMA_SPLIT_NEON
