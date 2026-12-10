// The U and V planes of a hardware-decoded frame that FFmpeg sends as it was
// downloaded (NV12, P010): its chroma comes as U and V samples in turn
// (u0 v0 u1 v1 ...), which Vship takes as two planes. Private to vml_core,
// its bodies inline: they run for every frame (vship_frames.h's
// FrameStream::fill). SSE2 on x86-64 and NEON on 64-bit Arm take 16 or 32
// samples a step; the plain loop does the rest, and everything on other CPUs.
// Each writes exactly the bytes of the plain loop.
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

// NV12's chroma: `samples` pairs of 8-bit samples at `pairs` (2 x samples
// bytes) into `samples` bytes of U and of V.
inline void split_nv12_chroma(const std::uint8_t* pairs, std::uint8_t* u, std::uint8_t* v, std::size_t samples) {
    std::size_t at = 0;
#if defined(VML_CHROMA_SPLIT_SSE2)
    // 32 bytes (16 pairs) a step, read as 16-bit words that each hold one
    // pair, U in the low byte and V in the high one. Masking keeps U and
    // shifting right by 8 brings V down; both are then 0-255 in a word, so
    // packus (16-bit to 8-bit with unsigned saturation) packs them unchanged.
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
    // 32 bytes (16 pairs) a step: vld2q_u8 loads them de-interleaved, every
    // even byte (U) into val[0] and every odd byte (V) into val[1].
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

// P010's chroma: `samples` pairs of 16-bit samples at `pairs` (4 x samples
// bytes) into 2 x `samples` bytes of U and of V. The bytes are moved as they
// are, so the samples keep their byte order.
inline void split_p010_chroma(const std::uint8_t* pairs, std::uint8_t* u, std::uint8_t* v, std::size_t samples) {
    std::size_t at = 0;
#if defined(VML_CHROMA_SPLIT_SSE2)
    // 32 bytes (8 pairs) a step, read as 32-bit lanes that each hold one
    // pair, U in the low 16 bits and V in the high 16. SSE2 has no unsigned
    // 32-to-16-bit pack, so each sample is sign-extended to 32 bits (U:
    // shifted up 16, then arithmetic-shifted down 16; V: arithmetic-shifted
    // down 16) and packed with packs, the signed saturating pack: a
    // sign-extended 16-bit value is always in range, so it comes back with
    // its 16 bits unchanged.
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
    // 64 bytes (16 pairs) a step: vld4q_u8 loads every 4th byte into each of
    // its 4 vectors, so val[0] and val[1] hold U's low and high bytes and
    // val[2] and val[3] V's; vst2q_u8 interleaves each pair of vectors back
    // into 16-bit samples. (The pairs are named first: vst2q_u8 is a macro in
    // clang's arm_neon.h, and a braced list's comma would split its arguments.)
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
