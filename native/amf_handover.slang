// Compute shader for AMD fallback GPU hand-over (`amd/slots.h`'s `Slots::convert`):
// shifts 16-bit luma samples in place (`frame`) and deinterleaves `chroma` (UV) into planar U and V
// after luma, right-shifting P010 samples by `shift` (0 or 6).
// Compiled to SPIR-V into `amf_handover_spv.h` by `scripts/build_amf_shader.py`.

struct Params {
    uint first;        // Starting index: 0, or `lumaCount` when luma needs no shift.
    uint lumaCount;    // Number of cropped luma samples at the start of `frame`.
    uint chromaCount;  // Number of samples per chroma plane (U and V each).
    uint lumaOnly;     // 1 to skip chroma deinterleaving.
    uint shift;        // Right shift for 16-bit P010 samples (0 or 6).
    uint stride;       // Total grid threads (grid-stride loop step).
};
[[vk::push_constant]] Params pc;

#if BITS == 16
typealias Sample = uint16_t;
#else
typealias Sample = uint8_t;
#endif
[[vk::binding(0, 0)]] RWStructuredBuffer<Sample> frame;  // Planar slot buffer: Y (already copied), then U, then V.
[[vk::binding(1, 0)]] StructuredBuffer<Sample> chroma;   // Interleaved UV scratch buffer.

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    const uint end = pc.lumaCount + (pc.lumaOnly != 0 ? 0 : pc.chromaCount);
    for (uint i = pc.first + id.x; i < end; i += pc.stride) {
        if (i < pc.lumaCount) {
            frame[i] = Sample(uint(frame[i]) >> pc.shift);
        } else {
            const uint c = i - pc.lumaCount;
            frame[pc.lumaCount + c] = Sample(uint(chroma[2 * c]) >> pc.shift);
            frame[pc.lumaCount + pc.chromaCount + c] = Sample(uint(chroma[2 * c + 1]) >> pc.shift);
        }
    }
}
