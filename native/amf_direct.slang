// Compute shader for AMD direct GPU hand-over (`amd/slots.h`'s `Slots::direct_plane`):
// reads one cropped plane (Y, U, or V) directly from an imported D3D11 NV12/P010 texture via UINT views
// (exact bit transfer, no float conversion) and writes planar rows with stride `pitch` into `frame`,
// right-shifting 16-bit P010 samples by `shift` (0 or 6).
//
// When `wide != 0` (16-byte aligned offset and pitch), each thread packs and writes 16 bytes via `frame16`.
// Compiled to SPIR-V into `amf_handover_spv.h` by `scripts/build_amf_shader.py`.

struct Params {
    int x, y;         // Crop origin in samples within the target plane.
    uint width;       // Crop width in samples.
    uint height;      // Crop height in rows.
    uint offset;      // Destination start offset in `frame` (in samples).
    uint pitch;       // Destination row stride in `frame` (in samples).
    uint shift;       // Right shift for 16-bit P010 samples (0 or 6).
    uint component;   // 0 = Y (luma view), 1 = U, 2 = V (chroma view channels x/y).
    uint wide;        // 1 when offset and pitch are multiples of PER (vectorized 16-byte writes).
};
[[vk::push_constant]] Params pc;

#if BITS == 16
typealias Sample = uint16_t;
#define PER 8   // 16-bit samples per 16-byte vector write.
#else
typealias Sample = uint8_t;
#define PER 16
#endif
[[vk::binding(0, 0)]] Texture2D<uint> luma;      // Luma plane view (R16_UINT or R8_UINT).
[[vk::binding(1, 0)]] Texture2D<uint2> chroma;   // Interleaved chroma plane view (R16G16_UINT or R8G8_UINT).
[[vk::binding(0, 1)]] RWStructuredBuffer<Sample> frame;
[[vk::binding(1, 1)]] RWStructuredBuffer<uint4> frame16;  // Same output buffer aliased as 16-byte vectors.

uint sample_at(int x, int y)
{
    const int3 at = int3(pc.x + x, pc.y + y, 0);
    if (pc.component == 0)
        return luma.Load(at) >> pc.shift;
    const uint2 both = chroma.Load(at);
    return (pc.component == 1 ? both.x : both.y) >> pc.shift;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.y >= pc.height)
        return;
    const uint row = pc.offset + id.y * pc.pitch;
    if (pc.wide == 0) {
        if (id.x < pc.width)
            frame[row + id.x] = Sample(sample_at(int(id.x), int(id.y)));
        return;
    }
    const uint first = id.x * PER;
    if (first >= pc.width)
        return;
    if (first + PER <= pc.width) {
        uint words[4] = { 0, 0, 0, 0 };
        [unroll] for (uint k = 0; k < PER; ++k) {
#if BITS == 16
            words[k / 2] |= sample_at(int(first + k), int(id.y)) << ((k % 2) * 16);
#else
            words[k / 4] |= sample_at(int(first + k), int(id.y)) << ((k % 4) * 8);
#endif
        }
        frame16[(row + first) / PER] = uint4(words[0], words[1], words[2], words[3]);
        return;
    }
    for (uint k = first; k < pc.width; ++k)  // Scalar tail for remaining samples on the row.
        frame[row + k] = Sample(sample_at(int(k), int(id.y)));
}
