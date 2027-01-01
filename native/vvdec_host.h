#pragma once

#include "decoder_abi.h"

#include <cstdint>
#include <cstring>

// Borrow the visible rows only while the consumer holds the picture slot.
struct VvcRows {
    const unsigned char *data = nullptr;
    unsigned width = 0, height = 0, stride = 0;
};
template<class Picture>
bool vvc_rows(const Picture &frame, const Params &p, VvcRows (&rows)[3]) {
    const unsigned count = p.luma_only ? 1 : 3;
    const unsigned bytes = p.bit_depth == 8 ? 1 : 2;
    if (frame.numPlanes < count || p.crop_x < 0 || p.crop_y < 0) return false;
    for (unsigned i = 0; i < count; ++i) {
        const auto &plane = frame.planes[i];
        const unsigned divisor = i ? 2 : 1;
        const unsigned x = p.crop_x / divisor, y = p.crop_y / divisor;
        const unsigned w = p.crop_w / divisor, h = p.crop_h / divisor;
        if (!plane.ptr || plane.bytesPerSample != bytes || plane.width != unsigned(p.width) / divisor ||
            plane.height != unsigned(p.height) / divisor || plane.stride < size_t(plane.width) * bytes ||
            x + w > plane.width || y + h > plane.height) return false;
        rows[i] = {plane.ptr + size_t(y) * plane.stride + size_t(x) * bytes, w, h, plane.stride};
    }
    return true;
}

// High-aligned P016 or packed consumers need a copy.
template<class Picture>
bool copy_vvc_picture(const Picture &frame, const Params &p, unsigned char *out) {
    VvcRows rows[3]{};
    if (!out || !vvc_rows(frame, p, rows)) return false;
    const unsigned bytes = p.bit_depth == 8 ? 1 : 2;
    for (const auto &[data, w, h, stride] : rows) {
        for (unsigned row = 0; row < h; ++row) {
            const auto *src = data + size_t(row) * stride;
            if (bytes == 2 && p.shift == 0) {
                for (unsigned col = 0; col < w; ++col) {
                    uint16_t value;
                    memcpy(&value, src + 2 * col, 2);
                    value = static_cast<uint16_t>(value << 6);
                    memcpy(out + 2 * col, &value, 2);
                }
            } else {
                memcpy(out, src, size_t(w) * bytes);
            }
            out += size_t(w) * bytes;
        }
    }
    return true;
}
