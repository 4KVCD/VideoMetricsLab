// Whether an HEVC stream's unreferenced pictures can be left out safely (`frame_previews.h`, and Video Compare's seeks in
// `cpp/app/seek_skipping.h`). Plain C++ so the app and its unit tests can include it directly.

#pragma once

#include <cstddef>
#include <cstdint>

// Tracks whether an HEVC stream has only one temporal sub-layer (from extradata hvcC/Annex B and in-band SPS).
// In a single-sub-layer stream, pictures skipped by `AVDISCARD_NONREF` (TRAIL_N, RASL_N, etc.) are never referenced
// by any other picture, so skipping them before the target timestamp is bit-exact.
class HevcOneSubLayer {
public:
    HevcOneSubLayer(const uint8_t *data, int extradata_size) {
        const size_t size = extradata_size > 0 ? static_cast<size_t>(extradata_size) : 0;
        if (size >= 23 && data[0] == 1) {  // ISO/IEC 14496-15 hvcC record (length-prefixed NAL units).
            length_size_ = (data[21] & 3) + 1;
            read_hvcc(data, size);
        } else {
            read_annex_b(data, size);
        }
    }

    // Scans all NAL units in one packet.
    void read(const uint8_t *data, int packet_size) {
        const size_t size = packet_size > 0 ? static_cast<size_t>(packet_size) : 0;
        if (length_size_ == 0) {
            read_annex_b(data, size);
            return;
        }
        size_t at = 0;
        while (size - at >= length_size_) {
            size_t length = 0;
            for (size_t i = 0; i < length_size_; i++) length = length << 8 | data[at++];
            if (length > size - at) return;
            nal(data + at, length);
            at += length;
        }
    }

    bool yes() const { return seen_sps_ && one_; }

private:
    // Parses NAL unit arrays after the 23-byte hvcC header (2-byte big-endian length per unit).
    void read_hvcc(const uint8_t *data, size_t size) {
        size_t at = 23;
        for (int array = 0; array < data[22]; array++) {
            if (size - at < 3) return;
            const size_t units = static_cast<size_t>(data[at + 1] << 8 | data[at + 2]);
            at += 3;
            for (size_t unit = 0; unit < units; unit++) {
                if (size - at < 2) return;
                const size_t length = static_cast<size_t>(data[at] << 8 | data[at + 1]);
                at += 2;
                if (length > size - at) return;
                nal(data + at, length);
                at += length;
            }
        }
    }

    // Splits Annex B 00 00 01 start-code NAL units (only the first 3 bytes of each unit are inspected).
    void read_annex_b(const uint8_t *data, size_t size) {
        size_t begin = 0;
        bool in_unit = false;
        for (size_t i = 0; i + 2 < size; i++) {
            if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) {
                if (in_unit) nal(data + begin, i - begin);
                begin = i + 3;
                in_unit = true;
                i += 2;
            }
        }
        if (in_unit && begin < size) nal(data + begin, size - begin);
    }

    // Inspects the 2-byte HEVC NAL header (`nuh_layer_id`, `nuh_temporal_id_plus1`) and, for SPS (type 33),
    // `sps_max_sub_layers_minus1` in byte 2 (no emulation prevention byte can precede it since byte 1 is non-zero).
    void nal(const uint8_t *unit, size_t size) {
        constexpr int sps = 33;
        if (size < 2) return;
        const int type = (unit[0] >> 1) & 63;
        const int layer = (unit[0] & 1) << 5 | unit[1] >> 3;
        const int temporal_id_plus1 = unit[1] & 7;
        if (layer != 0 || temporal_id_plus1 > 1) one_ = false;
        if (type != sps || size < 3) return;
        seen_sps_ = true;
        if ((unit[2] >> 1) & 7) one_ = false;
    }

    size_t length_size_ = 0;  // NAL length field size in bytes (hvcC), or 0 for Annex B start codes.
    bool seen_sps_ = false;
    bool one_ = true;
};
