// VVC's NAL units (H.266 7.3.1.2 and Table 5): the types the app reads a
// stream by, and a unit's type and layer from the two bytes of its header.
#pragma once

#include <cstdint>

namespace vml::vvc_unit {

constexpr int radl = 2, rasl = 3;        // leading pictures, as HEVC's
constexpr int idr_w_radl = 7, idr_n_lp = 8;
constexpr int cra = 9;
constexpr int gdr = 10;                  // gradual decoding refresh
constexpr int last_random_access = 11;   // 7-11: IDR, CRA, GDR and a reserved random access picture's slices
constexpr int last_picture = 11;         // 0-11 hold pictures' slices
constexpr int sps = 15, pps = 16;
constexpr int picture_header = 19;
constexpr int end_of_sequence = 21, end_of_bitstream = 22;
constexpr int prefix_sei = 23;

// A unit's type and layer, from its two header bytes.
constexpr int type_of(std::uint8_t second) { return second >> 3; }
constexpr int layer_of(std::uint8_t first) { return first & 0x3f; }

// Whether a unit that holds no picture nor its header starts the next access unit: OPI, DCI, VPS, SPS, PPS, prefix
// APS, the delimiter and prefix SEI.
constexpr bool starts_access_unit(int type) {
    return (type >= 12 && type <= 17) || type == 20 || type == prefix_sei;
}

}  // namespace vml::vvc_unit
