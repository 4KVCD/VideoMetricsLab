// HEVC NAL unit types (ITU-T H.265 section 7.3.1.2, Table 7-1) and header parsers.
#pragma once

namespace vml::hevc_unit {

constexpr int radl_n = 6, radl_r = 7;  // leading pictures referencing only their random-access point
constexpr int rasl_n = 8, rasl_r = 9;  // leading pictures referencing prior pictures
constexpr int last_picture = 31;       // 0-31: VCL picture slice NALUs
constexpr int first_random_access = 16;  // 16-23: BLA (16-18), IDR (19-20), CRA (21)
constexpr int first_idr = 19;
constexpr int cra = 21;
constexpr int last_random_access = 23;
constexpr int first_parameter_set = 32;  // 32-34: VPS, SPS, PPS
constexpr int sps = 33;
constexpr int pps = 34;
constexpr int last_parameter_set = 34;
constexpr int end_of_sequence = 36;
constexpr int end_of_bitstream = 37;
constexpr int prefix_sei = 39;

constexpr int type_of(int first_byte) { return (first_byte >> 1) & 0x3F; }
constexpr int layer_of(int first_byte, int second_byte) { return ((first_byte & 1) << 5) | (second_byte >> 3); }

// Returns true if a non-VCL NAL unit type starts a new access unit (H.265
// 7.4.2.4.4): parameter sets, AUD, prefix SEI, and reserved prefix types
// (excludes EOS, EOB, filler, suffix SEI, and trailing types like Dolby Vision 62/63).
constexpr bool starts_access_unit(int type) {
    return (type >= first_parameter_set && type <= 35) || type == prefix_sei || (type >= 41 && type <= 44) ||
           (type >= 48 && type <= 55);
}

}  // namespace vml::hevc_unit
