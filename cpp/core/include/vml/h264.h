// H.264 NAL unit types (ITU-T H.264 section 7.3.1, Table 7-1) and header parser.
#pragma once

namespace vml::h264_unit {

constexpr int slice = 1;  // non-IDR coded picture slice
constexpr int idr_slice = 5;
constexpr int sei = 6;
constexpr int sps = 7;
constexpr int pps = 8;

constexpr int type_of(int first_byte) { return first_byte & 0x1F; }

}  // namespace vml::h264_unit
