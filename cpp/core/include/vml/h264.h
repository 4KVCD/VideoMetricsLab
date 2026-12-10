// H.264's NAL units (H.264 7.3.1 and table 7-1): the types the app reads a
// stream by, and a unit's type from the byte of its header.
#pragma once

namespace vml::h264_unit {

constexpr int slice = 1;  // of a picture that is not an IDR one
constexpr int idr_slice = 5;
constexpr int sei = 6;
constexpr int sps = 7;
constexpr int pps = 8;

constexpr int type_of(int first_byte) { return first_byte & 0x1F; }

}  // namespace vml::h264_unit
