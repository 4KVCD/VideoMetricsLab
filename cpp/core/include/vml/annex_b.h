// H.264, HEVC, and VVC NAL-unit inspection: recovery points, keyframe
// classification, and H.264 parameter-set extraction.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

// True if an Annex B H.264 packet has an SEI recovery point before its first
// slice with recovery_frame_cnt == 0, exact_match_flag == 1, broken_link_flag == 0
// (H.264 D.2.8; used by Blu-ray non-IDR keyframes).
bool h264_exact_recovery_point(const std::vector<std::uint8_t>& packet);
// True if an H.264 packet is a clean random-access point (IDR or exact recovery point).
bool h264_opens_cleanly(const std::vector<std::uint8_t>& packet);
// True if an H.264 packet's first slice is an I-slice (including IDR).
bool h264_i_picture(std::span<const std::uint8_t> packet);
// True if an H.264 packet's first slice is IDR (`length_bytes == 0` for Annex B
// start codes, or length-prefixed NALUs as in MP4/Matroska).
bool h264_idr_picture(std::span<const std::uint8_t> packet, int length_bytes);
// Returns the Annex B prefix before the first slice if it contains an SPS; empty otherwise.
std::span<const std::uint8_t> h264_sets_before_picture(std::span<const std::uint8_t> packet);

// Classifies a keyframe packet by NAL type for `vml-cli inspect`: "idr",
// "recovery_point" (H.264 exact SEI), "cra" (HEVC/VVC), "bla" (HEVC),
// "gdr" (VVC), "other" (flagged by container only), or "keyframe" (other codecs).
std::string keyframe_kind(std::string_view codec, const std::vector<std::uint8_t>& packet);

// Extracts SPS/PPS NALUs with 4-byte Annex B start codes from FFmpeg extradata
// (converting avcC records or passing Annex B through). Empty on invalid input.
std::vector<unsigned char> h264_parameter_sets(const std::vector<unsigned char>& extradata);

// Parses the NAL unit length-field size (1, 2, or 4 bytes; never 3) from ISO
// 14496-15 avcC ("h264"), hvcC ("hevc"), or vvcC ("vvc") extradata. Returns 0
// for Annex B, unknown codecs, or malformed extradata.
int nal_length_size(std::string_view codec, std::span<const std::uint8_t> extradata);

// Appends length-prefixed NALUs from `packet` into `out` with 4-byte Annex B
// start codes. Returns false if `length_bytes` is invalid, a NAL length is zero
// or truncated, or `out` would exceed `max_output_size`.
bool length_prefixed_to_annex_b(std::span<const std::uint8_t> packet, int length_bytes, std::vector<std::uint8_t>& out,
                                std::size_t max_output_size = std::numeric_limits<std::size_t>::max());

}  // namespace vml
