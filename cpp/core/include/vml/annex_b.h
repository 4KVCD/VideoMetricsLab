// What H.264, HEVC and VVC say in their NAL units: recovery points, what kind of
// keyframe a packet is, the parameter sets of an H.264 configuration.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

// An H.264 packet (Annex B) whose SEI, before its first slice, holds a recovery point that says the pictures at
// and after it in output order decode exactly: recovery_frame_cnt 0, exact_match_flag 1, broken_link_flag 0
// (H.264 D.2.8). A Blu-ray's keyframes are such I pictures, not IDR ones.
bool h264_exact_recovery_point(const std::vector<std::uint8_t>& packet);
// Whether an H.264 packet's picture opens the video cleanly from it on, in display order: an IDR picture, or
// an I picture with such a recovery point.
bool h264_opens_cleanly(const std::vector<std::uint8_t>& packet);
// Whether an H.264 packet's picture is an I picture, by its first slice (an IDR one too): some files' keyframes
// are, and say nowhere that they are keyframes.
bool h264_i_picture(std::span<const std::uint8_t> packet);
// Whether an H.264 packet's picture is an IDR one, by its first slice. Its NAL units after start codes
// (`length_bytes` 0), or each after its length in that many bytes, as in MP4 and Matroska.
bool h264_idr_picture(std::span<const std::uint8_t> packet, int length_bytes);
// What an H.264 packet (Annex B) holds before its first slice, where an SPS is in it: what a decoder starting
// later must know first. Empty without one.
std::span<const std::uint8_t> h264_sets_before_picture(std::span<const std::uint8_t> packet);

// What kind of keyframe a keyframe's packet is (Annex B for H.264, HEVC and VVC), as vml-cli inspect lists
// it, by the codec's own NAL types: "idr" (H.264's, HEVC's or VVC's IDR picture: nothing before it is
// needed, and no picture after it is shown before it); "recovery_point" (H.264: an I picture with an exact
// recovery point, h264_exact_recovery_point, as a Blu-ray's keyframes are); "cra" (HEVC's or VVC's clean
// random access picture, whose leading pictures may need ones before it); "bla" (HEVC: a broken link);
// "gdr" (VVC: gradual decoding refresh); "other" for a packet of those codecs that is none of them (a
// container flags it a keyframe, its NAL units do not), and "keyframe" for any other codec, which only
// the container flags.
std::string keyframe_kind(std::string_view codec, const std::vector<std::uint8_t>& packet);

// An H.264 stream's SPS and PPS from its configuration (FFmpeg's extradata),
// each after a 00 00 00 01 start code: an avcC record's converted, Annex B
// ones as they are. Empty when there are none or the record is cut short.
std::vector<unsigned char> h264_parameter_sets(const std::vector<unsigned char>& extradata);

}  // namespace vml
