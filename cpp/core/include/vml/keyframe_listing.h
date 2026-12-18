// Initial keyframe inspection for `vml-cli inspect`: extracts timestamps and
// random-access types (IDR, CRA, recovery point) without decoding by copying
// only keyframe packets (`noise=drop=not(key)`) alongside a framecrc listing.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace vml {

struct ListedKeyframe {
    // Presentation time (seconds) on the file timeline, falling back to DTS; std::nullopt if untimed.
    std::optional<double> time;
    std::string kind;  // keyframe_kind() label
};

// Parses keyframes from FFmpeg's framecrc `listing` and concatenated Annex B
// `packets` for `codec` (returns std::nullopt on size mismatch; codecs without
// NAL units ignore `packets`).
std::optional<std::vector<ListedKeyframe>> keyframes_from_listing(std::string_view listing, std::string_view packets,
                                                                  std::string_view codec);

// Extracts the first `count` keyframes of `video`'s primary video stream via
// `ffmpeg`, or std::nullopt on failure/timeout (1 minute).
std::optional<std::vector<ListedKeyframe>> first_keyframes(const std::string& ffmpeg, const std::filesystem::path& video,
                                                           std::string_view codec, int count);

}  // namespace vml
