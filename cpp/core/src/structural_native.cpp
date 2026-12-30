#include "structural_native.h"

#include <algorithm>
#include <string_view>

namespace vml {

StructuralOptions structural_options(const std::vector<std::string>& keys, const VideoColour& source,
                                     const VideoColour& distorted) {
    const auto has = [&keys](std::string_view key) { return std::ranges::find(keys, key) != keys.end(); };
    return {.three = has("3ssim"),
            .psnr = has("hdr_psnr"),
            .ssim = has("hdr_ssim"),
            .multi = has("hdr_ms_ssim"),
            .primaries = source.primaries,
            .matrix = source.matrix,
            .test_matrix = distorted.matrix};
}

StructuralField structural_field(std::string_view key) {
    if (key == "3ssim") return &StructuralScores::three;
    if (key == "hdr_psnr") return &StructuralScores::psnr;
    if (key == "hdr_ssim") return &StructuralScores::ssim;
    if (key == "hdr_ms_ssim") return &StructuralScores::multi;
    return nullptr;
}

bool pu21_takes(const std::vector<std::string>& keys, const VideoColour& source, const VideoColour& distorted) {
    constexpr int pq = 16, bt2020 = 9, p3_d65 = 12, bt709 = 1;
    if (std::ranges::none_of(keys, [](const std::string& key) { return key.starts_with("hdr_"); })) {
        return true;
    }
    const int primaries = source.primaries;
    return source.transfer == pq && distorted.transfer == pq && distorted.primaries == primaries &&
           (primaries == bt2020 || primaries == p3_d65 || primaries == bt709);
}

namespace {

// Neither the kernels nor FFmpeg's conversion to RGB, whose scores they match, reads where the chroma samples lie.
// These are the markings checked. UHD discs have "topleft".
bool native_chroma_location(std::string_view marking) {
    return marking.empty() || marking == "unspecified" || marking == "left" || marking == "center" ||
           marking == "topleft";
}

// Format and colour checks for native_structural_video(), excluding frame dimensions.
bool native_structural_format(const VideoInfo& info, const VideoColour& colour) {
    return !info.marked_interlaced() && !info.resample_via &&
           (info.pix_fmt == "yuv420p" || info.pix_fmt == "yuv420p10le") &&
           native_chroma_location(info.chroma_location) &&
           (colour.matrix == 9 || colour.matrix == 1 || colour.matrix == 5 || colour.matrix == 6);
}

}  // namespace

bool native_structural_size(const Size& size) {
    const auto [width, height] = size;
    return width % 8 == 0 && height % 2 == 0 && height >= 16;
}

bool native_structural_video(const VideoInfo& info, const VideoColour& colour, const std::optional<CropBox>& crop,
                             const Size& size) {
    return content_size(info, crop) == size && native_structural_format(info, colour);
}

std::variant<StructuralColours, std::string> shared_pass_colours(const std::vector<std::string>& keys,
                                                               const VideoInfo& source, const VideoInfo& distorted,
                                                               long long first_frame, int step) {
    if (source.pix_fmt != distorted.pix_fmt) {
        return "mixed bit-depth structural metrics use their own native pass";
    }
    if (first_frame > 0 && step > 1) {
        return "ranged subsampled structural metrics use their own pass";
    }
    const auto [source_read, distorted_read] = with_shared_colours(source, distorted);
    const std::optional<VideoColour> source_colour = colour_of(source_read);
    const std::optional<VideoColour> distorted_colour = colour_of(distorted_read);
    if (!source_colour || !distorted_colour) {
        return "unsupported color tags for structural metrics";
    }
    if (!native_structural_format(source, *source_colour) || !native_structural_format(distorted, *distorted_colour)) {
        return "video format requires standalone structural pass";
    }
    if (!pu21_takes(keys, *source_colour, *distorted_colour)) {
        return pu21_refusal;
    }
    return StructuralColours{*source_colour, *distorted_colour};
}

StructuralYuv structural_picture(const VideoColour& colour, bool wide) {
    StructuralYuv picture;
    picture.wide = wide;
    picture.full = colour.full_range;
    picture.matrix = colour.matrix;
    return picture;
}

void point_at(StructuralYuv& picture, const FramePlanes& planes, bool luma_only) {
    for (std::size_t plane = 0; plane < (luma_only ? 1u : 3u); ++plane) {
        picture.data[plane] = planes[plane].data;
        picture.pitch[plane] = planes[plane].stride;
    }
}

}  // namespace vml
