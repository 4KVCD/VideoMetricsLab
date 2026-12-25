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

std::vector<double> structural_values(const std::vector<std::string>& keys, const StructuralScores& scores) {
    std::vector<double> values;
    values.reserve(keys.size());
    for (const std::string& key : keys) {
        values.push_back(key == "3ssim"      ? scores.three
                         : key == "hdr_psnr" ? scores.psnr
                         : key == "hdr_ssim" ? scores.ssim
                                             : scores.multi);
    }
    return values;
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

bool native_structural_size(const Size& size) {
    const auto [width, height] = size;
    return width % 8 == 0 && height % 2 == 0 && height >= 16;
}

bool native_structural_video(const VideoInfo& info, const VideoColour& colour, const std::optional<CropBox>& crop,
                             const Size& size) {
    return content_size(info, crop) == size && !info.marked_interlaced() && !info.resample_via &&
           (info.pix_fmt == "yuv420p" || info.pix_fmt == "yuv420p10le") &&
           (info.chroma_location == "left" || info.chroma_location == "center" || info.chroma_location.empty() ||
            info.chroma_location == "unspecified") &&
           (colour.matrix == 9 || colour.matrix == 1 || colour.matrix == 5 || colour.matrix == 6);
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
