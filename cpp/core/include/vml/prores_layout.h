#pragma once

#include <string_view>

namespace vml {

enum class ProResLayout { other, yuv422, yuv444, yuva444 };

constexpr ProResLayout prores_layout(std::string_view pixel) {
    if (pixel == "yuv422p10le") return ProResLayout::yuv422;
    if (pixel == "yuv444p12le") return ProResLayout::yuv444;
    if (pixel == "yuva444p12le") return ProResLayout::yuva444;
    return ProResLayout::other;
}

constexpr bool prores_4444_format(std::string_view pixel) {
    const auto layout = prores_layout(pixel);
    return layout == ProResLayout::yuv444 || layout == ProResLayout::yuva444;
}

constexpr bool prores_4444_stream(std::string_view codec, std::string_view pixel, std::string_view profile) {
    return codec == "prores" && prores_4444_format(pixel) && (profile == "4444" || profile == "XQ");
}

}  // namespace vml
