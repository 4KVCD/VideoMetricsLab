#pragma once

#include <string_view>

namespace vml {

enum class ChromaLayout { yuv420, yuv422, yuv444 };

struct PixelLayout {
    std::string_view name;
    int depth;
    ChromaLayout chroma;
    bool alpha = false;
    bool jpeg_range = false;
};

inline constexpr PixelLayout planar_formats[] = {
    {"yuv420p", 8, ChromaLayout::yuv420},
    {"yuvj420p", 8, ChromaLayout::yuv420, false, true},
    {"yuv420p10le", 10, ChromaLayout::yuv420},
    {"yuv420p10be", 10, ChromaLayout::yuv420},
    {"yuv420p12le", 12, ChromaLayout::yuv420},
    {"yuv422p", 8, ChromaLayout::yuv422},
    {"yuvj422p", 8, ChromaLayout::yuv422, false, true},
    {"yuv422p10le", 10, ChromaLayout::yuv422},
    {"yuv422p12le", 12, ChromaLayout::yuv422},
    {"yuv444p", 8, ChromaLayout::yuv444},
    {"yuvj444p", 8, ChromaLayout::yuv444, false, true},
    {"yuv444p10le", 10, ChromaLayout::yuv444},
    {"yuv444p12le", 12, ChromaLayout::yuv444},
    {"yuva444p12le", 12, ChromaLayout::yuv444, true},
};

constexpr const PixelLayout* planar_layout(std::string_view name) {
    for (const auto& format : planar_formats) if (format.name == name) return &format;
    return nullptr;
}

enum class ProResLayout { other, yuv422, yuv444, yuva444 };

constexpr ProResLayout prores_layout(std::string_view pixel) {
    const auto* format = planar_layout(pixel);
    if (!format) return ProResLayout::other;
    if (format->chroma == ChromaLayout::yuv422 && format->depth == 10) return ProResLayout::yuv422;
    if (format->chroma == ChromaLayout::yuv444 && format->depth == 12)
        return format->alpha ? ProResLayout::yuva444 : ProResLayout::yuv444;
    return ProResLayout::other;
}

constexpr bool prores_4444_format(std::string_view pixel) {
    const auto layout = prores_layout(pixel);
    return layout == ProResLayout::yuv444 || layout == ProResLayout::yuva444;
}

// The profile and decoded chroma must agree. Keep native MOV tags and
// hardware eligibility together, including the alpha-bearing 4444 case.
constexpr unsigned prores_tag(std::string_view profile, ChromaLayout chroma) {
    struct Profile { std::string_view name; ChromaLayout layout; std::string_view tag; };
    constexpr Profile profiles[] = {
        {"Proxy", ChromaLayout::yuv422, "apco"}, {"LT", ChromaLayout::yuv422, "apcs"},
        {"Standard", ChromaLayout::yuv422, "apcn"}, {"HQ", ChromaLayout::yuv422, "apch"},
        {"4444", ChromaLayout::yuv444, "ap4h"}, {"XQ", ChromaLayout::yuv444, "ap4x"},
    };
    for (const auto& entry : profiles) {
        if (entry.layout != chroma || entry.name != profile) continue;
        unsigned tag = 0;
        for (auto it = entry.tag.rbegin(); it != entry.tag.rend(); ++it)
            tag = (tag << 8) | static_cast<unsigned char>(*it);
        return tag;
    }
    return 0;
}

constexpr bool prores_4444_stream(std::string_view codec, std::string_view pixel, std::string_view profile) {
    return codec == "prores" && prores_4444_format(pixel) && prores_tag(profile, ChromaLayout::yuv444) != 0;
}

}  // namespace vml
