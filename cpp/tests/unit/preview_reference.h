// The three preview reference files have different required fields.
#pragma once

#include <algorithm>
#include <filesystem>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "reference.h"
#include "vml/frame_extract.h"
#include "vml/platform/system.h"

namespace vml::test {

enum class Preview { extraction, playback, native };

inline VideoInfo preview_video(const nlohmann::json& data, Preview file) {
    VideoInfo info;
    info.pix_fmt = data.at("pix_fmt");
    info.color_primaries = data.at("color_primaries");
    info.color_space = data.at("color_space");
    info.color_transfer = data.at("color_transfer");
    if (file == Preview::native) {
        info.path = data.at("name").get<std::string>();
        info.width = 3840;
        info.height = 2160;
        return info;
    }
    info.path = platform::path_from_text(data.at("path").get<std::string>());
    info.width = data.at("width");
    info.height = data.at("height");
    info.fps = reference_number(data.at("fps")).value();
    info.start_offset = reference_number(data.at("start_offset")).value();
    info.color_range = data.at("color_range");
    if (file == Preview::extraction) info.sar = data.at("sar");
    else info.codec_name = data.at("codec_name");
    return info;
}

inline FrameComparison preview_comparison(const nlohmann::json& data, Preview file) {
    FrameComparison pair;
    pair.source_info = preview_video(data.at("source"), file);
    pair.distorted_info = preview_video(data.at("distorted"), file);
    if (file == Preview::native) return pair;

    pair.source_crop = crop_from(data.at("source_crop"));
    pair.distorted_crop = crop_from(data.at("distorted_crop"));
    pair.scale_direction = data.at("scale_direction") == "distorted_to_source"
                               ? ScaleDirection::distorted_to_source
                               : ScaleDirection::source_to_distorted;
    pair.scale_algorithm = data.at("scale_algorithm");
    if (file == Preview::extraction && !data.at("resample_width").is_null()) {
        pair.resample_target = ResampleTarget{data.at("resample_width").get<int>(), "test"};
    }
    pair.fps = reference_number(data.at("fps")).value();
    pair.frame_count = data.at("frame_count");
    pair.auto_crop_pending = data.at("auto_crop_pending");
    return pair;
}

inline PreviewColorSettings preview_colours(const nlohmann::json& data) {
    PreviewColorSettings colours;
    colours.mode = preview_color_mode_from(data.at("mode").get<std::string>());
    if (!data.at("hdr").is_null()) colours.display_hdr_enabled = data.at("hdr").get<bool>();
    if (!data.at("white").is_null()) colours.display_sdr_white_nits = data.at("white").get<double>();
    return colours;
}

template <class Args>
auto& argument(Args& command, const std::string& name) {
    const auto pos = std::find(command.begin(), command.end(), name);
    if (pos == command.end() || std::next(pos) == command.end()) {
        throw std::runtime_error("Missing argument for " + name + " in " + nlohmann::json(command).dump());
    }
    return *std::next(pos);
}

inline std::vector<std::string> preview_command(const nlohmann::json& data,
                                                [[maybe_unused]] const std::filesystem::path& input) {
    auto command = data.get<std::vector<std::string>>();
#ifndef _WIN32
    // Complete the Windows reference path as this system does.
    argument(command, "-i") = platform::path_text(std::filesystem::weakly_canonical(input));
#endif
    return command;
}

}  // namespace vml::test
