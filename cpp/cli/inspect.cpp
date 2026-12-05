#include "inspect.h"

#include <algorithm>
#include <cmath>
#include <exception>

#include "codes.h"
#include "compare.h"
#include "vml/ffmpeg_tools.h"
#include "vml/ffprobe.h"
#include "vml/gpu_frames.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results_summary.h"

namespace vml::cli {

namespace {

using Json = nlohmann::ordered_json;

Json optional_json(const std::optional<bool>& value) { return value ? Json(*value) : Json(nullptr); }

// Whether the frame rate varies, by the app's own rule (VideoInfo::
// is_variable_frame_rate: soft pulldown does not); nothing for a raw stream,
// whose rates are ffprobe's guesses.
std::optional<bool> rate_varies(const VideoInfo& info) {
    if (info.is_raw_stream()) {
        return std::nullopt;
    }
    return info.is_variable_frame_rate();
}
std::string yes_no(const std::optional<bool>& value) {
    return !value ? "not known" : *value ? "yes" : "no";
}

}  // namespace

std::optional<bool> interlaced(const VideoInfo& info) {
    const std::string& order = info.field_order;
    if (order == "progressive") {
        return false;
    }
    if (order == "tt" || order == "bb" || order == "tb" || order == "bt") {
        return true;
    }
    return std::nullopt;
}

std::optional<std::string> hdr_transfer(const VideoInfo& info) {
    if (info.color_transfer == "smpte2084") {
        return "pq";
    }
    if (info.color_transfer == "arib-std-b67") {
        return "hlg";
    }
    return std::nullopt;
}

Json inspect_json(const std::vector<InspectedVideo>& videos) {
    Json document = document_head(inspect_format);
    Json list = Json::array();
    for (const InspectedVideo& video : videos) {
        Json entry{{"path", platform::path_text(video.path)}};
        if (!video.info) {
            entry["error"] = video.error;
            entry["error_code"] = video.error_code;
            list.push_back(std::move(entry));
            continue;
        }
        const VideoInfo& info = *video.info;
        add_media(entry, info);
        entry["frame_rate"] = Json{{"stated", info.nominal_fps > 0 ? Json(info.nominal_fps) : Json(nullptr)},
                                   {"average", info.average_fps > 0 ? Json(info.average_fps) : Json(nullptr)},
                                   {"varies", optional_json(rate_varies(info))},
                                   {"soft_pulldown", info.soft_pulldown}};
        entry["field_order"] = info.field_order.empty() ? Json(nullptr) : Json(info.field_order);
        entry["interlaced"] = optional_json(interlaced(info));
        const std::optional<std::string> hdr = hdr_transfer(info);
        entry["hdr"] = hdr ? Json(*hdr) : Json(nullptr);
        entry["raw_stream"] = info.is_raw_stream();
        entry["repeats_timestamps"] = optional_json(video.repeats_timestamps);
        if (video.keyframes) {
            Json keyframes = Json::array();
            for (const ListedKeyframe& keyframe : *video.keyframes) {
                keyframes.push_back(
                    Json{{"time", keyframe.time ? Json(*keyframe.time) : Json(nullptr)}, {"kind", keyframe.kind}});
            }
            entry["keyframes"] = std::move(keyframes);
        } else {
            entry["keyframes"] = nullptr;
        }
        list.push_back(std::move(entry));
    }
    document["videos"] = std::move(list);
    return document;
}

std::string inspect_text(const std::vector<InspectedVideo>& videos, bool keyframes_asked) {
    std::string text;
    for (const InspectedVideo& video : videos) {
        text += (text.empty() ? "" : "\n") + name_of(video.path) + "\n";
        if (!video.info) {
            text += "  Not read: " + video.error + "\n";
            continue;
        }
        const VideoInfo& info = *video.info;
        std::string codec = info.codec_name;
        if (!info.profile.empty()) {
            codec += " " + info.profile;
        }
        text += "  " + codec + ", " + std::to_string(info.width) + "x" + std::to_string(info.height) + ", " +
                info.pix_fmt + ", " + format_general(info.fps, 6) + " fps, " + format_fixed(info.duration, 3) +
                " s, " + (info.format_name.empty() ? "no container" : info.format_name) + "\n";
        const std::optional<bool> varies = rate_varies(info);
        text += "  Frame rate: stated " + format_general(info.nominal_fps, 6) + ", average " +
                format_general(info.average_fps, 6) +
                (!varies ? " (a raw stream: no timestamps)" : *varies ? " (it varies)" : "") +
                (info.soft_pulldown ? ", soft 3:2 pulldown" : "") + "\n";
        text += "  Interlaced: " + yes_no(interlaced(info)) +
                (info.field_order.empty() ? std::string() : " (field order " + info.field_order + ")") + "\n";
        const std::optional<std::string> hdr = hdr_transfer(info);
        text += "  HDR: " + (hdr ? *hdr == "pq" ? std::string("PQ (HDR10)") : std::string("HLG") : std::string("no")) +
                "\n";
        text += "  Packets repeat timestamps: " +
                (info.is_raw_stream() ? std::string("none to repeat (a raw stream)") : yes_no(video.repeats_timestamps)) +
                "\n";
        if (video.keyframes) {
            std::string listed;
            for (const ListedKeyframe& keyframe : *video.keyframes) {
                listed += (listed.empty() ? "" : ", ") + keyframe.kind +
                          (keyframe.time ? " at " + format_fixed(*keyframe.time, 3) + " s" : std::string());
            }
            text += "  First keyframes: " + (listed.empty() ? std::string("none") : listed) + "\n";
        } else if (keyframes_asked) {
            text += "  First keyframes: not read (FFmpeg could not list them)\n";
        }
    }
    return text;
}

int inspect(const InspectArguments& arguments, const ChosenSettings& chosen) {
    platform::on_interrupt([] { platform::end_process_now(exit_cancelled); });
    const std::vector<std::filesystem::path> paths = expand_videos(arguments.videos, std::nullopt);
    std::vector<InputFile> inputs;
    for (const std::filesystem::path& path : paths) {
        inputs.emplace_back(path, "one of the videos");
    }
    add_settings_input(inputs, arguments.profile);
    if (const std::optional<std::string> wrong = output_names_an_input({{"--json", arguments.json_path}}, inputs)) {
        print_error(*wrong);
        return exit_usage;
    }
    const Settings& settings = chosen.settings;
    const ToolStatus ffmpeg = check_tool("ffmpeg", settings);
    const ToolStatus ffprobe = check_tool("ffprobe", settings);
    if (!ffmpeg.runnable || !ffprobe.runnable) {
        print_error("FFmpeg cannot be used: put FFmpeg on PATH, or set FFmpeg's folder in the app's Settings tab.");
        return exit_usage;
    }
    std::vector<InspectedVideo> videos;
    for (const std::filesystem::path& path : paths) {
        InspectedVideo& video = videos.emplace_back(InspectedVideo{path, std::nullopt, std::nullopt, std::nullopt, {}, {}});
        if (std::optional<std::string> nothing = found_nothing(path)) {
            video.error = *std::move(nothing);
            video.error_code = codes::no_match;
            continue;
        }
        try {
            video.info = probe_video(path, ffprobe.path);
        } catch (const std::exception& error) {
            video.error = error.what();
            video.error_code = codes::unreadable;
            continue;
        }
        // A raw stream has no timestamps to repeat, and its keyframes' times are FFmpeg's guesses at a rate.
        const bool raw = video.info->is_raw_stream();
        if (!raw) {
            video.repeats_timestamps = timestamps_repeat_early(ffprobe.path, path);
        }
        if (arguments.keyframes > 0) {
            video.keyframes =
                first_keyframes(ffmpeg.path, path, ascii_lower(video.info->codec_name), arguments.keyframes);
            if (video.keyframes && raw) {
                for (ListedKeyframe& keyframe : *video.keyframes) {
                    keyframe.time.reset();
                }
            }
        }
    }
    const bool all_read = std::all_of(videos.begin(), videos.end(), [](const InspectedVideo& video) {
        return video.info.has_value();
    });
    const Json document = inspect_json(videos);
    bool ok = true;
    if (arguments.json_path && *arguments.json_path == "-") {
        ok = print_results(python_json_dumps(document) + "\n");
    } else {
        ok = print_results(inspect_text(videos, arguments.keyframes > 0));
        if (arguments.json_path) {
            if (const std::optional<std::string> failure = write_json_file(python_path(*arguments.json_path), document)) {
                print_error("The JSON file could not be written: " + *failure);
                ok = false;
            }
        }
    }
    return !all_read ? exit_input : ok ? exit_ok : exit_failed;
}

}  // namespace vml::cli
