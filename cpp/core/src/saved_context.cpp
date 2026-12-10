#include "saved_context.h"

#include <filesystem>
#include <ios>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "metric_cache_parts.h"
#include "vml/analysis_request.h"
#include "vml/build_info.h"
#include "vml/geometry.h"
#include "vml/metric_cache.h"
#include "vml/platform/paths.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/results.h"
#include "vml/temp_files.h"
#include "vml/video.h"

namespace vml {

namespace cache_parts {

const nlohmann::json& field_of(const nlohmann::json& object, const char* name) {
    static const nlohmann::json none;  // null
    if (!object.is_object()) {
        return none;
    }
    const auto found = object.find(name);
    return found != object.end() ? *found : none;
}

// Whether a comparison's context.json is a resolution test's.
bool context_resolution_test(const nlohmann::json& context) {
    if (!context.is_object()) {
        return false;
    }
    const nlohmann::json recipe = context.value("recipe", nlohmann::json());
    return python_truthy(context.value("resample_target", nlohmann::json())) ||
           (recipe.is_object() && python_truthy(recipe.value("resample_test", nlohmann::json())));
}

// Writes `bytes` to `path` through a temporary file that is then renamed
// over it, so that a crash never leaves half a file.
void write_atomically(const std::filesystem::path& path, const std::string& bytes) {
    std::filesystem::create_directories(path.parent_path());
    write_file_whole(path, [&bytes](std::ostream& file) {
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    });
}

ScaleDirection saved_scale_direction(const nlohmann::json& context, std::optional<ScaleDirection> unsaved) {
    const nlohmann::json& recipe = field_of(context, "recipe");
    // `object`'s direction, where it holds one of the two texts saved.
    const auto direction_in = [](const nlohmann::json& object) -> std::optional<ScaleDirection> {
        const nlohmann::json& saved = field_of(object, "scale_direction");
        if (!saved.is_string()) {
            return std::nullopt;
        }
        for (const ScaleDirection direction :
             {ScaleDirection::source_to_distorted, ScaleDirection::distorted_to_source}) {
            if (saved.get_ref<const std::string&>() == scale_direction_value(direction)) {
                return direction;
            }
        }
        return std::nullopt;
    };
    if (const std::optional<ScaleDirection> own = direction_in(context)) {
        return *own;
    }
    if (const std::optional<ScaleDirection> recipes = direction_in(recipe)) {
        return *recipes;
    }
    const auto saved_in = [](const nlohmann::json& object) {
        return object.is_object() && object.contains("scale_direction");
    };
    if (unsaved && !saved_in(context) && !saved_in(recipe)) {
        return *unsaved;
    }
    throw std::invalid_argument("the saved scale direction could not be read");
}

namespace {

nlohmann::json optional_text(const std::optional<std::string>& text) {
    return text ? nlohmann::json(*text) : nlohmann::json(nullptr);
}

}  // namespace

// The comparison's context.json: its files, crops, frame rate and recipe.
// With frames_short (frame_pairing.h) only where the result has one, which
// the Python app did not write.
nlohmann::json context_json(const ComparisonResult& result, const std::string& label, const ComparisonRecipe& recipe) {
    nlohmann::json context = {{"format_version", metric_cache_format_version},
            {"label", label},
            {"source", python_path_text(result.source)},
            {"distorted", python_path_text(result.distorted)},
            {"fps", result.fps},
            {"source_crop", nlohmann::json(crop_to_dict(result.source_crop))},
            {"distorted_crop", nlohmann::json(crop_to_dict(result.distorted_crop))},
            {"source_info", nlohmann::json(video_info_to_dict(result.source_info))},
            {"distorted_info", nlohmann::json(video_info_to_dict(result.distorted_info))},
            {"scale_direction", scale_direction_value(result.scale_direction)},
            {"scale_algorithm", result.scale_algorithm},
            {"resample_target", nlohmann::json(resample_target_to_dict(result.resample_target))},
            {"compared_frame_count", result.compared_frame_count},
            {"model", result.model},
            {"model_choice", optional_text(result.model_choice)},
            {"model_v1", result.model_v1},
            {"model_choice_v1", optional_text(result.model_choice_v1)},
            {"recipe", recipe.identity()},
            {"black_bars_rule", black_bars_rule_version},
            {"saved_by", build_stamp()}};
    if (result.model_choice_hdr) {
        // Only with HDR VMAF, so every other comparison's context stays as it was.
        context["model_hdr"] = result.model_hdr;
        context["model_choice_hdr"] = *result.model_choice_hdr;
    }
    if (result.frames_short) {
        context["frames_short"] = frames_short_json(result.frames_short);
    }
    if (result.scored_bit_rate) {
        // Only for scores of a part of the test video whose packets were read (KI-31).
        context["scored_bit_rate"] = *result.scored_bit_rate;
    }
    return context;
}

// The two videos' colour tags as a comparison's context.json has them.
std::vector<ColourTags> context_colour_tags(const nlohmann::json& context) {
    std::vector<ColourTags> infos;
    if (!context.is_object()) {
        return infos;
    }
    for (const char* key : {"source_info", "distorted_info"}) {
        const nlohmann::json info = context.value(key, nlohmann::json());
        if (info.is_object()) {
            const auto text = [&info](const char* name) {
                const nlohmann::json value = info.value(name, nlohmann::json());
                return value.is_null() ? std::string() : python_str(value);
            };
            const nlohmann::json height = info.value("height", nlohmann::json());
            infos.push_back({text("pix_fmt"), text("color_transfer"), text("chroma_location"), text("color_space"),
                             text("color_range"), height.is_number_integer() ? height.get<int>() : 0,
                             text("color_primaries")});
        }
    }
    return infos;
}

PairFacts pair_facts(const nlohmann::json& context) {
    return {context_colour_tags(context), decoding_marks(context), context_resolution_test(context)};
}

// The size this comparison's frames are compared at, worked out from the
// sizes and black bars in its context.json, as the run works it out. Auto
// picks VMAF's model by it.
std::optional<Size> compared_size(const nlohmann::json& context) {
    try {
        if (!context.is_object()) {
            return std::nullopt;
        }
        const VideoInfo source = video_info_from_dict(context.at("source_info"));
        if (python_truthy(context.value("resample_target", nlohmann::json()))) {
            // A resolution test compares at the source's own (cropped) size:
            // the downscale is undone before the comparison.
            return resample_analysis_dimensions(source,
                                                crop_from_dict(context.value("source_crop", nlohmann::json())));
        }
        const VideoInfo distorted = video_info_from_dict(context.at("distorted_info"));
        return compared_dimensions(source, distorted, saved_scale_direction(context, std::nullopt),
                                   crop_from_dict(context.value("source_crop", nlohmann::json())),
                                   crop_from_dict(context.value("distorted_crop", nlohmann::json())));
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

nlohmann::json frames_short_json(const std::optional<FramesShort>& short_of) {
    if (!short_of) {
        return nullptr;
    }
    const auto count = [](const std::optional<long long>& value) {
        return value ? nlohmann::json(*value) : nlohmann::json(nullptr);
    };
    nlohmann::json saved = {{"scored_pairs", short_of->scored_pairs},
                            {"length_frames", short_of->length_frames},
                            {"source_frames", count(short_of->source_frames)},
                            {"test_frames", count(short_of->test_frames)},
                            {"source_length", count(short_of->source_length)},
                            {"test_length", count(short_of->test_length)}};
    if (short_of->counts_refused) {
        saved["counts_refused"] = true;  // only where it is: a verdict saved before it has none
    }
    saved["counts_rule"] = frame_counts_rule_version;
    return saved;
}

std::optional<FramesShort> frames_short_from_json(const nlohmann::json& saved, const std::filesystem::path& source,
                                                  const std::filesystem::path& test) {
    if (!saved.is_object() || !saved.value("scored_pairs", nlohmann::json()).is_number_integer() ||
        !saved.value("length_frames", nlohmann::json()).is_number_integer()) {
        return std::nullopt;
    }
    const auto count = [&saved](const char* key) -> std::optional<long long> {
        const nlohmann::json value = saved.value(key, nlohmann::json());
        return value.is_number_integer() ? std::optional(value.get<long long>()) : std::nullopt;
    };
    FramesShort short_of{.scored_pairs = saved["scored_pairs"].get<long long>(),
                         .length_frames = saved["length_frames"].get<long long>(),
                         .source_frames = count("source_frames"),
                         .test_frames = count("test_frames"),
                         .source_length = count("source_length"),
                         .test_length = count("test_length"),
                         .counts_refused = saved.value("counts_refused", nlohmann::json()) == nlohmann::json(true)};
    const nlohmann::json rule = saved.value("counts_rule", nlohmann::json());
    if (rule.is_number_integer() && rule.get<long long>() >= frame_counts_rule_version) {
        return short_of;
    }
    // Counted by an earlier rule, which only an MP4's counts still match (its
    // stated samples, less its first packets flagged to be discarded). An
    // AVI's were its stated count (v3.0: with the empty frames that stand for
    // its gaps, so two AVIs with the same gaps read as damaged now) or its
    // packets with a presentation time (test builds of v3.1: none for H.264,
    // only the B-frames of MPEG-4 ASP), and so were those of Matroska's
    // VFW-mode tracks, program streams and bare streams; a refusal could be
    // of a count of 0. Set aside, to be counted again (or "may be out of
    // sync" until then), unless both videos are MP4s.
    const auto mp4 = [](const std::filesystem::path& path) {
        const std::string extension = ascii_lower(platform::path_text(path.extension()));
        return extension == ".mp4" || extension == ".m4v" || extension == ".mov";
    };
    if ((short_of.counted() || short_of.counts_refused) && !(mp4(source) && mp4(test))) {
        short_of.source_frames.reset();
        short_of.test_frames.reset();
        short_of.counts_refused = false;
    }
    return short_of;
}

std::optional<nlohmann::json> read_json(const std::filesystem::path& path) {
    bool unread = false;
    return read_json(path, unread);
}

std::optional<nlohmann::json> read_json(const std::filesystem::path& path, bool& unread) {
    const std::optional<std::string> text = platform::read_file(path);
    if (!text) {
        std::error_code error;
        if (std::filesystem::exists(path, error) || error) {
            unread = true;
        }
        return std::nullopt;
    }
    nlohmann::json data = nlohmann::json::parse(python_json_readable(*text), nullptr, false);
    if (data.is_discarded()) {
        return std::nullopt;
    }
    return data;
}

void with_profiles_read_now(nlohmann::json& context, const ComparisonRecipe& recipe) {
    if (!context.is_object()) {
        return;
    }
    using VideoProfile = std::pair<const char*, const std::string*>;  // the context's field, the profile read now
    for (const auto& [video, profile] :
         {VideoProfile{"source_info", &recipe.source_profile}, VideoProfile{"distorted_info", &recipe.distorted_profile}}) {
        auto info = context.find(video);
        if (profile->empty() || info == context.end() || !info->is_object()) {
            continue;
        }
        const auto saved = info->find("profile");
        if (saved == info->end() || !saved->is_string() || saved->get<std::string>().empty()) {
            (*info)["profile"] = *profile;
        }
    }
}

}  // namespace cache_parts

}  // namespace vml
