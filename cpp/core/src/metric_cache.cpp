#include "vml/metric_cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <utility>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <variant>

#include "metric_cache_parts.h"
#include "vml/app_log.h"
#include "vml/build_info.h"
#include "vml/colour.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/npz.h"
#include "vml/platform/system.h"
#include "vml/temp_files.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/result_json.h"
#include "vml/saved_index.h"
#include "vml/score_identity.h"
#include "vml/settings.h"
#include "vml/sha256.h"
#include "vml/vship.h"

namespace vml {

namespace {

using namespace cache_parts;

// The id of a score saved before scores recorded their provenance.
constexpr const char* unversioned_compatibility = "unversioned";

// What a score's metadata carries when its pair has a video of a codec the
// GPUs decode to other pictures than FFmpeg's (gpu_decodes_exactly), which
// is decoded in software now: the version of that list. Such a pair's scores
// saved without it, or with an older one, may have been made from a GPU's
// pictures, and are calculated again. Raise it when a codec joins the list.
constexpr const char* exact_decoding = "exact_decoding";
constexpr int exact_decoding_version = 1;

// What a score's metadata carries when its pair has H.264 in a lossless 4:4:4
// profile, or of no known profile (hardware_decoding.h): such a video was
// decoded to other pictures by Intel's GPUs before 550f10e, and by NVIDIA's
// before the RTX 50 series before 9f983c8, which a score does not record.
// Such a pair's scores saved without it are calculated again.
constexpr const char* exact_lossless_h264 = "exact_lossless_h264";
constexpr int exact_lossless_h264_version = 1;

// What a score's metadata carries when its pair has a video scored with its
// AV1 film grain, added as dav1d adds it, or an AV1 video whose grain is not
// known, decoded as dav1d decodes it: every route on every system does so
// from 2.3 on, and the score shares Windows' identity (film_grain_identity).
// A Mac's score made before may hold VideoToolbox's grain, which no score
// records: outside Windows, such a pair's scores count only with it. Windows writes it and asks for
// nothing (every route there added it alike). Raise it when a decoder that
// adds AV1's grain otherwise joins.
constexpr const char* av1_grain_dav1d = "av1_grain_dav1d";
constexpr int av1_grain_dav1d_version = 1;

// The marks a pair's saved scores carry, and must carry to be taken.
struct DecodingMarks {
    bool inexact_codec = false;  // exact_decoding
    bool lossless_h264 = false;  // exact_lossless_h264
    bool av1_grain = false;      // av1_grain_dav1d: scored with its AV1 grain
    bool av1_grain_unknown = false;  // an AV1 video whose grain is not known
};

// The two rules of the av1_grain_dav1d mark, for a video as a run reads it
// and as a saved comparison's context.json gives it (grain_facts).
bool adds_av1_grain(const VideoInfo& info) {
    const FilmGrainScoring grain = effective_film_grain(info);
    return grain.scoring == GrainScoring::with && (grain.kinds & film_grain_av1) != 0;
}

bool av1_grain_unknown(const VideoInfo& info) { return ascii_lower(info.codec_name) == "av1" && !info.film_grain; }

void add_grain_marks(DecodingMarks& marks, const VideoInfo& source, const VideoInfo& distorted) {
    marks.av1_grain = adds_av1_grain(source) || adds_av1_grain(distorted);
    marks.av1_grain_unknown = av1_grain_unknown(source) || av1_grain_unknown(distorted);
}

// What the mark's rules read of a video in a context.json: its codec and its
// film grain, as video_info_to_dict wrote them. Grain in another shape is not
// known; a video with no codec named may be an AV1 one.
VideoInfo grain_facts(const nlohmann::json& info) {
    VideoInfo video;
    video.codec_name = "av1";
    if (!info.is_object()) {
        return video;
    }
    if (const nlohmann::json codec = info.value("codec_name", nlohmann::json()); codec.is_string()) {
        video.codec_name = codec.get<std::string>();
    }
    if (const nlohmann::json names = info.value("film_grain", nlohmann::json()); names.is_array() &&
        std::all_of(names.begin(), names.end(), [](const nlohmann::json& name) { return name.is_string(); })) {
        video.film_grain = film_grain_from_names(names.get<std::vector<std::string>>());
    }
    if (const nlohmann::json with = info.value("with_film_grain", nlohmann::json()); with.is_boolean()) {
        video.with_film_grain = with.get<bool>();
    }
    return video;
}

DecodingMarks decoding_marks(const std::string& source_codec, const std::string& source_profile,
                             const std::string& distorted_codec, const std::string& distorted_profile) {
    const auto lossless_h264 = [](const std::string& codec, const std::string& profile) {
        VideoInfo video;
        video.codec_name = codec;
        video.profile = profile;
        return h264_444_profile(video) || h264_profile_unknown(video);
    };
    return {!gpu_decodes_exactly(source_codec) || !gpu_decodes_exactly(distorted_codec),
            lossless_h264(source_codec, source_profile) || lossless_h264(distorted_codec, distorted_profile)};
}

// The RGB pixel formats Vship scored wrongly without a transfer tag before
// app version 1.2.2, and the transfer tags that count as none.
const std::regex& old_vship_rgb() {
    static const std::regex pattern(
        "gbrp(?:(?:9|10|12|14|16)(?:le|be)?)?|rgb24|bgr24|rgba|bgra|argb|abgr|rgb0|bgr0|rgb48(?:le|be)|rgba64(?:le|be)");
    return pattern;
}

std::string sha256_hex(const std::string& text) {
    Sha256 hash;
    hash.update(text.data(), text.size());
    return hash.hexdigest();
}

// A provenance read back (provenance_from_dict); nothing for one of another
// shape.
std::optional<MetricProvenance> provenance_from(const nlohmann::json& data) {
    if (!data.is_object()) {
        return std::nullopt;
    }
    try {
        return provenance_from_dict(data);
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

// A video as the rules read it from its tags.
VideoInfo tagged_video(const ColourTags& tags) {
    VideoInfo info;
    info.pix_fmt = tags.pix_fmt;
    info.color_transfer = tags.color_transfer;
    info.color_primaries = tags.color_primaries;
    info.color_space = tags.color_space;
    info.height = tags.height;
    return info;
}

// Whether a pair's video is now read with the other's colours, as a score of
// the mapping before colours_lent was not; not where the tags are not known.
bool colours_read_otherwise(const std::vector<ColourTags>& infos) {
    return infos.size() == 2 && colours_lent(tagged_video(infos[0]), tagged_video(infos[1]));
}

// Whether the pair's videos are read with another colour matrix now than
// each video's own tag or guess gave (matrix_shared in colour.h); not where
// the two videos' tags are not known.
bool matrix_read_otherwise(const std::vector<ColourTags>& infos) {
    if (infos.size() != 2) {
        return false;
    }
    try {
        return matrix_shared(tagged_video(infos[0]), tagged_video(infos[1]));
    } catch (const std::exception&) {
        return false;
    }
}

// Whether a CPU SSIMULACRA2 or Butteraugli score predates the colour
// handling the CPU's tools have now: one made before 8-bit videos were
// converted to RGB precisely, for a pair with an 8-bit video (or a format
// not known: FFmpeg's 8-bit 4:2:0 and 4:2:2 ones changed); one made before
// the pair was read with one colour matrix only where that changes what is
// read.
bool stale_cpu_score(const MetricProvenance& provenance, const std::vector<ColourTags>& infos) {
    if (!made_on_cpu(provenance) ||
        (provenance.implementation != "ssimulacra2" && provenance.implementation != "butteraugli")) {
        return false;
    }
    const nlohmann::json mapping = parameter(provenance, "color_tags");
    if (mapping == nlohmann::json(score_identity::cpu_colour_tags)) {
        return false;
    }
    if (colours_read_otherwise(infos)) {
        return true;
    }
    if (mapping == nlohmann::json(score_identity::cpu_colour_tags_unlent)) {
        return false;
    }
    const bool eight_bit = infos.size() != 2 || std::any_of(infos.begin(), infos.end(), [](const ColourTags& info) {
                               return bit_depth(info.pix_fmt) <= 8;
                           });
    if (eight_bit) {
        return true;
    }
    if (mapping == nlohmann::json(score_identity::cpu_colour_tags_8_bit_rgb)) {
        return false;
    }
    return mapping != nlohmann::json(score_identity::cpu_colour_tags_unshared_matrix) || matrix_read_otherwise(infos);
}

// Whether a video is gray tagged full range, which Vship 5.1 was sent
// squeezed into the limited range.
bool full_range_gray(const ColourTags& info) {
    static const std::regex gray("gray(?:(?:9|10|12|14|16)(?:le|be)?)?");
    const std::string range = ascii_lower(python_strip(info.color_range));
    return std::regex_match(ascii_lower(python_strip(info.pix_fmt)), gray) &&
           is_full_range_name(range);
}

// Whether a saved XPSNR is FFmpeg's xpsnr filter's of a pair compared at more
// than 8 bits, which it scores wrongly where FFmpeg pads a picture's rows
// (ffmpeg_scores_xpsnr in ffmpeg_run.cpp); which of them it padded is not
// known, so none is used.
bool unsure_ffmpeg_xpsnr(const MetricProvenance& provenance, const std::vector<ColourTags>& infos) {
    if (provenance.implementation != "ffmpeg/xpsnr" || infos.empty()) {
        return false;
    }
    std::vector<std::string> pix_fmts;
    for (const ColourTags& info : infos) {
        pix_fmts.push_back(info.pix_fmt);
    }
    return bit_depth(analysis_pix_fmt(pix_fmts)) > 8;
}

// Whether a saved score of a resolution test (`resolution_test`) is a CPU
// SSIMULACRA2 or Butteraugli score of the app's own engines without the size
// its test picture was scaled down to (score_identity::cpu_resample_via): one
// made in their process before it was told of the test, which scored the
// source against itself (100 and 0 on every frame). libjxl's tools' scores
// (before the engines) were made in the app's own process, scaled: kept.
bool unscaled_resolution_test_score(const MetricProvenance& provenance, bool resolution_test) {
    return resolution_test && made_on_cpu(provenance) &&
           (provenance.implementation == "ssimulacra2" || provenance.implementation == "butteraugli") &&
           provenance.implementation_version == in_app_scoring_version &&
           !provenance.parameters.contains(std::string(score_identity::cpu_resample_via));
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

// Whether a saved score is known to be wrong and must be calculated again:
// FFmpeg's XPSNR above 8 bits (unsure_ffmpeg_xpsnr), a stale CPU score, or a
// Vship 5.1 GPU score of a pair a later fix reads otherwise, for a score
// that predates the fix. That is a pair with a full-range gray video
// (full_range_gray) for a score of a mapping before "/4", which came after
// that fix (the mappings before cannot tell); one whose videos are read with
// one colour matrix where that changes what Vship reads
// (matrix_read_otherwise), one with a video without chroma siting read with
// the other's where that changes what it reads (chroma_location_shared), or,
// from app version 1.2 or 1.2.1, one with an RGB video without a transfer
// tag. Vship-fast's scores are stale only for a pair with a video now read
// with the other's colours. For a resolution test (`resolution_test`), also
// a CPU score made before its process scaled the test picture
// (unscaled_resolution_test_score).
bool stale_score(const MetricProvenance& provenance, const std::vector<ColourTags>& infos, bool resolution_test) {
    if (unsure_ffmpeg_xpsnr(provenance, infos) || stale_cpu_score(provenance, infos) ||
        unscaled_resolution_test_score(provenance, resolution_test)) {
        return true;
    }
    if (made_on_gpu(provenance) && score_identity::is_vship_fast_id(provenance.implementation_compatibility_id)) {
        return parameter(provenance, "color_tags") != nlohmann::json(score_identity::vship_colour_tags) &&
               colours_read_otherwise(infos);
    }
    if (!made_on_gpu(provenance) || !score_identity::is_vship51_id(provenance.implementation_compatibility_id)) {
        return false;
    }
    const nlohmann::json mapping = parameter(provenance, "color_tags");
    if (mapping == nlohmann::json(score_identity::vship_colour_tags)) {
        return false;
    }
    if (std::any_of(infos.begin(), infos.end(), full_range_gray)) {
        return true;
    }
    if (colours_read_otherwise(infos)) {
        return true;
    }
    if (mapping == nlohmann::json(score_identity::vship_colour_tags_unlent)) {
        return false;
    }
    if (matrix_read_otherwise(infos)) {
        return true;
    }
    if (mapping == nlohmann::json(score_identity::vship_colour_tags_unshared_matrix)) {
        return false;
    }
    if (infos.size() == 2 && chroma_location_shared(infos[0].chroma_location, infos[1].chroma_location)) {
        return true;
    }
    if (mapping == nlohmann::json(score_identity::vship_colour_tags_unshared_siting)) {
        return false;
    }
    return std::any_of(infos.begin(), infos.end(), [](const ColourTags& info) {
        const std::string transfer = ascii_lower(python_strip(info.color_transfer));
        return std::regex_match(ascii_lower(python_strip(info.pix_fmt)), old_vship_rgb()) &&
               is_untagged_tag(transfer);
    });
}

// Whether a saved perceptual score's compatibility id answers such a
// request: the request's Vship build's on the GPU, or libjxl's on the CPU,
// whose id may have a version inside.
bool auto_perceptual_compatible(const MetricRequestSpec& spec, const std::string& value) {
    const std::string& key = spec.key;
    const bool vship51 = spec.implementation_compatibility_id.ends_with(score_identity::vship51_gpu_or_cpu_suffix);
    return (vship51 ? score_identity::is_vship51_gpu(key, value) : value == score_identity::vship_gpu(key)) ||
           value == score_identity::libjxl_cpu(key) ||
           (value.starts_with(key + "-libjxl-") && value.ends_with("-cpu-v1"));
}

bool compatible(const MetricRequestSpec& spec, const MetricProvenance& provenance) {
    const std::string& compatibility = provenance.implementation_compatibility_id;
    if (is_auto_perceptual(spec)) {
        return auto_perceptual_compatible(spec, compatibility);
    }
    if (compatibility == unversioned_compatibility) {
        return spec.implementation_compatibility_id == score_identity::libvmaf;
    }
    return compatibility == spec.implementation_compatibility_id;
}

}  // namespace

namespace cache_parts {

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

}  // namespace cache_parts

namespace {


// The metadata saved with a score: the cache format, the kind of score, the
// request it answers and the score's provenance (with the version that made
// it, which the results name; no lookup reads it), and the pair's decoding
// marks: the AV1 grain mark as the score itself says where it was kept from
// an earlier result (av1_grain_dav1d), as the pair says for one made now.
std::string metadata(const std::string& key, const char* kind, const MetricRequestSpec& spec,
                     const MetricProvenance& provenance, const DecodingMarks& marks,
                     const std::optional<bool>& av1_grain_mark) {
    nlohmann::json data{{"format_version", metric_cache_format_version},
                        {"kind", kind},
                        {"key", key},
                        {"request", spec.identity()},
                        {"provenance", provenance_to_dict(provenance)}};
    if (marks.inexact_codec) {
        data[exact_decoding] = exact_decoding_version;
    }
    if (marks.lossless_h264) {
        data[exact_lossless_h264] = exact_lossless_h264_version;
    }
    // A score this run made: as its pair; one it kept: as it was saved.
    if (av1_grain_mark.value_or(marks.av1_grain || marks.av1_grain_unknown)) {
        data[av1_grain_dav1d] = av1_grain_dav1d_version;
    }
    return python_json_compact(data);
}

// The request whose file holds `spec`'s scores: a YUV metric's Y plane is
// saved as the plain metric it equals (saved_as), one file for both.
MetricRequestSpec saved_spec(const MetricRequestSpec& spec) {
    MetricRequestSpec saved = spec;
    saved.key = std::string(saved_as(spec.key));
    return saved;
}

// The file named after `spec` itself, where a YUV metric's Y plane was
// saved before it was filed as its plain metric (metric_path): still read.
std::filesystem::path own_metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec) {
    return directory / platform::path_from_text(spec.key + "_" + metric_identity_hash(spec) + ".npz");
}

// The request a perceptual score is saved under: the implementation that
// made it, so that a CPU score never passes for a Vship GPU one, nor one
// Vship build's for the other's. A score the run's other build made (Vship
// 5.1.2 standing in for Vship-fast) is so kept for that build's requests.
MetricRequestSpec stored_spec(const MetricRequestSpec& spec, const MetricProvenance& provenance) {
    MetricRequestSpec stored = saved_spec(spec);
    if (spec.backend_id == "perceptual") {
        stored.implementation_compatibility_id = provenance.implementation_compatibility_id;
    }
    return stored;
}

// Whether a score of `key` is saved with its scores as calculated (the
// "exact" array): PSNR's and SSIM's, the Y that PSNR YUV and SSIM YUV take
// from the save to calculate only their U and V (JobRun's make_611).
bool saves_exact(const std::string& key) { return key == "psnr" || key == "ssim"; }

void store_metric(const std::filesystem::path& directory, const FrameMetricResult& result,
                  const MetricRequestSpec& spec, const DecodingMarks& marks) {
    const MetricRequestSpec stored = stored_spec(spec, result.provenance);
    const std::string described =
        metadata(stored.key, "frame", stored, result.provenance, marks, result.av1_grain_dav1d);
    std::vector<std::pair<std::string, NpyArray>> arrays{{"metadata", npy_text(described)},
                                                         {"frame", npy_int32(result.frame)},
                                                         {"time", npy_float64(result.time)},
                                                         {"values", npy_float32(result.values)}};
    if (saves_exact(stored.key) && !result.exact.empty() && result.exact.size() == result.values.size()) {
        arrays.emplace_back("exact", npy_float64(result.exact));
    }
    write_atomically(metric_path(directory, stored), npz_bytes(arrays));
}

void store_metric(const std::filesystem::path& directory, const SequenceMetricResult& result,
                  const MetricRequestSpec& spec, const DecodingMarks& marks) {
    const MetricRequestSpec stored = stored_spec(spec, result.provenance);
    std::vector<std::pair<std::string, NpyArray>> arrays{
        {"metadata",
         npy_text(metadata(stored.key, "sequence", stored, result.provenance, marks, result.av1_grain_dav1d))},
        {"score", npy_float64_scalar(result.score)}};
    if (result.has_timeline()) {
        arrays.emplace_back("frame", npy_int32(result.frame));
        arrays.emplace_back("time", npy_float64(result.time));
        arrays.emplace_back("values", npy_float32(result.values));
    }
    write_atomically(metric_path(directory, stored), npz_bytes(arrays));
}

nlohmann::json optional_text(const std::optional<std::string>& text) {
    return text ? nlohmann::json(*text) : nlohmann::json(nullptr);
}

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

// The decoding marks of the pair a comparison's context.json gives, whose
// saved scores count only with them. A context saved before 2.3 has no
// profile: its H.264 videos count as maybe lossless.
DecodingMarks decoding_marks(const nlohmann::json& context) {
    if (!context.is_object()) {
        DecodingMarks marks;
        marks.av1_grain_unknown = true;  // nothing says the videos are not AV1 ones
        return marks;
    }
    const auto field = [&context](const char* video, const char* name) {
        const nlohmann::json info = context.value(video, nlohmann::json());
        const nlohmann::json value = info.is_object() ? info.value(name, nlohmann::json()) : nlohmann::json();
        return value.is_string() ? value.get<std::string>() : std::string();
    };
    const std::string source_codec = field("source_info", "codec_name");
    const std::string distorted_codec = field("distorted_info", "codec_name");
    DecodingMarks marks = decoding_marks(source_codec, field("source_info", "profile"), distorted_codec,
                                         field("distorted_info", "profile"));
    // A video with no codec named is no video of either kind (as before).
    marks.inexact_codec = (!source_codec.empty() && !gpu_decodes_exactly(source_codec)) ||
                          (!distorted_codec.empty() && !gpu_decodes_exactly(distorted_codec));
    add_grain_marks(marks, grain_facts(context.value("source_info", nlohmann::json())),
                    grain_facts(context.value("distorted_info", nlohmann::json())));
    return marks;
}

// Whether a saved score was made from the pictures its pair is decoded to
// now: one with each of the pair's decoding marks.
bool decoded_as_now(const nlohmann::json& metadata, const DecodingMarks& marks) {
#ifndef _WIN32
    if ((marks.av1_grain || marks.av1_grain_unknown) &&
        metadata.value(av1_grain_dav1d, nlohmann::json()) != av1_grain_dav1d_version) {
        return false;
    }
#endif
    return (!marks.inexact_codec || metadata.value(exact_decoding, nlohmann::json()) == exact_decoding_version) &&
           (!marks.lossless_h264 ||
            metadata.value(exact_lossless_h264, nlohmann::json()) == exact_lossless_h264_version);
}

// A saved score's metadata, or nothing if the file cannot be read.
std::optional<std::pair<nlohmann::json, std::map<std::string, NpyArray>>> read_score(const std::filesystem::path& path) {
    std::optional<std::map<std::string, NpyArray>> arrays = read_npz(path);
    if (!arrays || !arrays->contains("metadata")) {
        return std::nullopt;
    }
    const std::optional<std::string> text = npy_text_value(arrays->at("metadata"));
    if (!text) {
        return std::nullopt;
    }
    nlohmann::json metadata = nlohmann::json::parse(python_json_readable(*text), nullptr, false);
    if (!metadata.is_object()) {
        return std::nullopt;
    }
    return std::pair{std::move(metadata), std::move(*arrays)};
}

// `object` without the keys `names`.
nlohmann::json without(nlohmann::json object, std::initializer_list<const char*> names) {
    if (object.is_object()) {
        for (const char* name : names) {
            object.erase(name);
        }
    }
    return object;
}

// A saved timeline's arrays, or nothing if one is missing or their lengths
// differ.
std::optional<std::tuple<std::vector<int>, std::vector<double>, std::vector<float>>> timeline(
    const std::map<std::string, NpyArray>& arrays) {
    if (!arrays.contains("frame") || !arrays.contains("time") || !arrays.contains("values")) {
        return std::nullopt;
    }
    const auto frames = npy_numbers(arrays.at("frame"));
    const auto times = npy_numbers(arrays.at("time"));
    const auto values = npy_numbers(arrays.at("values"));
    if (!frames || !times || !values || frames->size() != times->size() || frames->size() != values->size()) {
        return std::nullopt;
    }
    std::tuple<std::vector<int>, std::vector<double>, std::vector<float>> converted;
    for (const double frame : *frames) {
        std::get<0>(converted).push_back(static_cast<int>(frame));
    }
    std::get<1>(converted) = *times;
    for (const double value : *values) {
        std::get<2>(converted).push_back(static_cast<float>(value));
    }
    return converted;
}

// The score saved in `path` if it was saved for exactly `spec`
// (_load_metric_file), from the pictures the pair is decoded to now
// (the pair's decoding marks); nothing otherwise, or if the file cannot be
// read.
std::optional<LoadedMetric> load_metric_file(const std::filesystem::path& path, const MetricRequestSpec& spec,
                                             const DecodingMarks& marks) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return std::nullopt;
    }
    try {
        const auto score = read_score(path);
        if (!score) {
            return std::nullopt;
        }
        const auto& [metadata, arrays] = *score;
        if (!current_format(metadata) || !decoded_as_now(metadata, marks) ||
            metadata.value("key", nlohmann::json()) != spec.key ||
            metadata.value("request", nlohmann::json()) != spec.identity()) {
            return std::nullopt;
        }
        const std::optional<MetricProvenance> provenance = provenance_from(metadata.at("provenance"));
        if (!provenance) {
            return std::nullopt;
        }
        const nlohmann::json kind = metadata.at("kind");
        const bool marked = metadata.value(av1_grain_dav1d, nlohmann::json()) == av1_grain_dav1d_version;
        if (kind == "frame") {
            auto frames = timeline(arrays);
            if (!frames) {
                return std::nullopt;
            }
            auto& [frame, time, values] = *frames;
            FrameMetricResult result{spec.key, std::move(frame), std::move(time), std::move(values), *provenance, marked};
            if (arrays.contains("exact")) {
                // A score saved before it had them, or cut short: none, the rounded scores stand alone.
                if (std::optional<std::vector<double>> exact = npy_numbers(arrays.at("exact"));
                    exact && exact->size() == result.values.size()) {
                    result.exact = std::move(*exact);
                }
            }
            return sampled_every(std::move(result), spec.coverage ? spec.coverage->step : 1);
        }
        if (kind == "sequence") {
            std::optional<std::vector<double>> score_value;
            if (arrays.contains("score")) {
                score_value = npy_numbers(arrays.at("score"));
            }
            if (!score_value || score_value->size() != 1) {
                return std::nullopt;
            }
            SequenceMetricResult result{spec.key, score_value->front(), *provenance, {}, {}, {}, marked};
            if (arrays.contains("values")) {
                auto frames = timeline(arrays);
                if (!frames) {
                    return std::nullopt;
                }
                std::tie(result.frame, result.time, result.values) = std::move(*frames);
            }
            return result;
        }
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    }
    return std::nullopt;
}

// The comparison's score files of one metric, by name: <key>_<hash>.npz.
std::vector<std::filesystem::path> score_files(const std::filesystem::path& directory, const std::string& key) {
    std::vector<std::filesystem::path> paths;
    std::error_code error;
    std::filesystem::directory_iterator entry(directory, error);
    for (; !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        const std::string name = platform::path_text(entry->path().filename());
        if (name.starts_with(key + "_") && name.ends_with(".npz")) {
            paths.push_back(entry->path());
        }
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

// The saved scores that answer a perceptual request which does not fix
// where the metric is calculated, each with the request carrying its
// implementation: the request's Vship build's first, then the CPU's.
std::vector<std::pair<std::filesystem::path, MetricRequestSpec>> auto_perceptual_candidates(
    const std::filesystem::path& directory, const MetricRequestSpec& spec) {
    std::vector<std::pair<int, std::pair<std::filesystem::path, MetricRequestSpec>>> ranked;
    for (const std::filesystem::path& path : score_files(directory, spec.key)) {
        try {
            const auto score = read_score(path);
            if (!score) {
                continue;
            }
            const nlohmann::json& metadata = score->first;
            const nlohmann::json request = metadata.value("request", nlohmann::json::object());
            const nlohmann::json compatibility = request.value("implementation_compatibility_id", nlohmann::json());
            const nlohmann::json provenance = metadata.value("provenance", nlohmann::json::object());
            const std::string value = compatibility.is_string() ? compatibility.get<std::string>() : std::string();
            if (!current_format(metadata) || metadata.value("key", nlohmann::json()) != spec.key ||
                !auto_perceptual_compatible(spec, value) || !provenance.is_object() ||
                provenance.value("implementation_compatibility_id", nlohmann::json()) != compatibility) {
                continue;
            }
            MetricRequestSpec concrete = spec;
            concrete.implementation_compatibility_id = value;
            if (request != concrete.identity()) {
                continue;
            }
            const int rank = is_vship_id(value) ? 0 : 1;
            ranked.push_back({rank, {path, concrete}});
        } catch (const nlohmann::json::exception&) {
            continue;
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<std::filesystem::path, MetricRequestSpec>> found;
    for (auto& [rank, candidate] : ranked) {
        found.push_back(std::move(candidate));
    }
    return found;
}

// The size this comparison's frames are compared at, worked out from the
// sizes and black bars in its context.json, as the run works it out. Auto
// picks VMAF's model by it.
std::optional<Size> compared_size(const std::filesystem::path& directory) {
    try {
        const std::optional<nlohmann::json> context = read_json(directory / "context.json");
        if (!context || !context->is_object()) {
            return std::nullopt;
        }
        const VideoInfo source = video_info_from_dict(context->at("source_info"));
        if (python_truthy(context->value("resample_target", nlohmann::json()))) {
            // A resolution test compares at the source's own (cropped) size:
            // the downscale is undone before the comparison.
            return resample_analysis_dimensions(source,
                                                crop_from_dict(context->value("source_crop", nlohmann::json())));
        }
        const VideoInfo distorted = video_info_from_dict(context->at("distorted_info"));
        return compared_dimensions(source, distorted, saved_scale_direction(*context, std::nullopt),
                                   crop_from_dict(context->value("source_crop", nlohmann::json())),
                                   crop_from_dict(context->value("distorted_crop", nlohmann::json())));
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

// An object's member, or {} when it is missing, null or not an object (the
// Python app's `x.get(name) or {}`).
nlohmann::json member_object(const nlohmann::json& object, const char* name) {
    const nlohmann::json value = object.is_object() ? object.value(name, nlohmann::json()) : nlohmann::json();
    return value.is_object() ? value : nlohmann::json::object();
}

// The model a saved VMAF score was calculated with, or nothing when that is
// not certain (_vmaf_model_ran): an explicitly chosen (or bundled) model is
// the model; for Auto, the model the score's provenance records, or the one
// a score migrated from the first cache format was saved under.
std::optional<std::string> vmaf_model_ran(const nlohmann::json& request, const nlohmann::json& provenance) {
    const nlohmann::json parameters = member_object(request, "parameters");
    const nlohmann::json choice = parameters.value("model_choice", nlohmann::json());
    if (choice.is_string() && choice != "" && choice != std::string(auto_model_choice) &&
        choice != std::string(custom_model_choice)) {
        return choice.get<std::string>();
    }
    if (choice != std::string(auto_model_choice)) {
        return std::nullopt;
    }
    const nlohmann::json ran = member_object(provenance, "parameters").value("model", nlohmann::json());
    if (ran.is_string() && ran.get<std::string>().starts_with("version=")) {
        return ran.get<std::string>();
    }
    const nlohmann::json model = parameters.value("model", nlohmann::json());
    if (provenance.is_object() && provenance.value("implementation", nlohmann::json()) == "legacy-v1-cache" &&
        model.is_string() && model.get<std::string>().starts_with("version=")) {
        return model.get<std::string>();
    }
    return std::nullopt;
}

// Saved VMAF scores of the same comparison under another request that were
// calculated with the same model, best match first: for a request on Auto,
// any other Auto score, or a score of the model Auto picks here; for an
// explicit model, an Auto score that certainly ran it.
std::vector<std::pair<std::filesystem::path, MetricRequestSpec>> vmaf_equivalents(const std::filesystem::path& directory,
                                                                                  const MetricRequestSpec& spec) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json& parameters = wanted["parameters"];
    const nlohmann::json choice = parameters.value("model_choice", nlohmann::json());
    const nlohmann::json rest = without(wanted, {"parameters"});
    const std::filesystem::path exact = metric_path(directory, spec);
    std::optional<std::optional<std::string>> auto_model;  // worked out once, only if needed
    std::vector<std::pair<int, std::pair<std::filesystem::path, MetricRequestSpec>>> ranked;
    for (const std::filesystem::path& path : score_files(directory, "vmaf")) {
        if (path == exact) {
            continue;
        }
        try {
            const auto score = read_score(path);
            if (!score) {
                continue;
            }
            const nlohmann::json& metadata = score->first;
            const nlohmann::json request = member_object(metadata, "request");
            const nlohmann::json stored = member_object(request, "parameters");
            if (!current_format(metadata) || metadata.value("key", nlohmann::json()) != "vmaf" ||
                without(request, {"parameters"}) != rest ||
                stored.value("custom_model", nlohmann::json("")) != parameters.value("custom_model", nlohmann::json(""))) {
                continue;
            }
            int rank = 1;
            if (stored.value("model_choice", nlohmann::json()) != choice) {
                const std::optional<std::string> ran = vmaf_model_ran(request, member_object(metadata, "provenance"));
                if (!ran) {
                    continue;
                }
                if (choice == std::string(auto_model_choice)) {
                    if (!auto_model) {
                        auto_model.emplace();
                        if (const std::optional<Size> size = compared_size(directory)) {
                            *auto_model = model_for_resolution(size->first, size->second);
                        }
                    }
                    if (*auto_model != *ran) {
                        continue;
                    }
                } else if (!(choice.is_string() && choice.get<std::string>().starts_with("version=") &&
                             stored.value("model_choice", nlohmann::json()) == std::string(auto_model_choice) &&
                             *ran == choice.get<std::string>())) {
                    continue;
                }
                rank = 2;
            }
            MetricRequestSpec concrete = spec;
            concrete.parameters = stored;
            ranked.push_back({rank, {path, concrete}});
        } catch (const nlohmann::json::exception&) {
            continue;
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<std::filesystem::path, MetricRequestSpec>> found;
    for (auto& [rank, candidate] : ranked) {
        found.push_back(std::move(candidate));
    }
    return found;
}

bool is_v1_choice(const nlohmann::json& choice) {
    return choice.is_string() && !choice.get<std::string>().empty() && is_builtin_model_choice(choice.get<std::string>());
}

// VMAF v1 scores saved before VMAF v1 had a column of its own: under the key
// "vmaf", with a bundled v1 model as the model choice. They answer a VMAF v1
// request for that model, or one on Auto when it is the model Auto picks.
std::vector<std::pair<std::filesystem::path, MetricRequestSpec>> old_v1_scores(const std::filesystem::path& directory,
                                                                               const MetricRequestSpec& spec) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json choice = wanted["parameters"].value("model_choice", nlohmann::json());
    const nlohmann::json rest = without(wanted, {"key", "parameters"});
    std::optional<std::optional<std::string>> auto_model;
    std::vector<std::pair<std::filesystem::path, MetricRequestSpec>> found;
    for (const std::filesystem::path& path : score_files(directory, "vmaf")) {
        try {
            const auto score = read_score(path);
            if (!score) {
                continue;
            }
            const nlohmann::json& metadata = score->first;
            const nlohmann::json request = member_object(metadata, "request");
            const nlohmann::json stored = member_object(request, "parameters");
            const nlohmann::json stored_choice = stored.value("model_choice", nlohmann::json());
            if (!current_format(metadata) || metadata.value("key", nlohmann::json()) != "vmaf" ||
                !is_v1_choice(stored_choice) || without(request, {"key", "parameters"}) != rest) {
                continue;
            }
            if (choice == std::string(auto_model_choice)) {
                if (!auto_model) {
                    auto_model.emplace();
                    if (const std::optional<Size> size = compared_size(directory)) {
                        *auto_model = v1_model_for_resolution(size->first, size->second);
                    }
                }
                if (!*auto_model || stored_choice != **auto_model) {
                    continue;
                }
            } else if (stored_choice != choice) {
                continue;
            }
            MetricRequestSpec concrete = spec;
            concrete.key = "vmaf";
            concrete.parameters = stored;
            found.emplace_back(path, concrete);
        } catch (const nlohmann::json::exception&) {
            continue;
        }
    }
    return found;
}

// A score file's score as read_saved_score gives it, from its metadata and
// arrays read, and its comparison's context.json (null where none).
std::optional<SavedScore> saved_score_of(const nlohmann::json& metadata, const std::map<std::string, NpyArray>& arrays,
                                         const nlohmann::json& context) {
    try {
        const nlohmann::json key = metadata.value("key", nlohmann::json());
        if (!current_format(metadata) || !key.is_string()) {
            return std::nullopt;
        }
        const std::optional<MetricProvenance> provenance = provenance_from(metadata.at("provenance"));
        if (!provenance) {
            return std::nullopt;
        }
        // The checks load_metric makes of any score, whatever is asked.
        // Issue #133: without them, the tab showed, opened and exported
        // scores the Videos tab calculates again.
        const bool outdated = !decoded_as_now(metadata, decoding_marks(context)) ||
                              stale_score(*provenance, context_colour_tags(context), context_resolution_test(context));
        const bool marked = metadata.value(av1_grain_dav1d, nlohmann::json()) == av1_grain_dav1d_version;
        const nlohmann::json kind = metadata.at("kind");
        if (kind == "frame") {
            auto frames = timeline(arrays);
            if (!frames) {
                return std::nullopt;
            }
            auto& [frame, time, values] = *frames;
            return SavedScore{FrameMetricResult{key.get<std::string>(), std::move(frame), std::move(time),
                                                std::move(values), *provenance, marked},
                              outdated};
        }
        if (kind == "sequence" && arrays.contains("score")) {
            const std::optional<std::vector<double>> value = npy_numbers(arrays.at("score"));
            if (!value || value->size() != 1) {
                return std::nullopt;
            }
            SequenceMetricResult result{key.get<std::string>(), value->front(), *provenance, {}, {}, {}, marked};
            if (arrays.contains("values")) {
                auto frames = timeline(arrays);
                if (!frames) {
                    return std::nullopt;
                }
                std::tie(result.frame, result.time, result.values) = std::move(*frames);
            }
            return SavedScore{std::move(result), outdated};
        }
    } catch (const nlohmann::json::exception&) {
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

}  // namespace

std::optional<SavedScore> read_saved_score(const std::filesystem::path& file) {
    try {
        const auto score = read_score(file);
        if (!score || !current_format(score->first)) {
            return std::nullopt;
        }
        const nlohmann::json context = read_json(file.parent_path() / "context.json").value_or(nlohmann::json());
        return saved_score_of(score->first, score->second, context);
    } catch (const std::exception&) {
    }
    return std::nullopt;
}

SavedScoreFileRead read_saved_score_file(const std::filesystem::path& file, const nlohmann::json& context) {
    SavedScoreFileRead read;
    try {
        if (const auto score = read_score(file)) {
            read.metadata = score->first;
            read.score = saved_score_of(score->first, score->second, context);
        }
    } catch (const std::exception&) {
    }
    return read;
}

namespace cache_parts {

std::string hash_of(const std::string& source_identity, const std::string& distorted_identity,
                    const nlohmann::json& recipe_identity) {
    return sha256_hex(python_json_compact(
        {{"source", source_identity}, {"distorted", distorted_identity}, {"recipe", recipe_identity}}));
}

nlohmann::json older_identity(const ComparisonRecipe& recipe) {
    nlohmann::json identity = recipe.identity();
    if (recipe.resample_test) {
        identity["scale_algorithm"] = recipe.resample_test->scaler;
        identity["resample_test"].erase("scaler");
    } else {
        identity["scale_algorithm"] = recipe.scale_algorithm;
    }
    return identity;
}

std::optional<nlohmann::json> parameter(const MetricProvenance& provenance, const std::string& name) {
    const auto found = provenance.parameters.find(name);
    if (found == provenance.parameters.end()) {
        return std::nullopt;
    }
    return nlohmann::json::parse(python_json_readable(found->second), nullptr, false);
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

void loaded_model(const MetricResultSet& results, const std::vector<MetricRequestSpec>& specs, const std::string& key,
                  std::string& model, std::optional<std::string>& choice) {
    const FrameMetricResult* metric = results.frame(key);
    const auto spec =
        std::find_if(specs.begin(), specs.end(), [&key](const MetricRequestSpec& asked) { return asked.key == key; });
    if (metric == nullptr || spec == specs.end()) {
        return;
    }
    if (const std::optional<nlohmann::json> ran = parameter(metric->provenance, "model");
        ran && ran->is_string() && !ran->get<std::string>().empty()) {
        model = ran->get<std::string>();
    }
    if (const auto chosen = spec->parameters.find("model_choice"); chosen != spec->parameters.end()) {
        if (chosen->is_string()) {
            choice = chosen->get<std::string>();
        } else {
            choice.reset();
        }
    }
}

const MetricProvenance& provenance_of(const LoadedMetric& metric) {
    return std::visit([](const auto& result) -> const MetricProvenance& { return result.provenance; }, metric);
}

bool is_vship_id(std::string_view id) { return id.find("-vship-") != std::string_view::npos; }

bool is_auto_perceptual(const MetricRequestSpec& spec) {
    const std::string& id = spec.implementation_compatibility_id;
    return spec.backend_id == "perceptual" &&
           (id.ends_with(score_identity::gpu_or_cpu_suffix) || id.ends_with(score_identity::vship51_gpu_or_cpu_suffix));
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

bool current_format(const nlohmann::json& metadata) {
    const nlohmann::json version = metadata.value("format_version", nlohmann::json());
    return version.is_number() && version.get<double>() == metric_cache_format_version;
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

std::vector<std::pair<nlohmann::json, double>> other_parameters(const std::filesystem::path& directory,
                                                                const MetricRequestSpec& spec, bool ranged,
                                                                const ComparisonRecipe& recipe) {
    const nlohmann::json wanted = spec.identity();
    const nlohmann::json rest = without(wanted, {"parameters"});
    const std::vector<std::filesystem::path> paths = score_files(directory, spec.key);
    nlohmann::json context =
        paths.empty() ? nlohmann::json() : read_json(directory / "context.json").value_or(nlohmann::json());
    if (made_with_another_scaler(context, recipe)) {
        return {};
    }
    with_profiles_read_now(context, recipe);
    const std::vector<ColourTags> infos = context_colour_tags(context);
    const bool resolution_test = context_resolution_test(context);
    const DecodingMarks marks = decoding_marks(context);
    std::vector<std::pair<nlohmann::json, double>> found;
    for (const std::filesystem::path& path : paths) {
        try {
            const auto score = read_score(path);
            if (!score) {
                continue;
            }
            const auto& [metadata, arrays] = *score;
            const nlohmann::json request = metadata.value("request", nlohmann::json::object());
            const nlohmann::json request_rest = without(request, {"parameters"});
            if (!current_format(metadata) || !decoded_as_now(metadata, marks) ||
                metadata.value("key", nlohmann::json()) != spec.key ||
                metadata.value("kind", nlohmann::json()) != "sequence" ||
                request_rest != rest ||
                request.value("parameters", nlohmann::json()) == wanted.at("parameters")) {
                continue;
            }
            const nlohmann::json made = metadata.value("provenance", nlohmann::json());
            if (made.is_object()) {
                const std::optional<MetricProvenance> provenance = provenance_from(made);
                if (!provenance || stale_score(*provenance, infos, resolution_test) ||
                    (ranged && !provenance->parameters.contains("range_frames"))) {
                    continue;
                }
            } else if (ranged) {
                continue;
            }
            const nlohmann::json parameters = request.at("parameters");
            const std::optional<std::vector<double>> value =
                arrays.contains("score") ? npy_numbers(arrays.at("score")) : std::nullopt;
            if (!parameters.is_object() || !value || value->size() != 1) {
                continue;
            }
            if (std::isfinite(value->front())) {
                found.emplace_back(parameters, value->front());
            }
        } catch (const nlohmann::json::exception&) {
            continue;
        }
    }
    return found;
}

std::optional<LoadedMetric> load_metric(const std::filesystem::path& directory, const MetricRequestSpec& spec,
                                        Device backend, const nlohmann::json& context) {
    const std::vector<ColourTags> infos = context_colour_tags(context);
    const DecodingMarks marks = decoding_marks(context);
    const bool resolution_test = context_resolution_test(context);
    const auto stale = [&infos, resolution_test](const LoadedMetric& metric) {
        return stale_score(provenance_of(metric), infos, resolution_test);
    };
    if (saved_as(spec.key) != spec.key) {
        // A YUV metric's Y: the plain metric's score, from its file, or from
        // the Y's own file of before (own_metric_path).
        std::optional<LoadedMetric> result = load_metric(directory, saved_spec(spec), backend, context);
        if (!result) {
            result = load_metric_file(own_metric_path(directory, spec), spec, marks);
            return result && !stale(*result) ? result : std::nullopt;
        }
        std::visit([&spec](auto& metric) { metric.key = spec.key; }, *result);
        return result;
    }
    if (is_auto_perceptual(spec)) {
        for (const auto& [path, concrete] : auto_perceptual_candidates(directory, spec)) {
            if (backend == Device::cpu && is_vship_id(concrete.implementation_compatibility_id)) {
                continue;
            }
            std::optional<LoadedMetric> result = load_metric_file(path, concrete, marks);
            if (result && !stale(*result)) {
                return result;
            }
        }
        return std::nullopt;
    }
    std::optional<LoadedMetric> result = load_metric_file(metric_path(directory, spec), spec, marks);
    if (result && stale(*result)) {
        return std::nullopt;
    }
    if (!result && spec.key == "vmaf" && spec.backend_id == "ffmpeg") {
        for (const auto& [path, concrete] : vmaf_equivalents(directory, spec)) {
            result = load_metric_file(path, concrete, marks);
            if (result) {
                break;
            }
        }
    }
    if (!result && spec.key == "vmaf_v1" && spec.backend_id == "ffmpeg") {
        for (const auto& [path, concrete] : old_v1_scores(directory, spec)) {
            std::optional<LoadedMetric> old = load_metric_file(path, concrete, marks);
            if (old && std::holds_alternative<FrameMetricResult>(*old)) {
                FrameMetricResult v1 = std::get<FrameMetricResult>(std::move(*old));
                v1.key = "vmaf_v1";
                return v1;
            }
        }
    }
    return result;
}

}  // namespace cache_parts

std::filesystem::path default_cache_dir() {
    return app_data_folder() / "results_cache";
}

std::filesystem::path cache_folder_of(const Settings& settings) {
    return settings.cache_dir_path().value_or(default_cache_dir());
}

std::string recipe_hash(const std::filesystem::path& source, const std::filesystem::path& distorted,
                        const ComparisonRecipe& recipe) {
    return hash_of(file_identity(source), file_identity(distorted), recipe.identity());
}

std::string metric_identity_hash(const MetricRequestSpec& spec) {
    return sha256_hex(python_json_compact(spec.identity()));
}


ColourTags colour_tags_of(const VideoInfo& video) {
    return {video.pix_fmt,     video.color_transfer, video.chroma_location, video.color_space,
            video.color_range, video.height,         video.color_primaries};
}

std::vector<ColourTags> colour_tags(const VideoInfo& source, const VideoInfo& distorted) {
    return {colour_tags_of(source), colour_tags_of(distorted)};
}

bool answers(const MetricRequestSpec& spec, const MetricProvenance& provenance, const std::vector<ColourTags>& infos,
             bool resolution_test) {
    return compatible(spec, provenance) && !stale_score(provenance, infos, resolution_test);
}

bool made_as_chosen(const std::string& key, std::optional<Device> choice, const MetricProvenance& made,
                    const std::function<bool(const std::string&)>& gpu_can_score) {
    if (choice == Device::cpu) {
        return made_on_cpu(made);
    }
    if (choice == Device::gpu && made_on_cpu(made)) {
        return !gpu_can_score(key);
    }
    return true;
}

std::filesystem::path metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec) {
    return own_metric_path(directory, saved_spec(spec));
}

bool run_takes(const std::filesystem::path& folder, const MetricRequestSpec& spec, const std::filesystem::path& file,
               const MetricProvenance& made, std::optional<Device> choice,
               const std::function<bool(const std::string&)>& gpu_can_score, const std::vector<ColourTags>& infos,
               bool resolution_test) {
    // A SSIMULACRA2 or Butteraugli request that leaves the device open reads
    // each implementation's file (auto_perceptual_candidates): the one this
    // score's implementation is saved in (stored_spec).
    const MetricRequestSpec read = is_auto_perceptual(spec) ? stored_spec(spec, made) : spec;
    return file.filename() == metric_path(folder, read).filename() &&
           made_as_chosen(spec.key, choice, made, gpu_can_score) && answers(spec, made, infos, resolution_test);
}

std::vector<std::string> reusable_keys(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                                       const PerceptualBackends& backends,
                                       const std::function<bool(const std::string&)>& gpu_can_score,
                                       const std::vector<ColourTags>& infos) {
    std::vector<std::string> kept;
    const bool resolution_test = result.resample_target.has_value();
#ifndef _WIN32
    // A score loaded without the av1_grain_dav1d mark (a run file's) of a pair
    // that must have it: its AV1 grain may be VideoToolbox's.
    DecodingMarks marks;
    add_grain_marks(marks, result.source_info, result.distorted_info);
    const auto unmarked = [&marks](const std::optional<bool>& mark) {
        return (marks.av1_grain || marks.av1_grain_unknown) && mark == false;
    };
#else
    const auto unmarked = [](const std::optional<bool>&) { return false; };
#endif
    for (const MetricRequestSpec& spec : specs) {
        if (const SequenceMetricResult* sequence = result.metric_results.sequence(spec.key)) {
            // One score for the video (CVVDP).
            if (std::isfinite(sequence->score) && !unmarked(sequence->av1_grain_dav1d) &&
                answers(spec, sequence->provenance, infos, resolution_test)) {
                kept.push_back(spec.key);
            }
            continue;
        }
        const FrameMetricResult* metric = result.metric_results.frame(spec.key);
        if (metric == nullptr || unmarked(metric->av1_grain_dav1d) ||
            std::all_of(metric->values.begin(), metric->values.end(), [](float value) { return std::isnan(value); })) {
            continue;
        }
        std::optional<Device> choice;
        if (const auto found = backends.find(spec.key); found != backends.end()) {
            choice = found->second;
        }
        if (made_as_chosen(spec.key, choice, metric->provenance, gpu_can_score) &&
            answers(spec, metric->provenance, infos, resolution_test)) {
            kept.push_back(spec.key);
        }
    }
    return kept;
}

MetricResultSet reusable(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                         const PerceptualBackends& backends,
                         const std::function<bool(const std::string&)>& gpu_can_score,
                         const std::vector<ColourTags>& infos) {
    MetricResultSet kept;
    for (const std::string& key : reusable_keys(result, specs, backends, gpu_can_score, infos)) {
        kept.copy_from(result.metric_results, key);
    }
    return kept;
}

namespace {

// Moves `folder`, a comparison's, out of the saved comparisons, whole: into
// v2's replaced_folder, under a name of its own. Nothing there is listed or
// found by a lookup (two folders down, as what a delete moved aside);
// Settings' Delete all deletes it with the rest. Why it could not be moved, or
// none.
std::error_code set_aside(const std::filesystem::path& base, const std::filesystem::path& folder) {
    const std::filesystem::path aside = base / format_folder / replaced_folder;
    std::error_code error;
    const std::filesystem::file_type type = std::filesystem::symlink_status(aside, error).type();
    if (type != std::filesystem::file_type::directory && type != std::filesystem::file_type::not_found) {
        return std::make_error_code(std::errc::not_a_directory);  // a link someone made, say
    }
    std::filesystem::create_directories(aside, error);
    if (error) {
        return error;
    }
    std::random_device random;
    const std::filesystem::path moved =
        aside / platform::path_from_text(platform::path_text(folder.filename()) + "." + std::to_string(random()));
    error = rename_when_closed(folder, moved);
    if (!error) {
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Saved scores that may be of two scaling algorithms were set aside, not deleted: " +
                           platform::path_text(moved));
    }
    return error;
}

// Where the folder named for `recipe`'s comparison holds scores made with
// another scaling algorithm (made_with_another_scaler), gives them back: the
// folder, whole, takes the name its own recipe gives. Nothing has the folder's
// old name then. Why it could not be done (a file held open), or why it is not
// known whose it is (its context.json cannot be read now), or none.
//
// A folder that has the name already is set aside first, unless it goes back
// to yet another algorithm itself. Its scores may be of two algorithms: v2.4
// to v3.1.1 renamed a third one's folder to the name, left free, and then
// saved in it. Nothing tells which are whose, so none of them is moved in; nor
// does anything tell it from a right one, which v2.4 to v2.6 could make there.
// `further`: how many more folders may be looked at so.
std::error_code give_back_another_scalers_scores(const std::filesystem::path& base,
                                                 const std::filesystem::path& source,
                                                 const std::filesystem::path& distorted,
                                                 const ComparisonRecipe& recipe,
                                                 std::size_t further = scalers.size()) {
    const std::filesystem::path root = base / format_folder;
    const std::filesystem::path directory = root / recipe_hash(source, distorted, recipe);
    const std::filesystem::path context_file = directory / "context.json";
    bool unread = false;
    std::optional<nlohmann::json> context = read_json(context_file, unread);
    if (unread && wait_until_closed(context_file)) {
        unread = false;
        context = read_json(context_file, unread);  // a scan or a backup held it for a moment
    }
    if (unread) {
        return std::make_error_code(std::errc::device_or_resource_busy);
    }
    if (!context || further == 0 || !made_with_another_scaler(*context, recipe)) {
        return {};
    }
    const nlohmann::json& saved_recipe = field_of(*context, "recipe");
    const std::filesystem::path own =
        root / hash_of(file_identity(source), file_identity(distorted), saved_recipe);
    ComparisonRecipe own_recipe = recipe;
    own_recipe.scale_algorithm = field_of(saved_recipe, "scale_algorithm").get<std::string>();
    if (const std::error_code error =
            give_back_another_scalers_scores(base, source, distorted, own_recipe, further - 1)) {
        return error;
    }
    const saved_index::Change change(std::vector{directory, own});
    std::error_code error;
    if (std::filesystem::exists(own, error)) {
        error = set_aside(base, own);
    }
    if (!error) {
        error = rename_when_closed(directory, own);
    }
    recorded_changed(directory);
    recorded_changed(own);
    if (!error) {
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "The scores of " + platform::path_text(distorted.filename()) + " made with " +
                           own_recipe.scale_algorithm + ", which an earlier version kept as " +
                           recipe.scale_algorithm + "'s, have a folder of their own again");
    }
    return error;
}

// What own_directory's `error` is told as.
std::runtime_error not_given_back(const std::error_code& error, const std::filesystem::path& directory) {
    if (error == std::errc::device_or_resource_busy) {
        return std::runtime_error("the saved scores there cannot be read now: " +
                                  platform::path_text(directory / "context.json"));
    }
    return std::runtime_error("the saved scores there are another scaling algorithm's and could not be moved: " +
                              python_os_error(error, directory));
}

// recipe_directory's folder for a save or a clear, the scores of each scaling
// algorithm given back to their own first: those kept under this algorithm's
// name, and this one's kept under another's. `error` says why the first could
// not be, none where nothing else is in this comparison's folder. The second,
// where they cannot be moved now, are used where they are, as the lookups do;
// where it cannot be read now whether a folder holds them, `error` says so and
// that folder is returned. (None holds the default algorithm's.)
std::filesystem::path own_directory(const std::filesystem::path& base, const std::filesystem::path& source,
                                    const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                    std::error_code& error) {
    error = give_back_another_scalers_scores(base, source, distorted, recipe);
    if (!recipe.resample_test) {
        for (const std::string_view scaler : scalers) {
            ComparisonRecipe other = recipe;
            other.scale_algorithm = scaler;
            if (scaler == recipe.scale_algorithm) {
                continue;
            }
            const std::error_code kept = give_back_another_scalers_scores(base, source, distorted, other);
            if (!error && kept == std::errc::device_or_resource_busy && recipe.scale_algorithm != default_scaler) {
                error = kept;
                return base / format_folder / recipe_hash(source, distorted, other);
            }
        }
    }
    if (const std::optional<OtherRecipeFolder> kept = folder_under_another_scaler(base, source, distorted, recipe)) {
        return kept->directory;
    }
    return recipe_directory(base, source, distorted, recipe);
}

}  // namespace

std::filesystem::path store_result(const std::filesystem::path& base, const std::filesystem::path& source,
                                   const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                   const ComparisonResult& result, const std::string& label,
                                   const std::vector<MetricRequestSpec>& specs) {
    std::error_code error;
    const std::filesystem::path directory = own_directory(base, source, distorted, recipe, error);
    if (error) {
        throw not_given_back(error, directory);  // nothing written: two algorithms' scores could be one comparison's
    }
    // Should this end half-way, the index reads the folder as it is: at once
    // where a file cannot be written (the exception ends `change`), at its
    // next listing after a crash.
    const saved_index::Change change(directory);
    const std::string context = python_json_compact(context_json(result, label, recipe));
    forget_scores_of_another_picture(directory, nlohmann::json::parse(context));
    write_atomically(directory / "context.json", context);
    recorded_changed(directory);
    // A score saved under a request it does not answer would answer it from
    // then on: loading checks the saved request, not the score. A perceptual
    // score is saved under its own implementation's id (stored_spec), which
    // answers only requests that take that implementation's scores.
    const auto answers_request = [](const MetricRequestSpec& spec, const MetricProvenance& provenance) {
        if (spec.backend_id == "perceptual" || compatible(spec, provenance)) {
            return true;
        }
        app_log::write(app_log::Level::warning, "vml.metric_cache",
                       spec.key + " not saved: its score is " + provenance.implementation_compatibility_id +
                           "'s, the request asks for " + spec.implementation_compatibility_id + "'s");
        return false;
    };
    DecodingMarks marks =
        decoding_marks(result.source_info.codec_name, result.source_info.profile, result.distorted_info.codec_name,
                       result.distorted_info.profile);
    add_grain_marks(marks, result.source_info, result.distorted_info);
    // A kept score that says nothing of its pair's AV1 grain (a run file's,
    // which Windows takes) never replaces a saved one of the current format
    // that says it; any other it replaces as before.
    const auto overwrites_marks = [&](const MetricRequestSpec& spec, const MetricProvenance& provenance,
                                      const std::optional<bool>& mark) {
        if (!(marks.av1_grain || marks.av1_grain_unknown) || mark != false) {
            return false;
        }
        try {
            const auto saved = read_score(metric_path(directory, stored_spec(spec, provenance)));
            return saved && current_format(saved->first) &&
                   saved->first.value(av1_grain_dav1d, nlohmann::json()) == av1_grain_dav1d_version;
        } catch (const std::exception&) {
            return false;
        }
    };
    // A plain metric and its YUV metric's Y share a file (metric_path): it is
    // written once, from the score that has its scores as calculated where
    // one has (saves_exact), and the Y's own file of before goes.
    std::vector<const MetricRequestSpec*> ordered;
    for (const MetricRequestSpec& spec : specs) {
        ordered.push_back(&spec);
    }
    std::stable_partition(ordered.begin(), ordered.end(), [&result](const MetricRequestSpec* spec) {
        const FrameMetricResult* metric = result.metric_results.frame(spec->key);
        return metric != nullptr && !metric->exact.empty();
    });
    std::set<std::filesystem::path> written;
    for (const MetricRequestSpec* spec_of : ordered) {
        const MetricRequestSpec& spec = *spec_of;
        if (const FrameMetricResult* metric = result.metric_results.frame(spec.key)) {
            if (!answers_request(spec, metric->provenance) ||
                overwrites_marks(spec, metric->provenance, metric->av1_grain_dav1d)) {
                continue;
            }
            // A Y never replaces its plain metric's saved score, which another route may have made (a CPU
            // MS-SSIM, 1e-6 from the GPU's on a few frames), except to add the scores as calculated (the CPU's
            // PSNR and SSIM, the same either way).
            const std::filesystem::path path = metric_path(directory, stored_spec(spec, metric->provenance));
            const bool alias = saved_as(spec.key) != spec.key;
            const bool keep_saved = alias && metric->exact.empty() && std::filesystem::exists(path);
            if (!keep_saved && written.insert(path).second) {
                store_metric(directory, *metric, spec, marks);
            }
            if (alias) {
                std::error_code ignored;
                std::filesystem::remove(own_metric_path(directory, spec), ignored);
            }
        } else if (const SequenceMetricResult* sequence = result.metric_results.sequence(spec.key)) {
            if (answers_request(spec, sequence->provenance) &&
                !overwrites_marks(spec, sequence->provenance, sequence->av1_grain_dav1d)) {
                store_metric(directory, *sequence, spec, marks);
            }
        }
    }
    // What the files are, to know them by when their paths change.
    record_identity(directory, source, distorted, recipe, false);
    return directory;
}

int clear_metrics(const std::filesystem::path& base, const std::filesystem::path& source,
                  const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                  const std::vector<MetricRequestSpec>& specs) {
    std::error_code error;
    const std::filesystem::path directory = own_directory(base, source, distorted, recipe, error);
    if (error == std::errc::device_or_resource_busy) {
        throw not_given_back(error, directory);  // it may hold nothing to clear: not known
    }
    if (error) {
        return 0;  // not moved now: another algorithm's scores, none of this comparison's to clear
    }
    const saved_index::Change change(directory);
    int removed = 0;
    const auto remove = [&removed](const std::filesystem::path& path) {
        std::error_code error;
        if (std::filesystem::remove(path, error)) {
            ++removed;
        }
    };
    for (const MetricRequestSpec& spec : specs) {
        if (is_auto_perceptual(spec)) {
            for (const auto& [path, concrete] : auto_perceptual_candidates(directory, spec)) {
                remove(path);
            }
            continue;
        }
        // A YUV metric's Y goes with the plain metric's file that holds it,
        // and with its own file of before (own_metric_path).
        const MetricRequestSpec saved = saved_spec(spec);
        if (saved.key == "vmaf" && saved.backend_id == "ffmpeg") {
            for (const auto& [path, concrete] : vmaf_equivalents(directory, saved)) {
                remove(path);
            }
        } else if (saved.key == "vmaf_v1" && saved.backend_id == "ffmpeg") {
            for (const auto& [path, concrete] : old_v1_scores(directory, saved)) {
                remove(path);
            }
        }
        remove(metric_path(directory, spec));
        if (saved.key != spec.key) {
            remove(own_metric_path(directory, spec));
        }
    }
    // The folder goes with its last score.
    bool scores_left = false;
    for (std::filesystem::directory_iterator entry(directory, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        // Not a save that a crash cut short (write_file_whole's ".name.N.npz" of old).
        scores_left = scores_left || (entry->path().extension() == ".npz" &&
                                      !platform::path_text(entry->path().filename()).starts_with('.'));
    }
    if (!error && !scores_left) {
        std::filesystem::remove_all(directory, error);
        recorded_changed(directory);
    }
    return removed;
}

std::string lookup_token(const std::filesystem::path& source, const std::filesystem::path& distorted,
                         const AnalysisRequest& request) {
    nlohmann::json metrics = nlohmann::json::array();
    for (const MetricRequestSpec& spec : request.metrics) {
        metrics.push_back(spec.identity());
    }
    return sha256_hex(nlohmann::json{{"recipe", recipe_hash(source, distorted, request.recipe)},
                                     {"test_rate", rate_text(request.recipe.test_rate)},
                                     {"metrics", metrics}}
                          .dump());
}


}  // namespace vml
