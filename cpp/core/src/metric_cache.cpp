#include "vml/metric_cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <future>
#include <utility>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <tuple>
#include <variant>

#include "metric_cache_parts.h"
#include "vml/app_log.h"
#include "vml/append.h"
#include "vml/bitrate_store.h"
#include "vml/build_info.h"
#include "vml/cancel.h"
#include "vml/colour.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/crop_detect.h"
#include "vml/file_fingerprint.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/geometry.h"
#include "vml/hardware_decoding.h"
#include "vml/metrics.h"
#include "vml/model_select.h"
#include "vml/npz.h"
#include "vml/number_format.h"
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
    if (provenance.compute_backend != "cpu" ||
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
    return resolution_test && provenance.compute_backend == "cpu" &&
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
    if (provenance.compute_backend == "gpu" &&
        score_identity::is_vship_fast_id(provenance.implementation_compatibility_id)) {
        return parameter(provenance, "color_tags") != nlohmann::json(score_identity::vship_colour_tags) &&
               colours_read_otherwise(infos);
    }
    if (provenance.compute_backend != "gpu" ||
        !score_identity::is_vship51_id(provenance.implementation_compatibility_id)) {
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

// Writes `bytes` to `path` through a temporary file that is then renamed
// over it, so that a crash never leaves half a file.
void write_atomically(const std::filesystem::path& path, const std::string& bytes) {
    std::filesystem::create_directories(path.parent_path());
    write_file_whole(path, [&bytes](std::ostream& file) {
        file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    });
}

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

// A frame metric with only every `step`-th frame (sampled_every): the
// frames a subsampled request covers.
FrameMetricResult sampled_every(FrameMetricResult result, int step) {
    if (step <= 1 || std::none_of(result.frame.begin(), result.frame.end(), [step](int f) { return f % step != 0; })) {
        return result;
    }
    FrameMetricResult kept{result.key, {}, {}, {}, result.provenance, result.av1_grain_dav1d};
    const bool exact = result.exact.size() == result.frame.size();
    for (std::size_t i = 0; i < result.frame.size(); ++i) {
        if (result.frame[i] % step == 0) {
            kept.frame.push_back(result.frame[i]);
            kept.time.push_back(result.time[i]);
            kept.values.push_back(result.values[i]);
            if (exact) {
                kept.exact.push_back(result.exact[i]);
            }
        }
    }
    return kept;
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
        return compared_dimensions(source, distorted,
                                   scale_direction_from(context->at("scale_direction").get<std::string>()),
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

void merge_legacy(const std::filesystem::path& legacy, const std::filesystem::path& directory) {
    std::error_code error;
    std::filesystem::directory_iterator item(legacy, error);
    for (; !error && item != std::filesystem::directory_iterator(); item.increment(error)) {
        const std::filesystem::path target = directory / item->path().filename();
        std::error_code ignored;
        if (std::filesystem::exists(target, ignored)) {
            if (item->is_regular_file(ignored)) {
                std::filesystem::remove(item->path(), ignored);
            }
        } else {
            std::filesystem::rename(item->path(), target, ignored);
        }
    }
    std::error_code ignored;
    std::filesystem::remove(legacy, ignored);  // only if it is empty now
}

}  // namespace

namespace {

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
                                        const std::string& backend, const nlohmann::json& context) {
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
            if (backend == "cpu" && is_vship_id(concrete.implementation_compatibility_id)) {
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

namespace {

// What the saved scores know of files, kept for the process: their sampled
// hashes, video fingerprints and stream fingerprints by path identity (each
// read once), and each base's comparisons as their identity.json and
// context.json record them (each read again when either file changes:
// another process, the command line or another window, saves comparisons
// too).
struct RecordedComparison {
    std::filesystem::path folder;
    nlohmann::json recipe;
    std::string source_path, source_sampled, source_video, source_stream;
    // Whether its reference's stream was recorded, in this form: empty for a
    // reference with none to read (raw pictures).
    bool source_stream_recorded = false;
    // Files confirmed since by their streams to be its reference and its test
    // video at other paths or times (identity.json's "confirmed"): found by
    // their paths as the recorded ones are.
    std::vector<std::string> source_confirmed, distorted_confirmed;
    std::string distorted_path, distorted_sampled;
    std::string distorted_rate, distorted_head, distorted_stream;
    // Whether its test video's stream was recorded, in this form: empty for
    // one with none to read (raw pictures).
    bool distorted_stream_recorded = false;
    // One saved before identity.json was recorded (before 2026-11-18): only
    // its recipe and the paths its context.json saved, the other texts
    // empty (folder_named_by_saved_paths).
    bool named_by_paths = false;
    std::string saved_source, saved_distorted;
    // Its folder's time when it was read (as_read).
    std::filesystem::file_time_type folder_time{};
};

// A comparison folder as last read: its time as its folder's listing gave
// it, and what its identity.json and context.json recorded (nothing where
// either was missing or unreadable).
struct ReadComparison {
    std::filesystem::file_time_type folder_time;
    std::shared_ptr<const RecordedComparison> recorded;
};

// The saved comparisons recorded under a base (recorded_comparisons).
using RecordedList = std::vector<std::shared_ptr<const RecordedComparison>>;

// A base's comparison folders as last listed and read, kept for the process
// (recorded_comparisons).
struct Listing {
    // Whether its folder was listed, and the folder's time then (none where
    // there was no folder).
    bool listed = false;
    std::optional<std::filesystem::file_time_type> folder_time;
    // By folder, and those with a record.
    std::map<std::filesystem::path, ReadComparison> folders;
    std::shared_ptr<const RecordedList> list = std::make_shared<const RecordedList>();
    // The folders this process changed since (recorded_changed), each by the
    // number of its latest change; and the number of the latest change to
    // the whole folder (recorded_forgotten), 0 for none since it was listed.
    std::map<std::filesystem::path, std::uint64_t> changed;
    std::uint64_t forgotten = 0;
};

struct KnownFiles {
    std::mutex mutex;
    VideoFingerprinter fingerprinter;
    StreamFingerprinter stream_fingerprinter;
    std::map<std::string, std::optional<std::string>> sampled;
    std::map<std::string, std::optional<std::string>> video;
    // The video fingerprints being made (video_of), by file: the answer, or
    // none where the one making it was stopped.
    std::map<std::string, std::shared_future<std::optional<std::optional<std::string>>>> video_pending;
    // Read (or recorded) by file identity and packets; and those whose read
    // failed (not cancelled), not read again in this process, nor taken for
    // another stream.
    std::map<std::pair<std::string, int>, std::string> stream;
    std::set<std::pair<std::string, int>> stream_failed;
    // The files taken for those saved by their samples, size and time
    // (same_by_samples), by identity: said in the log once.
    std::set<std::string> taken_by_samples;
    // The files found by their streams to be a comparison's reference (true)
    // or test video at another path or time, by the comparison's folder, by
    // identity (note_confirmed), until its identity.json records them.
    std::map<std::filesystem::path, std::set<std::pair<bool, std::string>>> confirmed;
    // By base. A Listing's folders and list are changed only by the thread
    // that holds `listing` as well as `mutex`: that thread reads them with
    // `listing` alone.
    std::map<std::filesystem::path, Listing> recorded;
    std::mutex listing;
    // Numbers this process's changes to the comparisons' files
    // (recorded_changed, recorded_forgotten).
    std::uint64_t changes = 0;
};

KnownFiles& known_files() {
    static KnownFiles known;
    return known;
}

// This process wrote the identity.json or context.json of the comparison in
// `folder`, made it or deleted it: it is read again (or dropped) at the next
// lookup (recorded_comparisons), whatever the file system did to the times.
void recorded_changed(const std::filesystem::path& folder) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    for (auto& [base, listing] : known.recorded) {
        // A listing being made has it read again too, after.
        listing.changed[base / format_folder / folder.filename()] = known.changes;
    }
}

// This process deleted comparisons under `base` (Settings' Clear): its
// folder is listed again at the next lookup.
void recorded_forgotten(const std::filesystem::path& base) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    ++known.changes;
    if (const auto found = known.recorded.find(base); found != known.recorded.end()) {
        found->second.forgotten = known.changes;
    }
}

std::optional<std::string> sampled_of(const std::filesystem::path& file) {
    const std::string identity = file_identity(file);
    KnownFiles& known = known_files();
    {
        const std::lock_guard lock(known.mutex);
        if (const auto found = known.sampled.find(identity); found != known.sampled.end()) {
            return found->second;
        }
    }
    std::optional<std::string> hash = sampled_file_hash(file);
    const std::lock_guard lock(known.mutex);
    known.sampled[identity] = hash;
    return hash;
}

// The video fingerprint of `file`, made once per process: a caller asking
// while another makes it waits for that answer (without the mutex). One
// stopped by `cancel` is not kept; a caller that waited for it then makes it
// itself, unless its own `cancel` stopped too.
std::optional<std::string> video_of(const std::filesystem::path& file, const CancelToken& cancel = CancelToken()) {
    const std::string identity = file_identity(file);
    KnownFiles& known = known_files();
    while (true) {
        VideoFingerprinter fingerprinter;
        std::shared_future<std::optional<std::optional<std::string>>> pending;
        std::promise<std::optional<std::optional<std::string>>> answer;
        {
            const std::lock_guard lock(known.mutex);
            if (const auto found = known.video.find(identity); found != known.video.end()) {
                return found->second;
            }
            // One recorded for this file before (another comparison of the
            // same reference): no decoding.
            for (const auto& [base, listing] : known.recorded) {
                for (const auto& [folder, read] : listing.folders) {
                    if (read.recorded && read.recorded->source_path == identity &&
                        !read.recorded->source_video.empty()) {
                        known.video[identity] = read.recorded->source_video;
                        return read.recorded->source_video;
                    }
                }
            }
            if (const auto making = known.video_pending.find(identity); making != known.video_pending.end()) {
                pending = making->second;
            } else {
                fingerprinter = known.fingerprinter;
                if (!fingerprinter) {
                    return std::nullopt;
                }
                known.video_pending.emplace(identity, answer.get_future().share());
            }
        }
        if (pending.valid()) {
            if (const std::optional<std::optional<std::string>> made = pending.get()) {
                return *made;
            }
            if (cancel.cancelled()) {
                return std::nullopt;
            }
            continue;  // the one making it was stopped: made here
        }
        // Ends the wait of those waiting for it, whatever happens here.
        std::optional<std::optional<std::string>> made;
        struct Answers {
            KnownFiles& known;
            const std::string& identity;
            std::promise<std::optional<std::optional<std::string>>>& answer;
            std::optional<std::optional<std::string>>& made;
            ~Answers() {
                {
                    const std::lock_guard lock(known.mutex);
                    known.video_pending.erase(identity);
                    if (made) {
                        known.video[identity] = *made;
                    }
                }
                answer.set_value(made);
            }
        } const answers{known, identity, answer, made};
        std::optional<std::string> fingerprint = fingerprinter(file, cancel);
        if (cancel.cancelled()) {
            return std::nullopt;  // not kept: the next caller makes it
        }
        made = fingerprint;
        return fingerprint;
    }
}

// What a test video's stream fingerprint is made of: its first
// `head_packets` packets, a cheap first check, or all of them.
constexpr int head_packets = 100;

// How the lookups on this thread read streams (StreamReads): what stops
// them (none: nothing), whether they may read whole streams, and whom to
// tell first; and whether one would have read a whole stream.
struct ThreadStreamReads {
    std::optional<CancelToken> cancel;
    bool whole = false;
    std::function<void(const std::filesystem::path&)> announce;
    bool whole_wanted = false;
};
thread_local ThreadStreamReads lookup_reads;

// The stream of the file of identity `identity` (its first `packets`
// packets: all, or head_packets for a test video) that a saved comparison
// this process has read recorded for it, as its own file or as one confirmed
// since to have its stream (a master moved once: not read again for each of
// its comparisons); nothing for none. `known`'s mutex held.
std::optional<std::string> recorded_stream_locked(const KnownFiles& known, const std::string& identity, int packets) {
    const auto among = [&identity](const std::string& path, const std::vector<std::string>& confirmed) {
        return path == identity || std::find(confirmed.begin(), confirmed.end(), identity) != confirmed.end();
    };
    for (const auto& [base, listing] : known.recorded) {
        for (const auto& [folder, read] : listing.folders) {
            const RecordedComparison* recorded = read.recorded.get();
            if (recorded == nullptr) {
                continue;
            }
            if (packets == 0 && recorded->source_stream_recorded &&
                among(recorded->source_path, recorded->source_confirmed)) {
                return recorded->source_stream;
            }
            if (recorded->distorted_stream_recorded && among(recorded->distorted_path, recorded->distorted_confirmed)) {
                if (packets == 0) {
                    return recorded->distorted_stream;
                }
                if (packets == head_packets) {
                    return recorded->distorted_head;
                }
            }
        }
    }
    return std::nullopt;
}

// The stream fingerprint of `file`'s first `packets` packets (0: all), read
// once a process (a read cancelled is not kept, one failed is not tried
// again: stream_failed), or as a saved comparison recorded it for this same
// file (another comparison of the same reference: not read again). Not
// `read`: only one read or recorded before. Nothing without a stream
// fingerprinter (the setting off), not even one read before, and nothing
// kept for when one is set. Empty for a file with no coded stream to read
// (raw pictures).
std::optional<std::string> stream_of(const std::filesystem::path& file, int packets, bool read = true,
                                     const CancelToken& cancel = lookup_reads.cancel.value_or(CancelToken())) {
    const std::pair<std::string, int> key{file_identity(file), packets};
    KnownFiles& known = known_files();
    StreamFingerprinter fingerprinter;
    {
        const std::lock_guard lock(known.mutex);
        fingerprinter = known.stream_fingerprinter;
        if (!fingerprinter) {
            return std::nullopt;
        }
        if (const auto found = known.stream.find(key); found != known.stream.end()) {
            return found->second;
        }
        if (known.stream_failed.contains(key)) {
            return std::nullopt;
        }
        if (std::optional<std::string> recorded = recorded_stream_locked(known, key.first, packets)) {
            known.stream.emplace(key, *recorded);
            return recorded;
        }
    }
    if (!read || cancel.cancelled()) {
        return std::nullopt;
    }
    std::optional<std::string> fingerprint = fingerprinter(file, packets, cancel);
    if (cancel.cancelled()) {
        return std::nullopt;
    }
    const std::lock_guard lock(known.mutex);
    if (fingerprint) {
        known.stream[key] = *fingerprint;
    } else {
        known.stream_failed.insert(key);
    }
    return fingerprint;
}

// Whether a read of `file`'s stream (its first `packets` packets) failed in
// this process: not known, rather than another stream.
bool stream_failed(const std::filesystem::path& file, int packets) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    return known.stream_failed.contains({file_identity(file), packets});
}

// Whether streams are read (a stream fingerprinter set: Settings' "Recognize
// scored test videos even after they're remuxed" on).
bool streams_read() {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    return static_cast<bool>(known.stream_fingerprinter);
}

// Whether `file`'s whole stream is `recorded` (a saved comparison's), `head`
// (where recorded) checked first from its first packets. The whole stream
// is read once a process, and only where this thread's lookups may
// (StreamReads with `whole`, told first): any other lookup reads none, says
// one was wanted (take_whole_stream_wanted) and matches nothing. Nothing
// (not known) where streams are not read, or the file's could not be read
// (a share that dropped: not another stream for all that). `what` says in
// the log what the read was for.
std::optional<bool> stream_is(const std::filesystem::path& file, const std::string& recorded,
                              const std::string& head, const std::string& what) {
    if (!streams_read()) {
        return std::nullopt;
    }
    if (recorded.empty()) {
        return false;
    }
    if (!head.empty()) {
        const std::optional<std::string> first = stream_of(file, head_packets);
        if (!first) {
            return stream_failed(file, head_packets) ? std::nullopt : std::optional(false);
        }
        if (*first != head) {
            return false;  // another stream: told by its first packets
        }
    }
    std::optional<std::string> whole = stream_of(file, 0, false);
    if (!whole) {
        if (stream_failed(file, 0)) {
            return std::nullopt;
        }
        if (!lookup_reads.whole) {
            lookup_reads.whole_wanted = true;
            return false;
        }
        if (lookup_reads.cancel && lookup_reads.cancel->cancelled()) {
            return false;  // the lookup is over: nothing to read, nor to say
        }
        if (lookup_reads.announce) {
            lookup_reads.announce(file);
        }
        const auto started = std::chrono::steady_clock::now();
        whole = stream_of(file, 0);
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Read " + platform::path_text(file.filename()) + "'s whole stream to tell whether it is " +
                           what + ": " +
                           format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                                            .count(),
                                        1) +
                           " s, " + (!whole ? "not read" : *whole == recorded ? "the same stream" : "another stream"));
        if (!whole) {
            return stream_failed(file, 0) ? std::nullopt : std::optional(false);
        }
    }
    return *whole == recorded;
}

// This process found by its whole stream that the file of identity
// `identity` is the reference (`reference`) or test video of the comparison
// in `folder`, though at another path or time: kept until the comparison's
// identity.json records it (record_confirmed), so that another process
// finds it by its path without reading it again.
void note_confirmed(const std::filesystem::path& folder, bool reference, const std::string& identity) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.confirmed[folder].insert({reference, identity});
}

// Whether the file of identity `identity` is the one a comparison recorded
// as `path`, or confirmed since by its stream (`confirmed`).
bool known_as(const std::string& identity, const std::string& path, const std::vector<std::string>& confirmed) {
    return identity == path || std::find(confirmed.begin(), confirmed.end(), identity) != confirmed.end();
}

// Whether `file`, at another path or time than `recorded_path` (the
// file_identity the comparison in `folder` saved for its reference or test
// video, `reference`) but with the sampled hash saved with it, is the file
// saved. The sampled hash reads a few megabytes: a file changed between its
// samples keeps it (a copy damaged in its middle, a frame patched in place),
// and its scores would be the old file's. Where the comparison recorded the
// file's whole stream and streams are read, that stream decides (stream_is:
// read whole once, by a lookup allowed to; `head` first), and a file found
// so is noted for the comparison to record (note_confirmed). Else (none
// recorded, streams not read, or the stream could not be read) only a file
// whose size and time are those saved is taken (same_size_and_time: a move,
// a rename, a copy that keeps the time; a file written since has a new
// time, unless the tool that wrote it set the old one back), and the log
// says so once; one with another time is scored again.
bool same_by_samples(const std::filesystem::path& file, const std::filesystem::path& folder, bool reference,
                     const std::string& recorded_path, const std::string& recorded_stream, const std::string& head) {
    const std::string identity = file_identity(file);
    if (!recorded_stream.empty()) {
        if (const std::optional<bool> same =
                stream_is(file, recorded_stream, head, "a scored video moved, renamed or copied")) {
            if (*same) {
                note_confirmed(folder, reference, identity);
            }
            return *same;
        }
    }
    if (!same_size_and_time(identity, recorded_path)) {
        return false;
    }
    KnownFiles& known = known_files();
    bool first = false;
    {
        const std::lock_guard lock(known.mutex);
        first = known.taken_by_samples.insert(identity).second;
    }
    if (first) {
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Took " + platform::path_text(file.filename()) +
                           " as the file whose scores were saved: the same by its samples, its size and its time "
                           "(no stream recorded, or read, to confirm it)");
    }
    return true;
}

// Whether `candidate` was saved with the reference `source` in another file
// (a remux): its video fingerprint the same (five pictures, a cheap first
// check: a reference re-exported with a few frames changed shares it), and
// then its whole stream the one recorded (noted for the comparison to record:
// note_confirmed). With none recorded, or streams not read, it is not taken
// for it: its scores are calculated.
bool reference_remuxed(const RecordedComparison& candidate, const std::filesystem::path& source) {
    if (candidate.source_video.empty() || candidate.source_stream.empty() || !streams_read()) {
        return false;  // nothing decoded where the stream could not decide
    }
    // Its whole stream known already, and another: no pictures decoded.
    if (const std::optional<std::string> known = stream_of(source, 0, false);
        known && *known != candidate.source_stream) {
        return false;
    }
    const std::string video = video_of(source).value_or("");
    if (video.empty() || video != candidate.source_video ||
        !stream_is(source, candidate.source_stream, {}, "a scored reference remuxed").value_or(false)) {
        return false;
    }
    note_confirmed(candidate.folder, true, file_identity(source));
    return true;
}

// A test video's frame rate as identity.json records it, to the hundredth:
// a remux to MP4 can state 24.003 for 24 (an average over its rounded
// duration). Empty for none.
std::string rate_text(double fps) {
    if (!(fps > 0.0)) {
        return {};
    }
    char text[32];
    std::snprintf(text, sizeof text, "%.2f", fps);
    return text;
}

std::string text_at(const nlohmann::json& data, const char* side, const char* field) {
    const nlohmann::json value = data.value(side, nlohmann::json::object()).value(field, nlohmann::json());
    return value.is_string() ? value.get<std::string>() : std::string();
}

// The texts of a list `field` of `side` in identity.json `data`: none where
// it is not a list of texts.
std::vector<std::string> texts_at(const nlohmann::json& data, const char* side, const char* field) {
    std::vector<std::string> texts;
    const nlohmann::json value = data.value(side, nlohmann::json::object()).value(field, nlohmann::json());
    if (value.is_array()) {
        for (const nlohmann::json& text : value) {
            if (text.is_string()) {
                texts.push_back(text.get<std::string>());
            }
        }
    }
    return texts;
}

// Whether identity.json `data` recorded the stream of its test video (or
// its reference: `side` "source") in the form stream_fingerprint makes now:
// one recorded in another (or before forms were recorded: 1) is as if none
// were, read again and never matched.
bool stream_of_this_format(const nlohmann::json& data, const char* side = "distorted") {
    const nlohmann::json format = data.value(side, nlohmann::json::object()).value("stream_format", nlohmann::json());
    return format.is_number_integer() && format.get<int>() == stream_fingerprint_format;
}

// What the comparison in `folder` (whose time is `folder_time`) recorded in
// its identity.json and context.json. Saved before identity.json was
// recorded, only its recipe and the paths its context.json saved
// (`saved_source`, `saved_distorted`), to know it by its folder's name
// (folder_named_by_saved_paths). Nothing where context.json has no recipe or
// cannot be read.
ReadComparison recorded_as(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                           const std::optional<nlohmann::json>& identity, const std::optional<nlohmann::json>& recipe,
                           const std::string& saved_source, const std::string& saved_distorted) {
    ReadComparison read{folder_time, nullptr};
    if (!recipe || recipe->is_null()) {
        return read;
    }
    if (!identity) {
        if (!saved_source.empty() && !saved_distorted.empty()) {
            // Field by field: clang's -Wmissing-field-initializers (an error on the Mac) refuses a brace list that
            // leaves fields out.
            RecordedComparison recorded;
            recorded.folder = folder;
            recorded.recipe = *recipe;
            recorded.named_by_paths = true;
            recorded.saved_source = saved_source;
            recorded.saved_distorted = saved_distorted;
            recorded.folder_time = folder_time;
            read.recorded = std::make_shared<const RecordedComparison>(std::move(recorded));
        }
        return read;
    }
    if (identity->is_object()) {
        RecordedComparison recorded;
        recorded.folder = folder;
        recorded.recipe = *recipe;
        recorded.source_path = text_at(*identity, "source", "path");
        recorded.source_sampled = text_at(*identity, "source", "sampled");
        recorded.source_video = text_at(*identity, "source", "video");
        if (stream_of_this_format(*identity, "source")) {
            recorded.source_stream = text_at(*identity, "source", "stream");
            recorded.source_stream_recorded = true;
        }
        recorded.source_confirmed = texts_at(*identity, "source", "confirmed");
        recorded.distorted_path = text_at(*identity, "distorted", "path");
        recorded.distorted_confirmed = texts_at(*identity, "distorted", "confirmed");
        recorded.distorted_sampled = text_at(*identity, "distorted", "sampled");
        recorded.distorted_rate = text_at(*identity, "distorted", "rate");
        if (stream_of_this_format(*identity)) {
            recorded.distorted_head = text_at(*identity, "distorted", "stream_head");
            recorded.distorted_stream = text_at(*identity, "distorted", "stream");
            recorded.distorted_stream_recorded = true;
        }
        recorded.folder_time = folder_time;
        read.recorded = std::make_shared<const RecordedComparison>(std::move(recorded));
    }
    return read;
}

// Its folder's files read.
ReadComparison read_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time) {
    const std::optional<nlohmann::json> context = read_json(folder / "context.json");
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    // The saved paths as the index takes them (saved_index.cpp), only where
    // they are needed: reading the whole comparison takes longer. Not for an
    // identity.json there and unreadable (held open by another program): a
    // save may be changing it.
    std::string saved_source, saved_distorted;
    std::error_code error;
    if (!identity && context && context->is_object() &&
        !std::filesystem::exists(folder / "identity.json", error) && !error) {
        if (const auto saved = saved_comparison(*context)) {
            saved_source = platform::path_text(saved->first.source);
            saved_distorted = platform::path_text(saved->first.distorted);
        }
    }
    return recorded_as(folder, folder_time, identity,
                       context && context->is_object()
                           ? std::optional(context->value("recipe", nlohmann::json()))
                           : std::nullopt,
                       saved_source, saved_distorted);
}

// As the index (saved_index.h) recorded them: the same, without reading the
// folder's files. Its texts are empty where the folder had no such file.
ReadComparison indexed_comparison(const std::filesystem::path& folder, std::filesystem::file_time_type folder_time,
                                  const IndexedRecord& record) {
    const auto parsed = [](const std::string& text) -> std::optional<nlohmann::json> {
        if (text.empty()) {
            return std::nullopt;
        }
        nlohmann::json json = nlohmann::json::parse(text, nullptr, false);
        return json.is_discarded() ? std::nullopt : std::optional(std::move(json));
    };
    return recorded_as(folder, folder_time, parsed(record.identity), parsed(record.recipe), record.source,
                       record.distorted);
}

// Every comparison under `base` with an identity.json, or with a recipe and
// the paths its context.json saved (one saved before identity.json was
// recorded: recorded_as). Issue #136: the
// whole folder was listed at every lookup or save whose own folder is
// missing, which with thousands of comparisons, or a cache on a network
// share, held up every new row and every first save.
//
// What each folder recorded comes from the saved results' index where there
// is one (saved_index::records): reading both files of 20,000 folders, the
// first time in each session, took 3-6 min on a VM runner's disk after its
// file cache was emptied and 6 s warm; the index, 2.7 s and 0.55 s. A
// folder the index cannot vouch for (a change begun and not yet told) is
// read from its files. A change another program makes inside a folder
// without telling the index (an older version, an edit by hand) is seen once
// the index is made again, as the Saved Results tab sees it.
//
// The listing is kept for the process. The folder is listed again (a
// comparison read again only where its folder's time changed) where its own
// time changed since: comparisons saved or deleted by another process (the
// command line, another window), on a file system that changes it (NTFS,
// network shares); and after Settings' Clear. What this process saves or
// deletes is read again on its own (recorded_changed). A comparison another
// process deleted or saved again is read again when a lookup would take it
// (as_read), whatever the file system did to the folder's time; one it
// saved, on a file system that leaves the folder's time (FAT, a RAM drive),
// is found once that time changes, or in the next session.
std::shared_ptr<const RecordedList> recorded_comparisons(const std::filesystem::path& base) {
    KnownFiles& known = known_files();
    const std::lock_guard one_listing(known.listing);  // one lists, the others take what it found
    const std::filesystem::path root = base / format_folder;
    std::optional<std::filesystem::file_time_type> folder_time;
    std::error_code error;
    if (const auto time = std::filesystem::last_write_time(root, error); !error) {
        folder_time = time;
    }
    Listing* listing = nullptr;
    std::uint64_t changes = 0;
    bool whole = false;
    std::set<std::filesystem::path> changed;
    {
        const std::lock_guard lock(known.mutex);
        listing = &known.recorded[base];
        changes = known.changes;
        whole = !listing->listed || listing->forgotten != 0 || listing->folder_time != folder_time;
        if (!whole && listing->changed.empty()) {
            return listing->list;
        }
        for (const auto& [folder, number] : listing->changed) {
            changed.insert(folder);
        }
    }
    // Read without `mutex`: only this thread changes the listing's folders.
    std::map<std::filesystem::path, ReadComparison> now;
    bool listed_whole = false;  // the folder listed to its end
    std::vector<std::pair<std::filesystem::path, std::optional<ReadComparison>>> updates;
    if (whole) {
        std::vector<std::pair<std::filesystem::path, std::filesystem::file_time_type>> to_read;
        std::filesystem::directory_iterator folder(root, error);
        for (; !error && folder != std::filesystem::directory_iterator(); folder.increment(error)) {
            std::error_code unread;
            const std::filesystem::file_time_type time = folder->last_write_time(unread);
            if (unread || !folder->is_directory(unread)) {
                continue;
            }
            if (const auto known_read = listing->folders.find(folder->path());
                known_read != listing->folders.end() && known_read->second.folder_time == time &&
                !changed.contains(folder->path())) {
                now.insert(*known_read);
                continue;
            }
            to_read.emplace_back(folder->path(), time);
        }
        listed_whole = !error;
        // From the index where there is one: one read of it, not two files
        // a folder (each listed again in its folder). Those this process
        // changed are read from their files: the index may not have them yet.
        std::vector<std::string> names;
        for (const auto& [path, time] : to_read) {
            if (!changed.contains(path)) {
                names.push_back(platform::path_text(path.filename()));
            }
        }
        std::map<std::string, IndexedRecord> indexed;
        if (!names.empty()) {
            if (std::optional<std::vector<IndexedRecord>> records = saved_index::records(base, names)) {
                for (IndexedRecord& record : *records) {
                    std::string name = record.name;
                    indexed.emplace(std::move(name), std::move(record));
                }
            }
        }
        for (const auto& [path, time] : to_read) {
            const auto found =
                changed.contains(path) ? indexed.end() : indexed.find(platform::path_text(path.filename()));
            now.emplace(path, found != indexed.end() ? indexed_comparison(path, time, found->second)
                                                     : read_comparison(path, time));
        }
    } else {
        for (const std::filesystem::path& folder : changed) {
            std::error_code unread;
            const std::filesystem::file_time_type time = std::filesystem::last_write_time(folder, unread);
            if (unread || !std::filesystem::is_directory(folder, unread)) {
                updates.emplace_back(folder, std::nullopt);  // deleted
            } else {
                updates.emplace_back(folder, read_comparison(folder, time));
            }
        }
    }
    const std::lock_guard lock(known.mutex);
    if (whole) {
        listing->folders = std::move(now);
        // A listing that could not be made, or stopped part-way (a share
        // gone, access refused), serves this lookup only: kept, it would
        // stand for the rest of the session while the folder's time stays.
        listing->listed = listed_whole;
        listing->folder_time = folder_time;
        if (listing->forgotten <= changes) {
            listing->forgotten = 0;  // else cleared meanwhile: listed again next time
        }
    } else {
        for (auto& [folder, read] : updates) {
            if (read) {
                listing->folders[folder] = std::move(*read);
            } else {
                listing->folders.erase(folder);
            }
        }
    }
    // A folder changed again while it was being read is read again next time.
    std::erase_if(listing->changed, [changes](const auto& folder) { return folder.second <= changes; });
    auto list = std::make_shared<RecordedList>();
    list->reserve(listing->folders.size());
    for (const auto& [path, read] : listing->folders) {
        if (read.recorded) {
            list->push_back(read.recorded);
        }
    }
    listing->list = std::move(list);
    return listing->list;
}

// Whether the comparison `recorded`, of a kept listing, is still as it was
// read: its identity.json there (one named by its paths: its context.json
// there, still without identity.json), its folder's time the same. Where it
// is not (deleted or saved again by another process), it is read again at
// the next lookup (recorded_comparisons).
bool as_read(const RecordedComparison& recorded) {
    std::error_code error;
    const std::filesystem::file_time_type time = std::filesystem::last_write_time(recorded.folder, error);
    const bool files_as_read =
        recorded.named_by_paths
            ? std::filesystem::is_regular_file(recorded.folder / "context.json", error) &&
                  !std::filesystem::exists(recorded.folder / "identity.json", error) && !error
            : std::filesystem::is_regular_file(recorded.folder / "identity.json", error);
    if (!error && time == recorded.folder_time && files_as_read) {
        return true;
    }
    recorded_changed(recorded.folder);
    return false;
}

// The one of `candidates` (each saved for the test video `distorted` at
// its path or by its sampled hash) saved for these same files: the
// reference known, cheapest first, by its path; by its sampled hash
// (same_by_samples); by its stream (reference_remuxed: decoded only where a
// candidate recorded its pictures and its stream). In each, the test video
// at its path first, then one known by its sampled hash once it is known to
// be the file saved (same_by_samples); a way that finds no such pair leaves
// the next tried.
std::optional<RecordedComparison> same_files(const std::vector<RecordedComparison>& candidates,
                                             const std::filesystem::path& source,
                                             const std::filesystem::path& distorted) {
    const std::string source_path = file_identity(source);
    const std::string distorted_path = file_identity(distorted);
    const auto test_at_path = [&](const RecordedComparison& candidate) {
        return known_as(distorted_path, candidate.distorted_path, candidate.distorted_confirmed);
    };
    // The recorded time of a comparison's file (`reference`, or its test
    // video), -1 for none.
    const auto time_of = [](const RecordedComparison& candidate, bool reference) {
        const std::optional<IdentityParts> parts =
            identity_parts(reference ? candidate.source_path : candidate.distorted_path);
        return parts ? parts->modified_ns : -1LL;
    };
    // Of `passed`, those saved for files of one time, or else the one whose
    // time is the file's own (`now`): a file near the times of comparisons
    // saved for files of other times (2 s on a coarse grain: a copy on a FAT
    // disk of the file scored, and of a copy of it saved a second later) is
    // not known to be either. None: scored again.
    const auto one_of = [&](const std::vector<const RecordedComparison*>& passed, bool reference,
                            long long now) -> std::optional<RecordedComparison> {
        if (passed.empty()) {
            return std::nullopt;
        }
        const long long first_time = time_of(*passed.front(), reference);
        if (std::all_of(passed.begin(), passed.end(), [&](const RecordedComparison* candidate) {
                return time_of(*candidate, reference) == first_time;
            })) {
            return *passed.front();
        }
        const auto exact = std::find_if(passed.begin(), passed.end(), [&](const RecordedComparison* candidate) {
            return time_of(*candidate, reference) == now;
        });
        return exact == passed.end() ? std::nullopt : std::optional(**exact);
    };
    const auto time_now = [](const std::string& identity) {
        const std::optional<IdentityParts> parts = identity_parts(identity);
        return parts ? parts->modified_ns : -2LL;
    };
    // `by_samples`: the reference known by its samples (so by its size and
    // time, where no stream told): the same rule for it.
    const auto first = [&](const auto& same_reference, bool by_samples) -> std::optional<RecordedComparison> {
        std::vector<const RecordedComparison*> at_path;
        for (const RecordedComparison& candidate : candidates) {
            if (test_at_path(candidate) && same_reference(candidate)) {
                if (!by_samples) {
                    return candidate;
                }
                at_path.push_back(&candidate);
            }
        }
        if (std::optional<RecordedComparison> found = one_of(at_path, true, time_now(source_path))) {
            return found;
        }
        if (!at_path.empty()) {
            return std::nullopt;
        }
        std::vector<const RecordedComparison*> passed;
        for (const RecordedComparison& candidate : candidates) {
            if (!test_at_path(candidate) && same_reference(candidate) &&
                same_by_samples(distorted, candidate.folder, false, candidate.distorted_path,
                                candidate.distorted_stream, candidate.distorted_head)) {
                passed.push_back(&candidate);
            }
        }
        if (by_samples) {
            // Both sides by their samples: the reference's times must tell too.
            std::vector<const RecordedComparison*> one_reference;
            if (const std::optional<RecordedComparison> chosen = one_of(passed, true, time_now(source_path))) {
                for (const RecordedComparison* candidate : passed) {
                    if (time_of(*candidate, true) == time_of(*chosen, true)) {
                        one_reference.push_back(candidate);
                    }
                }
            }
            return one_of(one_reference, false, time_now(distorted_path));
        }
        return one_of(passed, false, time_now(distorted_path));
    };
    if (auto found = first(
            [&](const RecordedComparison& candidate) {
                return known_as(source_path, candidate.source_path, candidate.source_confirmed);
            },
            false)) {
        return found;
    }
    const std::string source_sampled = sampled_of(source).value_or("");
    if (!source_sampled.empty()) {
        if (auto found = first(
                [&](const RecordedComparison& candidate) {
                    return candidate.source_sampled == source_sampled &&
                           same_by_samples(source, candidate.folder, true, candidate.source_path,
                                           candidate.source_stream, {});
                },
                true)) {
            return found;
        }
    }
    return first([&](const RecordedComparison& candidate) { return reference_remuxed(candidate, source); }, false);
}

// A folder saved for the same test stream in another file: a remux of it
// (raw, MKV or MP4), with the same reference and recipe, read at the same
// frame rate (recipe_directory), of those `recorded` (recorded_comparisons).
// Nothing is read unless a comparison of the same recipe and rate recorded a
// stream; the whole test stream only where its first packets and the
// reference matched one.
std::optional<RecordedComparison> folder_of_same_stream(const RecordedList& recorded_list,
                                                          const std::filesystem::path& source,
                                                          const std::filesystem::path& distorted,
                                                          const ComparisonRecipe& recipe) {
    // A raw stream's recipe has its rate and a remux's has none: the rates
    // are compared as identity.json records them instead.
    const auto without_rate = [](nlohmann::json identity) {
        if (identity.is_object()) {
            identity.erase("test_rate");
        }
        return identity;
    };
    const nlohmann::json identity = without_rate(recipe.identity());
    const std::string rate = rate_text(recipe.test_rate);
    std::vector<RecordedComparison> candidates;
    for (const std::shared_ptr<const RecordedComparison>& recorded : recorded_list) {
        if (!rate.empty() && recorded->distorted_rate == rate && !recorded->distorted_head.empty() &&
            !recorded->distorted_stream.empty() && without_rate(recorded->recipe) == identity) {
            candidates.push_back(*recorded);
        }
    }
    if (candidates.empty()) {
        return std::nullopt;
    }
    const std::string head = stream_of(distorted, head_packets).value_or("");
    std::erase_if(candidates, [&](const RecordedComparison& candidate) {
        return head.empty() || candidate.distorted_head != head;
    });
    if (candidates.empty()) {
        return std::nullopt;  // another stream: told by its first packets
    }
    // Any of them saved with this reference, known by its path, its sampled
    // hash or its stream (each read once, and only where needed).
    const std::string source_path = file_identity(source);
    std::erase_if(candidates, [&](const RecordedComparison& candidate) {
        if (known_as(source_path, candidate.source_path, candidate.source_confirmed)) {
            return false;
        }
        const std::string sampled = sampled_of(source).value_or("");
        if (!sampled.empty() && candidate.source_sampled == sampled &&
            same_by_samples(source, candidate.folder, true, candidate.source_path, candidate.source_stream, {})) {
            return false;
        }
        return !reference_remuxed(candidate, source);
    });
    if (candidates.empty()) {
        return std::nullopt;
    }
    // The whole stream: as recorded already, or read where this thread's
    // lookups may (StreamReads), told first.
    std::optional<std::string> whole = stream_of(distorted, 0, false);
    if (!whole) {
        if (stream_failed(distorted, 0)) {
            return std::nullopt;  // not read in this process: not tried again
        }
        if (!lookup_reads.whole) {
            lookup_reads.whole_wanted = true;
            return std::nullopt;
        }
        if (lookup_reads.cancel && lookup_reads.cancel->cancelled()) {
            return std::nullopt;  // the lookup is over: nothing to read, nor to say
        }
        if (lookup_reads.announce) {
            lookup_reads.announce(distorted);
        }
        const auto started = std::chrono::steady_clock::now();
        whole = stream_of(distorted, 0);
        const std::string stream = whole.value_or("");
        const auto same = std::find_if(candidates.begin(), candidates.end(), [&stream](const RecordedComparison& c) {
            return !stream.empty() && c.distorted_stream == stream;
        });
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Read " + platform::path_text(distorted.filename()) +
                           "'s whole stream to tell a remux of a scored test video: " +
                           format_fixed(std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
                                            .count(),
                                        1) +
                           " s, " + (stream.empty() ? "not read" : same != candidates.end() ? "a remux" : "another encode"));
        if (same == candidates.end()) {
            return std::nullopt;
        }
        note_confirmed(same->folder, false, file_identity(distorted));
        return *same;
    }
    const std::string stream = whole.value_or("");
    for (const RecordedComparison& candidate : candidates) {
        if (!stream.empty() && candidate.distorted_stream == stream) {
            note_confirmed(candidate.folder, false, file_identity(distorted));
            return candidate;
        }
    }
    return std::nullopt;
}

// The comparison of `recorded_list` saved before identity.json was recorded
// for the files `source` and `distorted` moved or renamed since. Its folder's
// name is made of its files' paths, sizes and times (recipe_directory), and a
// moved file keeps its size and time: the folder whose name, made again with
// the paths its context.json saved and the sizes and times of the files now,
// is its own name. A file that cannot be read (no size or time) matches none.
// The name was made from each path as file_identity resolves it, which
// context.json did not always save (a path through a link, as macOS's
// /var and /tmp are): both texts are tried.
std::optional<RecordedComparison> folder_named_by_saved_paths(const RecordedList& recorded_list,
                                                              const std::filesystem::path& source,
                                                              const std::filesystem::path& distorted,
                                                              const nlohmann::json& identity) {
    // A saved path's folder resolved as file_identity resolves it (identity_path), once a lookup for each folder:
    // the saved paths of many comparisons share a few folders, and the file itself has moved.
    std::map<std::string, std::filesystem::path> resolved_folders;
    const auto resolved_text = [&resolved_folders](const std::string& saved) {
        const std::filesystem::path path = platform::path_from_text(saved);
        const std::string folder = platform::path_text(path.parent_path());
        auto found = resolved_folders.find(folder);
        if (found == resolved_folders.end()) {
            found = resolved_folders.emplace(folder, identity_path(path.parent_path())).first;
        }
        return platform::path_text(found->second / path.filename());
    };
    // file_identity's ":<size>:<time>" after the path, once a lookup.
    const auto size_and_time = [](const std::filesystem::path& file) -> std::optional<std::string> {
        const std::optional<IdentityParts> parts = identity_parts(file_identity(file));
        return parts ? std::optional(":" + std::to_string(parts->size) + ":" + std::to_string(parts->modified_ns))
                     : std::nullopt;
    };
    std::optional<std::optional<std::string>> source_tail, distorted_tail;
    for (const std::shared_ptr<const RecordedComparison>& recorded : recorded_list) {
        if (!recorded->named_by_paths || recorded->recipe != identity) {
            continue;
        }
        if (!source_tail) {
            source_tail = size_and_time(source);
            distorted_tail = size_and_time(distorted);
        }
        if (!*source_tail || !*distorted_tail) {
            return std::nullopt;
        }
        const std::string folder_name = platform::path_text(recorded->folder.filename());
        const auto named_by = [&](const std::string& source_path, const std::string& distorted_path) {
            return hash_of(source_path + **source_tail, distorted_path + **distorted_tail, identity) == folder_name;
        };
        if (named_by(recorded->saved_source, recorded->saved_distorted)) {
            return *recorded;
        }
        const std::string source_resolved = resolved_text(recorded->saved_source);
        const std::string distorted_resolved = resolved_text(recorded->saved_distorted);
        if ((source_resolved != recorded->saved_source || distorted_resolved != recorded->saved_distorted) &&
            named_by(source_resolved, distorted_resolved)) {
            return *recorded;
        }
    }
    return std::nullopt;
}

// The comparison of `recorded_list` saved for the same files under other
// paths.
std::optional<RecordedComparison> folder_of_same_files_in(const RecordedList& recorded_list,
                                                            const std::filesystem::path& source,
                                                            const std::filesystem::path& distorted,
                                                            const ComparisonRecipe& recipe) {
    const nlohmann::json identity = recipe.identity();
    const std::string distorted_path = file_identity(distorted);
    std::optional<std::string> distorted_sampled;
    std::vector<RecordedComparison> candidates;
    // The file first, the recipe only where it is the same: comparing the
    // recipes (JSON) of thousands of comparisons takes longer.
    for (const std::shared_ptr<const RecordedComparison>& recorded : recorded_list) {
        bool same = known_as(distorted_path, recorded->distorted_path, recorded->distorted_confirmed);
        if (!same && !recorded->distorted_sampled.empty()) {
            if (!distorted_sampled) {
                distorted_sampled = sampled_of(distorted).value_or("");
            }
            same = !distorted_sampled->empty() && *distorted_sampled == recorded->distorted_sampled;
        }
        if (same && recorded->recipe == identity) {
            candidates.push_back(*recorded);
        }
    }
    if (!candidates.empty()) {
        if (std::optional<RecordedComparison> same = same_files(candidates, source, distorted)) {
            return same;
        }
    }
    if (std::optional<RecordedComparison> named = folder_named_by_saved_paths(recorded_list, source, distorted,
                                                                               identity)) {
        return named;
    }
    // Not this file: perhaps its stream in another (a remux).
    return folder_of_same_stream(recorded_list, source, distorted, recipe);
}

// A folder saved for the same files under other paths (recipe_directory),
// as it was read.
std::optional<std::filesystem::path> folder_of_same_files(const std::filesystem::path& base,
                                                         const std::filesystem::path& source,
                                                         const std::filesystem::path& distorted,
                                                         const ComparisonRecipe& recipe) {
    // One found changed since it was read is read again and all looked at
    // again: a few times at most, should another process change them as fast.
    for (int tries = 0; tries < 4; ++tries) {
        const std::optional<RecordedComparison> found =
            folder_of_same_files_in(*recorded_comparisons(base), source, distorted, recipe);
        if (!found) {
            return std::nullopt;
        }
        if (as_read(*found)) {
            return found->folder;
        }
    }
    return std::nullopt;
}

}  // namespace

void set_video_fingerprinter(VideoFingerprinter fingerprinter) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.fingerprinter = std::move(fingerprinter);
}

void fingerprint_ahead(const std::filesystem::path& file, const CancelToken& cancel) {
    video_of(file, cancel);
}

void set_stream_fingerprinter(StreamFingerprinter fingerprinter) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    known.stream_fingerprinter = std::move(fingerprinter);
}

StreamReads::StreamReads(const CancelToken& cancel, bool whole,
                         std::function<void(const std::filesystem::path&)> announce) {
    lookup_reads.cancel = cancel;
    lookup_reads.whole = whole;
    lookup_reads.announce = std::move(announce);
}

StreamReads::~StreamReads() {
    lookup_reads.cancel.reset();
    lookup_reads.whole = false;
    lookup_reads.announce = nullptr;
}

bool take_whole_stream_wanted() {
    return std::exchange(lookup_reads.whole_wanted, false);
}

namespace {

// A comparison saved for a test video, and which of its videos' streams it
// has not recorded (record_streams): its test video's, and its reference's
// where that file is still as saved (its path, size and time; a reference
// moved since is not known for sure to be the one scored). Neither where a
// read of it failed in this process (not tried again until the next).
struct StreamsWanted {
    std::filesystem::path folder;
    bool test = false;
    std::filesystem::path reference;  // none: its stream recorded, or the file not there as saved
};

// The comparisons saved for the test video `distorted` (of identity `path`)
// that have not recorded a stream of their videos.
std::vector<StreamsWanted> streams_wanted_for(const std::filesystem::path& base, const std::filesystem::path& distorted,
                                              const std::string& path) {
    const bool test_failed = stream_failed(distorted, head_packets) || stream_failed(distorted, 0);
    // Those saved for it, as they are now (as_read): a few times at most,
    // should another process change them as fast.
    for (int tries = 0; tries < 4; ++tries) {
        std::vector<StreamsWanted> wanted;
        bool changed = false;
        // Held while it is looked through: in a range-for, the temporary
        // shared_ptr would be gone before the loop's body (C++20), and
        // another thread's listing would free the list under it.
        const std::shared_ptr<const RecordedList> listed = recorded_comparisons(base);
        // Each reference's file looked at once.
        std::map<std::string, std::filesystem::path> references;
        for (const std::shared_ptr<const RecordedComparison>& recorded : *listed) {
            if (recorded->distorted_path != path) {
                continue;
            }
            changed = !as_read(*recorded) || changed;
            StreamsWanted folder;
            folder.folder = recorded->folder;
            folder.test = !recorded->distorted_stream_recorded && !test_failed;
            if (!recorded->source_stream_recorded && !recorded->source_path.empty()) {
                auto reference = references.find(recorded->source_path);
                if (reference == references.end()) {
                    const std::optional<IdentityParts> parts = identity_parts(recorded->source_path);
                    const std::filesystem::path file = parts ? parts->file : std::filesystem::path();
                    const bool there = !file.empty() && file_identity(file) == recorded->source_path &&
                                       !stream_failed(file, 0);
                    reference = references.emplace(recorded->source_path, there ? file : std::filesystem::path())
                                    .first;
                }
                folder.reference = reference->second;
            }
            if (folder.test || !folder.reference.empty()) {
                wanted.push_back(std::move(folder));
            }
        }
        if (!changed) {
            return wanted;
        }
    }
    return {};
}

}  // namespace

void saved_comparison_deleted(const std::filesystem::path& folder) {
    recorded_changed(folder);
}

bool streams_wanted(const std::filesystem::path& base, const std::filesystem::path& distorted) {
    return !streams_wanted_for(base, distorted, file_identity(distorted)).empty();
}

bool record_streams(const std::filesystem::path& base, const std::filesystem::path& distorted,
                    const CancelToken& cancel, const std::function<void(const std::filesystem::path&)>& reading) {
    const std::string path = file_identity(distorted);
    const std::vector<StreamsWanted> wanted = streams_wanted_for(base, distorted, path);
    if (wanted.empty()) {
        return false;  // nothing saved for it, or its streams recorded already: nothing read
    }
    const auto started = std::chrono::steady_clock::now();
    // Each file's stream as read (or recorded with another comparison of the
    // same file: not read again), the files read named for the log.
    std::vector<std::string> read_names, failed_names;
    const auto stream_of_file = [&](const std::filesystem::path& file, int packets, const std::string& name) {
        std::optional<std::string> stream = stream_of(file, packets, false);
        if (!stream && !cancel.cancelled() && !stream_failed(file, packets)) {
            if (reading && packets == 0) {
                reading(file);
            }
            stream = stream_of(file, packets, true, cancel);
            if (packets == 0) {
                (stream || cancel.cancelled() ? read_names : failed_names).push_back(name);
            }
        }
        return stream;
    };
    std::optional<std::string> head, stream;
    if (std::any_of(wanted.begin(), wanted.end(), [](const StreamsWanted& folder) { return folder.test; })) {
        const std::string name = platform::path_text(distorted.filename());
        head = stream_of_file(distorted, head_packets, name);
        stream = head ? stream_of_file(distorted, 0, name) : std::nullopt;
        if (!head && !cancel.cancelled()) {
            failed_names.push_back(name);
        }
    }
    // Each reference once.
    std::map<std::filesystem::path, std::optional<std::string>> references;
    for (const StreamsWanted& folder : wanted) {
        if (!folder.reference.empty() && !references.contains(folder.reference) && !cancel.cancelled()) {
            references.emplace(folder.reference,
                               stream_of_file(folder.reference, 0,
                                              "the reference " + platform::path_text(folder.reference.filename())));
        }
    }
    const auto joined = [](const std::vector<std::string>& names) {
        std::string text;
        for (const std::string& name : names) {
            text += (text.empty() ? "" : ", ") + name;
        }
        return text;
    };
    if (!read_names.empty() || !failed_names.empty() || cancel.cancelled()) {
        app_log::write(app_log::Level::info, "vml.metric_cache",
                       "Read the streams of the videos of comparisons saved for " +
                           platform::path_text(distorted.filename()) + ", for a remux to keep their scores: " +
                           format_fixed(
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(), 1) +
                           " s" + (read_names.empty() ? "" : ", read " + joined(read_names)) +
                           (failed_names.empty() ? "" : ", not read " + joined(failed_names)) +
                           (cancel.cancelled() ? ", stopped" : ""));
    }
    if (cancel.cancelled() || file_identity(distorted) != path) {
        return false;  // stopped, or the file changed meanwhile
    }
    // Each reference as it was before its read: one changed meanwhile is not recorded.
    std::map<std::filesystem::path, std::string> reference_identities;
    for (const auto& [reference, reference_stream] : references) {
        if (reference_stream) {
            reference_identities.emplace(reference, file_identity(reference));
        }
    }
    bool recorded_any = false;
    for (const StreamsWanted& folder : wanted) {
        std::optional<nlohmann::json> identity = read_json(folder.folder / "identity.json");
        if (!identity || !identity->is_object() || text_at(*identity, "distorted", "path") != path) {
            continue;  // saved again for another file meanwhile
        }
        bool changed = false;
        if (folder.test && head && stream) {
            (*identity)["distorted"]["stream_head"] = *head;
            (*identity)["distorted"]["stream"] = *stream;
            // Confirmed against no stream: not vouched for by this one.
            (*identity)["distorted"].erase("confirmed");
            (*identity)["distorted"]["stream_format"] = stream_fingerprint_format;
            changed = true;
        }
        // A reference with no coded stream to read (raw pictures) is recorded
        // with an empty one: no other process wants it again.
        const auto read = references.find(folder.reference);
        if (!folder.reference.empty() && read != references.end() && read->second &&
            reference_identities[folder.reference] == text_at(*identity, "source", "path")) {
            (*identity)["source"]["stream"] = *read->second;
            (*identity)["source"].erase("confirmed");  // confirmed against no stream
            (*identity)["source"]["stream_format"] = stream_fingerprint_format;
            changed = true;
        }
        if (!changed) {
            continue;
        }
        saved_index::changing(folder.folder);
        try {
            write_atomically(folder.folder / "identity.json", python_json_compact(*identity));
            recorded_changed(folder.folder);
            recorded_any = true;
        } catch (const std::exception&) {
            // a record only: the scores stay found by the files' paths and sampled hashes
        }
        saved_index::changed(folder.folder);
    }
    return recorded_any;
}

namespace {

// How many files confirmed by their streams a comparison's side keeps (the
// latest): a file kept in a few places, or moved a few times.
constexpr std::size_t confirmed_kept = 8;

// The files this process noted for the reference (`reference`) or test
// video of the comparison in `folder` (note_confirmed), taken: recorded now.
std::vector<std::string> take_confirmed(const std::filesystem::path& folder, bool reference) {
    KnownFiles& known = known_files();
    const std::lock_guard lock(known.mutex);
    std::vector<std::string> taken;
    const auto found = known.confirmed.find(folder);
    if (found == known.confirmed.end()) {
        return taken;
    }
    for (auto it = found->second.begin(); it != found->second.end();) {
        if (it->first == reference) {
            taken.push_back(it->second);
            it = found->second.erase(it);
        } else {
            ++it;
        }
    }
    if (found->second.empty()) {
        known.confirmed.erase(found);
    }
    return taken;
}

// A side's "confirmed" list: `recorded` and `noted` (the later last), its own
// `path` and the files that could not be read left out, the latest kept.
// Whether it holds any.
bool set_confirmed(nlohmann::json& side, std::vector<std::string> recorded, const std::vector<std::string>& noted) {
    const std::string path = side.value("path", std::string());
    for (const std::string& identity : noted) {
        std::erase(recorded, identity);
        recorded.push_back(identity);
    }
    std::erase_if(recorded, [&path](const std::string& identity) { return identity == path || !identity_parts(identity); });
    if (recorded.size() > confirmed_kept) {
        recorded.erase(recorded.begin(), recorded.end() - static_cast<std::ptrdiff_t>(confirmed_kept));
    }
    if (recorded.empty()) {
        side.erase("confirmed");
        return false;
    }
    side["confirmed"] = recorded;
    return true;
}

}  // namespace

bool cache_parts::record_confirmed(const std::filesystem::path& directory) {
    std::vector<std::string> noted[2] = {take_confirmed(directory, true), take_confirmed(directory, false)};
    if (noted[0].empty() && noted[1].empty()) {
        return false;
    }
    std::optional<nlohmann::json> identity = read_json(directory / "identity.json");
    if (!identity || !identity->is_object()) {
        return false;
    }
    for (const auto& [index, side] : {std::pair(0, "source"), std::pair(1, "distorted")}) {
        if (!noted[index].empty() && (*identity)[side].is_object()) {
            set_confirmed((*identity)[side], texts_at(*identity, side, "confirmed"), noted[index]);
        }
    }
    const saved_index::Change change(directory);
    try {
        write_atomically(directory / "identity.json", python_json_compact(*identity));
        recorded_changed(directory);
        return true;
    } catch (const std::exception&) {
        return false;  // a record only: the file is read again by the next process
    }
}

void cache_parts::record_identity(const std::filesystem::path& directory, const std::filesystem::path& source,
                                  const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                  bool only_if_missing) {
    std::error_code error;
    if (only_if_missing && std::filesystem::exists(directory / "identity.json", error)) {
        return;
    }
    // What this folder recorded before (a metric added since): the
    // reference's picture fingerprint is taken from it where it is of this
    // same file, rather than decoded again by each process's first save.
    const std::optional<nlohmann::json> before = read_json(directory / "identity.json");
    const std::string source_identity = file_identity(source);
    nlohmann::json source_side = {{"path", source_identity}, {"sampled", sampled_of(source).value_or("")}};
    const bool recorded_video = before && before->is_object() && text_at(*before, "source", "path") == source_identity &&
                                !text_at(*before, "source", "video").empty();
    if (recorded_video) {
        source_side["video"] = text_at(*before, "source", "video");
    } else if (const std::optional<std::string> video = video_of(source)) {
        source_side["video"] = *video;
    }
    // Its stream, for a remux of it to be known by (reference_remuxed),
    // where it has been read, else as recorded before for this same file:
    // record_streams reads it apart from the saving.
    std::optional<std::string> source_stream = stream_of(source, 0, false);
    if (!source_stream && before && before->is_object() && text_at(*before, "source", "path") == source_identity &&
        !text_at(*before, "source", "stream").empty() && stream_of_this_format(*before, "source")) {
        source_stream = text_at(*before, "source", "stream");
    }
    if (source_stream) {
        source_side["stream"] = *source_stream;
        source_side["stream_format"] = stream_fingerprint_format;
    }
    nlohmann::json distorted_side = {{"path", file_identity(distorted)},
                                     {"sampled", sampled_of(distorted).value_or("")}};
    if (const std::string rate = rate_text(recipe.test_rate); !rate.empty()) {
        distorted_side["rate"] = rate;
    }
    // The test stream, for a remux of it to be known by, where it has been
    // read (a lookup that matched it): reading it takes as long as reading
    // the file, which record_streams does apart from the saving.
    std::optional<std::string> head = stream_of(distorted, head_packets, false);
    std::optional<std::string> stream = stream_of(distorted, 0, false);
    if (!head || !stream) {
        // Or as recorded before for this same file (a metric added since).
        if (before && before->is_object() && text_at(*before, "distorted", "path") == file_identity(distorted) &&
            !text_at(*before, "distorted", "stream").empty() && stream_of_this_format(*before)) {
            head = text_at(*before, "distorted", "stream_head");
            stream = text_at(*before, "distorted", "stream");
        }
    }
    if (head && stream) {
        distorted_side["stream_head"] = *head;
        distorted_side["stream"] = *stream;
        distorted_side["stream_format"] = stream_fingerprint_format;
    }
    // The files confirmed by their streams to be these (note_confirmed), as
    // recorded before and noted since: confirmed against the stream recorded
    // before, so dropped where the side now records another (or one where
    // there was none), else a stale confirmation would give old files the
    // new stream.
    const bool before_read = before && before->is_object();
    for (const auto& [side, name, reference] :
         {std::tuple(&source_side, "source", true), std::tuple(&distorted_side, "distorted", false)}) {
        std::vector<std::string> noted = take_confirmed(directory, reference);
        std::vector<std::string> recorded =
            before_read ? texts_at(*before, name, "confirmed") : std::vector<std::string>();
        const std::optional<std::string> was =
            before_read && stream_of_this_format(*before, name) ? std::optional(text_at(*before, name, "stream"))
                                                                : std::nullopt;
        const std::optional<std::string> now =
            side->contains("stream") ? std::optional(side->value("stream", std::string())) : std::nullopt;
        if (now && now != was) {
            noted.clear();
            recorded.clear();
        }
        set_confirmed(*side, std::move(recorded), noted);
    }
    const nlohmann::json identity = {
        {"format", 1}, {"source", std::move(source_side)}, {"distorted", std::move(distorted_side)}};
    try {
        write_atomically(directory / "identity.json", python_json_compact(identity));
        recorded_changed(directory);
    } catch (const std::exception&) {
        return;  // a record only: the scores are saved without it
    }
}

std::filesystem::path recipe_directory(const std::filesystem::path& base, const std::filesystem::path& source,
                                       const std::filesystem::path& distorted, const ComparisonRecipe& recipe) {
    const std::filesystem::path root = base / format_folder;
    const std::string source_identity = file_identity(source);
    const std::string distorted_identity = file_identity(distorted);
    const nlohmann::json identity = recipe.identity();
    const std::filesystem::path directory = root / hash_of(source_identity, distorted_identity, identity);
    std::error_code error;
    if (std::filesystem::exists(directory, error) || !std::filesystem::is_directory(root, error)) {
        return directory;
    }
    std::vector<std::string> algorithms{recipe.scale_algorithm};
    // The older identity had a folder per scaling algorithm, a resolution test's too.
    for (const std::string_view algorithm : scalers) {
        if (algorithm != recipe.scale_algorithm) {
            algorithms.emplace_back(algorithm);
        }
    }
    nlohmann::json legacy_identity = identity;
    if (recipe.resample_test) {
        // A resolution test's scores come from its own scaling algorithm:
        // only the folder of that one is its, under the identity before
        // tests had one.
        algorithms = {recipe.resample_test->scaler};
        legacy_identity["resample_test"].erase("scaler");
    }
    std::vector<std::filesystem::path> legacy;
    for (const std::string& algorithm : algorithms) {
        nlohmann::json old_identity = legacy_identity;
        old_identity["scale_algorithm"] = algorithm;
        const std::filesystem::path path = root / hash_of(source_identity, distorted_identity, old_identity);
        if (std::filesystem::is_directory(path, error)) {
            legacy.push_back(path);
        }
    }
    if (legacy.empty()) {
        // The same files saved under other paths: renamed, moved, copied, or
        // a remuxed reference.
        return folder_of_same_files(base, source, distorted, recipe).value_or(directory);
    }
    std::vector<std::filesystem::path> merged = legacy;
    merged.push_back(directory);
    const saved_index::Change change(merged);
    std::filesystem::rename(legacy.front(), directory, error);
    if (error) {
        return legacy.front();  // nothing moved: told as they are
    }
    recorded_changed(legacy.front());
    recorded_changed(directory);
    for (std::size_t i = 1; i < legacy.size(); ++i) {
        merge_legacy(legacy[i], directory);
        recorded_changed(legacy[i]);
    }
    return directory;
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

bool made_as_chosen(const std::string& key, const std::optional<std::string>& choice, const std::string& produced,
                    const std::function<bool(const std::string&)>& gpu_can_score) {
    if (choice == "cpu") {
        return produced == "cpu";
    }
    if (choice == "gpu" && produced == "cpu") {
        return !gpu_can_score(key);
    }
    return true;
}

std::filesystem::path metric_path(const std::filesystem::path& directory, const MetricRequestSpec& spec) {
    return own_metric_path(directory, saved_spec(spec));
}

bool run_takes(const std::filesystem::path& folder, const MetricRequestSpec& spec, const std::filesystem::path& file,
               const MetricProvenance& made, const std::optional<std::string>& choice,
               const std::function<bool(const std::string&)>& gpu_can_score, const std::vector<ColourTags>& infos,
               bool resolution_test) {
    // A SSIMULACRA2 or Butteraugli request that leaves the device open reads
    // each implementation's file (auto_perceptual_candidates): the one this
    // score's implementation is saved in (stored_spec).
    const MetricRequestSpec read = is_auto_perceptual(spec) ? stored_spec(spec, made) : spec;
    return file.filename() == metric_path(folder, read).filename() &&
           made_as_chosen(spec.key, choice, made.compute_backend, gpu_can_score) &&
           answers(spec, made, infos, resolution_test);
}

std::vector<std::string> reusable_keys(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                                       const std::map<std::string, std::string>& backends,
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
        std::optional<std::string> choice;
        if (const auto found = backends.find(spec.key); found != backends.end()) {
            choice = found->second;
        }
        if (made_as_chosen(spec.key, choice, metric->provenance.compute_backend, gpu_can_score) &&
            answers(spec, metric->provenance, infos, resolution_test)) {
            kept.push_back(spec.key);
        }
    }
    return kept;
}

MetricResultSet reusable(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                         const std::map<std::string, std::string>& backends,
                         const std::function<bool(const std::string&)>& gpu_can_score,
                         const std::vector<ColourTags>& infos) {
    MetricResultSet kept;
    for (const std::string& key : reusable_keys(result, specs, backends, gpu_can_score, infos)) {
        kept.copy_from(result.metric_results, key);
    }
    return kept;
}

std::filesystem::path store_result(const std::filesystem::path& base, const std::filesystem::path& source,
                                   const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                   const ComparisonResult& result, const std::string& label,
                                   const std::vector<MetricRequestSpec>& specs) {
    const std::filesystem::path directory = recipe_directory(base, source, distorted, recipe);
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
    const std::filesystem::path directory = recipe_directory(base, source, distorted, recipe);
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
    std::error_code error;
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

namespace {

// The bitrate saved beside the scores (bitrate_store.h): saved results too.
std::uintmax_t saved_bitrate_bytes(const std::filesystem::path& base) {
    std::uintmax_t bytes = 0;
    std::error_code error;
    std::filesystem::directory_iterator bitrate(bitrate_store_folder(base), error);
    for (; !error && bitrate != std::filesystem::directory_iterator(); bitrate.increment(error)) {
        std::error_code ignored;
        if (const std::uintmax_t size = bitrate->file_size(ignored); !ignored) {
            bytes += size;
        }
    }
    return bytes;
}

}  // namespace

CacheSummary cache_summary(const std::filesystem::path& base, const std::function<bool()>& stopped) {
    CacheSummary summary;
    // From the index (saved_index.h), which knows each comparison's files.
    if (const std::optional<std::vector<IndexedComparison>> indexed = saved_index::comparisons(base, stopped)) {
        for (const IndexedComparison& comparison : *indexed) {
            ++summary.comparisons;
            summary.bytes += comparison.bytes;
            summary.saved.push_back({base / format_folder / platform::path_from_text(comparison.name),
                                     comparison.saved, comparison.bytes});
        }
        summary.bytes += saved_bitrate_bytes(base);
        return summary;
    }
    if (stopped && stopped()) {
        return summary;  // not the walk either
    }
    // Without one, walked by directory entries, which come with their sizes
    // and times on Windows: asking each file for them takes about ten times
    // as long.
    std::map<std::filesystem::path, CacheSummary::Comparison> comparisons;
    std::error_code error;
    std::filesystem::recursive_directory_iterator walk(
        base / format_folder, std::filesystem::directory_options::skip_permission_denied, error);
    for (; !error && walk != std::filesystem::recursive_directory_iterator(); walk.increment(error)) {
        if (stopped && stopped()) {
            return CacheSummary{};
        }
        std::error_code ignored;
        if (!walk->is_regular_file(ignored)) {
            continue;
        }
        const std::uintmax_t size = walk->file_size(ignored);
        if (!ignored) {
            summary.bytes += size;
        }
        // A comparison's folder holds its context.json (<base>/v2/<hash>),
        // and its saved time is its newest file's.
        if (walk.depth() == 1) {
            CacheSummary::Comparison& comparison = comparisons[walk->path().parent_path()];
            comparison.bytes += ignored ? 0 : size;
            std::error_code untimed;
            const std::filesystem::file_time_type when = walk->last_write_time(untimed);
            if (!untimed && dates_saved_comparison(platform::path_text(walk->path().filename()))) {
                comparison.saved = std::max(comparison.saved, platform::system_time(when));
            }
            if (walk->path().filename() == "context.json") {
                ++summary.comparisons;
                comparison.folder = walk->path().parent_path();  // a comparison, not a folder half-written
            }
        }
    }
    for (auto& [folder, comparison] : comparisons) {
        if (!comparison.folder.empty()) {
            summary.saved.push_back(std::move(comparison));
        }
    }
    std::sort(summary.saved.begin(), summary.saved.end(),
              [](const CacheSummary::Comparison& a, const CacheSummary::Comparison& b) { return a.saved > b.saved; });
    summary.bytes += saved_bitrate_bytes(base);
    return summary;
}

bool reference_where_saved(const std::filesystem::path& folder) {
    const std::optional<nlohmann::json> context = read_json(folder / "context.json");
    if (!context || !context->is_object() || !context->contains("source")) {
        return true;  // not a comparison this app can read: nothing to keep it for
    }
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    const bool recorded = identity && identity->is_object();
    return reference_still_there(platform::path_from_text(python_str(context->at("source"))),
                                 recorded ? text_at(*identity, "source", "path") : std::string(),
                                 recorded ? text_at(*identity, "source", "sampled") : std::string());
}

bool reference_still_there(const std::filesystem::path& source, const std::string& recorded,
                           const std::string& sampled) {
    std::error_code error;
    if (source.empty() || !std::filesystem::is_regular_file(source, error)) {
        return false;
    }
    if (recorded.empty() || recorded == file_identity(source)) {
        return true;
    }
    // Touched, or copied back, since (another time, the same samples): still
    // there for Saved Results (listed as found, kept by Clear), known by its
    // sampled hash (sampled_of, read once for each of the file's times). The
    // lookups are stricter (same_by_samples): with another time and no
    // stream to confirm it, the Videos tab scores it again, into a
    // comparison of its own.
    return !sampled.empty() && sampled_of(source) == sampled;
}

namespace {

// Deletes the bitrate saved beside the scores (bitrate_store.h), but that of
// the files of the comparisons in `kept` (by their identity.json's sampled
// hashes). The rest is read again from a file still there; a kept
// comparison's graphs have nothing else to draw it from (issue #134).
void clear_saved_bitrate(const std::filesystem::path& base, const std::vector<std::filesystem::path>& kept) {
    const std::filesystem::path folder = bitrate_store_folder(base);
    std::error_code error;
    if (kept.empty()) {
        std::filesystem::remove_all(folder, error);
        return;
    }
    std::set<std::string> wanted;
    for (const std::filesystem::path& comparison : kept) {
        for (const bool reference : {true, false}) {
            if (std::string hash = saved_content_hash(comparison, reference); !hash.empty()) {
                wanted.insert(std::move(hash));
            }
        }
    }
    std::vector<std::filesystem::path> unwanted;
    for (std::filesystem::directory_iterator entry(folder, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        if (!wanted.contains(platform::path_text(entry->path().stem()))) {
            unwanted.push_back(entry->path());
        }
    }
    for (const std::filesystem::path& path : unwanted) {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
}

}  // namespace

ClearedResults clear_saved_results(const std::filesystem::path& base, bool keep_without_reference) {
    const std::filesystem::path root = base / format_folder;
    ClearedResults cleared;
    std::error_code error;
    if (!std::filesystem::exists(root, error)) {
        clear_saved_bitrate(base, {});
        return cleared;
    }
    std::vector<std::filesystem::path> kept;
    std::vector<std::filesystem::path> deleted;
    // What is no comparison (a folder half-written, or left by a delete cut
    // short) is deleted too, as it was with everything when nothing is kept:
    // no list shows it, nothing else deletes it.
    std::vector<std::filesystem::path> strays;
    // increment(error), not a range-for: its ++ throws if reading fails.
    for (std::filesystem::directory_iterator entry(root, error);
         !error && entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        std::error_code ignored;
        if (!std::filesystem::is_regular_file(entry->path() / "context.json", ignored)) {
            strays.push_back(entry->path());
            continue;
        }
        if (keep_without_reference && !reference_where_saved(entry->path())) {
            ++cleared.kept;
            kept.push_back(entry->path());
        } else {
            deleted.push_back(entry->path());
        }
    }
    clear_saved_bitrate(base, kept);
    // The index marked before and told after, as Delete does: one cut short
    // (a file held open, the process ended) left the rows of folders it had
    // half-removed, listed and undeletable.
    std::vector<std::filesystem::path> removing = deleted;
    for (const std::filesystem::path& stray : strays) {
        if (!platform::path_text(stray.filename()).starts_with('.')) {  // .deleted: never a row
            removing.push_back(stray);
        }
    }
    saved_index::changing(removing);
    if (cleared.kept == 0) {
        std::filesystem::remove_all(root, error);  // everything, as before
        recorded_forgotten(base);
        saved_index::changed(removing);
        cleared.removed = error ? 0 : static_cast<int>(deleted.size());
        return cleared;
    }
    bool all = !error;
    for (const std::filesystem::path& folder : deleted) {
        std::error_code not_removed;
        std::filesystem::remove_all(folder, not_removed);
        all = all && !not_removed;
    }
    for (const std::filesystem::path& stray : strays) {
        std::error_code not_removed;
        std::filesystem::remove_all(stray, not_removed);  // counted as no comparison either way
    }
    recorded_forgotten(base);
    saved_index::changed(removing);
    cleared.removed = all ? static_cast<int>(deleted.size()) : 0;
    return cleared;
}

bool saved_file_at(const std::filesystem::path& folder, bool reference, const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return false;
    }
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    const char* side = reference ? "source" : "distorted";
    const std::string recorded = identity && identity->is_object() ? text_at(*identity, side, "path") : std::string();
    // Or a file confirmed since by its stream to be that one (moved, copied).
    return recorded.empty() || known_as(file_identity(path), recorded, texts_at(*identity, side, "confirmed"));
}

void rewrite_saved_paths(const std::filesystem::path& folder, const std::optional<std::filesystem::path>& source,
                         const std::optional<std::filesystem::path>& distorted) {
    const std::filesystem::path context_file = folder / "context.json";
    const std::filesystem::path identity_file = folder / "identity.json";
    std::optional<nlohmann::json> context = read_json(context_file);
    std::optional<nlohmann::json> identity = read_json(identity_file);
    if (!context || !context->is_object() || !identity || !identity->is_object()) {
        throw std::runtime_error("The saved result's files could not be read: " + platform::path_text(folder));
    }
    // `file` is what the side's info and identity describe: its own path,
    // but for a resolution test's test video, which has no file of its own.
    const auto rewrite = [&](const std::filesystem::path& path, const std::filesystem::path& file, const char* side,
                             const char* info) {
        (*context)[side] = python_path_text(path);
        if (auto found = context->find(info); found != context->end() && found->is_object()) {
            (*found)["path"] = python_path_text(file);
        }
        auto& recorded = (*identity)[side];
        if (!recorded.is_object()) {
            recorded = nlohmann::json::object();
        }
        recorded["path"] = file_identity(file);
    };
    if (source) {
        rewrite(*source, *source, "source", "source_info");
    }
    if (distorted) {
        // A resolution test's save records the reference's file as its test
        // video's (SaveTarget::test, comparison_run.h: its info and identity),
        // and the made-up path only as its "distorted".
        const bool resolution_test = python_truthy(context->value("resample_target", nlohmann::json()));
        if (resolution_test && !source) {
            throw std::runtime_error("A resolution test's test video moves only with its reference: " +
                                     platform::path_text(folder));
        }
        rewrite(*distorted, resolution_test ? *source : *distorted, "distorted", "distorted_info");
    }
    // The saved date is context.json's time (dates_saved_comparison): kept.
    std::error_code error;
    const std::filesystem::file_time_type context_time = std::filesystem::last_write_time(context_file, error);
    write_atomically(identity_file, python_json_compact(*identity));
    write_atomically(context_file, python_json_compact(*context));
    if (!error) {
        std::filesystem::last_write_time(context_file, context_time, error);
    }
    recorded_changed(folder);
}

std::optional<bool> saved_file_confirmed(const std::filesystem::path& folder, bool reference,
                                         const std::filesystem::path& file, const CancelToken& cancel) {
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    if (!identity || !identity->is_object()) {
        return std::nullopt;
    }
    const char* side = reference ? "source" : "distorted";
    const std::string path = text_at(*identity, side, "path");
    const std::string now = file_identity(file);
    if (known_as(now, path, texts_at(*identity, side, "confirmed"))) {
        return true;
    }
    // Its stream, where recorded and streams are read: read here (a job of
    // its own, so allowed to read whole streams), and it decides.
    const std::string stream = stream_of_this_format(*identity, side) ? text_at(*identity, side, "stream") : "";
    if (!stream.empty()) {
        const StreamReads reads(cancel, true);
        if (const std::optional<bool> same =
                stream_is(file, stream, reference ? "" : text_at(*identity, side, "stream_head"),
                          "a scored video moved to where Relocate files looks")) {
            if (*same) {
                note_confirmed(folder, reference, now);
            }
            return *same;
        }
    }
    return same_size_and_time(now, path) ? std::optional(true) : std::nullopt;
}

std::vector<std::string> saved_file_identities(const std::filesystem::path& folder, bool reference) {
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    if (!identity || !identity->is_object()) {
        return {};
    }
    const char* side = reference ? "source" : "distorted";
    std::vector<std::string> identities = texts_at(*identity, side, "confirmed");
    if (const std::string path = text_at(*identity, side, "path"); !path.empty()) {
        identities.insert(identities.begin(), path);
    }
    return identities;
}

std::string saved_content_hash(const std::filesystem::path& folder, bool reference) {
    const std::optional<nlohmann::json> identity = read_json(folder / "identity.json");
    return identity && identity->is_object() ? text_at(*identity, reference ? "source" : "distorted", "sampled")
                                             : std::string();
}

std::optional<BitrateStats> saved_bitrate_stats(const std::filesystem::path& base, const std::filesystem::path& folder,
                                                bool reference, SavedBitrateStats* known) {
    const std::string content = saved_content_hash(folder, reference);
    if (content.empty()) {
        return std::nullopt;
    }
    // The reading of the file its scores were made from (its size and time,
    // or one confirmed since): kept by both, as two files of one sampled hash
    // may differ.
    const std::vector<std::string> files = saved_file_identities(folder, reference);
    std::string key = content;
    for (const std::string& file : files) {
        key += "|" + file;
    }
    if (known != nullptr) {
        if (const auto found = known->find(key); found != known->end()) {
            return found->second;
        }
    }
    const std::optional<SavedBitrate> saved = load_saved_bitrate(base, content, std::filesystem::path(), files, true);
    const std::optional<BitrateStats> stats = saved ? std::optional(bitrate_stats(saved->data)) : std::nullopt;
    if (known != nullptr && stats) {
        known->emplace(key, stats);
    }
    return stats;
}

}  // namespace vml
