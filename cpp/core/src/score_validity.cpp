#include "score_validity.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include "vml/analysis_request.h"
#include "vml/colour.h"
#include "vml/cpu_pair_scorer.h"
#include "vml/device.h"
#include "vml/film_grain_detect.h"
#include "vml/film_grain_scoring.h"
#include "vml/hardware_decoding.h"
#include "vml/metric_cache.h"
#include "vml/python_json.h"
#include "vml/python_text.h"
#include "vml/results.h"
#include "vml/score_identity.h"
#include "vml/video.h"
#include "vml/vship.h"

namespace vml {

namespace cache_parts {

namespace {

// Compatibility ID assigned to legacy scores saved before provenance existed.
constexpr const char* unversioned_compatibility = "unversioned";

// Helpers for the av1_grain_dav1d mark on live VideoInfo and context.json entries.
bool adds_av1_grain(const VideoInfo& info) {
    const FilmGrainScoring grain = effective_film_grain(info);
    return grain.scoring == GrainScoring::with && (grain.kinds & film_grain_av1) != 0;
}

bool av1_grain_unknown(const VideoInfo& info) { return ascii_lower(info.codec_name) == "av1" && !info.film_grain; }

}  // namespace

void add_grain_marks(DecodingMarks& marks, const VideoInfo& source, const VideoInfo& distorted) {
    marks.av1_grain = adds_av1_grain(source) || adds_av1_grain(distorted);
    marks.av1_grain_unknown = av1_grain_unknown(source) || av1_grain_unknown(distorted);
}

namespace {

// Extracts codec and film-grain fields from a context.json video object
// (defaults codec to "av1" when missing so unknown codecs are treated conservatively).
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

}  // namespace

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

namespace {

// RGB pixel formats that Vship mis-scored when transfer was untagged prior to v1.2.2.
const std::regex& old_vship_rgb() {
    static const std::regex pattern(
        "gbrp(?:(?:9|10|12|14|16)(?:le|be)?)?|rgb24|bgr24|rgba|bgra|argb|abgr|rgb0|bgr0|rgb48(?:le|be)|rgba64(?:le|be)");
    return pattern;
}

// Constructs a minimal VideoInfo populated with `tags` for color-rule helpers.
VideoInfo tagged_video(const ColourTags& tags) {
    VideoInfo info;
    info.pix_fmt = tags.pix_fmt;
    info.color_transfer = tags.color_transfer;
    info.color_primaries = tags.color_primaries;
    info.color_space = tags.color_space;
    info.height = tags.height;
    return info;
}

// Returns true if one video now borrows color tags from the other (post-colours_lent).
bool colours_read_otherwise(const std::vector<ColourTags>& infos) {
    return infos.size() == 2 && colours_lent(tagged_video(infos[0]), tagged_video(infos[1]));
}

// Returns true if the pair now shares a common color matrix (matrix_shared in colour.h).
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

// Returns true if a CPU SSIMULACRA2/Butteraugli score predates accurate 8-bit RGB
// conversion, shared color-tag lending, or shared matrix handling where relevant.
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

// Returns true for full-range grayscale videos (which Vship 5.1 previously squeezed to limited range).
bool full_range_gray(const ColourTags& info) {
    static const std::regex gray("gray(?:(?:9|10|12|14|16)(?:le|be)?)?");
    const std::string range = ascii_lower(python_strip(info.color_range));
    return std::regex_match(ascii_lower(python_strip(info.pix_fmt)), gray) &&
           is_full_range_name(range);
}

// Returns true for FFmpeg xpsnr scores above 8-bit, which FFmpeg mis-scored when rows were padded.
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

// Returns true for in-app CPU perceptual resolution-test scores saved before the child
// process received resample_via (which scored the source against itself). Legacy libjxl CLI
// scores ran in-process with scaling and remain valid.
bool unscaled_resolution_test_score(const MetricProvenance& provenance, bool resolution_test) {
    return resolution_test && made_on_cpu(provenance) &&
           (provenance.implementation == "ssimulacra2" || provenance.implementation == "butteraugli") &&
           provenance.implementation_version == in_app_scoring_version &&
           !provenance.parameters.contains(std::string(score_identity::cpu_resample_via));
}

// Returns true for 3-SSIM scores from FFmpeg's gray pictures when a video states a matrix other than gray's BT.601:
// up to v3.4 those pictures were converted between the two (own_luma_filter in colour.h).
bool converted_luma_score(const MetricProvenance& provenance, const std::vector<ColourTags>& infos) {
    return provenance.implementation == "3ssim" &&
           provenance.implementation_version == score_identity::structural_v2 &&
           parameter(provenance, "intermediate") == nlohmann::json("gray16le") &&
           std::any_of(infos.begin(), infos.end(), [](const ColourTags& info) {
               const std::string matrix = ascii_lower(info.color_space);
               return !is_rgb_format(info.pix_fmt) && !is_untagged_tag(matrix) && matrix != "smpte170m" &&
                      matrix != "bt470bg";
           });
}

}  // namespace

// Returns true if a saved score is known to be invalid under current scoring rules
// (FFmpeg >8-bit XPSNR, stale CPU color/resolution-test scores, 3-SSIM of a converted luma, or Vship
// color/siting/RGB fixes).
bool stale_score(const MetricProvenance& provenance, const std::vector<ColourTags>& infos, bool resolution_test) {
    if (unsure_ffmpeg_xpsnr(provenance, infos) || stale_cpu_score(provenance, infos) ||
        unscaled_resolution_test_score(provenance, resolution_test) || converted_luma_score(provenance, infos)) {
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

// Returns true if `value` satisfies an automatic GPU/CPU perceptual request (matching
// the requested Vship build on GPU or any versioned/unversioned libjxl CPU ID).
bool auto_direct_compatible(const MetricRequestSpec& spec, const std::string& value) {
    const std::string& key = spec.key;
    const bool vship51 = spec.implementation_compatibility_id.ends_with(score_identity::vship51_gpu_or_cpu_suffix);
    const bool linux_cuda = spec.implementation_compatibility_id == score_identity::linux_cuda_or_cpu;
    const bool gpu = linux_cuda ? value == score_identity::linux_cuda_ssimu2
                     : vship51 ? score_identity::is_vship51_gpu(key, value)
                               : value == score_identity::vship_gpu(key);
    return gpu || value == score_identity::libjxl_cpu(key) ||
           (value.starts_with(key + "-libjxl-") && value.ends_with("-cpu-v1"));
}

bool compatible(const MetricRequestSpec& spec, const MetricProvenance& provenance) {
    const std::string& compatibility = provenance.implementation_compatibility_id;
    if (is_auto_direct_metric(spec)) {
        return auto_direct_compatible(spec, compatibility);
    }
    if (compatibility == unversioned_compatibility) {
        return spec.implementation_compatibility_id == score_identity::libvmaf;
    }
    return compatibility == spec.implementation_compatibility_id;
}

// Computes required DecodingMarks from a comparison's context.json (pre-v2.3 entries
// lack profile, so H.264 entries are conservatively treated as potentially lossless).
DecodingMarks decoding_marks(const nlohmann::json& context) {
    if (!context.is_object()) {
        DecodingMarks marks;
        marks.av1_grain_unknown = true;  // non-object context: cannot rule out AV1 grain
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
    // Treat missing codec names as not requiring exact_decoding (matching legacy behavior).
    marks.inexact_codec = (!source_codec.empty() && !gpu_decodes_exactly(source_codec)) ||
                          (!distorted_codec.empty() && !gpu_decodes_exactly(distorted_codec));
    add_grain_marks(marks, grain_facts(context.value("source_info", nlohmann::json())),
                    grain_facts(context.value("distorted_info", nlohmann::json())));
    return marks;
}

// Returns true if `metadata` carries all decoding marks required by `marks`.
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

std::optional<nlohmann::json> parameter(const MetricProvenance& provenance, const std::string& name) {
    const auto found = provenance.parameters.find(name);
    if (found == provenance.parameters.end()) {
        return std::nullopt;
    }
    return nlohmann::json::parse(python_json_readable(found->second), nullptr, false);
}

bool is_vship_id(std::string_view id) { return id.find("-vship-") != std::string_view::npos; }

bool is_auto_direct_metric(const MetricRequestSpec& spec) {
    const std::string& id = spec.implementation_compatibility_id;
    return spec.backend_id == "perceptual" &&
           (id == score_identity::linux_cuda_or_cpu || id.ends_with(score_identity::gpu_or_cpu_suffix) ||
            id.ends_with(score_identity::vship51_gpu_or_cpu_suffix));
}

}  // namespace cache_parts

using namespace cache_parts;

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

std::vector<std::string> reusable_keys(const ComparisonResult& result, const std::vector<MetricRequestSpec>& specs,
                                       const MetricBackends& backends,
                                       const std::function<bool(const std::string&)>& gpu_can_score,
                                       const std::vector<ColourTags>& infos) {
    std::vector<std::string> kept;
    const bool resolution_test = result.resample_target.has_value();
#ifndef _WIN32
    // Outside Windows, reject scores without av1_grain_dav1d (e.g. run files) when AV1
    // grain is present/unknown, since macOS VideoToolbox grain differs from dav1d.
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
            // Sequence metric (CVVDP): single whole-video score.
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
                         const MetricBackends& backends,
                         const std::function<bool(const std::string&)>& gpu_can_score,
                         const std::vector<ColourTags>& infos) {
    MetricResultSet kept;
    for (const std::string& key : reusable_keys(result, specs, backends, gpu_can_score, infos)) {
        kept.copy_from(result.metric_results, key);
    }
    return kept;
}

}  // namespace vml
