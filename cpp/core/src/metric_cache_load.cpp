// Loading a request's saved scores (metric_cache.h's load_result): its own
// comparison's, a range's cut from a run over the whole videos, Source
// only's from Auto's where Auto compared the same pictures, another scaling
// algorithm's or direction's where nothing was scaled, the better of two
// where both have one; and other displays' CVVDP scores.
#include "vml/metric_cache.h"

#include "folder_edit.h"
#include "metric_cache_parts.h"
#include "saved_context.h"
#include "saved_score_files.h"
#include "score_validity.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <variant>

#include "vml/analysis_request.h"
#include "vml/append.h"
#include "vml/frame_pairing.h"
#include "vml/frame_range.h"
#include "vml/frame_sync.h"
#include "vml/geometry.h"
#include "vml/metrics.h"
#include "vml/number_format.h"
#include "vml/platform/system.h"
#include "vml/python_json.h"
#include "vml/result_json.h"

namespace vml {

namespace {

using namespace cache_parts;

// A duration limit's frame score, saved before ranges, as the range's [0,
// end): its frames past the range left out, and used only if it reaches the
// range's end or the videos' (`video_frames`), with, for a metric that looks
// at the next frame (VMAF's motion), the frame after its last.
bool fit_frames(FrameMetricResult& metric, long long end, long long video_frames, bool looks_ahead) {
    const auto past = std::lower_bound(metric.frame.begin(), metric.frame.end(), end);
    const auto kept = static_cast<std::size_t>(past - metric.frame.begin());
    const long long step = metric.frame.size() > 1 ? metric.frame[1] - metric.frame[0] : 1;
    const long long reached = kept == 0 ? 0 : metric.frame[kept - 1] + step;
    if (reached < std::min(end, video_frames) || (looks_ahead && past == metric.frame.end() && end < video_frames)) {
        return false;
    }
    metric.frame.resize(kept);
    metric.time.resize(std::min(kept, metric.time.size()));
    metric.values.resize(std::min(kept, metric.values.size()));
    metric.exact.resize(std::min(kept, metric.exact.size()));
    return true;
}

// A duration limit's CVVDP, saved before ranges, as the range's [0, end):
// its seconds before `end` pooled again, their JODs as saved (as a ranged
// run pools them), if its run reached `end`: it decoded the frames within
// the limit at the test video's rate (vship_run.cpp before ranges).
bool fit_seconds(SequenceMetricResult& metric, long long end, long long video_frames, const VideoInfo& distorted,
                 double limit) {
    const std::optional<long long> decoded = frames_within(format_fixed(limit, 6), frame_rate(distorted));
    const long long reached = std::min(decoded.value_or(0), video_frames);
    if (!metric.has_timeline() || reached < std::min(end, video_frames)) {
        return false;
    }
    std::vector<CvvdpWindow> windows;
    for (std::size_t at = 0; at < metric.frame.size() && metric.frame[at] < std::min(end, reached); ++at) {
        const long long next = at + 1 < metric.frame.size() ? metric.frame[at + 1] : reached;
        windows.push_back({metric.frame[at], std::min({next, end, reached}) - metric.frame[at], metric.values[at]});
    }
    if (windows.empty()) {
        return false;
    }
    metric.score = pool_cvvdp_windows(windows);
    metric.frame.resize(windows.size());
    metric.time.resize(std::min(windows.size(), metric.time.size()));
    metric.values.resize(windows.size());
    return true;
}

// Whether a score is of the whole videos from `recipe`'s leads on: with no
// range_frames, or, with a lead on the reference, marked from where a whole
// run of it starts (with_leads; at the metric's own step) to the end: such a
// run's frame scores are marked, its CVVDP is not.
bool of_whole_videos(const LoadedMetric& metric, const ComparisonRecipe& recipe) {
    if (!provenance_of(metric).parameters.contains("range_frames")) {
        return true;
    }
    const FrameMetricResult* frames = std::get_if<FrameMetricResult>(&metric);
    if (frames == nullptr || recipe.source_lead <= 0) {
        return false;
    }
    const int step = frames->frame.size() > 1 ? frames->frame[1] - frames->frame[0] : 1;
    const long long start = with_leads(FrameRange{}, recipe.source_lead, recipe.test_lead, step).start;
    return parameter(frames->provenance, "range_frames") == nlohmann::json::array({start, nullptr});
}

// A saved score as the score of `recipe`'s range (frame_range.h). A ranged
// run's (range_frames) is the range's already, and never the whole videos'. A
// duration limit's, saved before ranges, under the same name (the range from
// 0 to the limit), had the frames up to the limit and for VMAF one more:
// fit_frames, fit_seconds.
bool fit_to_range(LoadedMetric& metric, const ComparisonRecipe& recipe, const nlohmann::json& context) {
    if (recipe.range_start <= 0 && recipe.range_end <= 0) {
        return of_whole_videos(metric, recipe);
    }
    const bool marked = provenance_of(metric).parameters.contains("range_frames");
    if (recipe.range_unit != RangeUnit::seconds) {
        return marked;  // no score saved before ranges is of a range of frames or milliseconds
    }
    if (recipe.range_end <= 0 || marked) {
        return true;  // the range's own
    }
    if (recipe.range_start > 0) {
        return false;  // no score saved before ranges is of it
    }
    try {
        const VideoInfo source = video_info_from_dict(context.at("source_info"));
        const VideoInfo distorted = video_info_from_dict(context.at("distorted_info"));
        const long long end = first_frame_of_second(recipe.range_end, source.fps);
        const long long video_frames = std::min(source.estimated_frame_count(), distorted.estimated_frame_count());
        bool fits = false;
        if (auto* frames = std::get_if<FrameMetricResult>(&metric)) {
            const bool looks_ahead = is_vmaf_model_key(frames->key);
            fits = fit_frames(*frames, end, video_frames, looks_ahead);
        } else {
            fits = fit_seconds(std::get<SequenceMetricResult>(metric), end, video_frames, distorted,
                               static_cast<double>(recipe.range_end));
        }
        if (fits) {
            // As the range's own now: saved again with a run's other scores, it loads as one.
            std::visit([end](auto& fitted) { mark_range(fitted.provenance, FrameRange{0, end, 0, end}); }, metric);
        }
        return fits;
    } catch (const nlohmann::json::exception&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// load_metric, the score fitted to the recipe's range (fit_to_range).
std::optional<LoadedMetric> load_in_range(const SavedFolder& folder, const MetricRequestSpec& spec, Device backend,
                                          const ComparisonRecipe& recipe) {
    std::optional<LoadedMetric> metric = load_metric(folder, spec, backend);
    if (metric && !fit_to_range(*metric, recipe, folder.context)) {
        return std::nullopt;
    }
    return metric;
}

// A whole run's frame score as a ranged run of [start, end) scores it (end
// none: to the end): the same frames' scores, as a ranged run decodes the
// frames its metrics look at around them (frame_range.h). Not a subsampled
// score: kept for the range to calculate (subsampled runs were seen pairing
// frames wrongly under load, 2026-11-02, so their cut is not yet trusted).
bool cut_frames(FrameMetricResult& metric, long long start, std::optional<long long> end) {
    if (metric.frame.empty() || metric.frame.front() > start ||
        (metric.frame.size() > 1 && metric.frame[1] - metric.frame[0] != 1)) {
        return false;
    }
    const auto first = std::lower_bound(metric.frame.begin(), metric.frame.end(), start);
    const auto past = end ? std::lower_bound(first, metric.frame.end(), *end) : metric.frame.end();
    const auto from = static_cast<std::size_t>(first - metric.frame.begin());
    const auto to = static_cast<std::size_t>(past - metric.frame.begin());
    if (from == to || metric.time.size() < to || metric.values.size() < to) {
        return false;
    }
    const auto keep = [from, to](auto& values) {
        values = std::vector(values.begin() + static_cast<std::ptrdiff_t>(from),
                             values.begin() + static_cast<std::ptrdiff_t>(to));
    };
    const bool exact = metric.exact.size() == metric.values.size();  // the scores as calculated, where saved
    keep(metric.frame);
    keep(metric.time);
    keep(metric.values);
    if (exact) {
        keep(metric.exact);
    } else {
        metric.exact.clear();
    }
    return true;
}

// A whole run's CVVDP as a ranged run of [start, end) scores it: the seconds
// that start in the range, pooled again from their JODs as saved (float), as
// a ranged run pools them (vship_run.cpp's cvvdp_result), each second up to
// the next one's first frame or the range's end. The whole run's last second
// ends where its run reached (cvvdp_frames_reached, saved since 2026-11-02);
// without it, a range with that second is not cut. The first frame past the
// seconds kept, or nothing when they cannot be cut.
std::optional<long long> cut_seconds(SequenceMetricResult& metric, long long start, std::optional<long long> end) {
    if (!metric.has_timeline() || metric.values.size() != metric.frame.size() ||
        metric.time.size() != metric.frame.size()) {
        return std::nullopt;
    }
    std::optional<long long> reached;
    if (const std::optional<nlohmann::json> saved = parameter(metric.provenance, "cvvdp_frames_reached");
        saved && saved->is_number_integer()) {
        reached = saved->get<long long>();
    }
    std::vector<CvvdpWindow> windows;
    std::size_t first = metric.frame.size();
    for (std::size_t at = 0; at < metric.frame.size(); ++at) {
        if (metric.frame[at] < start) {
            continue;
        }
        if (end && metric.frame[at] >= *end) {
            break;
        }
        const std::optional<long long> next =
            at + 1 < metric.frame.size() ? std::optional<long long>(metric.frame[at + 1]) : reached;
        if (!next) {
            return std::nullopt;  // the whole run's last second, of a length not saved
        }
        first = std::min(first, at);
        const long long stop = end ? std::min(*next, *end) : *next;
        windows.push_back({metric.frame[at], stop - metric.frame[at], metric.values[at]});
    }
    if (windows.empty()) {
        return std::nullopt;
    }
    metric.score = pool_cvvdp_windows(windows);
    const auto keep = [first, count = windows.size()](auto& values) {
        values = std::vector(values.begin() + static_cast<std::ptrdiff_t>(first),
                             values.begin() + static_cast<std::ptrdiff_t>(first + count));
    };
    keep(metric.frame);
    keep(metric.time);
    keep(metric.values);
    metric.provenance.parameters.erase("cvvdp_frames_reached");  // a whole run's, which the cut is not
    return windows.back().first + windows.back().frames;
}

// A whole run's score (`metric`, of the whole videos' folder with
// `whole_context`) cut to `recipe`'s range, marked as the range's own
// (range_frames): saved again with a run's other scores, it loads as one.
// False where it cannot stand for the range: not a whole run's, no frame
// rate to count the range's frames by, or nothing to cut (see above).
bool cut_to_range(LoadedMetric& metric, const ComparisonRecipe& recipe, const nlohmann::json& whole_context) {
    if (!of_whole_videos(metric, recipe)) {
        return false;
    }
    try {
        const VideoInfo source = video_info_from_dict(whole_context.at("source_info"));
        const double fps = source.fps;
        if (!std::isfinite(fps) || fps <= 0.0) {
            return false;
        }
        const VideoInfo test = video_info_from_dict(whole_context.at("distorted_info"));
        // CVVDP's whole seconds of a range of frames, as a run scores them.
        const ComparedRange compared =
            std::holds_alternative<SequenceMetricResult>(metric)
                ? cvvdp_seconds(recipe.compared_range(), fps, source.estimated_frame_count(),
                                test.estimated_frame_count(), recipe.source_lead, recipe.test_lead)
                : recipe.compared_range();
        // From the reference's lead on, as a run of the range is.
        const FrameRange range =
            with_leads(frame_range(compared, fps, 1, false), recipe.source_lead, recipe.test_lead, 1);
        if (auto* frames = std::get_if<FrameMetricResult>(&metric)) {
            if (!cut_frames(*frames, range.start, range.end)) {
                return false;
            }
            mark_range(frames->provenance, range);
            return true;
        }
        auto& seconds = std::get<SequenceMetricResult>(metric);
        const std::optional<long long> reached = cut_seconds(seconds, range.start, range.end);
        if (!reached) {
            return false;
        }
        // Marked even where the range's nearest seconds are the whole
        // videos' ("frame 5 to the end" at 24 fps), as a ranged run marks it.
        mark_range(seconds.provenance, FrameRange{range.start, *reached, 0, std::nullopt}, reached);
        return true;
    } catch (const nlohmann::json::exception&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// A folder's context.json, when it is one this app reads: of the current
// format, whatever black-bar rule it was cut by (metric_cache.h's
// black_bars_rule_version). Its videos' missing profiles are `recipe`'s
// (with_profiles_read_now).
std::optional<nlohmann::json> current_context(const std::filesystem::path& directory, const ComparisonRecipe& recipe) {
    std::optional<nlohmann::json> context = read_json(directory / "context.json");
    if (context && (!context->is_object() || !current_format(*context))) {
        return std::nullopt;
    }
    if (context) {
        with_profiles_read_now(*context, recipe);
    }
    return context;
}

// The folder `directory` with its context.json as current_context gives it.
SavedFolder with_context(std::filesystem::path directory, nlohmann::json context) {
    PairFacts pair = pair_facts(context);
    return {std::move(directory), std::move(context), std::move(pair)};
}

}  // namespace

std::optional<cache_parts::SavedFolder> cache_parts::folder_under_another_scaler(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const ComparisonRecipe& recipe) {
    if (recipe.resample_test || recipe.scale_algorithm == default_scaler) {
        return std::nullopt;
    }
    const std::string source_identity = file_identity(source);
    const std::string distorted_identity = file_identity(distorted);
    for (const std::string_view scaler : scalers) {
        if (scaler == recipe.scale_algorithm) {
            continue;
        }
        ComparisonRecipe other = recipe;
        other.scale_algorithm = scaler;
        std::filesystem::path directory =
            base / format_folder / hash_of(source_identity, distorted_identity, other.identity());
        std::error_code ignored;
        if (!std::filesystem::is_directory(directory, ignored)) {
            continue;  // as nearly always: told in less time than a file not there is looked for
        }
        std::optional<nlohmann::json> context = current_context(directory, other);
        if (context && made_with_another_scaler(*context, other) &&
            field_of(*context, "recipe") == recipe.identity()) {
            return with_context(std::move(directory), std::move(*context));
        }
    }
    return std::nullopt;
}

namespace {

// The folder that holds `recipe`'s scores, with its context.json: `directory`,
// the one of its name or found by its files, or one under another scaling
// algorithm's name. Nothing where `directory` holds another algorithm's.
std::optional<SavedFolder> folder_of_recipe(const std::filesystem::path& base, const std::filesystem::path& source,
                                            const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                            const std::filesystem::path& directory) {
    if (std::optional<SavedFolder> found = folder_under_another_scaler(base, source, distorted, recipe)) {
        return found;
    }
    std::optional<nlohmann::json> context = current_context(directory, recipe);
    if (!context || made_with_another_scaler(*context, recipe)) {
        return std::nullopt;
    }
    return with_context(directory, std::move(*context));
}

// Black bars "Source only": Auto's saved scores of the same comparison,
// where they are Source only's. They are when Auto
// compared the test video at its whole frame: every route treats a box of
// the whole frame as no box (CropBox::is_noop), and common_picture then
// leaves the source's box as detected, the box Source only cuts. A
// resolution test runs the same code in both modes (both its crops are the
// source's). Where this recipe saved a comparison of its own, Auto's must
// have cut the same source box. The folder by its hash, not recipe_directory:
// a lookup must not move Auto's legacy folder while a save may write to it.
std::optional<SavedFolder> auto_folder_for_source_only(const std::filesystem::path& base,
                                                       const std::filesystem::path& source,
                                                       const std::filesystem::path& distorted,
                                                       const ComparisonRecipe& recipe, const SavedFolder* own) {
    if (recipe.crop_mode != CropMode::source_only) {
        return std::nullopt;
    }
    ComparisonRecipe automatic = recipe;
    automatic.crop_mode = CropMode::automatic;
    std::optional<SavedFolder> found = folder_of_recipe(
        base, source, distorted, automatic, base / format_folder / recipe_hash(source, distorted, automatic));
    if (!found) {
        return std::nullopt;
    }
    const nlohmann::json& context = found->context;
    try {
        const std::optional<CropBox> source_crop = crop_from_dict(context.value("source_crop", nlohmann::json()));
        if (own && crop_from_dict(own->context.value("source_crop", nlohmann::json())) != source_crop) {
            return std::nullopt;
        }
        if (!recipe.resample_test) {
            const std::optional<CropBox> test_crop = crop_from_dict(context.value("distorted_crop", nlohmann::json()));
            const auto [width, height] = video_info_from_dict(context.at("distorted_info")).frame_size();
            if (test_crop && !test_crop->is_noop(width, height)) {
                return std::nullopt;
            }
        }
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
    return found;
}

// Whether two contexts are of one comparison: the same black bars cut and
// the same resolution test, so that one's scores stand for the other's.
bool same_crops(const nlohmann::json& context, const nlohmann::json& other) {
    for (const char* field : {"source_crop", "distorted_crop", "resample_target"}) {
        if (context.value(field, nlohmann::json()) != other.value(field, nlohmann::json())) {
            return false;
        }
    }
    return true;
}

// The whole videos' recipe of a range: no range, in no unit (a range unit
// left set would put "range_unit" in its identity, a folder never saved).
ComparisonRecipe whole_video_recipe(ComparisonRecipe recipe) {
    recipe.range_start = 0;
    recipe.range_end = 0;
    recipe.range_unit = RangeUnit::seconds;
    return recipe;
}

// A range's comparison over the whole videos: its folder (by its hash, as
// auto_folder_for_source_only finds Auto's) and context, whose scores are cut
// to the range (cut_to_range). Nothing for a recipe of the whole videos, or
// where the range saved a comparison of its own with other black bars (an
// older crop detection's whole-video scores).
std::optional<SavedFolder> whole_video_folder(const std::filesystem::path& base, const std::filesystem::path& source,
                                              const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                              const SavedFolder* own) {
    if (recipe.range_start <= 0 && recipe.range_end <= 0) {
        return std::nullopt;
    }
    const ComparisonRecipe whole = whole_video_recipe(recipe);
    std::optional<SavedFolder> found = folder_of_recipe(
        base, source, distorted, whole, base / format_folder / recipe_hash(source, distorted, whole));
    if (found && own && !same_crops(own->context, found->context)) {
        return std::nullopt;
    }
    return found;
}

// Whether a comparison's context scaled neither video: no resolution test,
// no video scaled to its first frames' size (VideoInfo::scaled_to), and the
// two the same size after their crops. The scaling algorithm and direction
// then change nothing in the pictures compared.
bool scaled_nothing(const nlohmann::json& context) {
    try {
        if (python_truthy(context.value("resample_target", nlohmann::json()))) {
            return false;
        }
        const VideoInfo source = video_info_from_dict(context.at("source_info"));
        const VideoInfo distorted = video_info_from_dict(context.at("distorted_info"));
        return !source.scaled_to && !distorted.scaled_to &&
               content_size(source, crop_from_dict(context.value("source_crop", nlohmann::json()))) ==
                   content_size(distorted, crop_from_dict(context.value("distorted_crop", nlohmann::json())));
    } catch (const nlohmann::json::exception&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

}  // namespace

bool cache_parts::made_with_another_scaler(const nlohmann::json& context, const ComparisonRecipe& recipe) {
    if (recipe.resample_test || !context.is_object() || !context.contains("saved_by")) {
        return false;
    }
    const nlohmann::json& scaler = field_of(field_of(context, "recipe"), "scale_algorithm");
    return scaler.is_string() && scaler != recipe.scale_algorithm && !scaled_nothing(context);
}

namespace {

// The same comparison's folders under the other scaling algorithms and
// directions, where it scaled nothing (scaled_nothing): their scores are
// this recipe's, whose identity holds both, so that choosing another
// algorithm does not calculate them again. Nothing for a resolution test,
// which scales; nor where this recipe's own comparison scaled, which theirs
// with the same crops did too.
std::vector<SavedFolder> unscaled_folders(const std::filesystem::path& base, const std::filesystem::path& source,
                                          const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                                          const SavedFolder* own) {
    std::vector<SavedFolder> found;
    if (recipe.resample_test || (own && !scaled_nothing(own->context))) {
        return found;
    }
    const std::string source_identity = file_identity(source);
    const std::string distorted_identity = file_identity(distorted);
    constexpr std::array directions{ScaleDirection::source_to_distorted, ScaleDirection::distorted_to_source};
    for (const std::string_view algorithm : scalers) {
        for (const ScaleDirection direction : directions) {
            if (algorithm == recipe.scale_algorithm && direction == recipe.scale_direction) {
                continue;
            }
            ComparisonRecipe other = recipe;
            other.scale_algorithm = algorithm;
            other.scale_direction = direction;
            // Under its name today, and the default algorithm's under its older one too.
            std::vector<nlohmann::json> names{other.identity()};
            if (nlohmann::json older = older_identity(other); older != names.front()) {
                names.push_back(std::move(older));
            }
            for (const nlohmann::json& identity : names) {
                std::filesystem::path directory =
                    base / format_folder / hash_of(source_identity, distorted_identity, identity);
                std::optional<nlohmann::json> context = current_context(directory, other);
                if (context && scaled_nothing(*context) && (!own || same_crops(own->context, *context))) {
                    found.push_back(with_context(std::move(directory), std::move(*context)));
                }
            }
        }
    }
    return found;
}

// Whether a SSIMULACRA2 or Butteraugli score is Vship's, as
// auto_perceptual_candidates ranks them.
bool made_by_vship(const LoadedMetric& metric) { return is_vship_id(provenance_of(metric).implementation_compatibility_id); }

// The score found so far for `spec` (`own`), or another folder's
// (`load_other`, loaded only when needed) where there is none so far, or
// where it is the CPU's and the other's is Vship's for SSIMULACRA2 or
// Butteraugli set to the GPU: one folder's candidates rank Vship's first
// (auto_perceptual_candidates), and so do several.
std::optional<LoadedMetric> better_of(std::optional<LoadedMetric> own,
                                      const std::function<std::optional<LoadedMetric>()>& load_other,
                                      const MetricRequestSpec& spec, Device backend) {
    const bool ranked = is_auto_perceptual(spec) && backend == Device::gpu;
    if (own && (!ranked || made_by_vship(*own))) {
        return own;
    }
    std::optional<LoadedMetric> other = load_other();
    if (other && (!own || made_by_vship(*other))) {
        return other;
    }
    return own;
}

// The comparison a recipe's folder holds, from its context.json, with the
// scores loaded from it (`results`, for the requests `loaded_for`), and its
// label; nothing when the context cannot be read.
std::optional<std::pair<ComparisonResult, std::string>> comparison_from(
    const nlohmann::json& context, const ComparisonRecipe& recipe, MetricResultSet results,
    const std::vector<MetricRequestSpec>& loaded_for) {
    try {
        // A context saved before some of these fields were recorded lacks
        // them: the recipe's values stand in, the comparison found under the
        // recipe being the same one.
        ComparisonResult result;
        result.source = platform::path_from_text(context.at("source").get<std::string>());
        result.distorted = platform::path_from_text(context.at("distorted").get<std::string>());
        result.fps = context.at("fps").get<double>();
        const nlohmann::json model = context.value("model", nlohmann::json(""));
        result.model = model.is_string() ? model.get<std::string>() : std::string();
        result.source_crop = crop_from_dict(context.value("source_crop", nlohmann::json()));
        result.distorted_crop = crop_from_dict(context.value("distorted_crop", nlohmann::json()));
        result.source_info = video_info_from_dict(context.at("source_info"));
        result.distorted_info = video_info_from_dict(context.at("distorted_info"));
        result.scale_direction = saved_scale_direction(context, recipe.scale_direction);
        const nlohmann::json algorithm = context.value("scale_algorithm", nlohmann::json());
        result.scale_algorithm = algorithm.is_string() && !algorithm.get<std::string>().empty()
                                     ? algorithm.get<std::string>()
                                     : recipe.scale_algorithm;
        result.resample_target = recipe.resample_test;
        // Each video's lead: the recipe's, else as the context recorded it
        // (a saved comparison read without one). A damaged one throws: the
        // comparison is not read, rather than read with no lead.
        result.source_lead_frames = recipe.source_lead;
        result.test_lead_frames = recipe.test_lead;
        read_lead_frames(field_of(context, "recipe"), result);
        if (const nlohmann::json target = context.value("resample_target", nlohmann::json()); python_truthy(target)) {
            result.resample_target = resample_target_from_dict(target);
        }
        if (recipe.resample_test && algorithm.is_string() && !algorithm.get<std::string>().empty() &&
            algorithm.get<std::string>() != recipe.resample_test->scaler) {
            // A test saved before tests had a scaling algorithm of their own
            // was made with the Options one, under the default's identity:
            // another algorithm made another test video.
            return std::nullopt;
        }
        result.compared_frame_count = context.value("compared_frame_count", 0LL);
        result.frames_short =
            frames_short_from_json(context.value("frames_short", nlohmann::json()), result.source, result.distorted);
        // 0 too: the part's packets were read and gave it no rate (not read again at each load).
        if (const nlohmann::json rate = context.value("scored_bit_rate", nlohmann::json());
            rate.is_number_integer() && rate.get<long long>() >= 0) {
            result.scored_bit_rate = rate.get<long long>();
        }
        const auto optional_string = [&context](const char* name) -> std::optional<std::string> {
            const nlohmann::json value = context.value(name, nlohmann::json());
            if (!value.is_string()) {
                return std::nullopt;
            }
            return value.get<std::string>();
        };
        result.model_choice = optional_string("model_choice");
        result.model_v1 = optional_string("model_v1").value_or("");
        result.model_choice_v1 = optional_string("model_choice_v1");
        result.model_hdr = optional_string("model_hdr").value_or("");
        result.model_choice_hdr = optional_string("model_choice_hdr");
        result.metric_results = std::move(results);
        if (!context.contains("frames_short")) {
            // Saved before a run kept its frame pairing's verdict (or with none to keep): made as the run
            // makes it, from the saved lengths and scores, for a run of the videos to their ends. Its
            // subsampling is its requests' step.
            int step = 1;
            for (const MetricRequestSpec& spec : loaded_for) {
                step = std::max(step, spec.coverage ? spec.coverage->step : 1);
            }
            result.frames_short = frames_short_of_lengths(
                result,
                compares_to_the_end(result.source_info, result.distorted_info, recipe.compared_range(),
                                    result.source_lead_frames, result.test_lead_frames),
                step, result.source_lead_frames, result.test_lead_frames);
        }
        loaded_model(result.metric_results, loaded_for, "vmaf", result.model, result.model_choice);
        loaded_model(result.metric_results, loaded_for, "vmaf_v1", result.model_v1, result.model_choice_v1);
        loaded_model(result.metric_results, loaded_for, "vmaf_hdr", result.model_hdr, result.model_choice_hdr);
        std::optional<std::string> label = optional_string("label");
        if (!label || label->empty()) {
            label = platform::path_text(result.distorted.stem());
        }
        return std::pair{std::move(result), std::move(*label)};
    } catch (const nlohmann::json::exception&) {
        return std::nullopt;
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

// The frames a range compares, as a run of it counts them: those of
// [start, end) that both videos have (a comparison over the whole videos
// counts them all).
long long range_frame_count(const ComparisonResult& result, const ComparisonRecipe& recipe) {
    const double fps = result.source_info.fps;
    // The reference's frames (frame_range.h): the pairs start at its lead and end where either video does,
    // the test video's end moved by the leads.
    const long long video_frames =
        std::min(result.source_info.estimated_frame_count(),
                 result.distorted_info.estimated_frame_count() - recipe.test_lead + recipe.source_lead);
    const auto [range_start, end] = compared_frames(recipe.compared_range(), fps);
    const long long start = std::max(range_start, recipe.source_lead);
    return std::max(0LL, std::min(end.value_or(video_frames), video_frames) - start);
}

}  // namespace

void cache_parts::forget_scores_of_another_picture(const std::filesystem::path& directory,
                                                   const nlohmann::json& context) {
    // (its crops only: no profiles to fill)
    const std::optional<nlohmann::json> saved = current_context(directory, ComparisonRecipe{});
    if (!saved || same_crops(*saved, context)) {
        return;
    }
    std::error_code error;
    for (std::filesystem::directory_iterator entry(directory, error), end; !error && entry != end;
         entry.increment(error)) {
        if (entry->path().extension() == ".npz") {
            std::error_code not_removed;  // left: the context's own check (made_by, range) still applies
            std::filesystem::remove(entry->path(), not_removed);
        }
    }
}

namespace {

// The folders whose scores answer a recipe's requests.
struct RecipeFolders {
    std::optional<SavedFolder> own;
    // Auto's, for black bars set to Source only (auto_folder_for_source_only).
    std::optional<SavedFolder> automatic;
    // For a range: the whole videos', whose scores are cut to it, and, for
    // Source only, Auto's over the whole videos.
    std::optional<SavedFolder> whole, automatic_whole;
    // The same comparison's with another scaling algorithm or direction, where
    // it scaled nothing.
    std::vector<SavedFolder> unscaled;

    bool none() const { return !own && !automatic && !whole && !automatic_whole && unscaled.empty(); }
};

RecipeFolders recipe_folders(const std::filesystem::path& base, const std::filesystem::path& source,
                             const std::filesystem::path& distorted, const ComparisonRecipe& recipe,
                             StreamReads* reads) {
    const auto address = [](const std::optional<SavedFolder>& folder) { return folder ? &*folder : nullptr; };
    RecipeFolders found;
    found.own =
        folder_of_recipe(base, source, distorted, recipe, recipe_directory(base, source, distorted, recipe, reads));
    const SavedFolder* own = address(found.own);
    found.automatic = auto_folder_for_source_only(base, source, distorted, recipe, own);
    found.whole = whole_video_folder(base, source, distorted, recipe, own);
    // With no comparison of the range's own, Auto's over the range must have cut
    // the same source box as the whole videos' Source only: one result takes both.
    if (found.whole && found.automatic &&
        found.whole->context.value("source_crop", nlohmann::json()) !=
            found.automatic->context.value("source_crop", nlohmann::json())) {
        found.whole.reset();
    }
    if (recipe.range_start > 0 || recipe.range_end > 0) {
        found.automatic_whole = auto_folder_for_source_only(base, source, distorted, whole_video_recipe(recipe),
                                                            found.whole       ? address(found.whole)
                                                            : found.automatic ? address(found.automatic)
                                                                              : own);
    }
    found.unscaled = unscaled_folders(base, source, distorted, recipe, own);
    return found;
}

// The score of `spec` in `folders`, the first of them that has one
// (better_of). `others`: in another recipe's than the request's too.
std::optional<LoadedMetric> load_from(const RecipeFolders& folders, const MetricRequestSpec& spec, Device backend,
                                      const ComparisonRecipe& recipe, bool others) {
    std::optional<LoadedMetric> metric;
    if (folders.own) {
        metric = load_in_range(*folders.own, spec, backend, recipe);
    }
    if (!others) {
        return metric;
    }
    const auto or_in = [&](const SavedFolder& folder, bool whole_videos) {
        metric = better_of(std::move(metric),
                           [&]() -> std::optional<LoadedMetric> {
                               if (!whole_videos) {
                                   return load_in_range(folder, spec, backend, recipe);
                               }
                               std::optional<LoadedMetric> cut = load_metric(folder, spec, backend);
                               return cut && cut_to_range(*cut, recipe, folder.context) ? std::move(cut) : std::nullopt;
                           },
                           spec, backend);
    };
    if (folders.automatic) {
        or_in(*folders.automatic, false);
    }
    for (const std::optional<SavedFolder>* folder : {&folders.whole, &folders.automatic_whole}) {
        if (*folder) {
            or_in(**folder, true);
        }
    }
    for (const SavedFolder& folder : folders.unscaled) {
        or_in(folder, false);
    }
    return metric;
}

// The comparison `folders` hold of `recipe` with the scores loaded from them
// (`results`, for the requests `loaded_for`), and its label: as the recipe's
// own folder says it, else as another recipe's.
std::optional<std::pair<ComparisonResult, std::string>> comparison_in(
    const RecipeFolders& folders, const ComparisonRecipe& recipe, MetricResultSet results,
    const std::vector<MetricRequestSpec>& loaded_for) {
    const auto& [own, automatic, whole, automatic_whole, unscaled] = folders;
    if (own) {
        return comparison_from(own->context, recipe, std::move(results), loaded_for);
    }
    if (!automatic && !whole && !automatic_whole) {
        // Only another scaling algorithm's or direction's: the same
        // comparison, its crops and frames as they are, made with this one.
        auto found = comparison_from(unscaled.front().context, recipe, std::move(results), loaded_for);
        if (found) {
            found->first.scale_algorithm = recipe.scale_algorithm;
            found->first.scale_direction = recipe.scale_direction;
        }
        return found;
    }
    // This recipe's folder has no context this app reads: another recipe's
    // comparison. Auto's as a Source-only run gives it (the test video at its
    // full frame, which Auto's box is; a resolution test's crops are both the
    // source's in either mode); the whole videos' with the range's frames.
    const bool from_auto = automatic || !whole;
    const SavedFolder& other = automatic ? *automatic : whole ? *whole : *automatic_whole;
    auto found = comparison_from(other.context, recipe, std::move(results), loaded_for);
    if (found && from_auto && !recipe.resample_test) {
        found->first.distorted_crop.reset();
    }
    if (found && !automatic) {
        found->first.compared_frame_count = range_frame_count(found->first, recipe);
        found->first.frames_short.reset();  // the whole videos' (frame_pairing.h), not a range's
        found->first.scored_bit_rate.reset();  // read for the range's frames as it ends
    }
    return found;
}

// load_result, before the files' current paths are given to the result.
std::optional<std::pair<ComparisonResult, std::string>> load_saved_result(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const ComparisonRecipe& recipe, const std::vector<MetricRequestSpec>& specs, const PerceptualBackends& backends,
    const std::vector<MetricRequestSpec>& supplemental, const std::set<std::string>& not_from_other_recipes,
    StreamReads* reads) {
    const RecipeFolders folders = recipe_folders(base, source, distorted, recipe, reads);
    if (folders.none()) {
        return std::nullopt;
    }
    MetricResultSet results;
    const auto load = [&](const MetricRequestSpec& spec) {
        const auto chosen = backends.find(spec.key);
        const Device backend = chosen == backends.end() ? Device::gpu : chosen->second;
        // After a Recalculate, not answered by the scores it means to replace.
        const bool others = !not_from_other_recipes.contains(spec.key);
        if (std::optional<LoadedMetric> metric = load_from(folders, spec, backend, recipe, others)) {
            std::visit([&results](auto&& loaded) { results.add(std::move(loaded)); }, std::move(*metric));
        }
    };
    for (const MetricRequestSpec& spec : specs) {
        load(spec);
    }
    for (const MetricRequestSpec& spec : supplemental) {
        const bool asked = std::any_of(specs.begin(), specs.end(),
                                       [&spec](const MetricRequestSpec& other) { return other.key == spec.key; });
        if (!asked && !results.has(spec.key)) {
            load(spec);
        }
    }
    if (results.empty()) {
        return std::nullopt;
    }
    std::vector<MetricRequestSpec> loaded_for = specs;  // the requests a loaded score answers
    append(loaded_for, supplemental);
    return comparison_in(folders, recipe, std::move(results), loaded_for);
}

}  // namespace

std::optional<std::pair<ComparisonResult, std::string>> load_result(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const ComparisonRecipe& recipe, const std::vector<MetricRequestSpec>& specs, const PerceptualBackends& backends,
    const std::vector<MetricRequestSpec>& supplemental, const std::set<std::string>& not_from_other_recipes,
    StreamReads* reads) {
    auto found = load_saved_result(base, source, distorted, recipe, specs, backends, supplemental,
                                   not_from_other_recipes, reads);
    if (found) {
        // The files as they are now: the folder may be one saved for them
        // under other paths (recipe_directory), its context.json naming those.
        // Their details' paths too, which a run file exported from the row
        // keeps, and Video Compare decodes once it is loaded: `distorted` is
        // the file decoded (a companion row's or a resolution test's identity
        // file), and a resolution test decodes the reference.
        found->first.source = source;
        found->first.distorted = distorted;
        found->first.source_info.path = source;
        found->first.distorted_info.path = found->first.resample_target ? source : distorted;
        // A folder saved before files were recorded is recorded by the
        // caller, once the scores are shown (record_saved_files).
    }
    return found;
}

void record_saved_files(const std::filesystem::path& base, const std::filesystem::path& source,
                        const std::filesystem::path& distorted, const ComparisonRecipe& recipe, StreamReads* reads) {
    const std::filesystem::path directory = recipe_directory(base, source, distorted, recipe, reads);
    // Only a comparison saved and not yet recorded: the index is told of a
    // change (two commits, its folder read) only where there will be one.
    std::error_code error;
    if (std::filesystem::exists(directory / "context.json", error) &&
        !std::filesystem::exists(directory / "identity.json", error)) {
        FolderEdit edit(directory);
        record_identity(edit, directory, source, distorted, recipe, true);
    }
    // A file found by its stream at another path or time: recorded, for the
    // next process to find it by its path.
    record_confirmed(directory);
}

std::optional<OtherCvvdpScores> other_cvvdp_scores(const std::filesystem::path& base,
                                                   const std::filesystem::path& source,
                                                   const std::filesystem::path& distorted,
                                                   const ComparisonRecipe& recipe,
                                                   const std::vector<MetricRequestSpec>& specs,
                                                   const std::vector<MetricRequestSpec>& supplemental,
                                                   const std::set<std::string>& not_from_other_recipes,
                                                   StreamReads* reads) {
    const MetricRequestSpec* spec = nullptr;
    for (const std::vector<MetricRequestSpec>* list : {&specs, &supplemental}) {
        for (const MetricRequestSpec& asked : *list) {
            if (spec == nullptr && asked.key == "cvvdp") {
                spec = &asked;
            }
        }
    }
    if (spec == nullptr) {
        return std::nullopt;
    }
    const std::filesystem::path directory = recipe_directory(base, source, distorted, recipe, reads);
    const std::optional<SavedFolder> own = folder_of_recipe(base, source, distorted, recipe, directory);
    const bool ranged = recipe.range_end > 0;
    std::vector<std::pair<nlohmann::json, double>> saved =
        other_parameters(own ? own->directory : directory, *spec, ranged, recipe);
    // Auto's other displays too, and another scaling algorithm's or
    // direction's where nothing was scaled, where this recipe has none of its
    // own: load_result would take them (not after a Recalculate of CVVDP).
    std::vector<std::filesystem::path> others;
    if (!not_from_other_recipes.contains("cvvdp")) {
        const SavedFolder* known = own ? &*own : nullptr;
        if (const auto automatic = auto_folder_for_source_only(base, source, distorted, recipe, known)) {
            others.push_back(automatic->directory);
        }
        for (const SavedFolder& unscaled : unscaled_folders(base, source, distorted, recipe, known)) {
            others.push_back(unscaled.directory);
        }
    }
    for (const std::filesystem::path& other : others) {
        for (auto& [parameters, score] : other_parameters(other, *spec, ranged, recipe)) {
            const bool known = std::any_of(saved.begin(), saved.end(),
                                           [&parameters](const auto& own) { return own.first == parameters; });
            if (!known) {
                saved.emplace_back(std::move(parameters), score);
            }
        }
    }
    OtherCvvdpScores found{spec->parameters, {}};
    for (const auto& [parameters, score] : saved) {
        try {
            found.scores.emplace_back(CvvdpSettings::from_parameters(parameters), score);
        } catch (const std::invalid_argument&) {
            continue;  // a display CVVDP cannot model, as a hand-edited file can say
        } catch (const nlohmann::json::exception&) {
            continue;
        }
    }
    return found;
}

std::optional<std::pair<ComparisonResult, std::string>> saved_comparison(const std::filesystem::path& folder) {
    const std::optional<nlohmann::json> context = read_json(folder / "context.json");
    return context ? comparison_of(*context) : std::nullopt;
}

std::optional<std::pair<ComparisonResult, std::string>> cache_parts::comparison_of(const nlohmann::json& context) {
    if (!context.is_object()) {
        return std::nullopt;
    }
    // No recipe to stand in for what an old context lacks: the defaults do.
    return comparison_from(context, ComparisonRecipe{}, MetricResultSet{}, {});
}

}  // namespace vml
