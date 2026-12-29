// Loads cached scores for a request (metric_cache.h's load_result), including slicing whole-video
// scores to a sub-range, reusing Auto-crop scores for Source-only, reusing unscaled scores across
// scalers/directions, and loading CVVDP scores for other display presets.
#include "vml/metric_cache.h"

#include "folder_edit.h"
#include "metric_cache_parts.h"
#include "saved_context.h"
#include "saved_score_files.h"
#include "score_validity.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <variant>

#include "vml/analysis_request.h"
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

// Copy only the selected samples so a short range does not retain the whole video's storage.
const VideoInfo& source_of(const SavedFolder& folder) {
    if (!folder.source) folder.source = video_info_from_dict(folder.context.at("source_info"));
    return *folder.source;
}

const VideoInfo& test_of(const SavedFolder& folder) {
    if (!folder.distorted) folder.distorted = video_info_from_dict(folder.context.at("distorted_info"));
    return *folder.distorted;
}

// Legacy timelines may have fewer timestamps than scores.
void keep_slice(auto& values, std::size_t first, std::size_t past) {
    if (first == 0 && past >= values.size()) return;
    past = std::min(past, values.size());
    first = std::min(first, past);
    values = std::vector(values.begin() + static_cast<std::ptrdiff_t>(first),
                         values.begin() + static_cast<std::ptrdiff_t>(past));
}

void keep_samples(auto& metric, std::size_t first, std::size_t past) {
    keep_slice(metric.frame, first, past);
    keep_slice(metric.time, first, past);
    keep_slice(metric.values, first, past);
}

// Truncates a legacy duration-limited frame metric to [0, end), verifying it reached `end` (plus lookahead if needed).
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

// Re-pool the selected CVVDP windows. Only the final window needs the decoded end position.
std::optional<long long> pool_range(SequenceMetricResult& metric, std::optional<long long> start,
                                    std::optional<long long> end, std::optional<long long> reached) {
    std::vector<CvvdpWindow> windows;
    std::size_t first = metric.frame.size();
    for (std::size_t at = 0; at < metric.frame.size(); ++at) {
        if (start && metric.frame[at] < *start) {
            continue;
        }
        if (end && metric.frame[at] >= *end) {
            break;
        }
        const std::optional<long long> next =
            at + 1 < metric.frame.size() ? std::optional<long long>(metric.frame[at + 1]) : reached;
        if (!next || at >= metric.values.size()) {
            return std::nullopt;  // Missing final window length or score.
        }
        first = std::min(first, at);
        const long long stop = end ? std::min(*next, *end) : *next;
        windows.push_back({metric.frame[at], stop - metric.frame[at], metric.values[at]});
    }
    if (windows.empty()) {
        return std::nullopt;
    }
    metric.score = pool_cvvdp_windows(windows);
    keep_samples(metric, first, first + windows.size());
    return windows.back().first + windows.back().frames;
}

// Re-pools a legacy duration-limited CVVDP timeline to [0, end) if the run decoded through `end`.
bool fit_seconds(SequenceMetricResult& metric, long long end, long long video_frames, const VideoInfo& distorted,
                 double limit) {
    const std::optional<long long> decoded = frames_within(format_fixed(limit, 6), frame_rate(distorted));
    const long long reached = std::min(decoded.value_or(0), video_frames);
    if (!metric.has_timeline() || reached < std::min(end, video_frames)) {
        return false;
    }
    return pool_range(metric, std::nullopt, std::min(end, reached), reached).has_value();
}

// True if `metric` covers the whole video (from `recipe.leads.source` to EOF).
bool of_whole_videos(const MetricResult& metric, const ComparisonRecipe& recipe) {
    if (!provenance_of(metric).parameters.contains("range_frames")) {
        return true;
    }
    const FrameMetricResult* frames = std::get_if<FrameMetricResult>(&metric);
    if (frames == nullptr || recipe.leads.source <= 0) {
        return false;
    }
    const auto marked = parameter(frames->provenance, "range_frames");
    // A temporal pass needs the exact lead, including for spatial metrics sampled
    // from that pass. Independent spatial passes start on the first sample.
    if (marked == nlohmann::json::array({recipe.leads.source, nullptr}) &&
        (metric_definition(frames->key).looks_around || frames->provenance.parameters.contains("lead_history"))) {
        return true;
    }
    if (metric_definition(frames->key).looks_around || frames->frame.empty()) return false;
    const auto saved_step = parameter(frames->provenance, "coverage_step");
    const int step = frames->frame.size() > 1 ? frames->frame[1] - frames->frame[0]
                      : saved_step && saved_step->is_number_integer() ? std::max(1, saved_step->get<int>()) : 1;
    const long long start = with_leads(FrameRange{}, recipe.leads, step).start;
    return marked == nlohmann::json::array({start, nullptr});
}

// Validates and (for legacy duration-limited caches) trims `metric` to match `recipe`'s range.
bool fit_to_range(MetricResult& metric, const ComparisonRecipe& recipe, const SavedFolder& folder) {
    // Older shared passes rounded the reference lead up to a sample boundary. Their
    // XPSNR timeline can be short even though the request in the archive says "full".
    if (recipe.leads.source > 0) {
        if (const auto* frames = std::get_if<FrameMetricResult>(&metric);
            frames && metric_definition(frames->key).looks_around) {
            double fps = 0;
            try {
                fps = source_of(folder).fps;
            } catch (const nlohmann::json::exception&) {
                return false;
            } catch (const std::invalid_argument&) {
                return false;
            }
            const auto range = frame_range(recipe.compared_range(), fps, 1, true);
            const auto start = std::max(range.start, recipe.leads.source);
            const auto marked_range = parameter(frames->provenance, "range_frames");
            if (marked_range && marked_range->is_array() && !marked_range->empty() &&
                marked_range->front() != start) return false;
            if (frames->key == "xpsnr" && (frames->frame.empty() || frames->frame.front() != start)) return false;
            // A range starting on the first sample can still have lost its preceding
            // motion history. Older XPSNR archives do not retain the host pass's step.
            if (start > recipe.leads.source && range.decode_start <= recipe.leads.source &&
                !frames->provenance.parameters.contains("lead_history") &&
                (frames->key == "xpsnr" || frames->frame.size() == 1 ||
                 (frames->frame.size() > 1 && frames->frame[1] - frames->frame[0] > 1))) return false;
        }
    }
    if (recipe.range_start <= 0 && recipe.range_end <= 0) {
        return of_whole_videos(metric, recipe);
    }
    const bool marked = provenance_of(metric).parameters.contains("range_frames");
    if (recipe.range_unit != RangeUnit::seconds) {
        return marked;  // Legacy duration-limited scores only existed for second-based ranges.
    }
    if (recipe.range_end <= 0 || marked) {
        return true;  // Already matches this range.
    }
    if (recipe.range_start > 0) {
        return false;  // Legacy duration limits always started at 0.
    }
    try {
        const VideoInfo& source = source_of(folder);
        const VideoInfo& distorted = test_of(folder);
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
            // Mark as ranged so subsequent re-saves load directly as a range score.
            std::visit([end](auto& fitted) { mark_range(fitted.provenance, FrameRange{0, end, 0, end}); }, metric);
        }
        return fits;
    } catch (const nlohmann::json::exception&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// Loads a metric from `folder` and verifies/fits it to `recipe`'s range.
std::optional<MetricResult> load_in_range(const SavedFolder& folder, const MetricRequestSpec& spec, Device backend,
                                          const ComparisonRecipe& recipe) {
    std::optional<MetricResult> metric = load_metric(folder, spec, backend);
    if (metric && !fit_to_range(*metric, recipe, folder)) {
        return std::nullopt;
    }
    return metric;
}

// Slices a non-subsampled whole-video frame metric to [start, end). Subsampled scores are not sliced.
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
    if (metric.exact.size() == metric.values.size()) {
        keep_slice(metric.exact, from, to);
    } else {
        metric.exact.clear();
    }
    keep_samples(metric, from, to);
    return true;
}

// Slices and re-pools a whole-video CVVDP timeline to [start, end), returning the frame index past the last kept window.
// Requires `cvvdp_frames_reached` in provenance when the range includes the final window.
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
    return pool_range(metric, start, end, reached);
}

// Slices a whole-video score to `recipe`'s range and stamps range_frames in provenance.
bool cut_to_range(MetricResult& metric, const ComparisonRecipe& recipe, const SavedFolder& folder) {
    if (!of_whole_videos(metric, recipe)) {
        return false;
    }
    try {
        const VideoInfo& source = source_of(folder);
        const double fps = source.fps;
        if (!std::isfinite(fps) || fps <= 0.0) {
            return false;
        }
        const VideoInfo& test = test_of(folder);
        // Align CVVDP frame ranges to whole-second boundaries, matching a real ranged run.
        const ComparedRange compared =
            std::holds_alternative<SequenceMetricResult>(metric)
                ? cvvdp_seconds(recipe.compared_range(), fps, source.estimated_frame_count(),
                                test.estimated_frame_count(), recipe.leads)
                : recipe.compared_range();
        // Shift range by reference lead.
        const FrameRange range = with_leads(frame_range(compared, fps, 1, false), recipe.leads, 1);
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
        seconds.provenance.parameters.erase("cvvdp_frames_reached");
        // Always stamp range_frames even if rounded seconds span the full video, matching ranged runs.
        mark_range(seconds.provenance, FrameRange{range.start, *reached, 0, std::nullopt}, reached);
        return true;
    } catch (const nlohmann::json::exception&) {
        return false;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// Reads a current-format context.json from `directory` and fills in missing codec profiles from `recipe`.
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

// Wraps `directory` and its parsed `context` into a SavedFolder with derived PairFacts.
SavedFolder with_context(std::filesystem::path directory, nlohmann::json context) {
    PairFacts pair = pair_facts(context);
    return {std::move(directory), std::move(context), std::move(pair), {}, {}};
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
            continue;  // Fast path: avoid opening context.json when the directory does not exist.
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

// Returns `directory`'s SavedFolder (or one misnamed under another scaler), or nullopt if it belongs to another scaler.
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

// For Source-only black-bar mode, returns the Auto-mode folder if Auto left the test video uncropped
// (and matched `own`'s source crop, if present). Uses the direct hash path to avoid renaming legacy folders.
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
            const auto [width, height] = test_of(*found).frame_size();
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

// True if two context.json objects share the same crops and resolution-test target.
bool same_crops(const nlohmann::json& context, const nlohmann::json& other) {
    for (const char* field : {"source_crop", "distorted_crop", "resample_target"}) {
        if (context.value(field, nlohmann::json()) != other.value(field, nlohmann::json())) {
            return false;
        }
    }
    return true;
}

// Clears range fields (and resets range_unit so it is omitted from recipe.identity()).
ComparisonRecipe whole_video_recipe(ComparisonRecipe recipe) {
    recipe.range_start = 0;
    recipe.range_end = 0;
    recipe.range_unit = RangeUnit::seconds;
    return recipe;
}

// Returns the whole-video folder for a ranged `recipe` (matching `own`'s crops if present) so scores can be sliced.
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

// True if neither video was scaled (no resample test, no mid-stream size change, identical cropped dimensions).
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

// Finds cached folders for the same unscaled comparison saved under other scaling algorithms or directions.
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
            // Check both current and legacy (pre-2026-10-03) identity hashes.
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

// True if `metric` was produced by Vship (preferred over CPU for auto-device GPU requests).
bool made_by_vship(const MetricResult& metric) { return is_vship_id(provenance_of(metric).implementation_compatibility_id); }

// Both lists remain owned by the caller. Requested settings take precedence over supplemental ones.
using ScoreLists = std::array<std::span<const MetricRequestSpec>, 2>;

const MetricRequestSpec* find_spec(ScoreLists lists, std::string_view key) {
    for (const auto list : lists) {
        const auto found = std::ranges::find(list, key, &MetricRequestSpec::key);
        if (found != list.end()) {
            return &*found;
        }
    }
    return nullptr;
}

void loaded_model(const MetricResultSet& results, const MetricRequestSpec* spec, std::string& model,
                  std::optional<std::string>& choice) {
    const FrameMetricResult* metric = spec ? results.frame(spec->key) : nullptr;
    if (!metric) {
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

// Reconstructs a ComparisonResult and label from `context`, populated with `results`. Returns nullopt if malformed.
std::optional<std::pair<ComparisonResult, std::string>> comparison_from(
    const nlohmann::json& context, const ComparisonRecipe& recipe, MetricResultSet results,
    ScoreLists loaded_for, const SavedFolder* folder = nullptr) {
    try {
        // Fall back to `recipe` defaults for fields missing from older context.json files.
        ComparisonResult result;
        result.source = platform::path_from_text(context.at("source").get<std::string>());
        result.distorted = platform::path_from_text(context.at("distorted").get<std::string>());
        result.fps = context.at("fps").get<double>();
        const nlohmann::json model = context.value("model", nlohmann::json(""));
        result.model = model.is_string() ? model.get<std::string>() : std::string();
        result.source_crop = crop_from_dict(context.value("source_crop", nlohmann::json()));
        result.distorted_crop = crop_from_dict(context.value("distorted_crop", nlohmann::json()));
        result.source_info = folder && folder->source ? *folder->source
                                                     : video_info_from_dict(context.at("source_info"));
        result.distorted_info = folder && folder->distorted ? *folder->distorted
                                                              : video_info_from_dict(context.at("distorted_info"));
        result.scale_direction = saved_scale_direction(context, recipe.scale_direction);
        const nlohmann::json algorithm = context.value("scale_algorithm", nlohmann::json());
        result.scale_algorithm = algorithm.is_string() && !algorithm.get<std::string>().empty()
                                     ? algorithm.get<std::string>()
                                     : recipe.scale_algorithm;
        result.resample_target = recipe.resample_test;
        // Use recipe leads, overridden by any leads stored in context (throws on corrupt lead data).
        result.leads = recipe.leads;
        read_lead_frames(field_of(context, "recipe"), result);
        if (const nlohmann::json target = context.value("resample_target", nlohmann::json()); python_truthy(target)) {
            result.resample_target = resample_target_from_dict(target);
        }
        if (recipe.resample_test && algorithm.is_string() && !algorithm.get<std::string>().empty() &&
            algorithm.get<std::string>() != recipe.resample_test->scaler) {
            // Legacy resolution test saved with a different scaler under the default identity; reject.
            return std::nullopt;
        }
        result.compared_frame_count = context.value("compared_frame_count", 0LL);
        result.frames_short =
            frames_short_from_json(context.value("frames_short", nlohmann::json()), result.source, result.distorted);
        // Accept 0 as well (means packets were read and yielded no bitrate; avoids re-reading).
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
            // Recompute frames_short for legacy caches saved before it was stored.
            int step = 1;
            for (const auto list : loaded_for) {
                for (const auto& spec : list) {
                    step = std::max(step, spec.coverage ? spec.coverage->step : 1);
                }
            }
            result.frames_short = frames_short_of_lengths(
                result,
                compares_to_the_end(result.source_info, result.distorted_info, recipe.compared_range(), result.leads),
                step);
        }
        loaded_model(result.metric_results, find_spec(loaded_for, "vmaf"), result.model, result.model_choice);
        loaded_model(result.metric_results, find_spec(loaded_for, "vmaf_v1"), result.model_v1,
                     result.model_choice_v1);
        loaded_model(result.metric_results, find_spec(loaded_for, "vmaf_hdr"), result.model_hdr,
                     result.model_choice_hdr);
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

// Computes the expected compared frame count for `recipe`'s range within both videos.
long long range_frame_count(const ComparisonResult& result, const ComparisonRecipe& recipe) {
    const double fps = result.source_info.fps;
    // Reference-indexed pair count accounting for both streams' lead frames.
    const long long video_frames =
        recipe.leads.pairs_end(result.source_info.estimated_frame_count(),
                               result.distorted_info.estimated_frame_count());
    const auto [range_start, end] = compared_frames(recipe.compared_range(), fps);
    const long long start = std::max(range_start, recipe.leads.source);
    return std::max(0LL, std::min(end.value_or(video_frames), video_frames) - start);
}

}  // namespace

void cache_parts::forget_scores_of_another_picture(const std::filesystem::path& directory,
                                                   const nlohmann::json& context) {
    // Only comparing crop boxes here; no need to populate codec profiles.
    const std::optional<nlohmann::json> saved = current_context(directory, ComparisonRecipe{});
    if (!saved || same_crops(*saved, context)) {
        return;
    }
    std::error_code error;
    for (std::filesystem::directory_iterator entry(directory, error), end; !error && entry != end;
         entry.increment(error)) {
        if (entry->path().extension() == ".npz") {
            std::error_code not_removed;  // Ignore busy-file errors; metadata checks still guard against reuse.
            std::filesystem::remove(entry->path(), not_removed);
        }
    }
}

namespace {

// Candidate cache folders that can supply scores for a recipe.
struct RecipeFolders {
    // Borrowed for one load_result or lookup_with_displays call.
    const std::filesystem::path& base;
    const std::filesystem::path& source;
    const std::filesystem::path& distorted;
    const ComparisonRecipe& recipe;
    std::filesystem::path directory;  // Also needed for older displays without a current context.
    std::optional<SavedFolder> own;
    // Auto-crop folder reusable when recipe uses Source-only crop mode.
    std::optional<SavedFolder> automatic;
    // Whole-video folders (direct and Auto-crop) sliceable for ranged recipes.
    std::optional<SavedFolder> whole, automatic_whole;
    std::optional<std::vector<SavedFolder>> alternatives;

    RecipeFolders(const std::filesystem::path& root, const std::filesystem::path& reference,
                  const std::filesystem::path& test, const ComparisonRecipe& requested, StreamReads* reads,
                  bool migrate = true);

    // Also remember an empty search across metrics and other CVVDP displays.
    const std::vector<SavedFolder>& unscaled() {
        if (!alternatives) alternatives = unscaled_folders(base, source, distorted, recipe, own ? &*own : nullptr);
        return *alternatives;
    }

    std::optional<CachedComparison> comparison(MetricResultSet results, ScoreLists loaded_for) const;
};

RecipeFolders::RecipeFolders(const std::filesystem::path& root, const std::filesystem::path& reference,
                             const std::filesystem::path& test, const ComparisonRecipe& requested, StreamReads* reads,
                             bool migrate)
    : base(root), source(reference), distorted(test), recipe(requested) {
    const auto address = [](const std::optional<SavedFolder>& folder) { return folder ? &*folder : nullptr; };
    directory = recipe_directory(base, source, distorted, recipe, reads, migrate);
    own = folder_of_recipe(base, source, distorted, recipe, directory);
    const SavedFolder* current = address(own);
    automatic = auto_folder_for_source_only(base, source, distorted, recipe, current);
    whole = whole_video_folder(base, source, distorted, recipe, current);
    // Require matching source crops when combining `whole` and `automatic` without an `own` folder.
    if (whole && automatic &&
        whole->context.value("source_crop", nlohmann::json()) !=
            automatic->context.value("source_crop", nlohmann::json())) {
        whole.reset();
    }
    if (recipe.range_start > 0 || recipe.range_end > 0) {
        const SavedFolder* context = whole ? address(whole) : automatic ? address(automatic) : current;
        automatic_whole = auto_folder_for_source_only(base, source, distorted, whole_video_recipe(recipe), context);
    }
}

// The first hit wins, except that GPU auto-perceptual requests prefer the first Vship hit.
std::optional<MetricResult> load_from(RecipeFolders& folders, const MetricRequestSpec& spec, Device backend, bool others) {
    const bool prefer_vship = backend == Device::gpu && is_auto_direct_metric(spec);
    std::optional<MetricResult> metric;
    const auto settled = [&](std::optional<MetricResult> candidate) {
        if (!candidate) return false;
        const bool preferred = !prefer_vship || made_by_vship(*candidate);
        if (!metric || preferred) metric = std::move(candidate);
        return preferred;
    };
    const auto in_range = [&](const SavedFolder& folder) {
        return settled(load_in_range(folder, spec, backend, folders.recipe));
    };
    if (folders.own && in_range(*folders.own)) return metric;
    if (!others) return metric;
    if (folders.automatic && in_range(*folders.automatic)) return metric;
    for (const auto* folder : {&folders.whole, &folders.automatic_whole}) {
        if (!*folder) continue;
        auto cut = load_metric(**folder, spec, backend);
        if (cut && cut_to_range(*cut, folders.recipe, **folder) && settled(std::move(cut))) return metric;
    }
    for (const SavedFolder& folder : folders.unscaled()) {
        if (in_range(folder)) break;
    }
    return metric;
}

// Metadata comes from the first eligible context, even if a later one supplied the score.
std::optional<CachedComparison> RecipeFolders::comparison(MetricResultSet results, ScoreLists loaded_for) const {
    if (own) {
        return comparison_from(own->context, recipe, std::move(results), loaded_for, &*own);
    }
    if (!automatic && !whole && !automatic_whole) {
        // Reused from an unscaled alternate scaler/direction; stamp the requested scaler/direction.
        const SavedFolder& first = alternatives->front();
        auto found = comparison_from(first.context, recipe, std::move(results), loaded_for, &first);
        if (found) {
            found->first.scale_algorithm = recipe.scale_algorithm;
            found->first.scale_direction = recipe.scale_direction;
        }
        return found;
    }
    // Adapt fallback context (Auto or whole-video) to match the requested Source-only or ranged recipe.
    const bool from_auto = automatic || !whole;
    const SavedFolder& other = automatic ? *automatic : whole ? *whole : *automatic_whole;
    auto found = comparison_from(other.context, recipe, std::move(results), loaded_for, &other);
    if (found && from_auto && !recipe.resample_test) {
        found->first.distorted_crop.reset();
    }
    if (found && !automatic) {
        found->first.compared_frame_count = range_frame_count(found->first, recipe);
        found->first.frames_short.reset();     // Whole-video pairing verdict does not apply to a sub-range.
        found->first.scored_bit_rate.reset();  // Sub-range bitrate is computed when the run finishes.
    }
    return found;
}

std::optional<CachedComparison> load_saved_result(
    RecipeFolders& folders, const std::vector<MetricRequestSpec>& specs, const MetricBackends& backends,
    const std::vector<MetricRequestSpec>& supplemental, const std::set<std::string>& not_from_other_recipes) {
    MetricResultSet results;
    const auto load = [&](const MetricRequestSpec& spec) {
        const auto chosen = backends.find(spec.key);
        const Device backend = chosen == backends.end() ? Device::gpu : chosen->second;
        // Do not borrow from fallback folders for metrics explicitly being recalculated.
        const bool others = !not_from_other_recipes.contains(spec.key);
        if (std::optional<MetricResult> metric = load_from(folders, spec, backend, others)) {
            results.add(std::move(*metric));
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
    auto found = folders.comparison(std::move(results), {specs, supplemental});
    if (found) {
        // Update stored paths to the current file locations (folder may have been matched after a move/rename/remux).
        // Resolution tests always decode `source` for both sides.
        found->first.source = folders.source;
        found->first.distorted = folders.distorted;
        found->first.source_info.path = folders.source;
        found->first.distorted_info.path = found->first.resample_target ? folders.source : folders.distorted;
    }
    return found;
}

void record_files_in(const std::filesystem::path& directory, const std::filesystem::path& source,
                     const std::filesystem::path& distorted, const ComparisonRecipe& recipe) {
    // Only open a FolderEdit when identity.json is actually missing to avoid needless index updates.
    std::error_code error;
    if (std::filesystem::exists(directory / "context.json", error) &&
        !std::filesystem::exists(directory / "identity.json", error)) {
        FolderEdit edit(directory);
        record_identity(edit, directory, source, distorted, recipe, true);
    }
    // Persist any stream-confirmed relocated paths so future lookups match by path directly.
    record_confirmed(directory);
}

}  // namespace

std::optional<CachedComparison> load_result(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const ComparisonRecipe& recipe, const std::vector<MetricRequestSpec>& specs, const MetricBackends& backends,
    const std::vector<MetricRequestSpec>& supplemental, const std::set<std::string>& not_from_other_recipes,
    StreamReads* reads, bool backfill_identity) {
    RecipeFolders folders(base, source, distorted, recipe, reads, backfill_identity);
    auto found = load_saved_result(folders, specs, backends, supplemental, not_from_other_recipes);
    // Record the requested recipe even if another folder supplied the scores.
    if (found && backfill_identity) record_files_in(folders.directory, source, distorted, recipe);
    return found;
}

void record_saved_files(const std::filesystem::path& base, const std::filesystem::path& source,
                        const std::filesystem::path& distorted, const ComparisonRecipe& recipe, StreamReads* reads) {
    record_files_in(recipe_directory(base, source, distorted, recipe, reads), source, distorted, recipe);
}

std::optional<OtherCvvdpScores> lookup_with_displays(
    const std::filesystem::path& base, const std::filesystem::path& source, const std::filesystem::path& distorted,
    const AnalysisRequest& request, const std::vector<MetricRequestSpec>& supplemental,
    const std::set<std::string>& not_from_other_recipes, StreamReads* reads,
    const std::function<void(CachedComparison&&)>& primary) {
    const auto& [recipe, specs, backends] = request;
    RecipeFolders folders(base, source, distorted, recipe, reads);
    if (primary) {
        if (auto result = load_saved_result(folders, specs, backends, supplemental, not_from_other_recipes)) {
            primary(std::move(*result));
        }
    }
    const auto* spec = find_spec({specs, supplemental}, "cvvdp");
    if (!spec || (reads && reads->cancel.cancelled())) return std::nullopt;

    // Match only the requested range. Whole-video fallbacks supply primary scores, never display notes.
    std::vector<std::pair<nlohmann::json, double>> saved;
    const auto collect = [&](const SavedFolder& folder) {
        for (auto& entry : other_parameters(folder, *spec, recipe)) {
            if (std::ranges::none_of(saved, [&](const auto& known) { return known.first == entry.first; })) {
                saved.push_back(std::move(entry));
            }
        }
    };
    if (folders.own) {
        saved = other_parameters(*folders.own, *spec, recipe);
    } else if (!score_files(folders.directory, spec->key).empty()) {
        // A legacy score can have a readable display even without a current-format context.
        auto context = read_json(folders.directory / "context.json").value_or(nlohmann::json());
        with_profiles_read_now(context, recipe);
        saved = other_parameters(with_context(folders.directory, std::move(context)), *spec, recipe);
    }
    if (!not_from_other_recipes.contains("cvvdp")) {
        if (folders.automatic) collect(*folders.automatic);
        for (const auto& folder : folders.unscaled()) collect(folder);
    }
    OtherCvvdpScores found;
    for (const auto& [parameters, score] : saved) {
        try {
            found.emplace_back(CvvdpSettings::from_parameters(parameters), score);
        } catch (const std::invalid_argument&) {
            continue;  // Skip unrecognized or hand-edited display presets.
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
    // No caller recipe available; use defaults for fields absent from older contexts.
    return comparison_from(context, ComparisonRecipe{}, MetricResultSet{}, {});
}

}  // namespace vml
