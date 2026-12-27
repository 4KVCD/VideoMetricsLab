#include "vml/saved_results.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <random>
#include <system_error>
#include <tuple>
#include <variant>

#include "folder_edit.h"
#include "metric_cache_parts.h"
#include "vml/joining_thread.h"
#include "vml/analysis_request.h"
#include "vml/cvvdp.h"
#include "vml/metric_cache.h"
#include "vml/metrics.h"
#include "vml/platform/system.h"
#include "vml/saved_index.h"
#include "vml/settings.h"
#include "vml/text_case.h"

namespace vml {

namespace {

// Returns a metric's canonical display order (unknown metrics sort last).
std::size_t order_of(const std::string& key) {
    static const std::map<std::string, std::size_t> places = [] {
        std::map<std::string, std::size_t> found;
        const auto& all = metrics();
        for (std::size_t i = 0; i < all.size(); ++i) {
            found.emplace(all[i].key, i);
        }
        return found;
    }();
    const auto found = places.find(key);
    return found == places.end() ? metrics().size() : found->second;
}

// Adds virtual Y-plane entries for YUV metrics (e.g. psnr_y backed by psnr's file)
// when chroma planes exist without a separate Y file. Sets bytes = 0 to avoid double-counting.
void list_luma_planes(std::vector<SavedScoreFile>& scores) {
    const auto has = [&scores](const std::string& key) {
        return std::any_of(scores.begin(), scores.end(), [&key](const SavedScoreFile& score) { return score.key == key; });
    };
    std::vector<SavedScoreFile> planes;
    for (const SavedScoreFile& chroma : scores) {
        if (!chroma.key.ends_with("_u")) {
            continue;
        }
        const std::string luma = chroma.key.substr(0, chroma.key.size() - 1) + "y";
        const std::string_view metric = saved_as(luma);
        if (metric == luma || has(luma)) {
            continue;
        }
        for (const SavedScoreFile& score : scores) {
            if (score.key == metric) {
                planes.push_back({score.file, luma, score.saved, 0});
            }
        }
    }
    scores.insert(scores.end(), planes.begin(), planes.end());
}

}  // namespace

std::vector<std::string> SavedComparison::keys() const {
    std::vector<std::string> found;
    for (const SavedScoreFile& score : scores) {
        if (std::find(found.begin(), found.end(), score.key) == found.end()) {
            found.push_back(score.key);
        }
    }
    return found;
}

std::vector<std::string> SavedComparison::filter_texts() const {
    return {label, platform::path_text(distorted), platform::path_text(source)};
}

namespace {

// Normalizes Unicode composition (for macOS NFD filenames) and case-folds for filter matching.
std::string as_filtered(std::string_view text) { return case_folded(platform::composed_as_typed(text)); }

}  // namespace

SavedFilter::SavedFilter(std::string_view text) : folded_(as_filtered(without_surrounding_space(text))) {}

bool SavedFilter::matches(const SavedComparison& comparison) const {
    if (folded_.empty()) {
        return true;
    }
    const std::vector<std::string> texts = comparison.filter_texts();
    return std::ranges::any_of(
        texts, [this](const std::string& text) { return as_filtered(text).find(folded_) != std::string::npos; });
}

namespace {

// Sorts score files by canonical metric order, newest first within each metric.
void sort_scores(std::vector<SavedScoreFile>& scores) {
    std::stable_sort(scores.begin(), scores.end(), [](const SavedScoreFile& a, const SavedScoreFile& b) {
        const std::size_t x = order_of(a.key);
        const std::size_t y = order_of(b.key);
        return x != y ? x < y : a.key != b.key ? a.key < b.key : a.saved > b.saved;
    });
}

// Converts saved_index rows into SavedComparison entries (reference presence checked later).
std::vector<SavedComparison> from_index(const std::filesystem::path& base, std::vector<IndexedComparison> indexed,
                                        UnreadableSaves unreadable) {
    std::vector<SavedComparison> list;
    list.reserve(indexed.size());
    const std::filesystem::path root = base / cache_parts::format_folder;
    for (IndexedComparison& comparison : indexed) {
        if (!comparison.readable && unreadable == UnreadableSaves::left_out) {
            continue;  // match directory-scan behavior for unreadable saves
        }
        SavedComparison saved;
        saved.folder = root / platform::path_from_text(comparison.name);
        saved.label = std::move(comparison.label);
        saved.source = platform::path_from_text(comparison.source);
        saved.distorted = platform::path_from_text(comparison.distorted);
        saved.saved = comparison.saved;
        saved.bytes = comparison.bytes;
        saved.reference_checked = false;
        if (!comparison.readable) {
            saved.reference_checked = true;  // unreadable context cannot be re-scored
            saved.reference_found = false;
        }
        saved.source_identity = std::move(comparison.source_identity);
        saved.source_sampled = std::move(comparison.source_sampled);
        saved.scores.reserve(comparison.scores.size());
        for (const IndexedComparison::Score& score : comparison.scores) {
            saved.scores.push_back({saved.folder / platform::path_from_text(score.file), score.key, score.saved,
                                    score.bytes});
        }
        list_luma_planes(saved.scores);
        sort_scores(saved.scores);
        list.push_back(std::move(saved));
    }
    std::stable_sort(list.begin(), list.end(),
                     [](const SavedComparison& a, const SavedComparison& b) { return a.saved > b.saved; });
    return list;
}

}  // namespace

std::vector<bool> references_found(const std::vector<SavedComparison>& list, const std::function<bool()>& stopped) {
    // Deduplicate references by (path, identity, sampled_hash) before checking disk.
    using Reference = std::tuple<std::filesystem::path, std::string, std::string>;
    std::map<Reference, std::size_t> places;
    std::vector<Reference> distinct;
    std::vector<std::size_t> of(list.size(), 0);
    for (std::size_t i = 0; i < list.size(); ++i) {
        if (!list[i].reference_checked) {
            Reference reference{list[i].source, list[i].source_identity, list[i].source_sampled};
            const auto [found, added] = places.try_emplace(reference, distinct.size());
            if (added) {
                distinct.push_back(std::move(reference));
            }
            of[i] = found->second;
        }
    }
    // Check up to 8 distinct references concurrently to hide network-share stat latency
    // (cut 30 cold share checks from 0.6-1.0 s down to ~0.2 s).
    std::vector<char> there(distinct.size(), 0);
    std::atomic<std::size_t> next = 0;
    std::atomic<bool> ended = false;
    const auto check = [&] {
        for (std::size_t i = next++; i < distinct.size(); i = next++) {
            if (ended || (stopped && stopped())) {
                ended = true;
                return;
            }
            const auto& [source, identity, sampled] = distinct[i];
            there[i] = reference_still_there(source, identity, sampled) ? 1 : 0;
        }
    };
    {
        std::vector<JoiningThread> workers;
        const std::size_t count = std::min<std::size_t>(8, distinct.size());
        workers.reserve(count);
        for (std::size_t i = 1; i < count; ++i) {
            workers.emplace_back(check);
        }
        check();
    }
    if (ended) {
        return {};
    }
    std::vector<bool> found(list.size());
    for (std::size_t i = 0; i < list.size(); ++i) {
        found[i] = list[i].reference_checked ? list[i].reference_found : there[of[i]] != 0;
    }
    return found;
}

std::vector<SavedComparison> list_saved_comparisons(const std::filesystem::path& base,
                                                    const std::function<bool()>& stopped, ReferenceCheck references,
                                                    UnreadableSaves unreadable) {
    if (std::optional<std::vector<IndexedComparison>> indexed = saved_index::comparisons(base, stopped)) {
        std::vector<SavedComparison> list = from_index(base, std::move(*indexed), unreadable);
        if (references == ReferenceCheck::now) {
            const std::vector<bool> found = references_found(list, stopped);
            for (std::size_t i = 0; i < list.size(); ++i) {
                list[i].reference_found = found.empty() || found[i];
                list[i].reference_checked = !found.empty();
            }
        }
        return list;
    }
    if (stopped && stopped()) {
        return {};  // index scan was cancelled; skip falling back to a full folder scan
    }
    // Fallback when saved_index is unavailable: scan every comparison folder directly.
    std::vector<SavedComparison> list;
    std::error_code error;
    std::filesystem::directory_iterator folder(base / cache_parts::format_folder, error);
    for (; !error && folder != std::filesystem::directory_iterator(); folder.increment(error)) {
        if (stopped && stopped()) {
            break;
        }
        std::error_code ignored;
        if (!folder->is_directory(ignored)) {
            continue;
        }
        const std::optional<std::pair<ComparisonResult, std::string>> context = saved_comparison(folder->path());
        SavedComparison saved;
        saved.folder = folder->path();
        if (context) {
            saved.label = context->second;
            saved.source = context->first.source;
            saved.distorted = context->first.distorted;
            saved.reference_found = reference_where_saved(folder->path());
        } else if (unreadable == UnreadableSaves::listed &&
                   std::filesystem::is_regular_file(folder->path() / "context.json", ignored)) {
            saved.reference_found = false;  // unreadable context cannot be re-scored
        } else {
            continue;
        }
        std::filesystem::directory_iterator file(folder->path(), ignored);
        for (; !ignored && file != std::filesystem::directory_iterator(); file.increment(ignored)) {
            std::error_code unread;
            const std::uintmax_t bytes = file->file_size(unread);
            saved.bytes += unread ? 0 : bytes;
            const auto when = platform::system_time(file->last_write_time(unread));
            const std::string name = platform::path_text(file->path().filename());
            if (dates_saved_comparison(name)) {
                saved.saved = std::max(saved.saved, when);
            }
            if (std::optional<std::string> key = cache_parts::score_file_key(name)) {
                saved.scores.push_back({file->path(), std::move(*key), when, bytes});
            }
        }
        list_luma_planes(saved.scores);
        sort_scores(saved.scores);
        list.push_back(std::move(saved));
    }
    std::stable_sort(list.begin(), list.end(),
                     [](const SavedComparison& a, const SavedComparison& b) { return a.saved > b.saved; });
    return list;
}

std::optional<std::pair<ComparisonResult, std::string>> load_saved_comparison(
    const SavedComparison& comparison, const std::map<std::string, std::filesystem::path>& chosen,
    const std::function<std::optional<SavedScore>(const std::filesystem::path&)>& read) {
    std::optional<std::pair<ComparisonResult, std::string>> loaded = saved_comparison(comparison.folder);
    if (!loaded) {
        return std::nullopt;
    }
    // Plain metrics precede their virtual Y planes in registry order. Remember the
    // file that actually loaded, since either key can have a different pick or fallback.
    struct LumaSource {
        std::string_view key;
        const std::filesystem::path* file = nullptr;
    };
    const auto keys = comparison.keys();
    std::vector<LumaSource> sources;
    for (const auto& key : keys) {
        if (const auto base = saved_as(key); base != key) {
            sources.push_back({base});
        }
    }

    auto& results = loaded->first.metric_results;
    for (const std::string& key : keys) {
        const auto base = saved_as(key);
        const auto source = std::ranges::find(sources, base, &LumaSource::key);
        for (const SavedScoreFile* file : score_files_in_load_order(comparison, key, chosen)) {
            if (source != sources.end() && source->file && *source->file == file->file) {
                if (const auto* frame = results.frame(base)) {
                    auto plane = *frame;
                    plane.key = key;
                    results.add(std::move(plane));
                    break;
                }
            }
            if (auto score = read(file->file); score && !score->outdated) {
                if (source != sources.end() && base == key) {
                    source->file = &file->file;
                }
                std::visit([&key](auto& metric) { metric.key = key; }, score->metric);
                results.add(std::move(score->metric));
                break;
            }
        }
    }
    return loaded;
}

std::vector<const SavedScoreFile*> score_files_in_load_order(
    const SavedComparison& comparison, const std::string& key,
    const std::map<std::string, std::filesystem::path>& chosen) {
    std::vector<const SavedScoreFile*> files;
    const auto pick = chosen.find(key);
    for (const SavedScoreFile& file : comparison.scores) {
        if (file.key == key && pick != chosen.end() && file.file == pick->second) {
            files.insert(files.begin(), &file);
        } else if (file.key == key) {
            files.push_back(&file);
        }
    }
    return files;
}

const SavedScore* read_once(SavedScoreReads& reads, const std::filesystem::path& file) {
    const auto [kept, first_read] = reads.try_emplace(file);
    if (first_read) {
        kept->second = read_saved_score(file);
    }
    return kept->second ? &*kept->second : nullptr;
}

std::optional<SavedScore> take_read(SavedScoreReads& reads, const std::filesystem::path& file) {
    const auto kept = reads.find(file);
    if (kept == reads.end()) {
        return read_saved_score(file);
    }
    std::optional<SavedScore> score = std::move(kept->second);
    reads.erase(kept);
    return score;
}

namespace {

// Parses leading numeric version components from `made_by` (e.g. "2.6 (abc)" -> {2, 6}).
std::vector<int> app_version_of(const std::string& made_by) {
    std::vector<int> parts;
    int number = -1;
    for (const char c : made_by) {
        if (c >= '0' && c <= '9') {
            number = (number < 0 ? 0 : number * 10) + (c - '0');
        } else {
            if (number >= 0) {
                parts.push_back(number);
                number = -1;
            }
            if (c != '.') {
                break;  // stop at first non-digit, non-dot character
            }
        }
    }
    if (number >= 0) {
        parts.push_back(number);
    }
    return parts;
}

}  // namespace

DeviceRule device_rule_named(std::string_view text) {
    return text == device_text(Device::gpu)   ? DeviceRule::gpu
           : text == device_text(Device::cpu) ? DeviceRule::cpu
                                              : DeviceRule::any;
}

SavedScoreRule saved_score_rule(const Settings& settings) {
    return {settings.saved_score_pick, device_rule_named(settings.saved_score_device), settings.saved_score_engine};
}

std::optional<std::filesystem::path> pick_saved_score(const std::vector<SavedScoreChoice>& choices,
                                                      const SavedScoreRule& rule,
                                                      const std::function<bool(const SavedScoreChoice&)>& videos_would_use) {
    std::vector<const SavedScoreChoice*> usable;
    for (const SavedScoreChoice& choice : choices) {
        if (choice.provenance) {
            usable.push_back(&choice);
        }
    }
    if (usable.empty()) {
        return std::nullopt;
    }
    // Sort newest first so tie-breakers prefer the most recent save.
    std::stable_sort(usable.begin(), usable.end(),
                     [](const SavedScoreChoice* a, const SavedScoreChoice* b) { return a->saved > b->saved; });
    if (rule.pick == "videos" && videos_would_use) {
        for (const SavedScoreChoice* choice : usable) {
            if (videos_would_use(*choice)) {
                return choice->file;
            }
        }
        // Fall back to newest if no score matches the Videos tab's settings.
    }
    const auto device_rank = [&rule](const MetricProvenance& made) {
        // Unknown compute backends only rank first when DeviceRule::any is selected.
        const bool first =
            rule.device == DeviceRule::any || (rule.device == DeviceRule::gpu ? made_on_gpu(made) : made_on_cpu(made));
        return first ? 0 : 1;
    };
    const auto engine_rank = [&rule](const MetricProvenance& made) {
        if (rule.engine == "any") {
            return 0;
        }
        const bool ffmpeg = made.implementation.rfind("ffmpeg", 0) == 0;
        return (rule.engine == "ffmpeg") == ffmpeg ? 0 : 1;
    };
    const bool by_version = rule.pick == "newest_app";
    const auto better = [&](const SavedScoreChoice* a, const SavedScoreChoice* b) {
        if (rule.pick != "videos") {
            if (device_rank(*a->provenance) != device_rank(*b->provenance)) {
                return device_rank(*a->provenance) < device_rank(*b->provenance);
            }
            if (engine_rank(*a->provenance) != engine_rank(*b->provenance)) {
                return engine_rank(*a->provenance) < engine_rank(*b->provenance);
            }
        }
        if (by_version) {
            const std::vector<int> x = app_version_of(a->provenance->made_by);
            const std::vector<int> y = app_version_of(b->provenance->made_by);
            if (x != y) {
                return x > y;
            }
        }
        return false;  // preserve newest-first tie order
    };
    std::stable_sort(usable.begin(), usable.end(), better);
    return usable.front()->file;
}

std::optional<std::filesystem::path> saved_score_by_rule(
    const SavedComparison& comparison, const std::string& key, const SavedScoreRule& rule,
    const std::function<const SavedScore*(const std::filesystem::path&)>& score_of,
    const std::function<bool(const SavedScoreChoice&)>& videos_would_use) {
    std::vector<SavedScoreChoice> choices;
    for (const SavedScoreFile& file : comparison.scores) {
        if (file.key == key) {
            choices.push_back({file.file, file.saved, std::nullopt});
        }
    }
    if (choices.size() < 2) {  // 0 or 1 file: nothing to choose between
        return choices.empty() ? std::nullopt : std::optional(choices.front().file);
    }
    for (SavedScoreChoice& choice : choices) {
        if (const SavedScore* score = score_of(choice.file); score != nullptr && !score->outdated) {
            choice.provenance = std::visit([](const auto& metric) { return metric.provenance; }, score->metric);
        }
    }
    return pick_saved_score(choices, rule, videos_would_use).value_or(choices.front().file);
}

VideosWouldUse::VideosWouldUse(const Settings& settings, std::function<bool(VshipBuild)> gpu_can_score)
    : settings_(settings), gpu_can_score_(std::move(gpu_can_score)) {}

bool VideosWouldUse::operator()(const SavedComparison& saved, const std::string& key, const SavedScoreChoice& choice) {
    const auto* metric = find_metric(key);
    if (!metric || !choice.provenance) {
        return false;
    }
    auto found = videos_.find(saved.folder);
    if (found == videos_.end()) {
        std::optional<Videos> videos;
        if (const auto context = saved_comparison(saved.folder)) {
            videos.emplace();
            videos->source = context->first.source_info;
            videos->distorted = context->first.distorted_info;
            videos->resolution_test = context->first.resample_target.has_value();
        }
        found = videos_.emplace(saved.folder, std::move(videos)).first;
    }
    if (!found->second) {
        return false;
    }
    const VideoInfo& source = found->second->source;
    const VideoInfo& distorted = found->second->distorted;
    VmafOptions options;  // default options as used by the Videos tab
    settings_.take_default_routes(options);
    settings_.take_default_metrics(options);
    try {
        CvvdpSettings cvvdp;
        if (key == "cvvdp") {
            const auto display = cvvdp_preset_named(settings_.cvvdp_default_preset, settings_.cvvdp_presets_json);
            cvvdp = display ? display->settings : automatic_cvvdp_preset(&source).settings;
        }
        return run_takes(
            saved.folder, metric_spec(options, *metric, cvvdp), choice.file, *choice.provenance,
            chosen_backend(key, options.devices),
            [this, &options](const std::string& name) { return gpu_can_score_(options.devices.vship_build(name)); },
            colour_tags(source, distorted), found->second->resolution_test);
    } catch (const std::invalid_argument&) {
        // Metric cannot be computed under current settings, so Videos tab would not use it.
    }
    return false;
}

std::map<std::string, std::filesystem::path> saved_scores_by_rule(const SavedComparison& comparison,
                                                                  const SavedScoreRule& rule, SavedScoreReads& reads,
                                                                  VideosWouldUse* videos_would_use) {
    const auto score_of = [&reads](const std::filesystem::path& file) { return read_once(reads, file); };
    std::map<std::string, std::filesystem::path> chosen;
    for (const std::string& key : comparison.keys()) {
        std::function<bool(const SavedScoreChoice&)> videos;
        if (videos_would_use != nullptr) {
            videos = [videos_would_use, &comparison, &key](const SavedScoreChoice& choice) {
                return (*videos_would_use)(comparison, key, choice);
            };
        }
        if (const std::optional<std::filesystem::path> file =
                saved_score_by_rule(comparison, key, rule, score_of, videos)) {
            chosen[key] = *file;
        }
    }
    return chosen;
}

namespace {

// Prepares `<v2>/.deleted` as a staging folder for atomic comparison deletion and cleans
// out any leftover entries from previous deletes (leaving `.deleted` itself intact so
// concurrent CLI/GUI deletes don't race; #221). Returns nullopt if unsafe or unavailable.
std::optional<std::filesystem::path> emptied_aside(const std::filesystem::path& v2) {
    const std::filesystem::path aside = v2 / ".deleted";
    // Refuse if .deleted is a symlink or junction so we never clear or move into a foreign target.
    std::error_code ignored;
    const std::filesystem::file_type type = std::filesystem::symlink_status(aside, ignored).type();
    if (type != std::filesystem::file_type::directory && type != std::filesystem::file_type::not_found) {
        return std::nullopt;
    }
    ignored.clear();
    std::filesystem::directory_iterator left(aside, ignored);
    for (; !ignored && left != std::filesystem::directory_iterator(); left.increment(ignored)) {
        std::error_code still_open;
        std::filesystem::remove_all(left->path(), still_open);
    }
    std::error_code error;
    std::filesystem::create_directory(aside, error);  // non-recursive: don't recreate a missing v2 root
    return error ? std::nullopt : std::optional(aside);
}

// Atomically moves one comparison folder into `.deleted/<name>.<rand>` before removing it.
// Moving first ensures a locked file never leaves a half-deleted folder in `v2/` (any
// files still locked in `.deleted` are cleaned up on the next delete).
bool delete_one(cache_parts::FolderEdit& edit, const std::filesystem::path& v2, const std::filesystem::path& aside,
                const SavedComparison& comparison) {
    // Safety guard: only delete direct children of v2 that contain context.json.
    std::error_code error;
    const std::filesystem::path folder = std::filesystem::weakly_canonical(comparison.folder, error);
    if (error || folder.parent_path() != v2 || !std::filesystem::exists(folder / "context.json", error)) {
        return false;
    }
    std::random_device random;
    const std::filesystem::path moved =
        aside / platform::path_from_text(platform::path_text(folder.filename()) + "." + std::to_string(random()));
    std::filesystem::rename(folder, moved, error);
    if (error) {
        return false;  // rename refused (file in use): folder left intact
    }
    edit.changed(folder);  // notify index that folder is gone from v2
    std::filesystem::remove_all(moved, error);
    return true;
}

// Returns true if `folder` was already removed (e.g. by another instance) while `v2/` is still reachable.
bool gone_already(const std::filesystem::path& base, const std::filesystem::path& folder) {
    std::error_code error;
    const bool there = std::filesystem::exists(folder / "context.json", error);
    return !there && !error && std::filesystem::is_directory(base / cache_parts::format_folder, error);
}

}  // namespace

std::vector<bool> delete_saved_comparisons(const std::filesystem::path& base,
                                           const std::vector<SavedComparison>& comparisons) {
    // Batch index notification across all target folders in a single FolderEdit transaction.
    std::vector<std::filesystem::path> folders;
    for (const SavedComparison& comparison : comparisons) {
        std::error_code error;
        const std::filesystem::path folder = base / cache_parts::format_folder / comparison.folder.filename();
        if (!comparison.folder.filename().empty() && std::filesystem::is_directory(folder, error)) {
            folders.push_back(folder);
        }
    }
    cache_parts::FolderEdit edit(std::move(folders));
    std::vector<bool> gone(comparisons.size(), false);
    // Retry once for folders transiently locked on Windows (e.g. antivirus or search indexer).
    for (int attempt = 0; attempt < 2 && std::find(gone.begin(), gone.end(), false) != gone.end(); ++attempt) {
        std::error_code error;
        const std::filesystem::path v2 = std::filesystem::weakly_canonical(base / cache_parts::format_folder, error);
        const std::optional<std::filesystem::path> aside = error ? std::nullopt : emptied_aside(v2);
        if (!aside) {
            continue;
        }
        for (std::size_t i = 0; i < comparisons.size(); ++i) {
            gone[i] = gone[i] || delete_one(edit, v2, *aside, comparisons[i]);
        }
    }
    return gone;
}

ClearedResults delete_and_count(const std::filesystem::path& base, const std::vector<SavedComparison>& comparisons) {
    const std::vector<bool> gone = delete_saved_comparisons(base, comparisons);
    ClearedResults cleared;
    for (std::size_t i = 0; i < comparisons.size(); ++i) {
        if (gone[i]) {
            ++cleared.removed;
        } else if (!gone_already(base, comparisons[i].folder)) {
            cleared.failed.push_back(comparisons[i].folder);
        }
    }
    return cleared;
}

}  // namespace vml
