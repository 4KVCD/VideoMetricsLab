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

// The metric's place in the app's order (unknown metrics last).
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

// A YUV metric's Y plane is saved in its plain metric's file (metric_path):
// listed under the Y's key too, from that file, where the folder has the
// YUV metric's planes and no file of the Y's own (one saved before). The
// file's bytes are counted once, under the plain metric.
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

// A text as the Filter compares it: composed as typed (a macOS file name's
// accents may be apart), then case-folded.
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

// The metric's scores in the app's order, each metric's newest first.
void sort_scores(std::vector<SavedScoreFile>& scores) {
    std::stable_sort(scores.begin(), scores.end(), [](const SavedScoreFile& a, const SavedScoreFile& b) {
        const std::size_t x = order_of(a.key);
        const std::size_t y = order_of(b.key);
        return x != y ? x < y : a.key != b.key ? a.key < b.key : a.saved > b.saved;
    });
}

// The comparisons as the index has them, their references not yet looked
// for (references_found).
std::vector<SavedComparison> from_index(const std::filesystem::path& base, std::vector<IndexedComparison> indexed,
                                        UnreadableSaves unreadable) {
    std::vector<SavedComparison> list;
    list.reserve(indexed.size());
    const std::filesystem::path root = base / cache_parts::format_folder;
    for (IndexedComparison& comparison : indexed) {
        if (!comparison.readable && unreadable == UnreadableSaves::left_out) {
            continue;  // as the folders' listing leaves it out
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
            saved.reference_checked = true;  // nothing to score it again from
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
    // Each distinct reference once, by what its check reads.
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
    // Several at a time: on a share each look is a few round trips to the
    // server, waited for (8 at once took 30 on one from 0.6-1.0 s to 0.2 s,
    // its file details no longer cached).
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
        return {};  // a first reading of the index stopped: nobody waits for the list
    }
    // Without an index: every folder read.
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
            saved.reference_found = false;  // nothing to score it again from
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
    for (const std::string& key : comparison.keys()) {
        for (const SavedScoreFile* file : score_files_in_load_order(comparison, key, chosen)) {
            if (auto score = read(file->file); score && !score->outdated) {
                // Under the key listed: a YUV metric's Y is read from its plain metric's file (list_luma_planes).
                std::visit(
                    [&loaded, &key](auto&& metric) {
                        metric.key = key;
                        loaded->first.metric_results.add(std::move(metric));
                    },
                    std::move(score->metric));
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

// "2.6 (0123456789ab)" as numbers, {2, 6}: compared part by part; none known: empty, oldest.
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
                break;  // the version ends at the first that is neither a digit nor a dot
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
    // Newest first, whatever order they came in.
    std::stable_sort(usable.begin(), usable.end(),
                     [](const SavedScoreChoice* a, const SavedScoreChoice* b) { return a->saved > b->saved; });
    if (rule.pick == "videos" && videos_would_use) {
        for (const SavedScoreChoice* choice : usable) {
            if (videos_would_use(*choice)) {
                return choice->file;
            }
        }
        // None the Videos tab would take: the newest.
    }
    const auto device_rank = [&rule](const MetricProvenance& made) {
        // A score made on neither device ("unknown") is first only for any.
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
        return false;  // as they are: newest first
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
    if (choices.size() < 2) {  // nothing to choose; usable or not, it's the one there is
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
    if (!found->second || !choice.provenance) {
        return false;
    }
    const VideoInfo& source = found->second->source;
    const VideoInfo& distorted = found->second->distorted;
    VmafOptions options;  // a new video's, as the Videos tab starts one
    settings_.take_default_routes(options);
    settings_.take_default_metrics(options);
    const std::optional<CvvdpPreset> display =
        cvvdp_preset_named(settings_.cvvdp_default_preset, settings_.cvvdp_presets_json);
    const CvvdpSettings cvvdp = display ? display->settings : automatic_cvvdp_preset(&source).settings;
    try {
        const AnalysisRequest request =
            analysis_request(options, {key}, automatic_perceptual_backends, cvvdp, source, distorted);
        for (const MetricRequestSpec& spec : request.metrics) {
            if (spec.key != key) {
                continue;
            }
            const auto device = automatic_perceptual_backends.find(key);
            const VshipBuild build = options.vship_build;
            return run_takes(
                saved.folder, spec, choice.file, *choice.provenance,
                device == automatic_perceptual_backends.end() ? std::nullopt : std::optional(device->second),
                [this, build](const std::string&) { return gpu_can_score_(build); }, colour_tags(source, distorted),
                found->second->resolution_test);
        }
    } catch (const std::invalid_argument&) {
        // No way to calculate it with these settings: the Videos tab takes none.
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

// The folder a delete moves comparisons into, under `v2` (its canonical path),
// emptied of what deletes before left; none where it cannot be used.
//
// Each comparison moves there under a name of its own (delete_one): a
// leftover of the same one (one of its files still open then) does not block
// it, and a delete from vml-cli and one from the app at once do not take each
// other's .deleted folder away (#221's review). Only what is in it is
// cleared, never the folder itself, which another delete may be moving into.
std::optional<std::filesystem::path> emptied_aside(const std::filesystem::path& v2) {
    const std::filesystem::path aside = v2 / ".deleted";
    // Only a folder of v2's own, or none yet: were it a link (a junction or
    // symlink someone made), clearing it would empty the folder it points to,
    // and the comparisons would be moved there.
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
    std::filesystem::create_directory(aside, error);  // never v2 too: one that went away is not made empty
    return error ? std::nullopt : std::optional(aside);
}

// delete_saved_comparison's work, within the caller's `edit`, with `v2`'s
// canonical path and its `aside` (emptied_aside): whether it deleted it.
//
// Moved aside first, whole or not at all, then deleted: deleted where it is,
// file by file, a file open without leave to delete it (a details reader, a
// lookup, an antivirus) stopped it half-way, its context.json already gone,
// and what was left was listed by nothing and deletable by nothing. Moved, it
// is no comparison of v2's any more (none is listed two folders down);
// whatever of it cannot be deleted now is at the next delete.
bool delete_one(cache_parts::FolderEdit& edit, const std::filesystem::path& v2, const std::filesystem::path& aside,
                const SavedComparison& comparison) {
    // Only a comparison's own folder, directly under v2: never more.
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
        return false;  // refused (one of its files in use): nothing of it deleted
    }
    edit.changed(folder);  // gone from v2
    std::filesystem::remove_all(moved, error);
    return true;
}

// Whether the comparison in `folder` is no longer there, deleted by another
// VideoMetricsLab, say: only where `base`'s v2 folder still answers. On a
// share or drive that went away everything reads as not found.
bool gone_already(const std::filesystem::path& base, const std::filesystem::path& folder) {
    std::error_code error;
    const bool there = std::filesystem::exists(folder / "context.json", error);
    return !there && !error && std::filesystem::is_directory(base / cache_parts::format_folder, error);
}

}  // namespace

bool delete_saved_comparison(const std::filesystem::path& base, const SavedComparison& comparison) {
    return delete_saved_comparisons(base, {comparison}).front();
}

std::vector<bool> delete_saved_comparisons(const std::filesystem::path& base,
                                           const std::vector<SavedComparison>& comparisons) {
    // The index told once before and once after all of them (one
    // transaction each): should the process end in between, the next
    // listing reads what is left of them again.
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
    // Those refused tried once more after the rest: Windows moves no folder
    // while any file in it is open, even for the moment an antivirus or the
    // search index reads it.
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
